use super::super::exec::ExecMode;
use super::super::{ContinuousDeviceRing, ResidentEvalControls};
use super::planner::{
    self, ContinuousUpdateRequest, ResidentContinuousPlanner, ResidentPlanRequest,
};
use super::{ContinuousOptim, PolicyOptim, TdMpc2ResidentContinuousConfig};
use crate::toolkit::nets::{ContinuousNets, LatentModel, QSAEnsemble, TanhGaussianPolicy};
use crate::toolkit::{backend, nets};
use crate::{validation, wedge, wedge_algo};
use burn::optim::AdamConfig;
use burn::tensor::{Tensor, TensorData};
use cubecl::future;
use gymnasium::envs::{ResidentContinuousEnv, WgpuResidentPendulum};
use rand::RngExt;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use std::fs;
use std::path::Path;

/// Host-only validation regression: an update-enabled ring must hold one complete
/// `train_horizon + 1` window per lane. Collection-only diagnostics do not sample windows and
/// must keep accepting the same small ring.
#[test]
fn review_wedge_tdmpc2_continuous_rejects_update_ring_without_one_window_per_lane() {
    let mut config = TdMpc2ResidentContinuousConfig {
        num_envs: 2,
        iterations: 1,
        rollout_steps: 1,
        prefill_steps: 0,
        batch_size: 2,
        replay_cap: 2,
        train_horizon: 1,
        update: true,
        ..Default::default()
    };
    let error = super::validate_resident_config::<WgpuResidentPendulum>(&config, 2, 1)
        .expect_err("two transitions cannot form one two-step window per lane");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));

    config.update = false;
    assert!(
        super::validate_resident_config::<WgpuResidentPendulum>(&config, 2, 1).is_ok(),
        "no-update collection does not sample training windows"
    );

    config.update = true;
    config.replay_cap = 4;
    assert!(
        super::validate_resident_config::<WgpuResidentPendulum>(&config, 2, 1).is_ok(),
        "two transitions per lane are sufficient for a two-step window"
    );
}

/// Host-only validation regression: the resident planner keeps at most `n - 1` of its `n`
/// candidates as elites and refuses a single candidate, so validation must refuse one first
/// rather than admit a config the planner then rejects mid-run.
#[test]
fn review_wedge_tdmpc2_continuous_rejects_a_single_planner_candidate() {
    let mut config = TdMpc2ResidentContinuousConfig {
        plan_samples: 1,
        plan_pi_samples: 0,
        plan_elites: 1,
        ..Default::default()
    };
    let error = super::validate_resident_config::<WgpuResidentPendulum>(&config, 1, 1)
        .expect_err("one planner candidate cannot leave an elite and a non-elite");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
    assert!(
        super::validate_resident_eval_config::<WgpuResidentPendulum>(&config, 1).is_err(),
        "evaluation plans with the same planner"
    );

    config.plan_pi_samples = 1;
    super::validate_resident_config::<WgpuResidentPendulum>(&config, 1, 1)
        .expect("two candidates, one sampled and one from the policy, are enough");
}

/// Host-only eval regression: lane count 256 belongs to the evaluator. The checkpoint config
/// has a valid training ring at one lane (257 slots and batch 257), so eval must not floor that
/// training capacity against its unrelated 256 lanes.
#[test]
fn review_wedge_tdmpc2_continuous_eval_ignores_training_replay_rounding() {
    let config = TdMpc2ResidentContinuousConfig {
        num_envs: 1,
        replay_cap: 257,
        batch_size: 257,
        ..Default::default()
    };
    super::validate_resident_config::<WgpuResidentPendulum>(&config, 1, 1)
        .expect("training replay is valid at its one training lane");
    assert!(
        super::validate_resident_config::<WgpuResidentPendulum>(&config, 256, 1).is_err(),
        "training validation must retain floor-to-lanes rejection at 256 lanes"
    );
    super::validate_resident_eval_config::<WgpuResidentPendulum>(&config, 1)
        .expect("eval lane count must not invalidate the checkpoint's training replay");
}

/// Pin the native and browser elite selectors to their supported execution surfaces.
/// Browser code must avoid `topk_with_indices`, which performs a synchronous device read.
#[test]
fn resident_tdmpc2_continuous_selects_elites_in_one_place() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/wedge/tdmpc2_continuous/planner.rs");
    let source = fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!("expected src/wedge/tdmpc2_continuous/planner.rs to exist: {error}")
    });
    let production = match source.find("\nmod tests {") {
        Some(index) => &source[..index],
        None => &source[..],
    };
    assert!(
        production.contains("fn select_elites("),
        "the per-adapter elite selection must live in one named helper"
    );
    // CALL-SITE counts (leading `.` / exact statement): the rustdoc around them legitimately
    // NAMES both selectors to explain why the branch exists.
    assert_eq!(
        production.matches(".topk_with_indices(").count(),
        1,
        "the host-sort selector must be called from exactly one place — the native arm of \
             `select_elites`. A second call site means a planner twin is back, and it would panic \
             on wasm if the browser ever reached it"
    );
    assert_eq!(
        production
            .matches("let amax = work.clone().argmax(1);")
            .count(),
        1,
        "the wasm-safe iterated-masked-argmax selector must be implemented exactly once"
    );
    assert_eq!(
        production
            .matches("select_elites(score, elites, n, n_env, device, mode)")
            .count(),
        1,
        "the ONE shared planner must reach elite selection through the ONE helper"
    );
}

/// A small continuous-resident TD-MPC2 run exercises collection, host-sampled MPPI planning,
/// the device window loss, policy and EMA updates, and planned evaluation. It checks finite
/// update losses and eval returns. Six iterations cover the training path without checking for
/// a solve. The test also exercises the continuous ring, the resident planner, Q(z,a) masks,
/// and the checkpoint-less path.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks continuous resident rollout, loss, and checkpoint path"
)]
fn tdmpc2_resident_continuous_smoke_runs_and_loss_is_finite() {
    use burn::module::Module;
    use rand::SeedableRng;
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = TdMpc2ResidentContinuousConfig {
        iterations: 6,
        num_envs: 8,
        rollout_steps: 8,
        prefill_steps: 64, // ~1 iteration of prefill (8*8), then updates fire
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 3,
        train_horizon: 1,
        batch_size: 32,
        updates_per_iter: 4,
        plan_samples: 24,
        plan_pi_samples: 6,
        plan_elites: 8,
        plan_iters: 2,
        replay_cap: 8 * 64,
        eval_every: 3,
        eval_steps: 32,
        seed: 0,
        ..Default::default()
    };
    // Drive the loop directly so we can inspect a per-update loss (the public entry discards it).
    let dev = backend::device();
    dev.seed(config.seed);
    let (n, obs_dim, action_dim) = (
        config.num_envs,
        WgpuResidentPendulum::OBS_DIM,
        WgpuResidentPendulum::ACT_DIM,
    );
    let (alo, ahi) = (
        WgpuResidentPendulum::ACTION_LOW,
        WgpuResidentPendulum::ACTION_HIGH,
    );
    let cap = wedge_algo::lane_rounded_capacity(config.replay_cap, n)
        .expect("the configured replay capacity must fit whole environment lanes");
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut nets: ContinuousNets = ContinuousNets {
        model: LatentModel::new(
            obs_dim,
            action_dim,
            config.latent,
            config.hidden,
            &dev,
            None,
        ),
        q: QSAEnsemble::new(config.num_q, config.latent, action_dim, config.hidden, &dev),
    };
    let mut policy = TanhGaussianPolicy::new(config.latent, action_dim, config.hidden, &dev);
    let mut optim: ContinuousOptim = nets::adam_config(config.grad_clip).init();
    let mut pi_optim: PolicyOptim = AdamConfig::new().init();
    let mut target_q = nets.q.clone();
    // Per-dim bounds preserve scalar behavior when `action_dim = 1`.
    let (alo_d, ahi_d) = (
        WgpuResidentPendulum::ACTION_LOW_PER_DIM,
        WgpuResidentPendulum::ACTION_HIGH_PER_DIM,
    );
    let (mid_c, half_c) = planner::box_tensors(alo_d, ahi_d, &dev);
    let (mid_a, half_a) = planner::box_tensors(alo_d, ahi_d, &dev);
    let half_range = 0.5 * (ahi - alo);
    let mut replay = ContinuousDeviceRing::new(cap, n, obs_dim, action_dim, &dev);
    let mut env = WgpuResidentPendulum::new(
        n,
        validation::wrapping_seed(config.seed, 1).expect("training seed offset must not overflow"),
    );
    let env_device = ResidentContinuousEnv::device(&env).clone();
    env.reset();

    let mut updates_run = 0usize;
    let mut last_loss = f32::NAN;
    for iteration in 0..config.iterations {
        let collected_before = iteration * n * config.rollout_steps;
        {
            let model_valid = nets.model.valid();
            let q_valid = nets.q.valid();
            let policy_valid = policy.valid();
            for step_i in 0..config.rollout_steps {
                let steps_done = collected_before + step_i * n;
                let prefill = steps_done < config.prefill_steps;
                let s_t = wedge::resident_obs(&env, n, obs_dim, &env_device)
                    .expect(wedge::BRIDGE_INVARIANT);
                let action_host: Vec<f32> = if prefill {
                    (0..n * action_dim)
                        .map(|_| rng.random_range(alo..ahi))
                        .collect()
                } else {
                    let z0 = model_valid.encode(s_t.clone(), None);
                    let plans =
                        future::block_on(planner::plan_batch_resident_on(ResidentPlanRequest {
                            model: &model_valid,
                            q: &q_valid,
                            policy: &policy_valid,
                            initial_latent: &z0,
                            config: &config,
                            midpoint: &mid_c,
                            half_width: &half_c,
                            action_low: alo_d,
                            action_high: ahi_d,
                            device: &dev,
                            mode: ExecMode::Native,
                        }))
                        .expect("the shared MPPI planner must run");
                    let mut acts = vec![0.0f32; n * action_dim];
                    for (e, (mean, std)) in plans.iter().enumerate() {
                        for k in 0..action_dim {
                            let floor = config.explore_std * half_range;
                            let s = std[k].max(floor);
                            let eps: f32 = <StandardNormal as Distribution<f32>>::sample(
                                &StandardNormal,
                                &mut rng,
                            );
                            acts[e * action_dim + k] = (mean[k] + s * eps).clamp(alo, ahi);
                        }
                    }
                    acts
                };
                let action_t =
                    Tensor::<2>::from_data(TensorData::new(action_host, [n, action_dim]), &dev);
                // Flatten to `[n * action_dim]`; `action_dim = 1` retains the scalar bridge layout.
                let step = wedge::step_continuous(
                    &mut env,
                    wedge::float_handle(action_t.clone().reshape([n * action_dim])),
                )
                .expect(wedge::BRIDGE_INVARIANT);
                let reward_t = wedge::step_reward(&step, n, &env_device)
                    .expect(wedge::BRIDGE_INVARIANT)
                    .mul_scalar(config.reward_scale);
                let terminated_t = wedge::step_terminated(&step, n, &env_device)
                    .expect(wedge::BRIDGE_INVARIANT)
                    .float();
                let first_t = wedge::step_first(&step, n, &env_device)
                    .expect(wedge::BRIDGE_INVARIANT)
                    .float();
                replay.push(s_t, action_t, reward_t, terminated_t, first_t);
            }
        }
        let prefilled = collected_before + config.rollout_steps * n >= config.prefill_steps;
        if prefilled && replay.filled() >= config.batch_size {
            for _ in 0..config.updates_per_iter {
                let Some(w) =
                    replay.sample_windows(config.batch_size, config.train_horizon, &mut rng)
                else {
                    break;
                };
                let (u_nets, u_policy, u_optim, u_pi, loss_t) =
                    planner::tdmpc2_continuous_update(ContinuousUpdateRequest {
                        nets,
                        policy,
                        target_q: &target_q,
                        window: &w,
                        config: &config,
                        optim,
                        policy_optim: pi_optim,
                        midpoint: &mid_a,
                        half_width: &half_a,
                        rng: &mut rng,
                        device: &dev,
                    });
                nets = u_nets;
                policy = u_policy;
                optim = u_optim;
                pi_optim = u_pi;
                target_q = target_q.soft_update(&nets.q, config.q_ema_tau);
                let loss = loss_t.into_data().try_to_vec::<f32>().expect("loss export")[0];
                assert!(loss.is_finite(), "update loss must be finite, got {loss}");
                last_loss = loss;
                updates_run += 1;
            }
        }
    }
    assert!(
        updates_run > 0,
        "no updates occurred; prefill schedule exceeds this test's run length"
    );
    assert!(last_loss.is_finite(), "final loss must be finite");

    let ev = wedge::mean_or_zero(
        &future::block_on(planner::greedy_plan_returns_on::<WgpuResidentPendulum>(
            ResidentContinuousPlanner {
                model: &nets.model.valid(),
                q: &nets.q.valid(),
                policy: &policy.valid(),
                config: &config,
            },
            ResidentEvalControls {
                lanes: 8,
                steps: 32,
                seed: validation::evaluation_reset_seed(config.seed),
            },
            &dev,
            ExecMode::Native,
            None,
        ))
        .expect("the shared planned rollout must run"),
    );
    assert!(
        ev.is_finite(),
        "planned eval return must be finite, got {ev}"
    );
}

#[test]
fn direct_resident_continuous_tdmpc2_reports_invalid_config_without_device_work() {
    // These entries admit through the runtime context BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = TdMpc2ResidentContinuousConfig {
        iterations: 0,
        num_envs: 1,
        ..Default::default()
    };
    let error = super::train_tdmpc2_resident_continuous::<WgpuResidentPendulum>(&config)
        .expect_err("invalid resident continuous TD-MPC2 config must be returned");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
}

/// A planned-collection action is the mean shifted by `std * eps`, clamped to the action box.
#[test]
fn explored_action_shifts_the_mean_by_scaled_noise_and_clamps_to_the_box() {
    let explored = super::training::explored_action;
    assert!((explored(0.1, 0.5, 0.4, -1.0, 1.0) - 0.3).abs() < 1e-6);
    assert!((explored(0.1, 0.5, -0.4, -1.0, 1.0) + 0.1).abs() < 1e-6);
    assert_eq!(
        explored(0.9, 0.5, 2.0, -1.0, 1.0),
        1.0,
        "clamped to the upper bound"
    );
    assert!(
        (explored(-0.9, 0.5, -2.0, -2.0, 1.0) + 1.9).abs() < 1e-6,
        "inside a wider lower bound"
    );
}
