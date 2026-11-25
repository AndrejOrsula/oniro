use super::super::exec::{self, ExecMode, RESIDENT_DISCRETE_ENV};
use super::super::{DeviceRing, ResidentEvalControls};
use super::{PlannerTables, TdMpc2Optim, TdMpc2ResidentConfig};
use crate::runtime::RuntimeContext;
use crate::toolkit::nets::{LatentModel, QEnsemble, TdMpc2Nets};
use crate::toolkit::{backend, nets};
use crate::wedge::ResidentRun;
use crate::wedge::exec::{TdMpc2ResidentEvalFn, TdMpc2ResidentRunFn};
use crate::wedge::tdmpc2_continuous::TdMpc2ResidentContinuousConfig;
use crate::{tdmpc2, validation, wedge, wedge_algo};
use burn::tensor::{Distribution, Tensor};
use cubecl::future;
use gymnasium::envs::{ResidentDiscreteEnv, WgpuResidentCartPole, WgpuResidentPendulum};
use rand::rngs::StdRng;
use std::path::Path;
use std::time::Duration;
use std::{fs, ptr, thread};

/// Host-only validation regression: an update-enabled ring must hold one complete
/// `train_horizon + 1` window per lane. Collection-only diagnostics do not sample windows and
/// must keep accepting the same small ring.
/// resident TD-MPC2 restarts `iteration` at 0 on resume, so a chain of segments
/// carrying one `[run] schedule_steps` span must still walk the exploration decay exactly as
/// one unsegmented run does once each segment's prefill has passed.
#[test]
fn a_segment_chain_on_one_schedule_span_matches_the_unsegmented_exploration() {
    let (total, segment) = (12, 4);
    let config = |iterations, schedule| TdMpc2ResidentConfig {
        iterations,
        prefill_steps: 0,
        schedule,
        ..Default::default()
    };
    let whole: Vec<u64> = (0..total)
        .map(|iteration| super::collection_epsilon(&config(total, None), iteration, 1).to_bits())
        .collect();
    let chain = |spanned: bool| -> Vec<u64> {
        (0..total)
            .step_by(segment)
            .flat_map(|offset| {
                let segment_config = config(
                    segment,
                    spanned.then_some(crate::ScheduleSpan {
                        offset,
                        horizon: total,
                    }),
                );
                (0..segment)
                    .map(|iteration| {
                        super::collection_epsilon(&segment_config, iteration, 1).to_bits()
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    assert_eq!(chain(true), whole);
    assert_ne!(
        chain(false),
        whole,
        "without a schedule span, each resumed segment restarts its schedule"
    );
    // The random prefill still covers each run's own first steps.
    let prefill = TdMpc2ResidentConfig {
        prefill_steps: 10,
        ..config(
            segment,
            Some(crate::ScheduleSpan {
                offset: 8,
                horizon: total,
            }),
        )
    };
    assert_eq!(super::collection_epsilon(&prefill, 0, 9), 1.0);
}

#[test]
fn review_wedge_tdmpc2_rejects_update_ring_without_one_window_per_lane() {
    let mut config = TdMpc2ResidentConfig {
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
    let error = super::validate_resident_config::<WgpuResidentCartPole>(&config, 2, 1)
        .expect_err("two transitions cannot form one two-step window per lane");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));

    config.update = false;
    assert!(
        super::validate_resident_config::<WgpuResidentCartPole>(&config, 2, 1).is_ok(),
        "no-update collection does not sample training windows"
    );

    config.update = true;
    config.replay_cap = 4;
    assert!(
        super::validate_resident_config::<WgpuResidentCartPole>(&config, 2, 1).is_ok(),
        "two transitions per lane are sufficient for a two-step window"
    );
}

/// Host-only eval regression: lane count 256 belongs to the evaluator. The checkpoint config
/// has a valid training ring at one lane (257 slots and batch 257), so eval must not floor that
/// training capacity against its unrelated 256 lanes.
#[test]
fn review_wedge_tdmpc2_eval_ignores_training_replay_rounding() {
    let config = TdMpc2ResidentConfig {
        num_envs: 1,
        replay_cap: 257,
        batch_size: 257,
        ..Default::default()
    };
    super::validate_resident_config::<WgpuResidentCartPole>(&config, 1, 1)
        .expect("training replay is valid at its one training lane");
    assert!(
        super::validate_resident_config::<WgpuResidentCartPole>(&config, 256, 1).is_err(),
        "training validation must retain floor-to-lanes rejection at 256 lanes"
    );
    super::validate_resident_eval_config::<WgpuResidentCartPole>(&config, 1)
        .expect("eval lane count must not invalidate the checkpoint's training replay");
}

/// The resident discrete env's shape metadata, which production code derives every width from,
/// bound locally so these tests need no module-level CartPole constants.
const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

/// Both resident bodies' eval cadence call (`wedge::eval_due`).
const EVAL_SCHEDULE: &str = "eval_due(config.eval_every, iteration, config.iterations)";

/// Everything in this family source file BEFORE its unit-test module. The test modules legitimately
/// name the CartPole-hardwired constructs and the SYNC oracles, so the structural scans below look
/// only at production code.
#[must_use]
fn tdmpc2_production_section(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    let source = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
    let mut production = match source.find("\nmod tests {") {
        Some(index) => source[..index].to_string(),
        None => source,
    };
    if relative == "src/wedge/tdmpc2_continuous.rs" {
        for child in [
            "src/wedge/tdmpc2_continuous/training.rs",
            "src/wedge/tdmpc2_continuous/planner.rs",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(child);
            production.push_str(
                &fs::read_to_string(&path)
                    .unwrap_or_else(|error| panic!("expected {child} to exist: {error}")),
            );
        }
    }
    production
}

#[must_use]
fn without_whitespace(source: &str) -> String {
    source.chars().filter(|ch| !ch.is_whitespace()).collect()
}

/// Resident TD-MPC2 has exactly one per-iteration implementation per action kind, one MPPI
/// planner, and one greedy planned rollout per kind; every surface reaches them through an
/// adapter.
///
/// Host-only.
/// The blocking adapters for both native faces use cubecl's own executor
/// (`cubecl::future`, imported as `future`), not another crate's `block_on`.
#[test]
fn resident_tdmpc2_adapters_block_on_the_cubecl_executor() {
    for file in ["src/wedge/tdmpc2.rs", "src/wedge/tdmpc2_continuous.rs"] {
        assert!(
            tdmpc2_production_section(file).contains("use cubecl::future;"),
            "{file}: the blocking adapters must run on cubecl's own executor"
        );
    }
}

#[test]
fn resident_tdmpc2_has_one_execution_body_per_action_kind() {
    let discrete = tdmpc2_production_section("src/wedge/tdmpc2.rs");
    for (marker, what) in [
        (
            "for iteration in 0..config.iterations",
            "per-iteration loop",
        ),
        (
            "if steps_done < config.prefill_steps {",
            "ε / prefill schedule",
        ),
        (
            "let action_t = greedy_t.mask_where(coin, explore_pick);",
            "per-lane ε-greedy action mix",
        ),
        (
            "target_q = target_q.soft_update(&nets.q, config.q_ema_tau);",
            "EMA target-Q step",
        ),
        (EVAL_SCHEDULE, "eval schedule"),
        (
            "replay.push(s_t, action_t, reward_t, terminated_t, first_t);",
            "device-ring push",
        ),
        (
            "alive = alive.advance(term_k, first_k);",
            "window alive-prefix mask",
        ),
    ] {
        assert_eq!(
            discrete.matches(marker).count(),
            1,
            "src/wedge/tdmpc2.rs must implement the {what} exactly once. A second occurrence \
                 means the sync/browser TWIN is back, and a fix to {marker:?} would again have to \
                 be applied in more than one place"
        );
    }

    let continuous = tdmpc2_production_section("src/wedge/tdmpc2_continuous.rs");
    for (marker, what) in [
        (
            "for iteration in 0..config.iterations",
            "per-iteration loop",
        ),
        (
            "let prefill = steps_done < config.prefill_steps;",
            "off-policy prefill boundary",
        ),
        (
            // Production explores against per-dim bounds through `explored_action`; the scalar
            // oracle uses a separate `.clamp(alo, ahi)` marker.
            "= explored_action(",
            "explore-floor action sample",
        ),
        (
            "target_q = target_q.soft_update(&nets.q, config.q_ema_tau);",
            "EMA target-Q step",
        ),
        (EVAL_SCHEDULE, "eval schedule"),
        (
            // Production clamps each candidate per dim; its shape comment distinguishes this
            // draw from the refit mean clamp. The scalar oracle uses
            // `.clamp(action_low, action_high)`.
            ".min_pair(high_b.clone()); // [n_env,n_sample,d]",
            "MPPI candidate draw",
        ),
        (
            "score = score + survival.mul(vterm).mul_scalar(discount);",
            "MPPI terminal-value bootstrap",
        ),
        (
            // Production and oracle both apply the per-dim `clamp_min` floor.
            "std_steps.push(v.sqrt().max_pair(min_std_b.clone()));",
            "MPPI elite variance refit",
        ),
        (
            "let flat: Vec<f32> = plans.iter().flat_map(|(m, _)| m.iter().copied()).collect();",
            "greedy plan-mean execution",
        ),
    ] {
        assert_eq!(
            continuous.matches(marker).count(),
            1,
            "src/wedge/tdmpc2_continuous.rs must implement the {what} exactly once. A second \
                 occurrence means the sync/browser TWIN is back, and a fix to {marker:?} would \
                 again have to be applied in more than one place"
        );
    }

    // Each action kind's browser seam is the shared body with the UI hooks attached...
    assert!(
        discrete.contains("tdmpc2_resident_body::<"),
        "the discrete browser seam must delegate to the shared async body"
    );
    assert!(
        continuous.contains("tdmpc2_resident_continuous_body::<"),
        "the continuous browser seam must delegate to the shared async body"
    );
    // ...and each file's native run AND checkpoint-eval entries are BLOCKING adapters over that
    // same async code, driven by cubecl's own executor (`read_sync` IS `block_on(read_async)`),
    // not second implementations. TWO call sites per file, not one: unlike `dqn`, this family
    // owns its checkpoint eval as well as its run entry on BOTH faces. The trailing `(` keeps
    // this a CALL-SITE count: the adapters' rustdoc names `cubecl::future::block_on` without one.
    for (file, source) in [
        ("src/wedge/tdmpc2.rs", &discrete),
        ("src/wedge/tdmpc2_continuous.rs", &continuous),
    ] {
        assert_eq!(
            source.matches("future::block_on(").count(),
            2,
            "{file}: the native run and eval entries must be blocking adapters over the shared \
                 async code"
        );
    }
}

/// Typed-dispatch pin for THIS family: the resident discrete env table carries the
/// `tdmpc2_run`/`tdmpc2_eval` columns alongside reinforce's, PPO's, SAC's, DQN's and Dreamer's;
/// both of the family's admitted discrete entries dispatch from it; and its rows still carry
/// the env types' OWN validated metadata — the shapes the shared body builds its latent model,
/// Q-ensemble, planner enumeration and device ring from.
///
/// Like Dreamer's and unlike DQN's, this family's column shape is a genuine PAIR, and the
/// evidence is its call graph:
/// `wedge_algo::tdmpc2_eval_resident_discrete` calls `eval_tdmpc2_resident_admitted`, whose
/// checkpoint is a combined `TdMpc2Nets` (latent model + Q-ensemble) rolled through the
/// enumerated MPC planner. There is no `PolicyNet` in that artefact at all, so it mechanically
/// cannot borrow the `reinforce_eval` column DQN's checkpoint eval reuses. A separate
/// test independently pins this file at one evaluation context. Host-only.
#[test]
fn resident_tdmpc2_dispatches_from_the_typed_discrete_env_table() {
    let cartpole = exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)
        .expect("cartpole is the one production resident discrete env");
    assert_eq!(cartpole.obs_dim, OBS_DIM);
    assert_eq!(cartpole.n_actions, N_ACTIONS);
    let expected_tdmpc2_run: TdMpc2ResidentRunFn =
        super::run_tdmpc2_resident_admitted_on::<WgpuResidentCartPole>;
    let expected_tdmpc2_eval: TdMpc2ResidentEvalFn =
        super::eval_tdmpc2_resident_admitted_on::<WgpuResidentCartPole>;
    assert!(
        ptr::fn_addr_eq(cartpole.tdmpc2_run, expected_tdmpc2_run),
        "the cartpole row must dispatch TD-MPC2 training into the shared discrete body"
    );
    assert!(
        ptr::fn_addr_eq(cartpole.tdmpc2_eval, expected_tdmpc2_eval),
        "the cartpole row must dispatch TD-MPC2 checkpoint eval into the shared planned rollout"
    );

    // An env with no resident DISCRETE state surface is refused with the table's roster rather
    // than silently falling back onto CartPole — the same refusal the other families get.
    let error = exec::resident_discrete_env("pendulum")
        .expect_err("a continuous env name must not dispatch a discrete trainer");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
    assert!(
        error
            .to_string()
            .contains("resident-discrete envs: cartpole"),
        "the refusal must name the table's roster: {error}"
    );
}

/// Shape-generality pin for this family's DISCRETE face. The `gymnasium` crate
/// ships exactly ONE discrete state-observation resident env (CartPole; Flappy is pixel-only —
/// it has no `obs_packed_buffer`), so like `reinforce`, `ppo`, `sac`, `dqn` and `dreamer` this
/// face has NO production cell of a second shape to run. That gap is REPORTED, not papered over
/// with a fabricated test-only env; the family's second-shape evidence lives on its CONTINUOUS
/// face instead, which really does reach two production cells
/// (`resident_tdmpc2_continuous_generalizes_across_two_production_shapes`). What is enforced
/// here is that nothing in the discrete body could depend on CartPole's dimensions if
/// a second discrete env existed.
///
/// Concretely: the production section must not reach any CartPole-hardwired construct, and every
/// shape it builds — the latent model's obs/action widths, the Q-ensemble's logit width, the
/// planner's enumeration base, the one-hot action encoding, the device ring, the window slices —
/// must come from the env type's associated metadata. Host-only.
#[test]
fn resident_tdmpc2_shapes_come_from_env_metadata_not_cartpole_constants() {
    let production = tdmpc2_production_section("src/wedge/tdmpc2.rs");
    let production = without_whitespace(&production);
    for hardwired in [
        "WgpuResidentCartPole::new(",
        "cartpole_obs(",
        "DeviceRing::new(",
        "step_discrete(",
        "LatentModel::new(OBS_DIM",
        "one_hot::<2>(N_ACTIONS)",
        "0..OBS_DIM",
        "[n, N_ACTIONS]",
        "PlannerTables::new(config.plan_horizon",
    ] {
        let hardwired = without_whitespace(hardwired);
        assert!(
            !production.contains(&hardwired),
            "src/wedge/tdmpc2.rs still reaches a CartPole-hardwired construct: {hardwired:?}"
        );
    }
    for generic in [
        "fn validate_resident_config<Env: ResidentDiscreteExt>",
        "let obs_dim = Env::OBS_DIM;",
        "let n_actions = Env::N_ACTIONS;",
        "DeviceRing::with_obs_dim(cap, n, Env::OBS_DIM",
        "Env::build(n, env_seed)",
        "PlannerTables::new(Env::N_ACTIONS, config.plan_horizon",
        "one_hot_class_axis(n_actions, &action_i.device())",
        "one_hot(act_idx.clone(), &class_axis)",
        "[n, Env::N_ACTIONS]",
    ] {
        let generic = without_whitespace(generic);
        assert!(
            production.contains(&generic),
            "the shared body must size {generic:?} from the env type's validated metadata"
        );
    }
}

/// The one-hot class axis is built once per update, before the rolled horizon loop, and only
/// used inside it: the loop header must sit between the construction and the first use.
/// Host-only.
#[test]
fn resident_tdmpc2_builds_the_one_hot_class_axis_before_the_horizon_loop() {
    let production = without_whitespace(&tdmpc2_production_section("src/wedge/tdmpc2.rs"));
    let [build, rolled_loop, use_site] = [
        "let class_axis = one_hot_class_axis(n_actions, &action_i.device());",
        "for k in 0..horizon {",
        "one_hot(act_idx.clone(), &class_axis)",
    ]
    .map(|needle| {
        let needle = without_whitespace(needle);
        assert_eq!(
            production.matches(&needle).count(),
            1,
            "expected exactly one {needle:?} in src/wedge/tdmpc2.rs"
        );
        production.find(&needle).expect("counted above")
    });
    assert!(
        build < rolled_loop && rolled_loop < use_site,
        "the class axis must be built before the horizon loop that uses it"
    );
}

/// the resident face must reach the IDENTICAL planner-budget verdict as the CPU face,
/// with the same numbers in the message, because both build the same enumeration tables from the
/// same `(n_actions, horizon)` pair. `plan_horizon = 20` on the one production discrete env
/// (2 actions) passes the candidate cap exactly — `2^20` sequences — and then asks for
/// 364,904,448 estimated bytes of tables, so the ALLOCATION budget is what must refuse it.
/// Host-only: `validate_resident_config` reads the env TYPE's associated metadata and touches no
/// device.
#[test]
fn resident_validate_config_enforces_the_shared_planner_memory_budget() {
    let over = TdMpc2ResidentConfig {
        plan_horizon: 20,
        ..Default::default()
    };
    let error = super::validate_resident_config::<WgpuResidentCartPole>(
        &over,
        over.num_envs,
        over.eval_steps,
    )
    .expect_err("2^20 sequences of length 20 need 348 MiB of plan tables");
    let message = error.to_string();
    for expected in ["resident.tdmpc2.plan_horizon", "364904448", "67108864"] {
        assert!(
            message.contains(expected),
            "the resident refusal must name the knob, the estimate and the budget, \
                 got: {message}"
        );
    }
    // The CPU face's own refusal for the same pair carries the identical detail, so one fix
    // moves both tiers. (`TdMpc2Config::validate_planner` is private to its module; the shared
    // decision it calls is what is compared here.)
    let shared = tdmpc2::plan_budget(
        N_ACTIONS,
        over.plan_horizon,
        over.num_envs,
        over.latent,
        over.hidden,
        over.num_q,
    )
    .expect_err("the shared decision must refuse the same pair");
    assert!(
        message.contains(&shared),
        "both faces must report the SAME budget detail; resident said {message:?}, \
             the shared decision said {shared:?}"
    );

    // …and the shipped resident default is untouched (`plan_horizon = 5`, 3,456 bytes).
    let shipped = TdMpc2ResidentConfig::default();
    super::validate_resident_config::<WgpuResidentCartPole>(
        &shipped,
        shipped.num_envs,
        shipped.eval_steps,
    )
    .expect("the shipped resident default must stay admissible");
}

/// A small resident TD-MPC2 run checks collection, planning, the four-term device window loss,
/// optimizer and EMA updates, and planned evaluation. It checks finite losses and returns, and
/// exercises planner expansion, mask construction, TD targets, and checkpoint reload. The short
/// run does not check for a solve.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks resident predictive training, loss, and checkpoint reload"
)]
fn tdmpc2_resident_smoke_runs_and_loss_is_finite() {
    use burn::module::Module;
    use rand::SeedableRng;
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = TdMpc2ResidentConfig {
        iterations: 8,
        num_envs: 16,
        rollout_steps: 8,
        prefill_steps: 128, // ~1 iteration of prefill (16*8), then updates fire
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 3,
        train_horizon: 1,
        batch_size: 32,
        updates_per_iter: 4,
        replay_cap: 16 * 64,
        eval_every: 2,
        eval_steps: 64,
        seed: 0,
        ..Default::default()
    };
    let mut last_loss = f32::NAN;
    // Drive the loop directly so we can inspect a per-update loss (the public entry discards it).
    let dev = backend::device();
    dev.seed(config.seed);
    let n = config.num_envs;
    let cap = wedge_algo::lane_rounded_capacity(config.replay_cap, n)
        .expect("the configured replay capacity must fit whole environment lanes");
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut nets: TdMpc2Nets = TdMpc2Nets {
        model: LatentModel::new(OBS_DIM, N_ACTIONS, config.latent, config.hidden, &dev, None),
        q: QEnsemble::new(config.num_q, config.latent, config.hidden, N_ACTIONS, &dev),
    };
    let mut optim: TdMpc2Optim = nets::adam_config(config.grad_clip).init();
    let mut target_q = nets.q.clone();
    let planner = PlannerTables::new(
        N_ACTIONS,
        config.plan_horizon,
        n,
        config.latent,
        config.hidden,
        config.num_q,
        &dev,
    );
    let mut replay = DeviceRing::new(cap, n, &dev);
    let mut env = WgpuResidentCartPole::new(
        n,
        validation::wrapping_seed(config.seed, 1).expect("training seed offset must not overflow"),
    );
    let env_device = env.device().clone();
    let _ = env.reset();

    let mut updates_run = 0usize;
    for iteration in 0..config.iterations {
        let collected_before = iteration * n * config.rollout_steps;
        {
            let model_valid = nets.model.valid();
            let q_valid = nets.q.valid();
            for step_i in 0..config.rollout_steps {
                let steps_done = collected_before + step_i * n;
                let eps = if steps_done < config.prefill_steps {
                    1.0
                } else {
                    0.1
                };
                let s_t = wedge::cartpole_obs(&env, n, &env_device).expect(wedge::BRIDGE_INVARIANT);
                let z0 = model_valid.encode(s_t.clone(), None);
                let greedy_t =
                    super::plan_batch(&model_valid, &q_valid, &planner, config.gamma, &z0, &dev);
                let explore_pick =
                    Tensor::<2>::random([n, N_ACTIONS], Distribution::Uniform(0.0, 1.0), &dev)
                        .argmax(1)
                        .reshape([n]);
                let coin = Tensor::<2>::random([n, 1], Distribution::Uniform(0.0, 1.0), &dev)
                    .lower_elem(eps)
                    .reshape([n]);
                let action_t = greedy_t.mask_where(coin, explore_pick);
                let step = wedge::step_discrete(&mut env, wedge::int_handle(action_t.clone()))
                    .expect(wedge::BRIDGE_INVARIANT);
                let reward_t =
                    wedge::step_reward(&step, n, &env_device).expect(wedge::BRIDGE_INVARIANT);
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
                let (updated, updated_optim, loss_t) = super::tdmpc2_update::<WgpuResidentCartPole>(
                    nets, &target_q, &w, &config, optim, &dev,
                );
                nets = updated;
                optim = updated_optim;
                target_q = target_q.soft_update(&nets.q, config.q_ema_tau);
                // The shared update returns its loss LAZILY (a detached device tensor the
                // trainers discard); read it here, once per update, exactly as the continuous
                // corresponding continuous test does.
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

    // A planned greedy eval on the freshly-trained nets is finite (the full inference path).
    let ev = wedge::mean_or_zero(
        &future::block_on(super::greedy_plan_returns_on::<WgpuResidentCartPole>(
            &nets.model.valid(),
            &nets.q.valid(),
            &planner,
            config.gamma,
            ResidentEvalControls {
                lanes: 16,
                steps: 64,
                seed: validation::evaluation_reset_seed(config.seed),
            },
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
fn direct_resident_tdmpc2_reports_invalid_config_without_device_work() {
    // These entries admit through the runtime context BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = TdMpc2ResidentConfig {
        iterations: 0,
        num_envs: 1,
        ..Default::default()
    };
    let error = super::train_tdmpc2_resident(&config)
        .expect_err("invalid resident TD-MPC2 config must be returned");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
}

/// A `WebGpuReady` token without a real device: the browser entry only needs the PROOF token to
/// type-check, and this test never gets past admission, so no device is ever touched. (The
/// parity test in `wedge_tests` uses the shared real token, because it actually trains.)
#[must_use]
fn unchecked_ready() -> crate::WebGpuReady {
    crate::WebGpuReady {
        adapter_name: "no device (admission test)".to_string(),
        is_software: false,
        max_buffer_size: u64::MAX,
        max_storage_buffer_binding_size: u64::MAX,
    }
}

/// the resident half of
/// `crate::tdmpc2::tests::tdmpc2_direct_entries_enter_through_the_runtime_context` — every
/// direct resident TD-MPC2 entry point (discrete + continuous, native + browser,
/// train/run/eval) enters through the private [`crate::runtime::RuntimeContext`], which ADOPTS
/// the lease (one guard), so a held family context refuses all EIGHT with the exact same
/// `Busy` before validation or any device work. Unlike Dreamer's seven, the TD-MPC2 continuous
/// arm does have a browser twin. Host-only: `Busy` precedes `device()`.
#[test]
fn resident_direct_entries_enter_through_the_runtime_context() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let config = TdMpc2ResidentConfig::default();
    let continuous = TdMpc2ResidentContinuousConfig::default();
    let context = loop {
        match RuntimeContext::for_family_training(config.seed) {
            Ok(context) => break context,
            Err(crate::OniroError::Busy) => {
                // Tolerate a transient hold by a fail-fast lib test that does not take
                // `test_rng_guard` (see `crate::runtime::context::tests`).
                thread::sleep(Duration::from_millis(1));
            }
            Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
        }
    };
    assert_eq!(
        context.seed(),
        Some(config.seed),
        "the family training context owns the family config's seed"
    );

    let busy = super::train_tdmpc2_resident(&config)
        .expect_err("a held context must refuse a second direct run");
    assert!(matches!(busy, crate::OniroError::Busy));
    assert_eq!(
        busy.to_string(),
        "oniro runtime is busy",
        "busy semantics (including the message) must not change"
    );
    assert!(matches!(
        super::run_tdmpc2_resident(&config, Path::new("no-such-ckpt-dir"), None),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        super::eval_tdmpc2_resident(&config, Path::new("no-such-policy"), 16),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::tdmpc2_continuous::train_tdmpc2_resident_continuous::<WgpuResidentPendulum>(
            &continuous
        ),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::tdmpc2_continuous::run_tdmpc2_resident_continuous::<WgpuResidentPendulum>(
            &continuous,
            Path::new("no-such-ckpt-dir"),
            None
        ),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::tdmpc2_continuous::eval_tdmpc2_resident_continuous::<WgpuResidentPendulum>(
            &continuous,
            Path::new("no-such-ckpt-dir"),
            16
        ),
        Err(crate::OniroError::Busy)
    ));

    // Both async browser entries hold the context across the await.
    let ready = unchecked_ready();
    let browser_busy = pollster::block_on(super::train_tdmpc2_resident_browser(
        &config,
        &ready,
        |_it, _return, _obs| {},
        || false,
    ))
    .expect_err("a held context must refuse the direct browser entry");
    assert!(matches!(browser_busy, crate::OniroError::Busy));
    let continuous_browser_busy =
        pollster::block_on(
            wedge::tdmpc2_continuous::train_tdmpc2_resident_continuous_browser::<
                WgpuResidentPendulum,
            >(&continuous, &ready, |_it, _return, _obs| {}, || false),
        )
        .expect_err("a held context must refuse the continuous browser entry");
    assert!(matches!(continuous_browser_busy, crate::OniroError::Busy));
    assert!(
        matches!(
            crate::try_acquire_runtime_lease().map(|_| ()),
            Err(crate::OniroError::Busy)
        ),
        "the public runtime-lease seam must see the family context's hold — one guard, not two"
    );
    drop(context);

    // Reverse direction: the public lease blocks the family boundary through the same guard.
    let lease = loop {
        match crate::try_acquire_runtime_lease() {
            Ok(lease) => break lease,
            Err(crate::OniroError::Busy) => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(other) => panic!("lease acquisition must only fail Busy, got: {other}"),
        }
    };
    assert!(matches!(
        super::train_tdmpc2_resident(&config),
        Err(crate::OniroError::Busy)
    ));
    drop(lease);
}

///  resident resume: the EMA target Q-ensemble is checkpointed and restored. A frozen resume
/// (no update can move the target) re-saves exactly the lagged target it loaded; a checkpoint
/// without it (written before targets were persisted) still resumes, starting the target from the
/// live Q, which differs, so the first check cannot pass by accident.
#[test]
fn resident_tdmpc2_checkpoints_and_restores_the_lagged_target_q() -> crate::Result<()> {
    const TARGET: &str = "target_q.safetensors";
    use super::super::checkpoint;
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = |iterations: usize, update: bool| TdMpc2ResidentConfig {
        iterations,
        num_envs: 8,
        rollout_steps: 8,
        prefill_steps: 64,
        latent: 8,
        hidden: 16,
        plan_horizon: 2,
        batch_size: 16,
        updates_per_iter: 2,
        replay_cap: 8 * 32,
        eval_every: 0,
        eval_steps: 16,
        seed: 0x0520,
        update,
        ..Default::default()
    };
    let (trained, frozen) = (config(4, true), config(1, false));
    let tmp = tempfile::tempdir().expect("tempdir");
    let run = |name: &str| tmp.path().join(name);
    let ck = |name: &str| run(name).join("checkpoints");
    for name in ["a", "b", "c"] {
        fs::create_dir_all(ck(name)).expect("checkpoint dir");
    }

    let ResidentRun {
        checkpoints: saved, ..
    } = super::run_tdmpc2_resident(&trained, &ck("a"), None)?;
    assert!(
        saved.contains(&TARGET.to_string()) && ck("a").join(TARGET).is_file(),
        "resident TD-MPC2 must checkpoint its EMA target Q: {saved:?}"
    );
    let lagged = checkpoint::safetensors_tensors(&ck("a").join(TARGET));
    super::run_tdmpc2_resident(&frozen, &ck("b"), Some(&run("a")))?;
    assert!(
        checkpoint::safetensors_tensors(&ck("b").join(TARGET)) == lagged,
        "a resume must continue from the saved lagged target, not a copy of the live Q"
    );
    fs::remove_file(ck("a").join(TARGET)).expect("make an old-format checkpoint");
    super::run_tdmpc2_resident(&frozen, &ck("c"), Some(&run("a")))?;
    assert!(
        checkpoint::safetensors_tensors(&ck("c").join(TARGET)) != lagged,
        "contrast: an old checkpoint's target starts from the live Q"
    );
    Ok(())
}
