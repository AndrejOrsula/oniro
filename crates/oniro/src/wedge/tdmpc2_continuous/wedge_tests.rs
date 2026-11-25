use super::super::exec::ExecMode;
use super::TdMpc2ResidentContinuousConfig;
use super::planner::{self, ResidentPlanRequest};
use crate::run_metadata::WriteDirectory;
use crate::toolkit::backend::{self, Device};
use crate::toolkit::nets;
use crate::toolkit::nets::{
    ContinuousNets, GaussianParameters, LatentModel, QSAEnsemble, TanhGaussianPolicy,
};
use crate::wedge::{ResidentRun, exec};
use crate::{tdmpc2_continuous, toolkit, wedge};
use burn::module::Module;
use burn::tensor::{Distribution, Tensor, activation};
use gymnasium::envs::{ResidentContinuousEnv, WgpuResidentPendulum, WgpuResidentPointMass};
use std::fs;

/// Independent native planner oracle for the equivalence test below.
/// Its host-sort elite selection and synchronous reads provide a comparison for the shared
/// [`planner::plan_batch_resident_on`] implementation; production calls use the shared planner.
#[expect(
    clippy::too_many_arguments,
    reason = "Mirrors resident CEM planning with model, Q, policy, bounds, and oracle state."
)]
#[expect(
    clippy::many_single_char_names,
    reason = "names follow the TD-MPC2 MPPI planner notation (horizon h, action dim d, latent z, action a, Q-ensemble q)"
)]
#[expect(
    clippy::too_many_lines,
    reason = "reproduces the synchronous continuous planner as an oracle"
)]
#[must_use]
fn sync_plan_batch_resident_oracle(
    model: &LatentModel,
    q: &QSAEnsemble,
    policy: &TanhGaussianPolicy,
    z0: &Tensor<2>,
    config: &TdMpc2ResidentContinuousConfig,
    mid: &Tensor<2>,
    half_t: &Tensor<2>,
    action_low: f32,
    action_high: f32,
    device: &Device,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let h = config.plan_horizon;
    // This scalar oracle remains fixed at 1-D; production width comes from `E::ACT_DIM`.
    let d = 1usize;
    let n_sample = config.plan_samples;
    let n_pi = config.plan_pi_samples;
    let n = n_sample + n_pi;
    let [n_env, latent] = z0.dims();
    let half = 0.5 * (action_high - action_low);
    let center = 0.5 * (action_low + action_high);
    assert!(
        n >= 2,
        "plan_samples + plan_pi_samples must be >= 2 for elite selection"
    );
    // Elites STRICTLY fewer than the candidate count: Burn's `topk` requires `size > k`, so clamp to
    // `n - 1` — an over-large `plan_elites` refits on the top n-1 rather than panicking (the host
    // planner sliced `order[..min(elites, n)]` and tolerated `elites == n`; this keeps parity safe).
    let elites = config.plan_elites.min(n - 1).max(1);

    // Per-env per-step Gaussian `[n_env, h, d]`: mean at the box centre, std at the init fraction.
    let mut mean = Tensor::<3>::full([n_env, h, d], center, device);
    let mut std = Tensor::<3>::full([n_env, h, d], config.plan_init_std * half, device);

    // Expand `z0 [N, latent]` -> `[N·k, latent]` env-major (env e's k copies contiguous).
    let expand = |k: usize| {
        z0.clone()
            .reshape([n_env, 1, latent])
            .repeat_dim(1, k)
            .reshape([n_env * k, latent])
    };

    // Policy-prior rollouts (FIXED across plan iters): `pi_acts[t] = [n_env, n_pi, d]` (the TD-MPC2
    // prior). Each step samples the policy ON-DEVICE and rolls the model on that same action — the
    // actions never leave the GPU (the host version exported each step to a `Vec`).
    let mut pi_acts: Vec<Tensor<3>> = Vec::with_capacity(h);
    if n_pi > 0 {
        let mut z = expand(n_pi); // [N·n_pi, latent]
        for _ in 0..h {
            let GaussianParameters { mean: mu, log_std } = policy.forward(z.clone());
            let eps =
                Tensor::<2>::random([n_env * n_pi, d], Distribution::Normal(0.0, 1.0), device);
            let a = tdmpc2_continuous::squash_action(mu + log_std.exp().mul(eps), mid, half_t); // [N·n_pi, d]
            pi_acts.push(a.clone().reshape([n_env, n_pi, d]));
            z = model.step(z, a);
        }
    }

    let z_init = expand(n); // [N·n, latent]

    for _ in 0..config.plan_iters {
        // Candidate action sequences ON-DEVICE: `acts[t] = [n_env, n, d]` (n_sample fresh Gaussian
        // draws clamped to the box + the n_pi fixed policy-prior actions).
        let mut acts: Vec<Tensor<3>> = Vec::with_capacity(h);
        // `t` indexes the per-step Gaussian slice (`mean`/`std` at step t) AND the fixed pi rollouts.
        #[expect(
            clippy::needless_range_loop,
            reason = "The loop index selects aligned timestep slices from rollout tensors."
        )]
        for t in 0..h {
            let mean_t = mean.clone().slice([0..n_env, t..t + 1, 0..d]); // [n_env, 1, d]
            let std_t = std.clone().slice([0..n_env, t..t + 1, 0..d]);
            let eps =
                Tensor::<3>::random([n_env, n_sample, d], Distribution::Normal(0.0, 1.0), device);
            let a_sample = (mean_t + std_t.mul(eps)).clamp(action_low, action_high); // [n_env,n_sample,d]
            acts.push(if n_pi > 0 {
                Tensor::cat(vec![a_sample, pi_acts[t].clone()], 1) // [n_env, n, d]
            } else {
                a_sample
            });
        }

        // Roll all N·n candidates through the latent model and score, entirely on-device.
        let mut z = z_init.clone();
        let mut score = Tensor::<2>::zeros([n_env * n, 1], device);
        let mut survival = Tensor::<2>::ones([n_env * n, 1], device);
        let mut discount = 1.0f32;
        for a_t in &acts {
            let a = a_t.clone().reshape([n_env * n, d]);
            let reward = model.predict_reward(z.clone(), a.clone());
            let cont = activation::sigmoid(model.cont_logit(z.clone(), a.clone()));
            score = score + survival.clone().mul(reward).mul_scalar(discount);
            survival = survival.mul(cont);
            z = model.step(z, a);
            discount *= config.gamma;
        }
        // Terminal value at the policy's mean action.
        let a_term = tdmpc2_continuous::policy_mean_squashed(policy, z.clone(), mid, half_t);
        let vterm = nets::ensemble_min(&q.forward_all(z, a_term));
        score = score + survival.mul(vterm).mul_scalar(discount);

        // Sanitize before ranking: non-finite scores sink to the bottom (never elites), matching
        // the host planner (NaN and ±∞ -> f32::MIN).
        let score = score.reshape([n_env, n]);
        let score = score.clone().mask_fill(score.clone().is_nan(), f32::MIN);
        let score = score
            .clone()
            .mask_fill(score.abs().greater_equal_elem(f32::INFINITY), f32::MIN);

        // Elite selection (top-k by score, descending) + softmax weights, per env. The
        // `topk_with_indices` is the ONE non-device stage: burn-wgpu has no GPU sort, so this hits
        // burn's host-sort fallback (sync read → `sort_unstable_by` → upload). See the header.
        let (elite_score, elite_idx) = score.topk_with_indices(elites, 1); // [n_env, elites]
        let best = elite_score.clone().slice([0..n_env, 0..1]); // [n_env, 1] (max: topk is descending)
        let w = (elite_score - best)
            .mul_scalar(config.plan_temperature)
            .exp(); // [n_env, elites]
        let w = w.clone() / w.sum_dim(1).clamp_min(1e-9); // normalised weights [n_env, elites]

        // Softmax-weighted mean/variance refit of each step's Gaussian from the elite actions.
        let idx3 = elite_idx.reshape([n_env, elites, 1]).repeat_dim(2, d); // [n_env, elites, d]
        let w3 = w.reshape([n_env, elites, 1]); // [n_env, elites, 1]
        let (mut mean_steps, mut std_steps) = (Vec::with_capacity(h), Vec::with_capacity(h));
        for a_t in &acts {
            let elite_a = a_t.clone().gather(1, idx3.clone()); // [n_env, elites, d]
            let m = elite_a.clone().mul(w3.clone()).sum_dim(1); // [n_env, 1, d] (weights sum to 1)
            let delta = elite_a - m.clone(); // [n_env, elites, d]
            let v = delta.clone().mul(delta).mul(w3.clone()).sum_dim(1); // [n_env, 1, d]
            std_steps.push(v.sqrt().clamp_min(config.plan_min_std * half));
            mean_steps.push(m);
        }
        // A weighted mean of bounded actions is mathematically bounded, but the device reduction
        // can overshoot an endpoint by an ULP. Reassert the environment contract before export.
        mean = Tensor::cat(mean_steps, 1).clamp(action_low, action_high); // [n_env, h, d]
        std = Tensor::cat(std_steps, 1);
    }

    // Read the first-step (mean, std) per env to host — the only EXPLICIT device->host transfer
    // (the per-iteration `topk_with_indices` above hides one more behind burn's host-sort
    // fallback).
    let mean0 = mean
        .slice([0..n_env, 0..1, 0..d])
        .reshape([n_env, d])
        .into_data()
        .try_to_vec::<f32>()
        .expect("mean export");
    let std0 = std
        .slice([0..n_env, 0..1, 0..d])
        .reshape([n_env, d])
        .into_data()
        .try_to_vec::<f32>()
        .expect("std export");
    (0..n_env)
        .map(|e| {
            (
                mean0[e * d..(e + 1) * d].to_vec(),
                std0[e * d..(e + 1) * d].to_vec(),
            )
        })
        .collect()
}

/// Compare the shared planner with its independent native oracle using identical weights,
/// latents, and device RNG. Re-seeding both arms also pins deterministic RNG reset behavior.
///
/// Compare the browser adapter too. Its masked-argmax selector can differ from native top-k:
/// the sealed A/B cell moves one curve point by 2 `f32` ULP. Several seeds cover score ties.
#[test]
fn the_shared_planner_reproduces_the_sync_planner() {
    type E = WgpuResidentPendulum;
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = wedge::test_webgpu_ready();
    let dev = backend::device();
    let config = TdMpc2ResidentContinuousConfig {
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 3,
        plan_samples: 24,
        plan_pi_samples: 6,
        plan_elites: 8,
        plan_iters: 2,
        ..Default::default()
    };
    // Per-dim bounds preserve scalar behavior when `action_dim = 1`.
    let (mid, half) = planner::box_tensors(E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM, &dev);
    dev.seed(5);
    let nets: ContinuousNets = ContinuousNets {
        model: LatentModel::new(
            E::OBS_DIM,
            E::ACT_DIM,
            config.latent,
            config.hidden,
            &dev,
            None,
        ),
        q: QSAEnsemble::new(config.num_q, config.latent, E::ACT_DIM, config.hidden, &dev),
    };
    let policy = TanhGaussianPolicy::new(config.latent, E::ACT_DIM, config.hidden, &dev);
    let (model, q, pol) = (nets.model.valid(), nets.q.valid(), policy.valid());
    // Any bounded latent works: the planner only rolls it through the model.
    let z0 = Tensor::<2>::random([4, config.latent], Distribution::Uniform(-1.0, 1.0), &dev);

    let plan = |mode| {
        pollster::block_on(planner::plan_batch_resident_on(ResidentPlanRequest {
            model: &model,
            q: &q,
            policy: &pol,
            initial_latent: &z0,
            config: &config,
            midpoint: &mid,
            half_width: &half,
            // Production uses per-dim bounds; the scalar oracle below uses fixed scalar bounds.
            action_low: E::ACTION_LOW_PER_DIM,
            action_high: E::ACTION_HIGH_PER_DIM,
            device: &dev,
            mode,
        }))
        .expect("the shared MPPI planner must run on the local GPU")
    };
    let oracle = || {
        sync_plan_batch_resident_oracle(
            &model,
            &q,
            &pol,
            &z0,
            &config,
            &mid,
            &half,
            E::ACTION_LOW,
            E::ACTION_HIGH,
            &dev,
        )
    };

    for seed in [11u64, 12, 13] {
        dev.seed(seed);
        let expected = oracle();
        dev.seed(seed);
        let expected_again = oracle();
        assert_eq!(
            expected, expected_again,
            "seed {seed}: re-seeding must reset the device RNG stream, else the comparisons \
                 below prove nothing"
        );

        dev.seed(seed);
        let native = plan(ExecMode::Native);
        assert_eq!(
            expected.len(),
            native.len(),
            "seed {seed}: the shared planner must plan for every env"
        );
        let env_plans = expected.iter().zip(native.iter()).enumerate();
        for (e, (a, b)) in env_plans {
            assert_eq!(
                a, b,
                "seed {seed}: env {e}'s first-step (mean, std) diverges from the sync planner \
                     on the NATIVE adapter, which must match it exactly: oracle={a:?} \
                     shared={b:?}"
            );
        }

        dev.seed(seed);
        let browser = plan(ExecMode::Browser);
        let env_plans = native.iter().zip(browser.iter()).enumerate();
        for (e, (a, b)) in env_plans {
            assert_eq!(
                a, b,
                "seed {seed}: env {e}'s first-step (mean, std) diverges between the host-sort \
                     and device-only elite selectors: native={a:?} browser={b:?}"
            );
        }
    }
}

/// The continuous body is generic over `ResidentContinuousEnv`; this test exercises a second
/// production shape. The TD-MPC2 registry admits TWO real resident continuous cells whose
/// shapes genuinely differ — Pendulum (`OBS_DIM = 3`, action box ±2) and MountainCarContinuous
/// (`OBS_DIM = 2`, box ±1), both dispatched by `wedge_algo::run_tdmpc2_continuous` from
/// `[train] env`. It trains, checkpoints, reloads, and checks browser parity on
/// MountainCarContinuous.
///
/// The DISCRETE face cannot do this with a production cell — `gymnasium` ships exactly ONE
/// discrete state-observation resident env — and that gap is reported rather than papered over
/// (see `super::super::tdmpc2::tests::
/// resident_tdmpc2_shapes_come_from_env_metadata_not_cartpole_constants`). Runs on this
/// machine's GPU; a tiny planner/replay/eval keeps MountainCarContinuous's 999-step cap cheap.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks continuous resident training, resume, eval across env shapes"
)]
fn resident_tdmpc2_continuous_generalizes_across_two_production_shapes() {
    use gymnasium::envs::WgpuResidentMountainCarContinuous;

    assert_ne!(
        <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM,
        <WgpuResidentMountainCarContinuous as ResidentContinuousEnv>::OBS_DIM,
        "the second production shape must differ from the first or it proves nothing"
    );
    assert_ne!(
        <WgpuResidentPendulum as ResidentContinuousEnv>::ACTION_HIGH,
        <WgpuResidentMountainCarContinuous as ResidentContinuousEnv>::ACTION_HIGH,
        "the two production cells must also differ in their action box"
    );

    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let ready = wedge::test_webgpu_ready();
    let num_envs = 8;
    let config = TdMpc2ResidentContinuousConfig {
        seed: 21,
        num_envs,
        iterations: 6,
        rollout_steps: 8,
        prefill_steps: 64, // ~1 iteration of prefill (8*8), then the planner and updates fire
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 3,
        train_horizon: 1,
        batch_size: 32,
        updates_per_iter: 2,
        plan_samples: 24,
        plan_pi_samples: 6,
        plan_elites: 8,
        plan_iters: 2,
        replay_cap: 8 * 64,
        eval_every: 5,
        eval_steps: 32,
        ..Default::default()
    };

    let dir = tempfile::tempdir().expect("checkpoint tempdir");
    let ResidentRun {
        curve,
        checkpoints: saved,
    } = super::run_tdmpc2_resident_continuous_admitted::<WgpuResidentMountainCarContinuous>(
        &config,
        num_envs,
        Some(
            &WriteDirectory::open(dir.path(), "fixture")
                .expect("the temporary checkpoint directory must open"),
        ),
        None,
        None,
    )
    .expect("the generalized body must run the second production shape");
    assert_eq!(curve.len(), 2, "one point per eval: iterations 0 and 5");
    assert!(
        curve.iter().all(|point| point.is_finite()),
        "second-shape curve must stay finite: {curve:?}"
    );
    assert_eq!(
        saved,
        [
            "latent_model.safetensors",
            "q.safetensors",
            "policy.safetensors",
            "target_q.safetensors",
            "nets_state.bpk",
            "policy_state.bpk",
            "optim.bpk",
            "pi_optim.bpk",
        ],
        "the whole learner must be saved for every shape"
    );

    let eval =
        super::eval_tdmpc2_resident_continuous_admitted::<WgpuResidentMountainCarContinuous>(
            &config,
            dir.path(),
            32,
            None,
        )
        .expect("the generalized eval must reload and run the second shape");
    assert!(
        !eval.is_empty() && eval.iter().all(|value| value.is_finite()),
        "second-shape eval returns must be non-empty and finite: {eval:?}"
    );

    // A resume restores the saved EMA target Q beside the live Q: the full checkpoint resumes,
    // and one without `target_q.safetensors` is refused instead of restarting the target.
    for keep_target in [true, false] {
        let root = tempfile::tempdir().expect("resume tempdir");
        let checkpoints = root.path().join("checkpoints");
        fs::create_dir(&checkpoints).expect("the resume checkpoint directory must be created");
        for name in &saved {
            if keep_target || name != "target_q.safetensors" {
                fs::copy(dir.path().join(name), checkpoints.join(name))
                    .expect("the saved checkpoint must copy into the resume fixture");
            }
        }
        let resumed = super::run_tdmpc2_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >(&config, num_envs, None, Some(root.path()), None);
        if keep_target {
            resumed.expect("a full checkpoint must resume");
        } else {
            let error = resumed.expect_err("a resume without the EMA target must be refused");
            assert!(error.to_string().contains("target_q"), "{error}");
        }
    }

    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("tdmpc2", "mountaincarcontinuous", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser shape test owns the resident session lease");
    let browser = pollster::block_on(super::train_tdmpc2_resident_continuous_browser_admitted::<
        WgpuResidentMountainCarContinuous,
    >(
        &config,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))
    .expect("the browser adapter must run the second production shape too");
    exec::assert_test_browser_measurements(&measurement_events, &reporter, browser.len(), 1, &[0]);
    assert_eq!(
        curve.len(),
        browser.len(),
        "second-shape browser curve length must match the native adapter"
    );
    // The same TIGHT RELATIVE bound the Pendulum parity test argues for below, and for the same
    // measured reason: this trainer is not bit-reproducible run-to-run on this GPU (two
    // identical SYNC runs disagreed with themselves by 1 ULP under contention), so exact
    // equality would assert a property the native path does not have against itself.
    let curve_pairs = curve.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        let tol = 1e-4 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "second-shape browser curve diverges from native at iteration {i} by more than \
                 {tol}: native={a} browser={b}"
        );
    }
}

/// Untrained small nets saved as a resident continuous TD-MPC2 Pendulum checkpoint. Callers hold
/// the RNG guard and the WebGPU readiness proof.
fn untrained_pendulum_checkpoint()
-> crate::Result<(TdMpc2ResidentContinuousConfig, tempfile::TempDir)> {
    let dev = backend::device();
    dev.seed(29);
    let config = TdMpc2ResidentContinuousConfig {
        seed: 13,
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 2,
        plan_samples: 16,
        plan_pi_samples: 4,
        plan_elites: 4,
        plan_iters: 1,
        ..Default::default()
    };
    let action_dim = <WgpuResidentPendulum as ResidentContinuousEnv>::ACT_DIM;
    let nets: ContinuousNets = ContinuousNets {
        model: LatentModel::new(
            <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM,
            action_dim,
            config.latent,
            config.hidden,
            &dev,
            None,
        ),
        q: QSAEnsemble::new(config.num_q, config.latent, action_dim, config.hidden, &dev),
    };
    let policy = TanhGaussianPolicy::new(config.latent, action_dim, config.hidden, &dev);
    let temp = tempfile::tempdir()?;
    toolkit::save_module::<_>(&nets.model, &temp.path().join("latent_model.safetensors"))?;
    toolkit::save_module::<_>(&nets.q, &temp.path().join("q.safetensors"))?;
    toolkit::save_module::<_>(&policy, &temp.path().join("policy.safetensors"))?;
    Ok((config, temp))
}

/// A checkpoint evaluation seeds the device RNG its MPPI planner draws from, so it does not
/// depend on whatever RNG state the process reached before it: without that seed a fresh
/// `oniro eval` process drew an OS-entropy cubek seed and two evaluations of one checkpoint
/// disagreed. Runs on the local GPU.
#[test]
fn a_planned_continuous_checkpoint_eval_ignores_the_prior_device_rng_state() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = wedge::test_webgpu_ready();
    let (config, temp) = untrained_pendulum_checkpoint()?;
    let dev = backend::device();
    let mut runs = Vec::new();
    for prior in [1u64, 2] {
        dev.seed(prior);
        runs.push(super::eval_tdmpc2_resident_continuous_admitted::<
            WgpuResidentPendulum,
        >(&config, temp.path(), 64, None)?);
    }
    assert_eq!(
        runs[0], runs[1],
        "the evaluation seed, not the prior device RNG state, must fix the planned returns"
    );
    Ok(())
}

/// Measuring resident continuous TD-MPC2 checkpoint eval changes no return and
/// records every executed plan mean exactly once. The eval's fixed 256 lanes run 210 Pendulum
/// steps: three full `MEASURED_READ_STEPS` chunks plus an 18-step tail that holds the
/// truncation. Resident Pendulum has no terminal state and truncates every
/// lane on launch 200, so after the eval's device reset each lane has exactly one `first == 1`
/// row (launch 201, the discarded autoreset action) and the decision count is exactly
/// `n · (steps − 1)`; the 200-decision episode fits one window, so each lane closes exactly
/// two windows. Device RNG drives the MPPI draws; each eval seeds it itself. Untrained weights
/// are fine. Runs on the local GPU.
#[test]
fn a_measured_planned_continuous_eval_records_every_executed_decision() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = wedge::test_webgpu_ready();
    let (config, temp) = untrained_pendulum_checkpoint()?;
    let (n, steps) = (256usize, 210usize);
    let cap = <WgpuResidentPendulum as ResidentContinuousEnv>::MAX_EPISODE_STEPS;
    assert!(
        cap < steps && steps <= 2 * cap,
        "the horizon must cross exactly one Pendulum truncation"
    );

    let plain = super::eval_tdmpc2_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config,
        temp.path(),
        steps,
        None,
    )?;
    let mut events = Vec::new();
    let measured = super::eval_tdmpc2_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config,
        temp.path(),
        steps,
        Some(&mut events),
    )?;
    assert_eq!(
        plain, measured,
        "measuring must not change a planned return"
    );
    assert_eq!(
        plain.len(),
        n,
        "each lane completes exactly its one truncated episode: {plain:?}"
    );
    wedge::assert_one_episode_per_lane(&events, &plain, cap);
    let values = events[0].values();
    assert_eq!(values["version"], 1.0);
    assert!(
        values["window_decisions"] >= cap as f64,
        "a whole Pendulum episode must fit one window: {values:?}"
    );
    assert_eq!(
        values["decisions"],
        (n * (steps - 1)) as f64,
        "every lane step but the one autoreset launch is a recorded decision: {values:?}"
    );
    assert_eq!(
        values["windows"],
        (2 * n) as f64,
        "the autoreset splits every lane into exactly two windows: {values:?}"
    );
    Ok(())
}

/// Pins the browser adapter's stop, callback and snapshot POLICY on the CONTINUOUS face too. Same
/// shape as the discrete sibling: the callback rides the EVAL cadence, so with `eval_every = 1` and
/// `should_stop` firing after the first report exactly one curve point is kept, exactly one
/// callback carries that iteration's index and point, and the snapshot it saw is the
/// `[min(n, 64) × E::OBS_DIM]` overlay slice of that cell's own observation width. Runs on the
/// local GPU; a collection-only prefill keeps it fast.
#[test]
fn continuous_browser_stop_callback_and_snapshot_policy_holds() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let ready = wedge::test_webgpu_ready();
    let num_envs = 8;
    let config = TdMpc2ResidentContinuousConfig {
        seed: 4,
        num_envs,
        iterations: 4,
        rollout_steps: 4,
        prefill_steps: 100_000, // collection only — keeps this test small and fast
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 2,
        train_horizon: 1,
        batch_size: 16,
        updates_per_iter: 1,
        plan_samples: 16,
        plan_pi_samples: 4,
        plan_elites: 4,
        plan_iters: 2,
        replay_cap: 8 * 32,
        eval_every: 1,
        eval_steps: 16,
        ..Default::default()
    };

    let mut seen: Vec<(usize, f32, usize)> = Vec::new();
    let curve = pollster::block_on(super::train_tdmpc2_resident_continuous_browser_admitted::<
        WgpuResidentPendulum,
    >(
        &config,
        &ready,
        |it, point, obs| seen.push((it, point, obs.len())),
        || true, // stop as soon as the first iteration reports
        None,
    ))
    .expect("a stopped browser run still returns its partial curve");
    assert_eq!(
        curve.len(),
        1,
        "should_stop after iteration 0 must keep exactly one point: {curve:?}"
    );
    assert_eq!(seen.len(), 1, "exactly one callback before the stop");
    assert_eq!(seen[0].0, 0, "the one callback reports iteration 0");
    assert_eq!(seen[0].1, curve[0], "the callback point IS the curve point");
    assert_eq!(
        seen[0].2,
        num_envs.min(64) * <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM,
        "the snapshot is the [min(n, 64) × E::OBS_DIM] overlay slice"
    );
}

/// The async continuous browser trainer ([`train_tdmpc2_resident_continuous_browser`]) reproduces
/// `train_tdmpc2_resident_continuous` with the greedy MPPI-eval reads AWAITED (via the inlined
/// planned eval) and a device-only collection reset. The windowed update reads NOTHING to host (its
/// loss is a lazy detached device tensor), the on-device planned collection's host-RNG order
/// (prefill draws + explore-noise draw + the update's window/policy-noise draws) is unchanged, and
/// the async planner makes the same device-RNG draws as the sync planner, with only the elite
/// selector substituted (iterated masked argmax for `topk_with_indices`, which agrees
/// index-for-index on distinct scores) — so its curve must track the native trainer's ELEMENTWISE
/// on the local GPU. That agreement is exactly what makes this test the guard on the substitution.
/// It is checked against a tight RELATIVE bound rather than `assert_eq!`, for the measured reason
/// argued at the assertion below. Uses the concrete resident `WgpuResidentPendulum` env (the one
/// the native trainer/tests use). The shared `test_webgpu_ready()` inits the wgpu device once per
/// process; no-op `on_iteration` + `should_stop = || false` collect the full curve via
/// `pollster::block_on`. SMALL fast config — continuous TD-MPC2 MPPI planning is compute-heavy, so
/// keep planner/replay/eval minimal.
#[test]
fn tdmpc2_resident_continuous_browser_matches_native() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let num_envs = 8;
    let config = TdMpc2ResidentContinuousConfig {
        seed: 3,
        num_envs,
        rollout_steps: 8,
        prefill_steps: 64, // ~1 iteration of prefill (8*8), then updates fire
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 3,
        train_horizon: 1,
        iterations: 9,
        batch_size: 32,
        updates_per_iter: 4,
        plan_samples: 24,
        plan_pi_samples: 6,
        plan_elites: 8,
        plan_iters: 2,
        replay_cap: 8 * 64,
        eval_every: 3,
        eval_steps: 32,
        ..Default::default()
    };
    let ready = wedge::test_webgpu_ready();
    let native = super::train_tdmpc2_resident_continuous::<WgpuResidentPendulum>(&config)?;
    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("tdmpc2", "pendulum", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser parity test owns the resident session lease");
    let browser = pollster::block_on(super::train_tdmpc2_resident_continuous_browser_admitted::<
        WgpuResidentPendulum,
    >(
        &config,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))?;
    exec::assert_test_browser_measurements(&measurement_events, &reporter, browser.len(), 1, &[0]);
    assert_eq!(
        native.len(),
        browser.len(),
        "async curve length must match the native trainer"
    );
    // A TIGHT RELATIVE bound, not `assert_eq!`: this trainer is not bit-reproducible run-to-run
    // on this GPU, so exact equality was asserting a property the SYNC path does not have even
    // against itself. Measured with a throwaway diagnostic that ran `train_tdmpc2_resident_
    // continuous` TWICE back to back in one process — same seed, same config, no async anywhere
    // — while three sibling processes hammered the same device: runs disagreed with THEMSELVES
    // by exactly 1 ULP at iteration 2 (`-210.61266` vs `-210.61267`), in BOTH directions across
    // repetitions, which is float-reassociation noise inside the wgpu kernels and not a path
    // difference. The other eight `*_browser_matches_native` tests came through the identical
    // stress clean and keep their exact comparison — this is the one that is provably not exact.
    // `1e-4 · |native|` is ~0.02 on Pendulum's ~-200 returns: three orders of magnitude above
    // that ULP noise and three below the O(1)-and-up shift a real substitution error in the
    // async elite selector or the batched reads would move the greedy return by.
    let curve_pairs = native.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        let tol = 1e-4 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "continuous tdmpc2 async browser curve diverges from native at iteration {i} by \
                 more than {tol}: native={a} browser={b}"
        );
    }
    Ok(())
}

/// Resident continuous TD-MPC2 explores all action dimensions during planned collection on multi-dim boxes.
#[test]
fn resident_continuous_tdmpc2_samples_all_action_dims_during_planned_collection()
-> crate::Result<()> {
    let _guard = crate::test_rng_guard();
    let _ready = wedge::test_webgpu_ready();
    let config = TdMpc2ResidentContinuousConfig {
        seed: 0,
        num_envs: 4,
        rollout_steps: 4,
        prefill_steps: 16,
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 2,
        train_horizon: 1,
        iterations: 3,
        batch_size: 16,
        updates_per_iter: 1,
        plan_samples: 12,
        plan_pi_samples: 4,
        plan_elites: 4,
        plan_iters: 1,
        explore_std: 0.5,
        replay_cap: 64,
        eval_every: 3,
        eval_steps: 16,
        ..Default::default()
    };
    let mut events = Vec::new();
    let run = super::run_tdmpc2_resident_continuous_admitted::<WgpuResidentPointMass>(
        &config,
        config.num_envs,
        None,
        None,
        Some(&mut events),
    )?;
    assert!(!run.curve.is_empty(), "eval curve must be non-empty");
    assert_eq!(
        events.len(),
        2,
        "eval_due(3, _, 3) closes intervals at iteration 0 (prefill) and iteration 2 (planned)"
    );
    let planned_values = events[1].values();
    let dim0_diff = planned_values["dimension.0.mean_abs_first_difference"];
    let dim1_diff = planned_values["dimension.1.mean_abs_first_difference"];
    assert!(
        dim0_diff > 0.0 && dim1_diff > 0.0,
        "planned collection must vary every action dimension: {planned_values:?}"
    );
    // The noise arithmetic itself (shift by std times the draw, clamp to the box) is pinned by the
    // `explored_action` unit test, free of one GPU's numerics.
    Ok(())
}
