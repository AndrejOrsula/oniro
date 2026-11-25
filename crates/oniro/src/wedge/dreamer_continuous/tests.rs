use super::super::DreamerResidentConfig;
use super::DreamerContinuousNets;
use crate::toolkit::backend;
use crate::toolkit::nets::{Critic, GaussianPolicy};
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::wedge::ResidentRun;
use crate::world_model::{BehaviourObjective, DreamerConfig};
use crate::{toolkit, wedge, world_model};
use burn::module::Module;
use burn::tensor::{Distribution, Tensor};
use cubecl::wgpu::WgpuDevice;
use gymnasium::envs::{
    DeviceStep, ResidentContinuousEnv, WgpuResidentPendulum, WgpuResidentPointMass,
};
use gymnasium::{CubeClWgpuBuffer, GymnasiumError, GymnasiumResult};
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};

const INJECTED_EVAL_STEP_ERROR: &str = "r5 injected resident continuous step failure";
static EVAL_STEP_INJECTED: AtomicBool = AtomicBool::new(false);

/// Real Pendulum device, observation, reset, and metadata with one typed step fault.
/// This keeps the public evaluator's complete WGPU bridge path while making its failure
/// deterministic at the actual resident step boundary.
struct StepFailingPendulum {
    inner: WgpuResidentPendulum,
}

impl ResidentContinuousEnv for StepFailingPendulum {
    const OBS_DIM: usize = WgpuResidentPendulum::OBS_DIM;
    const ACT_DIM: usize = WgpuResidentPendulum::ACT_DIM;
    const ACTION_LOW: f32 = WgpuResidentPendulum::ACTION_LOW;
    const ACTION_HIGH: f32 = WgpuResidentPendulum::ACTION_HIGH;
    const ACTION_LOW_PER_DIM: &'static [f32] = WgpuResidentPendulum::ACTION_LOW_PER_DIM;
    const ACTION_HIGH_PER_DIM: &'static [f32] = WgpuResidentPendulum::ACTION_HIGH_PER_DIM;
    const MAX_EPISODE_STEPS: usize = WgpuResidentPendulum::MAX_EPISODE_STEPS;

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self> {
        Ok(Self {
            inner: WgpuResidentPendulum::try_new_on(num_envs, seed, device)?,
        })
    }

    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    fn device(&self) -> &WgpuDevice {
        self.inner.device()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.inner.obs_packed_buffer()
    }

    fn step_device(&mut self, _action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        EVAL_STEP_INJECTED.store(true, Ordering::SeqCst);
        Err(GymnasiumError::ValueError(
            INJECTED_EVAL_STEP_ERROR.to_string(),
        ))
    }
}

/// A small config shared by the training and determinism tests below, so both exercise the
/// identical pipeline shape (collect → WM window update via `run_sequence` → imagination AC via
/// `behaviour_losses_continuous` → EMA target → recurrent eval → full-state checkpoint).
#[must_use]
fn tiny_config(seed: u64) -> DreamerResidentConfig {
    let rssm = RssmConfig {
        hidden: 32,
        groups: 4,
        classes: 4,
        feature: 32,
        ..RssmConfig::default()
    };
    let dreamer = DreamerConfig {
        imag_horizon: 4,
        ..DreamerConfig::default()
    };
    DreamerResidentConfig {
        iterations: 6,
        num_envs: 8,
        rollout_steps: 8,
        prefill_steps: 64, // ~1 iteration of prefill (8*8), then updates fire
        wm_steps_per_round: 3,
        ac_steps_per_round: 3,
        batch_size: 16,
        window: 10,
        warmup: 3,
        replay_cap: 8 * 64,
        rssm,
        dreamer,
        eval_every: 2,
        eval_steps: 32,
        seed,
        ..Default::default()
    }
}

/// The public evaluator returns a typed Evaluate error when a real resident step fails,
/// and releases its process-wide runtime ownership on that returned error.
#[test]
fn resident_continuous_dreamer_eval_propagates_resident_step_error() -> crate::Result<()> {
    let _guard = crate::test_rng_guard();
    EVAL_STEP_INJECTED.store(false, Ordering::SeqCst);
    let config = tiny_config(0x5235);
    let rssm_config = super::resident_rssm_c::<StepFailingPendulum>(&config);
    let dev = backend::device();
    let state_dim = rssm_config.hidden + rssm_config.latent_dim();
    let nets = DreamerContinuousNets {
        rssm: Rssm::new(&rssm_config, &dev),
        actor: GaussianPolicy::new(
            state_dim,
            StepFailingPendulum::ACT_DIM,
            rssm_config.hidden,
            &dev,
        ),
        critic: Critic::new(state_dim, rssm_config.hidden, 1, &dev),
    };
    let temp = tempfile::tempdir()?;
    let checkpoint = temp.path().join("policy.safetensors");
    toolkit::save_module::<_>(&nets, &checkpoint)?;

    let error =
        super::eval_dreamer_resident_continuous::<StepFailingPendulum>(&config, &checkpoint, 1)
            .expect_err("an injected resident step error must be returned");

    assert!(
        EVAL_STEP_INJECTED.load(Ordering::SeqCst),
        "fixture must reach the real resident step"
    );
    assert_eq!(error.phase(), Some(crate::TrainerPhase::Evaluate));
    assert!(
        error.to_string().contains(INJECTED_EVAL_STEP_ERROR),
        "{error}"
    );
    drop(crate::try_acquire_runtime_lease().expect("evaluation must release runtime ownership"));
    // Drain queued device work before this test process tears down CubeCL and wgpu.
    backend::device()
        .sync()
        .expect("CubeCL should drain pending GPU work after evaluation failure");
    Ok(())
}

/// The exact production prefill sampler must respect PointMass's first-axis `[-1, 1]` bound.
/// Flex keeps this a fast, device-free regression while the large seeded sample makes the
/// old envelope draw's invalid-x result deterministic in practice.
#[test]
fn review_wedge_dreamer_continuous_pointmass_prefill_obeys_each_action_bound() {
    let _guard = crate::test_rng_guard();
    let dev = backend::cpu_device();
    dev.seed(0x504f_494e_544d_4153);
    let (mid, half, _, _) = super::box_rows(
        WgpuResidentPointMass::ACTION_LOW_PER_DIM,
        WgpuResidentPointMass::ACTION_HIGH_PER_DIM,
        WgpuResidentPointMass::ACT_DIM,
        &dev,
    );
    let actions = super::prefill_actions::<WgpuResidentPointMass>(1024, &dev, &mid, &half)
        .into_data()
        .try_to_vec::<f32>()
        .expect("Flex action data must be f32");
    let low = WgpuResidentPointMass::ACTION_LOW_PER_DIM;
    let high = WgpuResidentPointMass::ACTION_HIGH_PER_DIM;

    for (lane, action) in actions
        .chunks_exact(WgpuResidentPointMass::ACT_DIM)
        .enumerate()
    {
        let dimensions = action.iter().zip(low.iter().zip(high)).enumerate();
        for (dimension, (&value, (&lower, &upper))) in dimensions {
            assert!(
                (lower..=upper).contains(&value),
                "prefill action lane {lane}, dimension {dimension} is {value}, outside [{lower}, {upper}]"
            );
        }
    }
}

/// The shared seam must reproduce the scalar/equal-bound tensor draw element-for-element,
/// including its single RNG draw and shape.
#[test]
fn review_wedge_dreamer_continuous_scalar_prefill_keeps_the_same_draw() {
    let _guard = crate::test_rng_guard();
    let dev = backend::cpu_device();
    dev.seed(0x5343_414c_4152);
    let (mid, half, _, _) = super::box_rows(
        WgpuResidentPendulum::ACTION_LOW_PER_DIM,
        WgpuResidentPendulum::ACTION_HIGH_PER_DIM,
        WgpuResidentPendulum::ACT_DIM,
        &dev,
    );
    let actual = super::prefill_actions::<WgpuResidentPendulum>(16, &dev, &mid, &half)
        .into_data()
        .try_to_vec::<f32>()
        .expect("Flex action data must be f32");

    dev.seed(0x5343_414c_4152);
    let expected = Tensor::<2>::random(
        [16, WgpuResidentPendulum::ACT_DIM],
        Distribution::Uniform(
            f64::from(WgpuResidentPendulum::ACTION_LOW),
            f64::from(WgpuResidentPendulum::ACTION_HIGH),
        ),
        &dev,
    )
    .into_data()
    .try_to_vec::<f32>()
    .expect("Flex action data must be f32");

    assert_eq!(actual, expected);
}

/// Integration backstop for the checked resident step. Deferred to the suitable native Wgpu
/// host; the Flex sampler test above is the portable red-capable reproduction.
#[test]
#[ignore = "requires native Wgpu; run on a supported native GPU host"]
fn review_wedge_dreamer_continuous_pointmass_prefill_reaches_checked_step() -> crate::Result<()> {
    let _guard = crate::test_rng_guard();
    let config = DreamerResidentConfig {
        iterations: 1,
        num_envs: 256,
        rollout_steps: 1,
        prefill_steps: 1,
        replay_cap: 256,
        batch_size: 1,
        window: 1,
        warmup: 0,
        eval_every: 1,
        eval_steps: 1,
        update: false,
        ..Default::default()
    };

    let curve = super::train_dreamer_resident_continuous::<WgpuResidentPointMass>(&config)?;
    assert_eq!(curve.len(), 1, "one iteration must produce one eval point");
    assert!(curve[0].is_finite(), "the eval return must be finite");
    Ok(())
}

/// A tiny resident continuous Dreamer run yields a finite curve of the expected length, writes
/// a full-state checkpoint, then reloads it for a fresh greedy evaluation. This adds the
/// low-level checkpoint round-trip alongside the discrete training and registry-path tests.
#[test]
fn dreamer_resident_continuous_smoke_checkpoints_and_reloads() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = tiny_config(0);
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let ckpt_dir = tmp.path().join("checkpoints");
    fs::create_dir_all(&ckpt_dir).expect("create_dir_all succeeds");

    let ResidentRun {
        curve,
        checkpoints: saved,
    } = super::run_dreamer_resident_continuous::<WgpuResidentPendulum>(&config, &ckpt_dir, None)
        .expect("resident continuous Dreamer training must not error");

    // One eval point at least (eval_every=2 over 6 iterations), every point finite and a
    // plausible Pendulum RAW return (bounded well clear of NaN/Inf).
    assert!(!curve.is_empty(), "eval curve must have points");
    for (i, &v) in curve.iter().enumerate() {
        assert!(v.is_finite(), "eval[{i}] must be finite, got {v}");
    }
    // eval_every=2, iterations=6: points at iterations 0, 2, 4, and the final iteration (5) ->
    // 4 points. Pinned so a scheduling drift in the periodic-eval cadence is caught here, not
    // just by the finiteness check above.
    assert_eq!(
        curve.len(),
        4,
        "expected one eval point at iterations 0, 2, 4, 5 (eval_every=2, iterations=6)"
    );

    // The checkpoint round-trip: every file the RSSM+GaussianPolicy actor+critic save promises
    // (mirrors `save_dreamer_state_c`'s own doc comment) is actually on disk.
    for f in [
        "policy.safetensors",
        "policy_state.bpk",
        "wm_optim.bpk",
        "actor_optim.bpk",
        "critic_optim.bpk",
    ] {
        assert!(
            saved.iter().any(|s| s == f),
            "save_dreamer_state_c must report writing {f}"
        );
        assert!(
            ckpt_dir.join(f).is_file(),
            "save_dreamer_state_c must actually write {f}"
        );
    }

    // RELOAD: `eval_dreamer_resident_continuous` reconstructs the net from `config` and loads
    // the checkpoint by name — a shape or naming drift between save and load fails here.
    let reloaded = super::eval_dreamer_resident_continuous::<WgpuResidentPendulum>(
        &config,
        &ckpt_dir.join("policy.safetensors"),
        32,
    )
    .expect("reloading the checkpoint for a fresh eval must not error");
    assert!(
        !reloaded.is_empty(),
        "reloaded checkpoint must produce eval returns"
    );
    assert!(
        reloaded.iter().all(|r| r.is_finite()),
        "reloaded eval returns must be finite"
    );
}

/// DETERMINISM: two independent training runs at the SAME seed, in-process, produce
/// ELEMENTWISE-EQUAL eval curves. This is the resident tier's own determinism convention (every
/// other trainer's collection is seeded, its init RNG is seeded, and — per the module docs
/// above — this trainer's imagination actor is score-function-only with no unimix / pathwise
/// branch to introduce path-dependent nondeterminism), so a regression that leaks the
/// process-global RNG state or an unseeded random source between runs is caught here without
/// without fixed return values, since resident curves vary across machines. Two runs with the
/// same seed in the same process must still agree bit-for-bit.
#[test]
fn dreamer_resident_continuous_is_deterministic_at_one_seed() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = tiny_config(7);
    let curve_a = super::train_dreamer_resident_continuous::<WgpuResidentPendulum>(&config)?;
    let curve_b = super::train_dreamer_resident_continuous::<WgpuResidentPendulum>(&config)?;
    assert_eq!(
        curve_a.len(),
        curve_b.len(),
        "two same-seed runs must produce curves of the same length"
    );
    let eval_pairs = curve_a.iter().zip(curve_b.iter()).enumerate();
    for (i, (&a, &b)) in eval_pairs {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "eval[{i}] diverged between two same-seed runs: {a} (bits {:x}) vs {b} (bits {:x})",
            a.to_bits(),
            b.to_bits()
        );
    }
    Ok(())
}

/// Measuring the greedy recurrent continuous rollout changes no return and records
/// every executed lane decision exactly once. 150 steps cross the 64-step batched action read
/// twice plus a partial tail. The decision count is exact because no autoreset lands inside the
/// window: resident Pendulum has no terminal state, so `first == 1` only follows its step cap,
/// which lies past `steps` (asserted), and the evaluator's `reset()` consumes the all-lanes
/// autoreset launch. Each lane therefore contributes one full-window return. Freshly-initialised
/// nets. Runs on the local GPU.
#[test]
fn a_measured_greedy_recurrent_continuous_rollout_records_every_executed_decision() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let dev = backend::device();
    dev.seed(7);
    let rssm_config = super::resident_rssm_c::<WgpuResidentPendulum>(&tiny_config(7));
    let state_dim = rssm_config.hidden + rssm_config.latent_dim();
    let rssm = Rssm::new(&rssm_config, &dev).valid();
    let actor = GaussianPolicy::new(
        state_dim,
        WgpuResidentPendulum::ACT_DIM,
        rssm_config.hidden,
        &dev,
    )
    .valid();
    let (n, steps, seed) = (32usize, 150usize, 4242u64);
    assert!(steps > super::super::MEASURED_READ_STEPS);
    assert!(
        steps < WgpuResidentPendulum::MAX_EPISODE_STEPS,
        "the exact count below needs a window without an autoreset"
    );

    let plain = super::greedy_recurrent_returns_c::<WgpuResidentPendulum>(
        &rssm,
        &actor,
        &rssm_config,
        n,
        steps,
        seed,
        None,
    )
    .expect("greedy_recurrent_returns_c succeeds");
    let mut events = Vec::new();
    let measured = super::greedy_recurrent_returns_c::<WgpuResidentPendulum>(
        &rssm,
        &actor,
        &rssm_config,
        n,
        steps,
        seed,
        Some(&mut events),
    )
    .expect("greedy_recurrent_returns_c succeeds");
    assert_eq!(plain, measured, "measuring must not change a greedy return");
    assert_eq!(
        plain.len(),
        n,
        "every lane must contribute exactly one full-window return: {plain:?}"
    );
    wedge::assert_one_episode_per_lane(&events, &plain, steps);
    let values = events[0].values();
    assert_eq!(values["version"], 1.0);
    assert_eq!(
        values["decisions"],
        (n * steps) as f64,
        "every lane step is one recorded decision: {values:?}"
    );
    assert!(
        values["windows"] >= n as f64,
        "every lane closes at least one window: {values:?}"
    );
}

/// The two-hot reward head is refused here because the resident world-model recursion runs on
/// Wgpu and requires blocking reward-target reads, which panic on wasm.
#[test]
fn resident_continuous_dreamer_refuses_the_two_hot_reward_head() {
    // The entry admits before validating; without this a concurrent lease holder turns the
    // `InvalidConfig` assertion into `Busy`.
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config(0);
    config.rssm.reward_bins = 41;
    let error = super::train_dreamer_resident_continuous::<WgpuResidentPendulum>(&config)
        .expect_err("the resident continuous tier must refuse a wide reward head");
    match error {
        crate::OniroError::InvalidConfig(message) => assert!(
            message.contains("reward_bins") && message.contains("resident.dreamer_continuous"),
            "the refusal must name the field and this tier: {message}"
        ),
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
}

#[test]
fn resident_continuous_dreamer_refuses_entropy_coefficient_ramp() {
    let mut config = tiny_config(0);
    config.dreamer.entropy_coef_end = Some(config.dreamer.entropy_coef + 0.01);
    let error = super::validate_resident_config::<WgpuResidentPendulum>(
        &config,
        config.num_envs,
        config.eval_steps,
    )
    .expect_err("resident continuous Dreamer does not implement entropy annealing");
    match error {
        crate::OniroError::InvalidConfig(message) => assert!(
            message.contains("entropy_coef_end") && message.contains("resident.dreamer_continuous"),
            "the refusal must name the unsupported tier field: {message}"
        ),
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    super::validate_resident_eval_config::<WgpuResidentPendulum>(&config, config.eval_steps)
        .expect("evaluation never reads the entropy coefficient, so a saved ramp stays evaluable");
}

#[test]
fn direct_resident_continuous_dreamer_reports_invalid_config_without_device_work() {
    // These entries acquire the runtime lease BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = DreamerResidentConfig {
        iterations: 0,
        num_envs: 1,
        ..Default::default()
    };
    let error = super::train_dreamer_resident_continuous::<WgpuResidentPendulum>(&config)
        .expect_err("invalid resident continuous Dreamer config must be returned");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
}

#[test]
fn a_ring_too_small_for_one_training_window_is_refused() {
    let _guard = crate::test_rng_guard();
    // Two lanes over a 16-row ring hold 8 rows each; the default 20-step window needs 21.
    let config = DreamerResidentConfig {
        num_envs: 2,
        batch_size: 8,
        replay_cap: 16,
        ..Default::default()
    };
    let error = super::train_dreamer_resident_continuous::<WgpuResidentPendulum>(&config)
        .expect_err("a ring without one training window per lane must be refused");
    assert!(
        matches!(error, crate::OniroError::InvalidConfig(ref m) if m.contains("window + 1")),
        "{error}"
    );
}

fn assert_resident_continuous_non_finite_behaviour_objective_aborts(objective: BehaviourObjective) {
    let _guard = crate::test_rng_guard();
    let rssm = RssmConfig {
        hidden: 8,
        groups: 2,
        classes: 2,
        feature: 8,
        ..RssmConfig::default()
    };
    let config = DreamerResidentConfig {
        update: true,
        iterations: 1,
        num_envs: 1,
        rollout_steps: 2,
        prefill_steps: 2,
        wm_steps_per_round: 1,
        ac_steps_per_round: 1,
        batch_size: 1,
        window: 1,
        warmup: 0,
        replay_cap: 2,
        rssm,
        dreamer: DreamerConfig {
            imag_root_prefix: 0,
            imag_horizon: 2,
            imag_batch: 1,
            ..DreamerConfig::default()
        },
        eval_every: 0,
        eval_steps: 1,
        seed: 17,
        ..DreamerResidentConfig::default()
    };
    super::validate_resident_config::<WgpuResidentPendulum>(
        &config,
        config.num_envs,
        config.eval_steps,
    )
    .expect("resident continuous objective-fault fixture must validate");

    let (result, evidence) = world_model::with_forced_non_finite_objective(objective, || {
        super::train_dreamer_resident_continuous::<WgpuResidentPendulum>(&config)
    });
    assert!(
        evidence.injected,
        "the objective fault must be injected: {objective:?}; training result: {result:?}"
    );
    assert!(
        evidence.finite_imagined_returns_validated,
        "imagined returns must validate before asserting objective failure: {objective:?}"
    );
    let error = result.expect_err("non-finite resident continuous objective must abort its update");
    assert_eq!(
        error.phase(),
        Some(crate::TrainerPhase::UpdateActorValuePlanner)
    );
    assert!(error.to_string().contains("non-finite"), "{error}");
}

#[test]
fn resident_continuous_non_finite_actor_log_probability_aborts_at_update_boundary() {
    assert_resident_continuous_non_finite_behaviour_objective_aborts(
        BehaviourObjective::ActorLogProbability,
    );
}

#[test]
fn resident_continuous_non_finite_live_critic_prediction_aborts_at_update_boundary() {
    assert_resident_continuous_non_finite_behaviour_objective_aborts(
        BehaviourObjective::LiveCriticPrediction,
    );
}

/// Host-only eval regression: lane count 256 belongs to the evaluator. The checkpoint config
/// has a valid training ring at one lane (257 slots and batch 257), so eval must not floor that
/// training capacity against its unrelated 256 lanes.
#[test]
fn eval_ignores_training_replay_rounding() {
    let config = DreamerResidentConfig {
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

/// Same refusal as the discrete tier: `warmup >= window` leaves no overshoot step in training,
/// while evaluation still admits the saved config.
#[test]
fn resident_continuous_dreamer_training_refuses_a_warmup_without_an_overshoot_step() {
    let mut config = DreamerResidentConfig::default();
    config.warmup = config.window + 3;
    let error = super::validate_resident_config::<WgpuResidentPendulum>(
        &config,
        config.num_envs,
        config.eval_steps,
    )
    .expect_err("warmup > window leaves no overshoot step");
    assert!(
        matches!(&error, crate::OniroError::InvalidConfig(m)
            if m.contains("resident.dreamer_continuous.warmup")
                && m.contains("resident.dreamer_continuous.window")),
        "{error}"
    );
    super::validate_resident_eval_config::<WgpuResidentPendulum>(&config, config.eval_steps)
        .expect("evaluation never trains the world model");
}

///  resident resume, continuous arm: the EMA target critic is checkpointed and restored (a
/// frozen resume re-saves exactly the lagged target it loaded), and a checkpoint without it still
/// resumes from the live critic, which differs. See the discrete twin in `dreamer/tests.rs`.
#[test]
fn resident_continuous_dreamer_checkpoints_and_restores_the_lagged_target_critic()
-> crate::Result<()> {
    const TARGET: &str = "target_critic.safetensors";
    use super::super::checkpoint;
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = DreamerResidentConfig {
        iterations: 4,
        eval_every: 0,
        ..tiny_config(0x0520)
    };
    let frozen = DreamerResidentConfig {
        iterations: 1,
        update: false,
        eval_every: 0,
        ..tiny_config(0x0520)
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let run = |name: &str| tmp.path().join(name);
    let ck = |name: &str| run(name).join("checkpoints");
    for name in ["a", "b", "c"] {
        fs::create_dir_all(ck(name)).expect("checkpoint dir");
    }
    let train = |cfg: &DreamerResidentConfig, out: &str, from: Option<&str>| {
        super::run_dreamer_resident_continuous::<WgpuResidentPendulum>(
            cfg,
            &ck(out),
            from.map(run).as_deref(),
        )
    };

    let ResidentRun {
        checkpoints: saved, ..
    } = train(&config, "a", None)?;
    assert!(
        saved.contains(&TARGET.to_string()) && ck("a").join(TARGET).is_file(),
        "resident continuous Dreamer must checkpoint its EMA target critic: {saved:?}"
    );
    let lagged = checkpoint::safetensors_tensors(&ck("a").join(TARGET));
    train(&frozen, "b", Some("a"))?;
    assert!(
        checkpoint::safetensors_tensors(&ck("b").join(TARGET)) == lagged,
        "a resume must continue from the saved lagged target, not a copy of the live critic"
    );
    fs::remove_file(ck("a").join(TARGET)).expect("make an old-format checkpoint");
    train(&frozen, "c", Some("a"))?;
    assert!(
        checkpoint::safetensors_tensors(&ck("c").join(TARGET)) != lagged,
        "contrast: an old checkpoint's target starts from the live critic"
    );
    Ok(())
}

/// Multi-dimensional resident continuous Dreamer trains with prefix-replayed imagination roots and yields finite eval points.
#[test]
fn resident_continuous_dreamer_trains_multi_dim_actions_with_prefix_roots() {
    let _guard = crate::test_rng_guard();
    let base = tiny_config(0x2d);
    let config = DreamerResidentConfig {
        iterations: 2,
        num_envs: 4,
        rollout_steps: 4,
        prefill_steps: 16,
        wm_steps_per_round: 2,
        ac_steps_per_round: 2,
        batch_size: 4,
        window: 4,
        warmup: 1,
        replay_cap: 32,
        dreamer: DreamerConfig {
            imag_root_prefix: 2,
            ..base.dreamer
        },
        eval_every: 1,
        eval_steps: 16,
        ..base
    };
    let curve = super::train_dreamer_resident_continuous::<WgpuResidentPointMass>(&config)
        .expect("multi-dim resident continuous Dreamer with prefix roots must train");
    assert!(!curve.is_empty());
    assert!(curve.iter().all(|r| r.is_finite()));
}
