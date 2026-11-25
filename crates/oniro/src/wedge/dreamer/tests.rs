use super::super::DeviceRing;
use super::super::exec::{self, RESIDENT_DISCRETE_ENV};
use super::DreamerResidentConfig;
use crate::runtime::RuntimeContext;
use crate::toolkit::backend;
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::wedge::exec::{DreamerResidentEvalFn, DreamerResidentRunFn};
use crate::wedge::{ResidentRun, dreamer_continuous};
use crate::world_model::{BehaviourObjective, DreamerConfig};
use crate::{wedge_algo, world_model};
use burn::tensor::{Distribution, Int, Tensor};
use gymnasium::envs::{WgpuResidentCartPole, WgpuResidentPendulum};
use rand::rngs::StdRng;
use std::path::Path;
use std::time::Duration;
use std::{fs, ptr, thread};

/// The resident discrete env's shape metadata, which production code derives every width from,
/// bound locally so these tests need no module-level CartPole constants.
const OBS_DIM: usize = WgpuResidentCartPole::OBS_DIM;
const N_ACTIONS: usize = WgpuResidentCartPole::N_ACTIONS;

/// Everything in this family source file before its unit-test module. The test modules name
/// the CartPole-hardwired constructs, so the structural scans below look only at
/// production code.
#[must_use]
fn dreamer_production_section(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    let source = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
    match source.find("\nmod tests {") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

/// Structural check: the resident DISCRETE Dreamer has exactly ONE per-iteration
/// implementation, one world-model window update, and one greedy recurrent rollout — and every
/// surface reaches them through an ADAPTER.
///
/// Structural rather than behavioural: checks that a fix to the per-iteration algorithm (the
/// prefill boundary, the Gumbel-max action, the per-lane `h` reset, the minimum replay fill for updates,
/// the EMA critic step, the eval schedule, the alive-prefix window mask) has one site.
/// Host-only.
#[test]
fn resident_dreamer_has_one_execution_body() {
    let production = dreamer_production_section("src/wedge/dreamer.rs");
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
            "super::gumbel_max_sample(logits, &dev).reshape([n])",
            "on-device Gumbel-max action sample",
        ),
        (
            "let can_update = config.update && prefilled && replay.filled() >= config.batch_size;",
            "minimum replay fill for an update",
        ),
        (
            "target_critic = target_critic.soft_update(&critic, dreamer_config.critic_ema_tau);",
            "EMA target-critic step",
        ),
        (
            "super::eval_due(config.eval_every, iteration, config.iterations)",
            "eval schedule",
        ),
        (
            "let keep = first_t.clone().neg().add_scalar(1.0).reshape([n, 1]);",
            "collector per-lane recurrent-state reset",
        ),
        (
            "alive = alive.advance(term_k, first_k);",
            "world-model alive-prefix window mask",
        ),
        (
            "exec::action_scores::<Env>(actor.logits(state), n)?",
            "greedy recurrent eval action",
        ),
    ] {
        assert_eq!(
            production.matches(marker).count(),
            1,
            "src/wedge/dreamer.rs must implement the {what} exactly once. A second occurrence \
                 means the sync/browser TWIN is back, and a fix to {marker:?} would again have to \
                 be applied in more than one place"
        );
    }

    // The browser seam is the shared body with the UI hooks attached...
    assert!(
        production.contains("dreamer_resident_body::<"),
        "the browser seam must delegate to the shared async body"
    );
    // ...and the two native entries are BLOCKING adapters over the shared async code, driven by
    // cubecl's own executor (`read_sync` IS `block_on(read_async)`), not second
    // implementations. TWO call sites, not one: unlike `dqn`, this family owns its checkpoint
    // eval as well as its run entry (see
    // `resident_dreamer_dispatches_from_the_typed_discrete_env_table`). The
    // trailing `(` keeps this a CALL-SITE count: the adapters' rustdoc names
    // `cubecl::future::block_on` without one.
    assert!(
        production.contains("use cubecl::future;"),
        "adapters must use cubecl's executor"
    );
    assert_eq!(
        production.matches("future::block_on(").count(),
        2,
        "the native run and eval entries must be blocking adapters over the shared async code"
    );
}

/// Typed-dispatch check for this family: the resident discrete env table carries the
/// `dreamer_run`/`dreamer_eval` columns alongside reinforce's, PPO's, SAC's and DQN's; both of
/// the family's admitted entries dispatch from it; and its rows carry the env types' validated
/// metadata — the shapes the shared body builds its RSSM, actor, critic and device ring from.
///
/// Unlike `dqn`, this family's column shape is a genuine PAIR. Resident Dreamer has an
/// evaluation entry point of its own (`eval_dreamer_resident` /
/// `eval_dreamer_resident_admitted`,
/// reached from `wedge_algo::dreamer_eval_resident_discrete`), because its checkpoint is a
/// combined RSSM + actor + critic and its rollout is RECURRENT — it cannot borrow REINFORCE's
/// `PolicyNet` eval the way DQN's does. Host-only.
#[test]
fn resident_dreamer_dispatches_from_the_typed_discrete_env_table() {
    let cartpole = exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)
        .expect("cartpole is the one production resident discrete env");
    assert_eq!(cartpole.obs_dim, WgpuResidentCartPole::OBS_DIM);
    assert_eq!(cartpole.n_actions, WgpuResidentCartPole::N_ACTIONS);
    let expected_dreamer_run: DreamerResidentRunFn =
        super::run_dreamer_resident_admitted_on::<WgpuResidentCartPole>;
    let expected_dreamer_eval: DreamerResidentEvalFn =
        super::eval_dreamer_resident_admitted_on::<WgpuResidentCartPole>;
    assert!(
        ptr::fn_addr_eq(cartpole.dreamer_run, expected_dreamer_run),
        "the cartpole row must dispatch Dreamer training into the shared body"
    );
    assert!(
        ptr::fn_addr_eq(cartpole.dreamer_eval, expected_dreamer_eval),
        "the cartpole row must dispatch Dreamer checkpoint eval into the shared rollout"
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

/// Shape-generality check for this family. The `gymnasium` crate ships exactly one
/// discrete state-observation resident env (CartPole; Flappy is pixel-only). Enforces that
/// nothing in the execution body depends on hardcoded CartPole dimensions.
///
/// Concretely: the production section must not reach any CartPole-hardwired construct,
/// and every shape it builds — the RSSM's `obs_dim`/`n_actions`, the actor's logit width, the
/// one-hot action encoding, the device ring, the window slices — must come from the env type's
/// associated metadata. Host-only.
#[test]
fn resident_dreamer_shapes_come_from_env_metadata_not_cartpole_constants() {
    let production = dreamer_production_section("src/wedge/dreamer.rs")
        + &dreamer_production_section("src/wedge/dreamer/validation.rs");
    for hardwired in [
        "WgpuResidentCartPole::new(",
        "cartpole_obs(",
        "DeviceRing::new(",
        "step_discrete(",
        "rssm.obs_dim = OBS_DIM",
        "rssm.n_actions = N_ACTIONS",
        "one_hot::<2>(N_ACTIONS)",
        "0..OBS_DIM",
    ] {
        assert!(
            !production.contains(hardwired),
            "the resident Dreamer production code still reaches a CartPole-hardwired construct: {hardwired:?}"
        );
    }
    for generic in [
        "fn resident_rssm<Env: ResidentDiscreteExt>",
        "rssm.obs_dim = Env::OBS_DIM",
        "rssm.n_actions = Env::N_ACTIONS",
        "DeviceRing::with_obs_dim(cap, n, Env::OBS_DIM",
        "Env::build(n, env_seed)",
        "device_one_hot(action_t.clone(), n, Env::N_ACTIONS, &dev)",
    ] {
        assert!(
            production.contains(generic),
            "the shared body must size {generic:?} from the env type's validated metadata"
        );
    }
    // The guard itself is generic too, so a second shape would be range-checked on ITS width.
    assert!(
        production.contains("fn validate_resident_config<Env: ResidentDiscreteExt>"),
        "the config guard must validate the ENV TYPE's shape, not a module constant"
    );
}

/// A small resident Dreamer run checks recurrent collection, the device world-model loss,
/// imagined actor and critic losses, EMA updates, and recurrent evaluation. It checks that the
/// eval curve is finite and exercises masks, start-state sampling, and checkpointing. The short
/// run does not check for a solve.
#[test]
fn dreamer_resident_smoke_runs_and_eval_is_finite() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let rssm = RssmConfig {
        hidden: 32,
        groups: 4,
        classes: 4,
        feature: 32,
        obs_dim: OBS_DIM,
        n_actions: N_ACTIONS,
        ..RssmConfig::default()
    };
    let dreamer = DreamerConfig {
        imag_horizon: 4,
        ..DreamerConfig::default()
    };
    let config = DreamerResidentConfig {
        iterations: 6,
        num_envs: 16,
        rollout_steps: 8,
        prefill_steps: 128, // ~1 iteration of prefill (16*8), then updates fire
        wm_steps_per_round: 3,
        ac_steps_per_round: 3,
        batch_size: 16,
        window: 10,
        warmup: 3,
        replay_cap: 16 * 64,
        rssm,
        dreamer,
        eval_every: 2,
        eval_steps: 64,
        seed: 0,
        ..Default::default()
    };
    let curve = super::train_dreamer_resident(&config)?;
    assert!(!curve.is_empty(), "eval curve must have points");
    for (i, &v) in curve.iter().enumerate() {
        assert!(v.is_finite(), "eval[{i}] must be finite, got {v}");
        assert!(
            v > 0.0,
            "eval[{i}] must be a positive episode length, got {v}"
        );
    }
    Ok(())
}

/// A ring whose per-lane rows cannot hold one `window + 1` training window never yields a
/// batch, so the world model would silently never train: training refuses it up front, while
/// a run without updates (and evaluation, which samples no windows) does not need one.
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
    let error = super::train_dreamer_resident(&config)
        .expect_err("a ring without one training window per lane must be refused");
    assert!(
        matches!(error, crate::OniroError::InvalidConfig(ref m) if m.contains("window + 1")),
        "{error}"
    );
    let check = |window, required| {
        wedge_algo::validate_resident_window_capacity("dreamer", 16, 2, "window", window, required)
    };
    check(7, true).expect("check succeeds");
    assert!(check(8, true).is_err());
    check(8, false).expect("check succeeds");
}

/// The resident AC loop hands the imagination losses the constant `entropy_coef`, so an
/// `entropy_coef_end` ramp the mapper carries across is refused rather than silently ignored.
#[test]
fn resident_discrete_dreamer_refuses_entropy_coefficient_ramp() {
    let mut config = DreamerResidentConfig::default();
    config.dreamer.entropy_coef_end = Some(config.dreamer.entropy_coef);
    super::validation::validate_resident_config::<WgpuResidentCartPole>(
        &config,
        config.num_envs,
        config.eval_steps,
    )
    .expect("an end equal to the start is a constant schedule");
    config.dreamer.entropy_coef_end = Some(config.dreamer.entropy_coef + 0.01);
    let error = super::validation::validate_resident_config::<WgpuResidentCartPole>(
        &config,
        config.num_envs,
        config.eval_steps,
    )
    .expect_err("resident discrete Dreamer does not implement entropy annealing");
    match error {
        crate::OniroError::InvalidConfig(message) => assert!(
            message.contains("entropy_coef_end") && message.contains("resident.dreamer "),
            "the refusal must name the unsupported field and this tier: {message}"
        ),
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    super::validation::validate_resident_eval_config::<WgpuResidentCartPole>(
        &config,
        config.eval_steps,
    )
    .expect("evaluation never reads the entropy coefficient, so a saved ramp stays evaluable");
}

/// A `warmup` that covers the whole training window leaves `run_sequence` no open-loop step, so
/// the overshoot term would silently vanish: training refuses it, evaluation (which never trains
/// the world model) still admits the saved config.
#[test]
fn resident_discrete_dreamer_training_refuses_a_warmup_without_an_overshoot_step() {
    let mut config = DreamerResidentConfig::default();
    config.warmup = config.window;
    let error = super::validation::validate_resident_config::<WgpuResidentCartPole>(
        &config,
        config.num_envs,
        config.eval_steps,
    )
    .expect_err("warmup == window leaves no overshoot step");
    assert!(
        matches!(&error, crate::OniroError::InvalidConfig(m)
            if m.contains("resident.dreamer.warmup") && m.contains("resident.dreamer.window")),
        "{error}"
    );
    super::validation::validate_resident_eval_config::<WgpuResidentCartPole>(
        &config,
        config.eval_steps,
    )
    .expect("evaluation never trains the world model");
    config.warmup = config.window - 1;
    super::validation::validate_resident_config::<WgpuResidentCartPole>(
        &config,
        config.num_envs,
        config.eval_steps,
    )
    .expect("one overshoot step is enough");
}

#[test]
fn non_finite_imagined_returns_are_rejected_before_optimisation() {
    super::validate_imagined_return(1.0).expect("validate_imagined_return succeeds");
    let error = super::validate_imagined_return(f32::NAN)
        .expect_err("a non-finite imagined return must stop optimisation");
    assert!(matches!(
        error,
        crate::OniroError::Component(message) if message.contains("imagined return")
    ));
}

fn assert_resident_non_finite_behaviour_objective_aborts(objective: BehaviourObjective) {
    let _guard = crate::test_rng_guard();
    let rssm = RssmConfig {
        hidden: 8,
        groups: 2,
        classes: 2,
        feature: 8,
        obs_dim: OBS_DIM,
        n_actions: N_ACTIONS,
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
    super::validation::validate_resident_config::<WgpuResidentCartPole>(
        &config,
        config.num_envs,
        config.eval_steps,
    )
    .expect("resident discrete objective-fault fixture must validate");

    let (result, evidence) = world_model::with_forced_non_finite_objective(objective, || {
        super::train_dreamer_resident(&config)
    });
    assert!(
        evidence.injected,
        "the objective fault must be injected: {objective:?}; training result: {result:?}"
    );
    assert!(
        evidence.finite_imagined_returns_validated,
        "imagined returns must validate before asserting objective failure: {objective:?}"
    );
    let error = result.expect_err("non-finite resident objective must abort its update");
    assert_eq!(
        error.phase(),
        Some(crate::TrainerPhase::UpdateActorValuePlanner)
    );
    assert!(error.to_string().contains("non-finite"), "{error}");
}

#[test]
fn resident_non_finite_actor_log_probability_aborts_at_update_boundary() {
    assert_resident_non_finite_behaviour_objective_aborts(BehaviourObjective::ActorLogProbability);
}

#[test]
fn resident_non_finite_live_critic_prediction_aborts_at_update_boundary() {
    assert_resident_non_finite_behaviour_objective_aborts(BehaviourObjective::LiveCriticPrediction);
}

/// Imagination roots on this tier: the imagination root must actually be recovered by replaying
/// a ring prefix, not silently fall back to a zero-depth root.
///
/// The fallback is the real hazard here — [`super::sample_start_states_device`] drops to the
/// original `sample_obs` path whenever `sample_windows` cannot fit a window, which is correct while
/// a cold ring is still filling but would be an invisible no-op if the window request were ever
/// mis-sized. `h` is exactly zero on that path and cannot be zero after a replayed GRU step, so
/// the two branches are told apart by the one property that admits no tolerance. Cheap: no
/// trainer, no env — a hand-filled ring and one call per branch.
#[test]
fn resident_imagination_roots_replay_a_ring_prefix() {
    use rand::SeedableRng;
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let dev = backend::device();
    dev.seed(5);
    let config = RssmConfig {
        hidden: 8,
        groups: 2,
        classes: 2,
        feature: 8,
        obs_dim: OBS_DIM,
        n_actions: N_ACTIONS,
        ..RssmConfig::default()
    };
    let rssm = Rssm::new(&config, &dev);
    let lanes = 2usize;
    let mut ring = DeviceRing::new(64, lanes, &dev);
    for _ in 0..8 {
        ring.push(
            Tensor::<2>::random([lanes, OBS_DIM], Distribution::Default, &dev),
            Tensor::<1, Int>::zeros([lanes], &dev),
            Tensor::<1>::ones([lanes], &dev),
            Tensor::<1>::zeros([lanes], &dev),
            Tensor::<1>::zeros([lanes], &dev),
        );
    }

    let root = |prefix: usize| -> Vec<f32> {
        let (h, _z) = super::sample_start_states_device(
            &rssm,
            &config,
            &ring,
            4,
            prefix,
            &mut StdRng::seed_from_u64(1),
            &dev,
        )
        .expect("the ring holds both a single row and a 3-step window");
        h.into_data()
            .try_to_vec::<f32>()
            .expect("root state export")
    };

    assert!(
        root(0).iter().all(|value| *value == 0.0),
        "prefix = 0 must take the original zero-depth path verbatim"
    );
    assert!(
        root(3).iter().any(|value| value.abs() > 1e-6),
        "prefix = 3 must REPLAY the ring window; an all-zero root means the window sample \
             fell back to the single-row path and the depth knob reaches nothing on this tier"
    );
}

/// Tier capability: `[world_model.rssm] reward_bins` is mapped onto this tier's `RssmConfig`,
/// but the shared DISCRETE `behaviour_losses` decodes the reward head as one scalar column —
/// a `[batch, bins]` head would be silently re-split by `sync_columns` into `horizon * bins`
/// rows and trained on. So `>= 2` must be refused by name here, not ignored. `1` (the other
/// scalar spelling) must stay accepted.
#[test]
fn resident_dreamer_refuses_the_two_hot_reward_head() {
    // Like the sibling below: the entry admits before validating, so a concurrent lease holder
    // would turn this `InvalidConfig` assertion into `Busy`.
    let _guard = crate::test_rng_guard();
    let two_hot = DreamerResidentConfig {
        num_envs: 1,
        rssm: RssmConfig {
            reward_bins: 41,
            ..RssmConfig::default()
        },
        ..Default::default()
    };
    let error = super::train_dreamer_resident(&two_hot)
        .expect_err("a wide reward head has no discrete resident decode");
    match error {
        crate::OniroError::InvalidConfig(message) => assert!(
            message.contains("reward_bins") && message.contains("resident.dreamer"),
            "the refusal must name the field and this tier: {message}"
        ),
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    RssmConfig {
        reward_bins: 1,
        ..RssmConfig::default()
    }
    .require_scalar_reward_head("resident.dreamer")
    .expect("require_scalar_reward_head succeeds");
}

#[test]
fn direct_resident_dreamer_reports_invalid_config_without_device_work() {
    // These entries acquire the runtime lease BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = DreamerResidentConfig {
        iterations: 0,
        num_envs: 1,
        ..Default::default()
    };
    let error = super::train_dreamer_resident(&config)
        .expect_err("invalid resident Dreamer config must be returned");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
}

/// A [`crate::WebGpuReady`] for the admission test below WITHOUT initialising wgpu: the entry
/// it is passed to is refused before it touches `device()`, and the token is a proof marker the
/// body never dereferences, so building one by hand keeps that test host-only (and avoids
/// racing `test_webgpu_ready`'s one-shot init). Do NOT copy this into a test that actually
/// trains.
#[must_use]
fn unchecked_ready() -> crate::WebGpuReady {
    crate::WebGpuReady {
        adapter_name: "no device (admission test)".to_string(),
        is_software: false,
        max_buffer_size: u64::MAX,
        max_storage_buffer_binding_size: u64::MAX,
    }
}

/// Direct resident-Dreamer entry points (discrete + continuous, native + browser,
/// train/run/eval) enter through the private [`crate::runtime::RuntimeContext`], which adopts
/// the runtime lease (one guard), so a held family context refuses all seven with the exact
/// same `Busy` before validation or any device work. The continuous arm has no browser twin,
/// which is why this is seven entries and not eight. Host-only: `Busy` precedes `device()`.
#[test]
fn resident_direct_entries_enter_through_the_runtime_context() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let config = DreamerResidentConfig::default();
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

    let busy = super::train_dreamer_resident(&config)
        .expect_err("a held context must refuse a second direct run");
    assert!(matches!(busy, crate::OniroError::Busy));
    assert_eq!(
        busy.to_string(),
        "oniro runtime is busy",
        "busy semantics (including the message) must not change"
    );
    assert!(matches!(
        super::run_dreamer_resident(&config, Path::new("no-such-ckpt-dir"), None),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        super::eval_dreamer_resident(&config, Path::new("no-such-policy"), 16),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        dreamer_continuous::train_dreamer_resident_continuous::<WgpuResidentPendulum>(&config),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        dreamer_continuous::run_dreamer_resident_continuous::<WgpuResidentPendulum>(
            &config,
            Path::new("no-such-ckpt-dir"),
            None
        ),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        dreamer_continuous::eval_dreamer_resident_continuous::<WgpuResidentPendulum>(
            &config,
            Path::new("no-such-policy"),
            16
        ),
        Err(crate::OniroError::Busy)
    ));

    // The async browser entry holds the context across the await.
    let ready = unchecked_ready();
    let browser_busy = pollster::block_on(super::train_dreamer_resident_browser(
        &config,
        &ready,
        |_it, _return, _obs| {},
        || false,
    ))
    .expect_err("a held context must refuse the direct browser entry");
    assert!(matches!(browser_busy, crate::OniroError::Busy));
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
        super::train_dreamer_resident(&config),
        Err(crate::OniroError::Busy)
    ));
    drop(lease);
}

///  resident resume: the EMA target critic is checkpointed and RESTORED, not re-cloned from
/// the live critic. A frozen resume (no update can move the target) re-saves exactly the target it
/// loaded; a checkpoint without the file (written before targets were persisted) still resumes,
/// starting the target from the live critic, which differs from the lagged one, so the first
/// check cannot pass by accident.
#[test]
fn resident_dreamer_checkpoints_and_restores_the_lagged_target_critic() -> crate::Result<()> {
    const TARGET: &str = "target_critic.safetensors";
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let cfg = |iterations: usize, update: bool| {
        let rssm = RssmConfig {
            hidden: 32,
            groups: 4,
            classes: 4,
            feature: 32,
            obs_dim: OBS_DIM,
            n_actions: N_ACTIONS,
            ..RssmConfig::default()
        };
        let dreamer = DreamerConfig {
            imag_horizon: 4,
            ..DreamerConfig::default()
        };
        DreamerResidentConfig {
            iterations,
            num_envs: 16,
            rollout_steps: 8,
            prefill_steps: 128,
            wm_steps_per_round: 2,
            ac_steps_per_round: 3,
            batch_size: 16,
            window: 10,
            warmup: 3,
            replay_cap: 16 * 64,
            rssm,
            dreamer,
            eval_every: 0,
            eval_steps: 16,
            seed: 3,
            update,
            ..Default::default()
        }
    };
    let (config, frozen) = (cfg(4, true), cfg(1, false));
    let tmp = tempfile::tempdir().expect("tempdir");
    let run = |name: &str| tmp.path().join(name);
    let ck = |name: &str| run(name).join("checkpoints");
    for name in ["a", "b", "c"] {
        fs::create_dir_all(ck(name)).expect("checkpoint dir");
    }

    let ResidentRun {
        checkpoints: saved, ..
    } = super::run_dreamer_resident(&config, &ck("a"), None)?;
    assert!(
        saved.contains(&TARGET.to_string()) && ck("a").join(TARGET).is_file(),
        "resident Dreamer must checkpoint its EMA target critic: {saved:?}"
    );
    let lagged = super::super::checkpoint::safetensors_tensors(&ck("a").join(TARGET));

    super::run_dreamer_resident(&frozen, &ck("b"), Some(&run("a")))?;
    assert!(
        super::super::checkpoint::safetensors_tensors(&ck("b").join(TARGET)) == lagged,
        "a resume must continue from the saved lagged target, not a copy of the live critic"
    );

    fs::remove_file(ck("a").join(TARGET)).expect("make an old-format checkpoint");
    super::run_dreamer_resident(&frozen, &ck("c"), Some(&run("a")))?;
    assert!(
        super::super::checkpoint::safetensors_tensors(&ck("c").join(TARGET)) != lagged,
        "contrast: an old checkpoint's target starts from the live critic, which differs from \
         the lagged target"
    );
    Ok(())
}
