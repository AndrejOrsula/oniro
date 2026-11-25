use super::{
    FailingStepPpoCartPole, ObservedPpoStep, PpoSnapshotFailCartPole, PpoSnapshotFailureScope,
    PpoSnapshotFailureState, PpoStepFailureScope, PpoUncheckedStepScope, UncheckedOnlyPpoCartPole,
};
use crate::ppo::PpoConfig;
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::space::ActorCritic;
use crate::toolkit::backend;
use crate::wedge::exec::{PpoResidentEvalFn, PpoResidentRunFn};
use crate::wedge::ppo::discrete;
use crate::wedge::ppo::trainer::tests::{
    PPO_SNAPSHOT_FAILURE_STATE, PPO_STEP_FAILURE_MARKERS, PPO_UNCHECKED_STEPS,
};
use crate::wedge::ppo::trainer::{
    ActionMeasurements, ExecMode, IterationHooks, RESIDENT_DISCRETE_ENV,
};
use crate::wedge::{MEASURED_READ_STEPS, ResidentRun, exec, metrics};
use crate::{ppo, wedge};
use burn::module::Module;
use burn::tensor::Tensor;
use cubecl::future;
use gymnasium::envs::{
    ResidentContinuousEnv, ResidentDiscreteEnv, WgpuResidentCartPole, WgpuResidentPendulum,
};
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, mpsc};
use std::time::Duration;
use std::{fs, ptr, thread};

struct OwnerReporter {
    owner: Option<ActionMeasurements>,
    sender: SyncSender<bool>,
}

impl Deref for OwnerReporter {
    type Target = Option<ActionMeasurements>;

    fn deref(&self) -> &Self::Target {
        &self.owner
    }
}

impl DerefMut for OwnerReporter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.owner
    }
}

impl Drop for OwnerReporter {
    fn drop(&mut self) {
        let _ = self.sender.send(self.owner.is_none());
    }
}
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn resident_ppo_has_one_execution_body_per_action_kind() {
    let production = super::wedge_ppo_production_section("src/wedge/ppo/trainer.rs");
    let bodies = ["src/wedge/ppo/discrete.rs", "src/wedge/ppo/continuous.rs"]
        .map(|owner| (owner, super::wedge_ppo_production_section(owner)));
    for (marker, what) in [
        ("0..config.iterations", "per-iteration training loop"),
        ("mean_episode_return_carry(", "learning-curve point"),
        (
            "training_rows_normalized_adv(",
            "trained-row/advantage step",
        ),
        (
            "minibatch_size(rows.len(), config.minibatches)",
            "minibatch splitter",
        ),
        ("GradientsParams::from_grads(", "optimiser step"),
    ] {
        assert_eq!(
            production.matches(marker).count()
                + bodies
                    .iter()
                    .map(|(_, body)| body.matches(marker).count())
                    .sum::<usize>(),
            2,
            "resident PPO must implement the {what} exactly twice — once for the discrete \
                 body and once for the continuous one. A third or fourth occurrence means a \
                 sync/browser TWIN is back, and a fix to {marker:?} would again have to be applied \
                 in more than one place"
        );
        for (owner, body) in &bodies {
            assert_eq!(
                body.matches(marker).count(),
                1,
                "{owner} must own its action kind's {what}"
            );
        }
    }

    // Each action kind's browser seam is the shared body with the UI hooks attached...
    for body in ["ppo_resident_body::<", "ppo_resident_continuous_body::<"] {
        assert!(
            production.contains(body),
            "the browser seam must delegate to the shared async body {body:?}"
        );
    }
    //...and each native entry is the BLOCKING adapter over that same body, driven by cubecl's
    // own executor (`read_sync` IS `block_on(read_async)`), not a second implementation.
    assert!(
        production.contains("use cubecl::future;"),
        "adapters must use cubecl's executor"
    );
    assert_eq!(
        // The trailing `(` keeps this a CALL-SITE count: the prose references in the adapters'
        // rustdoc are written `cubecl::future::block_on` without one.
        production.matches("future::block_on(").count(),
        2,
        "each action kind's native entry must be a blocking adapter over the shared async body"
    );
}

/// The typed-dispatch pin for this family: the resident discrete env table carries the
/// PPO column pair alongside reinforce's, both discrete PPO entry points dispatch from it, and
/// its rows still carry the env types' OWN validated metadata (the shapes the shared body
/// builds its `ActorCritic` from). Host-only.
#[test]
fn resident_ppo_dispatches_from_the_typed_discrete_env_table() {
    let cartpole = exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)
        .expect("cartpole is the one production resident discrete env");
    assert_eq!(cartpole.obs_dim, WgpuResidentCartPole::OBS_DIM);
    assert_eq!(cartpole.n_actions, WgpuResidentCartPole::N_ACTIONS);
    let expected_ppo_run: PpoResidentRunFn =
        wedge::run_ppo_resident_admitted_on::<WgpuResidentCartPole>;
    let expected_ppo_eval: PpoResidentEvalFn =
        wedge::eval_ppo_resident_admitted_on::<WgpuResidentCartPole>;
    // The row's PPO entries ARE this family's monomorphized adapters, so the table — not a
    // hardwired `WgpuResidentCartPole::new` — is what the admitted entry points reach.
    assert!(
        ptr::fn_addr_eq(cartpole.ppo_run, expected_ppo_run),
        "the cartpole row must dispatch PPO training into the shared discrete body"
    );
    assert!(
        ptr::fn_addr_eq(cartpole.ppo_eval, expected_ppo_eval),
        "the cartpole row must dispatch PPO evaluation into the generalized eval"
    );

    // An env with no resident DISCRETE state surface is refused with the table's roster rather
    // than silently falling back onto CartPole — the same refusal reinforce gets.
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

/// The generalized discrete EVAL matches the CartPole-specific test rollout elementwise.
/// `eval_ppo_resident_admitted` runs the typed [`crate::wedge::exec::greedy_episode_returns_on`],
/// which resets on the device and steps through the unchecked door; the test oracle
/// [`crate::wedge::metrics::greedy_episode_returns`] resets with a host read of the initial
/// observation and steps through the checked door. Neither difference changes a value, so on the
/// same policy, lane count, horizon and seed the two must return the same per-episode returns.
/// Worth pinning separately because the sealed resident A/B covers TRAINING curves only —
/// nothing else in the suite exercises the resident PPO eval path. Untrained weights are fine:
/// this compares two rollouts of the SAME policy, not learning. Runs on the local GPU.
#[test]
fn the_generalized_discrete_eval_matches_the_cartpole_hardwired_rollout() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let dev = backend::device();
    dev.seed(7);
    let net: ActorCritic = ActorCritic::new(
        <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM,
        16,
        <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
        &dev,
    );
    let actor = net.valid().actor;
    let (n, steps, seed) = (32usize, 24usize, 4242u64);

    let generalized =
        exec::greedy_episode_returns_on::<WgpuResidentCartPole>(&actor, n, steps, seed, None)
            .expect("typed discrete greedy rollout must construct its resident env");
    let hardwired = metrics::greedy_episode_returns(&actor, n, steps, seed);
    assert_eq!(
        generalized, hardwired,
        "the typed discrete greedy rollout must reproduce the CartPole-hardwired helper it \
             replaced on the resident PPO eval path"
    );
    assert!(
        !generalized.is_empty() && generalized.iter().all(|value| value.is_finite()),
        "the compared rollout must be a real one: {generalized:?}"
    );
}

/// Measuring the shared greedy discrete rollout changes no return and records every
/// executed lane decision exactly once. 200 steps cross the 64-step batched action read three
/// times plus a partial tail. Every `first == 1` row is one discarded autoreset action and
/// pushes one completed return; a lane that never resets instead contributes one full-window
/// return, which (CartPole paying 1 per live step) is the only return equal to `steps`. So the
/// reset count, and with it the expected decision count, follows exactly from the returns.
/// Runs on the local GPU.
#[test]
fn a_measured_greedy_discrete_rollout_records_every_executed_decision() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let dev = backend::device();
    dev.seed(7);
    let net: ActorCritic = ActorCritic::new(
        <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM,
        16,
        <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
        &dev,
    );
    let actor = net.valid().actor;
    let (n, steps, seed) = (32usize, 200usize, 4242u64);

    let plain =
        exec::greedy_episode_returns_on::<WgpuResidentCartPole>(&actor, n, steps, seed, None)
            .expect("greedy_episode_returns_on succeeds");
    let mut events = Vec::new();
    let measured = exec::greedy_episode_returns_on::<WgpuResidentCartPole>(
        &actor,
        n,
        steps,
        seed,
        Some(&mut events),
    )
    .expect("greedy_episode_returns_on succeeds");
    assert_eq!(plain, measured, "measuring must not change a greedy return");
    let never_reset = plain.iter().filter(|&&ret| ret == steps as f32).count();
    let resets = plain.len() - never_reset;
    assert!(resets > 0, "the rollout must cross an autoreset: {plain:?}");
    wedge::assert_cartpole_episode_records(&events, &plain);
    let values = events[0].values();
    assert_eq!(values["version"], 1.0);
    assert_eq!(
        values["decisions"],
        (n * steps - resets) as f64,
        "every non-autoreset lane step is one recorded decision: {values:?}"
    );
    assert!(
        values["windows"] >= (resets + never_reset) as f64,
        "no window bridges an autoreset: {values:?}"
    );
}

/// This is second-shape evidence for the family, on production cells rather than a test-only
/// adapter. The continuous body is generic over gymnasium's `ResidentContinuousEnv`, and the
/// registry admits TWO real resident continuous envs whose shapes genuinely differ — Pendulum
/// (`OBS_DIM = 3`, action box ±2) and MountainCarContinuous (`OBS_DIM = 2`, box ±1). This runs
/// the SECOND one end to end through the unified body: train (native blocking adapter),
/// checkpoint, reload through the generalized eval, and confirm the BROWSER adapter over the
/// same body reproduces the native curve elementwise on that shape too.
///
/// The DISCRETE half cannot do this with a production cell: the `gymnasium` crate ships
/// exactly ONE discrete state-observation resident env (CartPole; Flappy is pixel-only, with no
/// `obs_packed_buffer`), so `RESIDENT_DISCRETE_ENVS` has one row by necessity. That gap is
/// REPORTED, not papered over — the discrete body is nonetheless shape-generic (its net and
/// action widths come from `Env::OBS_DIM`/`Env::N_ACTIONS`, pinned by the table test above),
/// and adding a second discrete env is one table row plus a resident env in gymnasium, not a
/// new trainer. Runs on the local GPU; small and fast.
#[test]
fn resident_ppo_continuous_generalizes_across_two_production_shapes() {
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
    let num_envs = 16;
    let config = PpoConfig {
        iterations: 6,
        rollout_steps: 8,
        hidden: 16,
        ..Default::default()
    };

    let dir = tempfile::tempdir().expect("checkpoint tempdir");
    let ResidentRun {
        curve,
        checkpoints: saved,
    } = wedge::run_ppo_resident_continuous_admitted::<WgpuResidentMountainCarContinuous>(
        &config,
        num_envs,
        Some(&WriteDirectory::open(dir.path(), "fixture").expect("WriteDirectory::open succeeds")),
        None,
        None,
    )
    .expect("the generalized body must run the second production shape");
    assert_eq!(curve.len(), config.iterations, "one point per iteration");
    assert!(
        curve.iter().all(|point| point.is_finite()),
        "second-shape curve must stay finite: {curve:?}"
    );
    assert_eq!(
        saved,
        ["policy.safetensors", "policy_state.bpk", "policy_optim.bpk"],
        "checkpoint policy must be saved for every shape"
    );

    let eval = wedge::eval_ppo_resident_continuous_admitted::<WgpuResidentMountainCarContinuous>(
        &config,
        &dir.path().join("policy.safetensors"),
        32,
        None,
    )
    .expect("the generalized eval must reload and run the second shape");
    assert!(
        !eval.is_empty() && eval.iter().all(|value| value.is_finite()),
        "second-shape eval returns must be non-empty and finite: {eval:?}"
    );

    let browser = pollster::block_on(wedge::train_ppo_resident_continuous_browser_admitted::<
        WgpuResidentMountainCarContinuous,
    >(
        &config,
        num_envs,
        &ready,
        |_it, _r, _obs| {},
        || false,
        None,
    ))
    .expect("the browser adapter must run the second production shape too");
    assert_eq!(
        curve.len(),
        browser.len(),
        "second-shape browser curve length must match the native adapter"
    );
    let curve_pairs = curve.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        assert_eq!(
            a, b,
            "second-shape browser curve diverges from native at iteration {i}: \
                 native={a} browser={b}"
        );
    }
}

/// Pins the browser adapters' stop, callback and snapshot POLICY for BOTH action kinds:
/// `should_stop` firing after the first iteration's report keeps exactly one curve point, delivers
/// exactly one callback carrying that iteration's index/point, and the snapshot the callback saw is
/// the `[min(n, 64) × OBS_DIM]` overlay slice of that cell's own observation width. Runs on the
/// local GPU.
#[test]
fn browser_stop_callback_and_snapshot_policy_holds() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let ready = wedge::test_webgpu_ready();
    let num_envs = 16;
    let config = PpoConfig {
        iterations: 5,
        rollout_steps: 4,
        hidden: 16,
        ..Default::default()
    };

    let mut seen: Vec<(usize, f32, usize)> = Vec::new();
    let curve = pollster::block_on(wedge::train_ppo_resident_browser_admitted(
        &config,
        num_envs,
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
        num_envs.min(64) * WgpuResidentCartPole::OBS_DIM,
        "the discrete snapshot is the [min(n, 64) × OBS_DIM] overlay slice"
    );

    let mut seen_c: Vec<(usize, f32, usize)> = Vec::new();
    let curve_c = pollster::block_on(wedge::train_ppo_resident_continuous_browser_admitted::<
        WgpuResidentPendulum,
    >(
        &config,
        num_envs,
        &ready,
        |it, point, obs| seen_c.push((it, point, obs.len())),
        || true,
        None,
    ))
    .expect("a stopped continuous browser run still returns its partial curve");
    assert_eq!(
        curve_c.len(),
        1,
        "should_stop after iteration 0 must keep exactly one point: {curve_c:?}"
    );
    assert_eq!(seen_c.len(), 1, "exactly one callback before the stop");
    assert_eq!(seen_c[0].0, 0, "the one callback reports iteration 0");
    assert_eq!(
        seen_c[0].1, curve_c[0],
        "the callback point IS the curve point"
    );
    assert_eq!(
        seen_c[0].2,
        num_envs.min(64) * <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM,
        "the continuous snapshot is the [min(n, 64) × E::OBS_DIM] overlay slice"
    );
}

/// The resident third of
/// `crate::ppo::tests::ppo_direct_entries_enter_through_the_runtime_context` — every direct
/// resident-PPO entry point (discrete + continuous, native + browser, train/run/eval) enters
/// through the private [`crate::runtime::RuntimeContext`], which adopts the
/// process-wide lease (one
/// guard), so a held family context refuses all eight with the exact same `Busy` before
/// validation or any device work. Host-only: `Busy` precedes `device()`.
#[test]
fn resident_direct_entries_enter_through_the_runtime_context() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let config = PpoConfig::default();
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

    let busy = wedge::train_ppo_resident(&config, 4)
        .expect_err("a held context must refuse a second direct run");
    assert!(matches!(busy, crate::OniroError::Busy));
    assert_eq!(
        busy.to_string(),
        "oniro runtime is busy",
        "busy semantics (including the message) must not change"
    );
    assert!(matches!(
        wedge::run_ppo_resident(&config, 4, Path::new("no-such-ckpt-dir"), None),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::eval_ppo_resident(&config, Path::new("no-such-policy"), 16),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::train_ppo_resident_continuous::<WgpuResidentPendulum>(&config, 4),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::run_ppo_resident_continuous::<WgpuResidentPendulum>(
            &config,
            4,
            Path::new("no-such-ckpt-dir"),
            None
        ),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::eval_ppo_resident_continuous::<WgpuResidentPendulum>(
            &config,
            Path::new("no-such-policy"),
            16
        ),
        Err(crate::OniroError::Busy)
    ));

    // The two async browser entries hold the context across the await.
    let ready = unchecked_ready();
    let browser_busy = pollster::block_on(wedge::train_ppo_resident_browser(
        &config,
        4,
        &ready,
        |_it, _return, _obs| {},
        || false,
    ))
    .expect_err("a held context must refuse the direct browser entry");
    assert!(matches!(browser_busy, crate::OniroError::Busy));
    assert!(matches!(
        pollster::block_on(wedge::train_ppo_resident_continuous_browser::<
            WgpuResidentPendulum,
        >(
            &config, 4, &ready, |_it, _return, _obs| {}, || false,
        )),
        Err(crate::OniroError::Busy)
    ));
    assert!(
        matches!(
            crate::try_acquire_runtime_lease().map(|_| ()),
            Err(crate::OniroError::Busy)
        ),
        "the public runtime-lease seam must see the family context's hold — one guard, not two"
    );
    drop(context);
}

/// The GPU tier must reject the same out-of-range `[ppo]` values the CPU tier does. `ppo_run`
/// calls `PpoConfig::validate` before collecting; the public resident wrapper must do the same,
/// so `minibatches = 0` returns a clean `InvalidConfig` without touching `device()`. Host-only.
#[test]
fn resident_ppo_rejects_an_out_of_range_config() {
    // These entries acquire the runtime lease BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        minibatches: 0,
        ..Default::default()
    };
    let err = wedge::train_ppo_resident(&config, 4)
        .expect_err("minibatches = 0 must be rejected, not divided by");
    assert!(
        matches!(&err, crate::OniroError::InvalidConfig(m) if m.contains("minibatches")),
        "expected the CPU tier's InvalidConfig message, got {err:?}"
    );
}

/// The continuous public resident wrapper carries the same guard (`epochs = 0` otherwise ran zero
/// optimiser steps yet still filled a curve and saved a checkpoint of the random init). Host-only.
#[test]
fn resident_continuous_ppo_rejects_an_out_of_range_config() {
    // These entries acquire the runtime lease BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        epochs: 0,
        ..Default::default()
    };
    let err = wedge::train_ppo_resident_continuous::<WgpuResidentPendulum>(&config, 4)
        .expect_err("epochs = 0 must be rejected, not silently skip every update");
    assert!(
        matches!(&err, crate::OniroError::InvalidConfig(m) if m.contains("epochs")),
        "expected the CPU tier's InvalidConfig message, got {err:?}"
    );
}

/// A `WebGpuReady` for the two guard tests below WITHOUT initialising wgpu: both trainers reject
/// the config before they touch `device()`, and the token is a proof marker the body never
/// dereferences, so building one by hand keeps these tests host-only (and avoids racing
/// `test_webgpu_ready`'s one-shot init). Do NOT copy this into a test that actually trains.
#[must_use]
fn unchecked_ready() -> crate::WebGpuReady {
    crate::WebGpuReady {
        adapter_name: "no device (config-guard test)".to_string(),
        is_software: false,
        max_buffer_size: u64::MAX,
        max_storage_buffer_binding_size: u64::MAX,
    }
}

/// The two `pub` BROWSER twins enforce the same `[ppo]` bounds as the native impls and propagate
/// their typed config errors before touching `device()`. Host-only — the guard runs before the
/// GPU path.
#[test]
fn resident_ppo_browser_rejects_an_out_of_range_config() {
    // These entries acquire the runtime lease BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        minibatches: 0,
        ..Default::default()
    };
    let ready = unchecked_ready();
    let err = pollster::block_on(wedge::train_ppo_resident_browser(
        &config,
        4,
        &ready,
        |_it, _r, _obs| {},
        || false,
    ))
    .expect_err("minibatches = 0 must be rejected with a typed error");
    assert!(
        matches!(&err, crate::OniroError::InvalidConfig(message) if message.contains("minibatches")),
        "expected InvalidConfig for minibatches = 0, got {err:?}"
    );
}

/// The continuous browser twin carries the same guard, for the same reason (`epochs = 0` would
/// otherwise return a full-length curve produced by ZERO optimiser steps). Host-only.
#[test]
fn resident_continuous_ppo_browser_rejects_an_out_of_range_config() {
    // These entries acquire the runtime lease BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        epochs: 0,
        ..Default::default()
    };
    let ready = unchecked_ready();
    let err = pollster::block_on(wedge::train_ppo_resident_continuous_browser::<
        WgpuResidentPendulum,
    >(&config, 4, &ready, |_it, _r, _obs| {}, || false))
    .expect_err("epochs = 0 must be rejected with a typed error");
    assert!(
        matches!(&err, crate::OniroError::InvalidConfig(message) if message.contains("epochs")),
        "expected InvalidConfig for epochs = 0, got {err:?}"
    );
}

/// The resident PPO update must split its rows with the CPU tier's `div_ceil` splitter. The
/// trained row count is the window MINUS one row per episode boundary, so unlike the CPU tier's
/// `rollout_steps · num_envs` it is essentially never divisible by `minibatches`: flooring made
/// `chunks` emit `minibatches + 1` pieces EVERY epoch, the last one a handful of samples that
/// still took a full-`lr` Adam step (see [`minibatch_size`]). 100 steps x 1 lane with a boundary
/// every 20 steps leaves 95 rows: floor(95/4) = 23 → 23,23,23,23,**3**; `div_ceil` → 24,24,24,23.
/// Host-only — no device needed.
#[test]
fn resident_ppo_row_split_never_emits_a_ragged_tail() {
    let (k, n, minibatches) = (100usize, 1usize, 4usize);
    let firsts: Vec<Vec<u32>> = (0..k).map(|t| vec![u32::from(t % 20 == 19)]).collect();
    let rows = wedge::training_rows(&firsts, n, k);
    assert_eq!(rows.len(), 95, "5 autoreset rows dropped from the window");
    let size = ppo::minibatch_size(rows.len(), minibatches);
    let pieces: Vec<usize> = rows.chunks(size).map(<[usize]>::len).collect();
    assert_eq!(
        pieces.len(),
        minibatches,
        "an epoch must take exactly `minibatches` optimiser steps, got {pieces:?}"
    );
}

/// The two ADAPTERS over the one shared discrete body agree elementwise. Since both adapters
/// use one body, the test isolates their differences:
/// single [`discrete::ppo_resident_body`], so what this test proves is exactly the ADAPTER
/// difference: the browser path attaches [`IterationHooks`] — the callback and its EXTRA
/// post-update obs snapshot read — and is driven by `pollster::block_on` here, while the native
/// path attaches no callback and drives the same body through `cubecl::future::block_on`. A
/// snapshot read or hook that perturbed device/RNG state, or a driver that resolved the awaited
/// reads differently, would show up as a curve divergence. Both runs train INDEPENDENTLY and are
/// compared point by point; it is not a self-comparison.
///
/// This test checks adapter parity; the shared body establishes body equivalence by
/// construction. The sealed resident A/B capture/compare pair (`tests/wedge_ab.rs`) pins the
/// native path bit-exact to its reference. No-op `on_iteration` + `should_stop = || false`
/// collect the full curve. Runs on the local GPU. Shared `test_webgpu_ready()` initializes
/// the wgpu device once per lib-test
/// process (registering the cubecl server before either trainer) — both PPO browser parity tests
/// route through it so they can run together without a double-init panic.
#[test]
fn ppo_resident_browser_matches_native() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let num_envs = 32;
    let config = PpoConfig {
        iterations: 12,
        rollout_steps: 16,
        hidden: 32,
        ..Default::default()
    };
    let ready = wedge::test_webgpu_ready();
    let native =
        wedge::train_ppo_resident(&config, num_envs).expect("native PPO training should succeed");
    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("ppo", "cartpole", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser parity test owns the resident session lease");
    let browser = pollster::block_on(wedge::train_ppo_resident_browser_admitted(
        &config,
        num_envs,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))
    .expect("async PPO browser training should succeed");
    exec::assert_test_browser_measurements(&measurement_events, &reporter, browser.len(), 1, &[]);
    assert_eq!(
        native.len(),
        browser.len(),
        "async curve length must match the native trainer"
    );
    let curve_pairs = native.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        assert_eq!(
            a, b,
            "ppo async browser curve diverges from native at iteration {i}: native={a} browser={b}"
        );
    }
}

/// The continuous sibling of the parity test above makes the same claim: both arms
/// drive ONE [`ppo_resident_continuous_body`], so this proves the ADAPTER difference is inert —
/// the browser's hooks and its EXTRA post-update snapshot read do not perturb device/RNG state,
/// and `pollster::block_on` resolves the awaited reads exactly as `cubecl::future::block_on`
/// does. The curve is the per-iteration collection MEAN episode return (not a greedy eval), so
/// the two arms are comparable elementwise; both train INDEPENDENTLY. Body equivalence
/// is carried by the sealed resident A/B pair instead. Uses the concrete
/// resident Pendulum env — the FIRST production shape; the second
/// (`WgpuResidentMountainCarContinuous`) gets the same treatment in
/// `resident_ppo_continuous_generalizes_across_two_production_shapes`. Routes through the shared
/// `test_webgpu_ready()` so both PPO browser tests share one wgpu init. Small fast config.
#[test]
fn ppo_resident_continuous_browser_matches_native() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let num_envs = 32;
    let config = PpoConfig {
        iterations: 12,
        rollout_steps: 16,
        hidden: 32,
        ..Default::default()
    };
    let ready = wedge::test_webgpu_ready();
    let native = wedge::train_ppo_resident_continuous::<WgpuResidentPendulum>(&config, num_envs)
        .expect("native continuous PPO training should succeed");
    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("ppo", "pendulum", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser parity test owns the resident session lease");
    let browser = pollster::block_on(wedge::train_ppo_resident_continuous_browser_admitted::<
        WgpuResidentPendulum,
    >(
        &config,
        num_envs,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))
    .expect("async continuous PPO browser training should succeed");
    exec::assert_test_browser_measurements(&measurement_events, &reporter, browser.len(), 1, &[]);
    assert_eq!(
        native.len(),
        browser.len(),
        "async curve length must match the native trainer"
    );
    let curve_pairs = native.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        assert_eq!(
            a, b,
            "continuous ppo async browser curve diverges from native at iteration {i}: native={a} browser={b}"
        );
    }
}

#[test]
fn an_entered_resident_ppo_body_discards_owner_on_pre_device_lane_validation_error() {
    let config = PpoConfig::default();
    let mut owner =
        Some(ActionMeasurements::try_new(3, None).expect("ActionMeasurements::try_new succeeds"));
    owner
        .as_mut()
        .expect("the value is present")
        .record(0, &[1.0], false)
        .expect("record succeeds");

    let error = pollster::block_on(discrete::ppo_resident_body::<WgpuResidentCartPole>(
        &config,
        4,
        None,
        None,
        ExecMode::Native,
        IterationHooks::native(),
        &mut owner,
    ))
    .expect_err("an undersized owner must fail before device initialization");

    assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
    assert!(
        error
            .to_string()
            .contains("lane index outside the collection")
    );
    assert!(owner.is_none());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential scenario; each expectation states its reason on its own line"
)]
fn resident_ppo_stop_flushes_prior_and_run_windows_before_owner_restore() {
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        seed: 913,
        hidden: 16,
        iterations: 5,
        rollout_steps: 3,
        epochs: 2,
        minibatches: 3,
        ..Default::default()
    };
    let lane_count = 4;
    let temp = tempfile::tempdir().expect("tempdir succeeds");
    let run_root = temp.path().join("stopped");
    let mut owner = Some(
        ActionMeasurements::try_new(lane_count, None)
            .expect("ActionMeasurements::try_new succeeds"),
    );
    for action in [0.0, 1.0] {
        for lane in 0..lane_count {
            owner
                .as_mut()
                .expect("the value is present")
                .record(lane, &[action], false)
                .expect("record succeeds");
        }
    }

    let mut callbacks = Vec::new();
    let result = {
        let mut on_iteration = |index, point, observations: &[f32]| {
            callbacks.push((index, point, observations.len()));
        };
        let should_stop = || true;
        let hooks = IterationHooks {
            on_iteration: Some(&mut on_iteration),
            should_stop: Some(&should_stop),
            tick: false,
            measurement_events: None,
            measurement_callback: None,
            pending_measurement: None,
        };
        super::train_observed_ppo_cartpole_with_hooks(&config, &run_root, None, &mut owner, hooks)
    };
    let (curve, saved, captured_steps) =
        result.expect("cooperative stop must save and restore the owner");

    assert_eq!(curve.len(), 1, "stop after update zero keeps one point");
    assert_eq!(
        captured_steps
            .lock()
            .expect("the lock is not poisoned")
            .len(),
        config.rollout_steps
    );
    assert_eq!(callbacks.len(), 1);
    assert_eq!(callbacks[0].0, 0);
    assert_eq!(callbacks[0].1, curve[0]);
    assert_eq!(
        callbacks[0].2,
        lane_count * <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM
    );

    let expected_saved = vec![
        "policy.safetensors".to_string(),
        "policy_state.bpk".to_string(),
        "policy_optim.bpk".to_string(),
    ];
    assert_eq!(saved, expected_saved);
    let checkpoint_path = run_root.join("checkpoints");
    for name in &saved {
        assert!(checkpoint_path.join(name).is_file(), "missing {name}");
    }

    let actual_steps = captured_steps
        .lock()
        .expect("the lock is not poisoned")
        .clone();
    let first = actual_steps.first().expect("one rollout was captured");
    let last = actual_steps.last().expect("one rollout was captured");
    assert!(first.firsts.iter().all(|&value| value == 0));
    assert!(last.firsts.iter().all(|&value| value == 0));

    let mut restored = owner.take().expect("successful stop restores the owner");
    let reset_row = || ObservedPpoStep {
        actions: vec![0; lane_count],
        firsts: vec![1; lane_count],
        terminated: vec![0; lane_count],
    };
    let mut expected_steps = vec![
        ObservedPpoStep {
            actions: vec![0; lane_count],
            firsts: vec![0; lane_count],
            terminated: vec![0; lane_count],
        },
        ObservedPpoStep {
            actions: vec![1; lane_count],
            firsts: vec![0; lane_count],
            terminated: vec![0; lane_count],
        },
        reset_row(),
    ];
    expected_steps.extend_from_slice(&actual_steps);
    expected_steps.push(reset_row());
    expected_steps.push(ObservedPpoStep {
        actions: last.actions.iter().map(|action| 1 - action).collect(),
        firsts: vec![0; lane_count],
        terminated: vec![0; lane_count],
    });
    for lane in 0..lane_count {
        restored
            .record(lane, &[(1 - last.actions[lane]) as f32], false)
            .expect("record succeeds");
    }
    let event = restored.finish(0).expect("finish succeeds");
    super::assert_ppo_event_matches_steps(&event, &expected_steps, "stop", false);
}

/// Both execution modes collect through the unchecked door, one call per rollout step, and
/// never reach the checked doors' per-step validation readback.
#[test]
fn resident_ppo_collects_through_the_unchecked_step_door() {
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        seed: 913,
        iterations: 2,
        rollout_steps: 3,
        hidden: 16,
        epochs: 2,
        minibatches: 3,
        ..Default::default()
    };
    for mode in [ExecMode::Native, ExecMode::Browser] {
        let unchecked = Arc::new(AtomicUsize::new(0));
        PPO_UNCHECKED_STEPS.with(|slot| {
            assert!(slot.borrow_mut().replace(unchecked.clone()).is_none());
        });
        let _scope = PpoUncheckedStepScope;
        let mut owner = None;
        let hooks = IterationHooks {
            on_iteration: None,
            should_stop: None,
            tick: false,
            measurement_events: None,
            measurement_callback: None,
            pending_measurement: None,
        };
        future::block_on(discrete::ppo_resident_body::<UncheckedOnlyPpoCartPole>(
            &config, 4, None, None, mode, hooks, &mut owner,
        ))
        .unwrap_or_else(|error| panic!("{mode:?} PPO run failed: {error}"));
        assert_eq!(
            unchecked.load(Ordering::SeqCst),
            config.iterations * config.rollout_steps,
            "{mode:?}: one unchecked step per rollout step"
        );
    }
    backend::device()
        .sync()
        .expect("drain queued device work before runtime teardown");
}

#[test]
fn resident_ppo_typed_step_error_discards_owner_after_one_completed_step() {
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        seed: 913,
        iterations: 2,
        rollout_steps: 3,
        hidden: 16,
        epochs: 2,
        minibatches: 3,
        ..Default::default()
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));
    PPO_STEP_FAILURE_MARKERS.with(|slot| {
        assert!(
            slot.borrow_mut()
                .replace((calls.clone(), completed.clone()))
                .is_none()
        );
    });
    let _failure_scope = PpoStepFailureScope;
    let mut owner =
        Some(ActionMeasurements::try_new(4, None).expect("ActionMeasurements::try_new succeeds"));
    let hooks = IterationHooks {
        on_iteration: None,
        should_stop: None,
        tick: false,
        measurement_events: None,
        measurement_callback: None,
        pending_measurement: None,
    };
    let error = future::block_on(discrete::ppo_resident_body::<FailingStepPpoCartPole>(
        &config,
        4,
        None,
        None,
        ExecMode::Native,
        hooks,
        &mut owner,
    ))
    .expect_err("the deliberate second-step failure must fail collection");

    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(completed.load(Ordering::SeqCst), 1);
    assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
    assert!(
        error
            .to_string()
            .contains("PPO typed resident step failure sentinel")
    );
    assert!(owner.is_none());
    backend::device()
        .sync()
        .expect("drain queued device work after collection failure");
}

#[test]
fn resident_ppo_snapshot_read_error_preserves_phase_and_discards_owner() {
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        seed: 913,
        iterations: 1,
        rollout_steps: 3,
        hidden: 16,
        epochs: 2,
        minibatches: 3,
        ..Default::default()
    };
    let state = Arc::new(PpoSnapshotFailureState {
        reads: AtomicUsize::new(0),
        completed_steps: AtomicUsize::new(0),
        fail_on_read: config.rollout_steps + 2,
    });
    PPO_SNAPSHOT_FAILURE_STATE.with(|slot| {
        assert!(slot.borrow_mut().replace(state.clone()).is_none());
    });
    let _failure_scope = PpoSnapshotFailureScope;
    let callback_count = Arc::new(AtomicUsize::new(0));
    let mut on_iteration = {
        let callback_count = callback_count.clone();
        move |_iteration, _point, _snapshot: &[f32]| {
            callback_count.fetch_add(1, Ordering::SeqCst);
        }
    };
    let hooks = IterationHooks {
        on_iteration: Some(&mut on_iteration),
        should_stop: None,
        tick: false,
        measurement_events: None,
        measurement_callback: None,
        pending_measurement: None,
    };
    let mut owner =
        Some(ActionMeasurements::try_new(4, None).expect("ActionMeasurements::try_new succeeds"));
    let error = future::block_on(discrete::ppo_resident_body::<PpoSnapshotFailCartPole>(
        &config,
        4,
        None,
        None,
        ExecMode::Browser,
        hooks,
        &mut owner,
    ))
    .expect_err("the callback snapshot observation read must fail");

    assert_eq!(
        state.completed_steps.load(Ordering::SeqCst),
        config.rollout_steps
    );
    assert_eq!(state.reads.load(Ordering::SeqCst), config.rollout_steps + 2);
    assert_eq!(callback_count.load(Ordering::SeqCst), 0);
    assert!(matches!(&error, crate::OniroError::BackendAdapter(_)));
    assert_eq!(error.phase(), None);
    assert!(
        error
            .to_string()
            .contains("PPO snapshot observation failure sentinel")
    );
    assert!(owner.is_none());
    backend::device()
        .sync()
        .expect("drain queued device work after snapshot failure");
}

#[test]
fn resident_ppo_checkpoint_save_error_discards_owner_after_iteration() {
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        seed: 913,
        iterations: 1,
        rollout_steps: 3,
        hidden: 16,
        epochs: 2,
        minibatches: 3,
        ..Default::default()
    };
    let temp = tempfile::tempdir().expect("tempdir succeeds");
    let checkpoint_path = temp.path().join("checkpoints");
    fs::create_dir(&checkpoint_path).expect("create_dir succeeds");
    fs::create_dir(checkpoint_path.join("policy.safetensors")).expect("create_dir succeeds");
    let checkpoint_dir =
        WriteDirectory::open(&checkpoint_path, "resident PPO checkpoint failure test")
            .expect("WriteDirectory::open succeeds");

    let callback_count = Arc::new(AtomicUsize::new(0));
    let snapshot_len = Arc::new(AtomicUsize::new(0));
    let mut on_iteration = {
        let callback_count = callback_count.clone();
        let snapshot_len = snapshot_len.clone();
        move |_iteration, _point, snapshot: &[f32]| {
            snapshot_len.store(snapshot.len(), Ordering::SeqCst);
            callback_count.fetch_add(1, Ordering::SeqCst);
        }
    };
    let hooks = IterationHooks {
        on_iteration: Some(&mut on_iteration),
        should_stop: None,
        tick: false,
        measurement_events: None,
        measurement_callback: None,
        pending_measurement: None,
    };
    let mut owner =
        Some(ActionMeasurements::try_new(4, None).expect("ActionMeasurements::try_new succeeds"));
    let error = future::block_on(discrete::ppo_resident_body::<WgpuResidentCartPole>(
        &config,
        4,
        Some(&checkpoint_dir),
        None,
        ExecMode::Native,
        hooks,
        &mut owner,
    ))
    .expect_err("the conflicting policy checkpoint target must fail save");

    assert_eq!(callback_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        snapshot_len.load(Ordering::SeqCst),
        4 * WgpuResidentCartPole::OBS_DIM
    );
    assert_eq!(error.phase(), Some(crate::TrainerPhase::Checkpoint));
    assert!(
        error
            .to_string()
            .contains("checkpoint commit rename failed")
    );
    assert!(owner.is_none());
    backend::device()
        .sync()
        .expect("drain queued device work after checkpoint failure");
}

#[test]
fn resident_ppo_native_callback_unwind_discards_owner_after_iteration() {
    let config = PpoConfig {
        seed: 913,
        iterations: 2,
        rollout_steps: 3,
        hidden: 16,
        epochs: 2,
        minibatches: 3,
        ..Default::default()
    };
    let callback_count = Arc::new(AtomicUsize::new(0));
    let snapshot_len = Arc::new(AtomicUsize::new(0));
    let (owner_tx, owner_rx) = mpsc::sync_channel(1);
    let panic = thread::scope(|scope| {
        scope
            .spawn(|| {
                let _guard = crate::test_rng_guard();
                let mut owner = OwnerReporter {
                    owner: Some(
                        ActionMeasurements::try_new(4, None)
                            .expect("ActionMeasurements::try_new succeeds"),
                    ),
                    sender: owner_tx,
                };
                let mut on_iteration = {
                    let callback_count = callback_count.clone();
                    let snapshot_len = snapshot_len.clone();
                    move |_iteration, _point, snapshot: &[f32]| {
                        snapshot_len.store(snapshot.len(), Ordering::SeqCst);
                        callback_count.fetch_add(1, Ordering::SeqCst);
                        panic!("intentional resident PPO callback unwind");
                    }
                };
                let hooks = IterationHooks {
                    on_iteration: Some(&mut on_iteration),
                    should_stop: None,
                    tick: false,
                    measurement_events: None,
                    measurement_callback: None,
                    pending_measurement: None,
                };
                future::block_on(discrete::ppo_resident_body::<WgpuResidentCartPole>(
                    &config,
                    4,
                    None,
                    None,
                    ExecMode::Native,
                    hooks,
                    &mut owner,
                ))
            })
            .join()
            .expect_err("the deliberate callback must unwind from the body")
    });
    assert_eq!(
        panic.downcast_ref::<&str>().copied(),
        Some("intentional resident PPO callback unwind")
    );
    assert_eq!(callback_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        snapshot_len.load(Ordering::SeqCst),
        4 * WgpuResidentCartPole::OBS_DIM
    );
    assert!(
        owner_rx
            .recv()
            .expect("the owner reporter runs during unwind"),
        "the callback unwind drops the local measurements"
    );
    backend::device()
        .sync()
        .expect("drain queued device work after callback unwind");
}

/// 130 Pendulum steps stay below its 200-step episode cap, so no autoreset action is
/// discarded and every one of the 256 lanes contributes exactly one decision per step.
#[test]
fn a_measured_continuous_ppo_eval_records_every_executed_decision() {
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        seed: 81,
        iterations: 1,
        rollout_steps: 8,
        hidden: 16,
        epochs: 1,
        minibatches: 1,
        ..Default::default()
    };
    let dir = tempfile::tempdir().expect("checkpoint tempdir");
    wedge::run_ppo_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config,
        8,
        Some(&WriteDirectory::open(dir.path(), "fixture").expect("WriteDirectory::open succeeds")),
        None,
        None,
    )
    .expect("create continuous PPO eval fixture");

    let (n, steps) = (256usize, 130usize);
    assert!(steps > MEASURED_READ_STEPS);
    assert!(steps < WgpuResidentPendulum::MAX_EPISODE_STEPS);
    let path = dir.path().join("policy.safetensors");
    let plain = wedge::eval_ppo_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config, &path, steps, None,
    )
    .expect("plain continuous PPO eval");
    let mut events = Vec::new();
    let measured = wedge::eval_ppo_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config,
        &path,
        steps,
        Some(&mut events),
    )
    .expect("measured continuous PPO eval");
    assert_eq!(plain, measured, "measurement must preserve eval returns");
    assert_eq!(plain.len(), n, "no lane resets inside the window");
    wedge::assert_one_episode_per_lane(&events, &plain, steps);
    let values = events[0].values();
    assert_eq!(values["version"], 1.0);
    assert_eq!(
        values["decisions"],
        (n * steps) as f64,
        "every lane step is one recorded decision: {values:?}"
    );
}

/// Asymmetric action boxes produce a midpoint row that shifts `bounded_mean` away from zero.
#[test]
fn action_box_rows_and_bounded_mean_shift_asymmetric_actions() {
    let _guard = crate::test_rng_guard();
    let dev = backend::device();
    let (half_row, mid_row) = super::super::action_box_rows(&[0.0, -1.0], &[2.0, 3.0], &dev);
    assert_eq!(half_row.dims(), [1, 2]);
    let mid_row = mid_row.expect("asymmetric box produces a midpoint row");
    assert_eq!(mid_row.dims(), [1, 2]);

    let mean = super::super::bounded_mean(Tensor::zeros([2, 2], &dev), &half_row, Some(&mid_row));
    let values = mean
        .into_data()
        .try_to_vec::<f32>()
        .expect("bounded mean export must succeed");
    assert_eq!(values, vec![1.0, 1.0, 1.0, 1.0]);
}
