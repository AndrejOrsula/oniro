//! DQN through the GPU-resident collector — off-policy value learning with a fixed minibatch
//! update independent of the collection width N.
//!
//! The async implementation body carries the per-iteration semantics over the typed discrete env
//! surface ([`crate::wedge::exec::ResidentDiscreteExt`]), so the Q-net width, ε-greedy exploration
//! draw and device replay use validated environment metadata. Native and browser adapters share
//! this body; environment dispatch comes from the typed table in [`crate::wedge::exec`].
//!
//! The learner is shared with the pixel trainer in [`crate::wedge::pixel`]. This leaf owns
//! collection, greedy evaluation, adapters and typed dispatch.

use cubecl::server::Handle;
use rand::rngs::StdRng;
use std::path::Path;

use crate::toolkit::backend;
use crate::toolkit::nets::PolicyNet;
use crate::toolkit::smoothness::ActionMeasurements;
use gymnasium::envs::WgpuResidentCartPole;

use super::super::TransitionReplay;
use super::super::exec::{
    self, ExecMode, IterationHooks, RESIDENT_DISCRETE_ENV, ResidentDiscreteExt, ResidentErrors,
};
use super::dqn_config::{self, DqnConfig};
use super::learner;
use super::learner::DqnLearner;
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::progress;
use crate::wedge::ResidentRun;
use crate::{validation, wedge};
use cubecl::future;

const ERRORS: ResidentErrors = ResidentErrors::new("DQN");

/// Off-policy DQN whose experience the large-N GPU-resident env collects into a device replay
/// buffer.
///
/// Observations stay device-resident and ε-greedy actions are sampled on-device; training is a
/// FIXED-size minibatch TD update, so the update cost is decoupled from the collection width.
/// Returns the greedy-eval curve: mean episode length, one point per evaluation at the
/// `eval_every` cadence.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment,
/// the learner, a training step or the greedy evaluation fails.
pub fn train_dqn_resident(config: &DqnConfig) -> crate::Result<Vec<f32>> {
    // The private runtime context admits every direct entry of this family and adopts the same
    // process-wide lease (one guard, not two, so `Busy`
    // and its message are unchanged and still precede validation and every device touch) and owns
    // the family config's seed at this boundary; the terminal result maps through the shared typed
    // outcome losslessly, so the public `Result` surface is byte-identical. DQN is resident-only,
    // so this file and the pixel face next door are the whole family boundary.
    RuntimeContext::admit_family_training(config.seed, || train_dqn_resident_admitted(config))
}

pub(crate) fn train_dqn_resident_admitted(config: &DqnConfig) -> crate::Result<Vec<f32>> {
    run_dqn_resident_admitted(config, None, None, None).map(|ResidentRun { curve, .. }| curve)
}

/// [`train_dqn_resident`] with optional checkpointing (see [`super::super::run_reinforce_resident`]).
///
/// `resume` is a run root whose `checkpoints/` holds the state to warm-start from; `ckpt_dir` is
/// the checkpoint directory itself, which receives the policy, learner and optimiser state at the
/// end.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, an error if `ckpt_dir` cannot be opened for
/// writing or the `resume` state cannot be loaded, and an error if the resident environment, a
/// training step, the greedy evaluation or the checkpoint save fails.
pub fn run_dqn_resident(
    config: &DqnConfig,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context admits this entry — see [`train_dqn_resident`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    dqn_config::validate_dqn_resident_config::<WgpuResidentCartPole>(config)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_dqn_resident_admitted(
        config,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

pub(crate) fn run_dqn_resident_admitted(
    config: &DqnConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // Dispatch through the typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.dqn_run)(
        config,
        ckpt_dir,
        resume,
        measurement_events,
    )
}

/// The native blocking adapter over the shared body, which each typed env row monomorphizes.
/// `cubecl::future::block_on` is the same executor cubecl's own synchronous GPU reads are built from
/// (`read_sync` IS `block_on(read_async)`), so native and browser runs perform the same reads;
/// the sealed resident A/B capture/compare pair and the parity test below pin the native numerics.
pub(crate) fn run_dqn_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &DqnConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // A `Some` sink arms the measurement slot and receives one `action.smoothness` event
    // per evaluation point; `None` is the unmeasured A/B-pinned path.
    let mut measurement_slot = match measurement_events {
        Some(_) => Some(ActionMeasurements::try_new(config.num_envs, None)?),
        None => None,
    };
    future::block_on(dqn_resident_body::<Env>(
        config,
        ckpt_dir,
        resume,
        ExecMode::Native,
        IterationHooks {
            measurement_events,
            ..IterationHooks::native()
        },
        &mut measurement_slot,
    ))
}

/// The one async implementation body behind every resident DQN state cell. The adapters differ
/// only in the [`IterationHooks`] they attach, the checkpoint IO they request, and the [`ExecMode`]
/// surface label (which also enables the browser-only phase measurement). Wasm-safe by construction:
/// every GPU→host read is `.await`ed (synchronous reads panic on wasm), and on native those awaited
/// reads resolve on the same wgpu device through the same `read_async` that cubecl's synchronous
/// reads wrap.
///
/// The collection step and the TD update read NOTHING to host on either adapter (device RNG via
/// `Tensor::random` for the ε coin and the exploration draw; the only host RNG is the replay-index
/// draw), so this body reads only the periodic greedy eval ([`exec::greedy_mean_return`], which
/// batches its `2·steps` per-step scalar reads into one `read_async` round-trip), the opt-in
/// action measurements and the browser overlay snapshot.
///
/// What each adapter preserves:
///   * native ([`run_dqn_resident_admitted_on`]): warm-start `resume` of the Q-net and its Adam
///     moments, the end-of-run checkpoint via [`DqnLearner::save`], and the run orchestrator's
///     per-iteration `resident_tick` seam (`hooks.tick`) — the crash-safe partial curve + clean
///     Ctrl-C abort boundary, carrying THIS iteration's eval point when one was produced. No
///     callback, so the browser's extra snapshot read never runs, and no phase measurement.
///   * browser ([`train_dqn_resident_browser_admitted`]): the `on_iteration` UI callback with its
///     post-eval `[M, Env::OBS_DIM]` obs snapshot (an EXTRA read that neither samples RNG nor feeds
///     training), fired on the SAME cadence the curve is pushed; the cooperative `should_stop` early
///     break; the opt-in `?measure=1` phase timing (which suppresses the overlay snapshot and feeds
///     the callback an empty one); and NO filesystem traffic (`ckpt_dir`/`resume` stay `None`, so
///     [`DqnLearner::save`] writes nothing and returns an empty name list).
#[expect(
    clippy::too_many_lines,
    reason = "runs resident q learning, replay updates, eval, checkpointing"
)]
async fn dqn_resident_body<Env: ResidentDiscreteExt>(
    config: &DqnConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    mode: ExecMode,
    mut hooks: IterationHooks<'_, '_>,
    measurement_slot: &mut Option<ActionMeasurements>,
) -> crate::Result<ResidentRun> {
    use rand::SeedableRng;
    let mut action_measurements = measurement_slot.take();
    // Validate BEFORE any device work, so a rejected config never has to bring a GPU adapter up
    // first (and the error path stays exercisable without one).
    dqn_config::validate_dqn_resident_config::<Env>(config)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    let eval_seed = validation::wrapping_seed(config.seed, 9973)?;
    if let Some(measurements) = action_measurements.as_mut() {
        if config.eval_every == 0 {
            // Intervals close on evaluation points; with none, every measured decision would be lost.
            return Err(crate::OniroError::Component(format!(
                "DQN {} action measurement requires a nonzero eval_every",
                mode.label()
            )));
        }
        for lane in 0..config.num_envs {
            super::super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let dev = backend::device();
    dev.seed(config.seed);
    let n = config.num_envs;
    let mut rng = StdRng::seed_from_u64(config.seed);

    // The learner owns the Q-net, target copy and Adam moments, shared with the pixel face.
    // Net dimensions come from the env type's validated metadata, not CartPole constants.
    // `D = 2`: this face's observations are `[batch, obs_dim]`.
    let mut learner: DqnLearner<PolicyNet> =
        DqnLearner::try_new(&config.hyper(), &dev, resume, |dev| {
            PolicyNet::new(Env::OBS_DIM, config.hidden, Env::N_ACTIONS, dev)
        })?;

    // The replay is sized from the env type's observation width, not a module constant.
    let mut replay: TransitionReplay<2, 1> =
        TransitionReplay::new([config.replay_cap, Env::OBS_DIM], [config.replay_cap], &dev);
    let mut env = Env::build(n, env_seed)?;
    // The collector's ONE expected device: every lease the env hands out is checked against it, so
    // an env built on a non-default selector can never be bridged onto the default one.
    let env_device = env.device().clone();
    // Device-only reset (no host read, so the browser runs it too); a provider failure stops the
    // run here.
    exec::reset_discrete_env(&mut env)?;
    // Each step's post-step observation is the next step's input: only collection steps touch
    // this env, so it is packed once per step.
    let mut obs_t =
        super::super::collect_result(exec::resident_discrete_obs(&env, n, &env_device))?;
    let mut eval_curve = Vec::new();

    for iteration in 0..config.iterations {
        // ε-greedy exploration decays linearly from the configured start to `EPS_FLOOR` — one
        // schedule, owned by the learner and shared with the pixel face.
        let eps = learner.epsilon_at(iteration);

        // Opt-in phase measurement — a BROWSER-perf facility (off in normal runs: no timers, no
        // barriers, snapshot intact), so the native adapter never reads the flag. See [`ExecMode`].
        // The measuring-only client exists solely for the phase `sync()` barriers below, so the
        // native path allocates none.
        let measure = mode == ExecMode::Browser && super::super::measuring();
        let mclient = measure.then(|| wedge::wgpu_client(&env_device));

        // ---- Collect: ε-greedy rollout on-device, transitions pushed to the device replay ----
        // Nothing is read to host here — observations and scalars stay device-resident.
        let q_valid = learner.online_valid();
        let lap_collect = measure.then(super::super::Lap::now);
        // Keep executed actions and first-flag handles only while measuring. DQN has
        // no prefill: every ε-greedy collection step is a decision, as on the replay it feeds.
        let mut measured_actions = Vec::new();
        let mut measured_first_handles: Vec<Handle> = Vec::new();
        for _ in 0..config.collect_steps {
            // The exploration policy is the learner's (one site, shared with the pixel face); the
            // Q read is this face's own, on its own net and its own observation rank.
            let q = super::super::collect_result(exec::action_scores::<Env>(
                q_valid.forward(obs_t.clone()),
                n,
            ))?;
            let action_t = learner::epsilon_greedy_actions(q, eps, &dev);
            // SAFETY: ε-greedy mixes two `argmax` outputs over `[n, N_ACTIONS]` lane-wise (the
            // scores' shape is checked above), so every action lies in `[0, N_ACTIONS)`; this
            // thread built both `action_t` and `env`.
            let step = super::super::collect_result(unsafe {
                exec::step_discrete_in_range(&mut env, &action_t)
            })?;
            let next_obs_t =
                super::super::collect_result(exec::resident_discrete_obs(&env, n, &env_device))?;

            let reward_t =
                super::super::collect_result(super::super::step_reward(&step, n, &env_device))?;
            // The `done` mask flags the terminal step and the autoreset step after it (rationale
            // at `transition_done`).
            let terminated_t =
                super::super::collect_result(super::super::step_terminated(&step, n, &env_device))?
                    .float();
            if action_measurements.is_some() {
                measured_actions.push(action_t.clone().reshape([n]));
                measured_first_handles.push(super::super::collect_result(
                    super::super::step_first_handle(&step),
                )?);
            }
            let first_t =
                super::super::collect_result(super::super::step_first(&step, n, &env_device))?
                    .float();
            replay.push(
                obs_t,
                action_t.reshape([n]),
                reward_t,
                next_obs_t.clone(),
                super::super::transition_done(terminated_t, first_t),
            );
            obs_t = next_obs_t;
        }
        // Read actions once in a stack and first flags once in a batch per measured iteration.
        if let Some(measurements) = action_measurements.as_mut() {
            super::super::collect_result(
                super::super::record_pending_discrete_actions(
                    "DQN",
                    measurements,
                    &env_device,
                    measured_actions,
                    measured_first_handles,
                    n,
                    Env::N_ACTIONS,
                )
                .await,
            )?;
        }
        // Barrier so `collect` captures the collection's real GPU+host cost, not just its queueing.
        let collect_ms = match (&mclient, &lap_collect) {
            (Some(client), Some(lap)) => {
                client
                    .sync()
                    .await
                    .map_err(|error| ERRORS.backend(mode, "collection sync", error))
                    .map_err(super::super::collect_error)?;
                lap.ms()
            }
            _ => 0.0,
        };
        let lap_update = measure.then(super::super::Lap::now);

        // ---- Update: FIXED minibatch TD step(s); cost independent of num_envs ----
        // Host RNG only for the replay indices (identical order on both adapters), drawn inside the
        // learner. This face contributes only its storage and its two Q reads.
        learner.run_updates(
            replay.filled(),
            &mut rng,
            &dev,
            |idx| {
                let (observation, action, reward, next_observation, done) = replay.sample(idx);
                learner::Transitions {
                    observation,
                    action,
                    reward,
                    next_observation,
                    done,
                }
            },
            PolicyNet::forward,
            PolicyNet::forward,
        );
        // Barrier so `update` captures the TD steps' real GPU+host cost.
        let update_ms = match (&mclient, &lap_update) {
            (Some(client), Some(lap)) => {
                client
                    .sync()
                    .await
                    .map_err(|error| ERRORS.backend(mode, "update sync", error))
                    .map_err(super::super::update_error)?;
                lap.ms()
            }
            _ => 0.0,
        };

        learner.sync_target_if_due(iteration);

        // Greedy evaluation (no exploration) to the full horizon — the true "solved" metric,
        // unbounded by the short collection rollout. Kept alongside the push so the tick below can
        // report THIS iteration's eval without re-deriving which iterations evaluated (as
        // `round_loop::run_rounds` does for rounds).
        let mut evaluated = None;
        let mut eval_ms = 0.0;
        if super::super::eval_due(config.eval_every, iteration, config.iterations) {
            let lap_eval = measure.then(super::super::Lap::now);
            let point = exec::greedy_mean_return::<Env>(
                &learner.online_valid(),
                config.eval_num_envs,
                config.eval_steps,
                eval_seed,
                ERRORS,
                mode,
            )
            .await
            .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            evaluated = Some(point);
            eval_curve.push(point);
            // Intervals close on the curve's cadence, so each event lands at an
            // iteration `wedge_outcome` stamps with a `resident.update` event.
            if let Some(measurements) = action_measurements.as_mut() {
                hooks.close_measurement_interval(measurements, iteration as u64)?;
            }
            if measure {
                // Measuring: skip the overlay snapshot read (UI is suppressed); the empty snapshot
                // keeps the curve/stop bookkeeping unchanged.
                eval_ms = lap_eval.as_ref().map_or(0.0, super::super::Lap::ms);
                if let Some(on_iteration) = hooks.on_iteration.as_mut() {
                    on_iteration(iteration, point, &[]);
                }
            } else if let Some(on_iteration) = hooks.on_iteration.as_mut() {
                // Overlay snapshot (browser adapter only, fired on the SAME cadence the curve is
                // pushed): async-read the collection env's current packed obs and hand the first M
                // lanes ([M, Env::OBS_DIM] row-major) to the callback for the swarm. An EXTRA read
                // that samples no RNG and feeds no training, so the curve stays bit-for-bit
                // identical. The native adapter attaches no callback, so none of this runs there.
                let snapshot = exec::overlay_snapshot(
                    exec::resident_discrete_obs(&env, n, &env_device)?,
                    ERRORS,
                    mode,
                )
                .await?;
                on_iteration(iteration, point, &snapshot);
            }
        }
        if measure {
            log::info!(target: "oniro::wedge::dqn",
                "[measure] dqn it={iteration} n={n} collect={collect_ms:.1}ms update={update_ms:.1}ms eval={eval_ms:.1}ms"
            );
        }
        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe partial
        // curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and how a run
        // killed mid-training still leaves the iterations it finished. No-op when nobody observes.
        // Native only: the browser adapter never ticks (its host is the UI callback above).
        if hooks.tick {
            progress::resident_tick(iteration as u64, evaluated)?;
        }
        hooks.publish_measurement()?;
        if hooks.should_stop.is_some_and(|should_stop| should_stop()) {
            break;
        }
    }

    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..n {
            super::super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let saved = learner
        .save(ckpt_dir)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    *measurement_slot = action_measurements;
    Ok(ResidentRun {
        curve: eval_curve,
        checkpoints: saved,
    })
}

/// Async, wasm-safe DQN-resident training for the browser, using the same `dqn_resident_body`
/// [`train_dqn_resident`] blocks on, with the UI hooks attached.
///
/// Its greedy-eval curve comes from `exec::greedy_mean_return` (awaited, batched reads) and the
/// collection env resets device-only — the collection step + TD update read NOTHING to host (device
/// RNG via `Tensor::random`; the only host RNG is the replay-index draw, whose order is unchanged).
/// `on_iteration(iter, eval_return, obs_snapshot)` fires once per eval point (the SAME cadence the
/// native adapter pushes its curve) with a `[M, OBS_DIM]` (`M = num_envs.min(64)`, row-major) swarm
/// snapshot of the collection env; stops early if `should_stop()`. No checkpoint IO. On native the
/// shared body's awaited reads resolve on the same wgpu device the blocking adapter uses, so the
/// returned curve equals `train_dqn_resident(&config)` — see the parity test in this module's
/// `tests`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment,
/// the learner, a training step or the greedy evaluation fails.
pub async fn train_dqn_resident_browser(
    config: &DqnConfig,
    ready: &crate::WebGpuReady,
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds the process-wide runtime lease — see [`train_dqn_resident`]. It is
    // held across the await (the admitted seam below stays the lease-free entry the GPU browser
    // calls under its own externally-held lease).
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_dqn_resident_browser_admitted(config, ready, on_iteration, should_stop, None).await,
    )
    .into_result()
}

/// `unstable` hidden seam for the lease-holding GPU-browser backend
/// (`hatch:resident-browser-admitted` in `docs/api_policy.md`) — change or remove only in
/// lockstep with the detached `oniro_web_gpu` workspace.
#[doc(hidden)]
pub async fn train_dqn_resident_browser_admitted<'a>(
    config: &DqnConfig,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // Browser adapter over the shared body — hooks on, no filesystem, no
    // orchestrator tick, the same CartPole cell the roster admits.
    let mut action_measurements = if measurement_callback.is_some() {
        Some(ActionMeasurements::try_new(config.num_envs, None)?)
    } else {
        None
    };
    let hooks = IterationHooks {
        on_iteration: Some(&mut on_iteration),
        should_stop: Some(&should_stop),
        tick: false,
        measurement_events: None,
        measurement_callback,
        pending_measurement: None,
    };
    let ResidentRun { curve, .. } = dqn_resident_body::<WgpuResidentCartPole>(
        config,
        None,
        None,
        ExecMode::Browser,
        hooks,
        &mut action_measurements,
    )
    .await?;
    Ok(curve)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::RuntimeContext;
    use crate::wedge;
    use crate::wedge::exec;
    use crate::wedge::exec::{DqnResidentRunFn, ResidentEvalFn};
    use gymnasium::envs::ResidentDiscreteEnv;
    use std::time::Duration;
    use std::{fs, ptr, thread};

    /// Acquires a family training context, tolerating a transient hold by a fail-fast lib test
    /// that does not take [`crate::test_rng_guard`] (see `crate::runtime::context::tests`).
    #[must_use]
    fn family_context_eventually(seed: u64) -> RuntimeContext {
        for _ in 0..2000 {
            match RuntimeContext::for_family_training(seed) {
                Ok(context) => return context,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            }
        }
        panic!("the runtime lease stayed foreign-held for two seconds");
    }

    /// Every direct state-vector DQN entry point enters through the private
    /// [`crate::runtime::RuntimeContext`], which adopts the process-wide lease — one guard,
    /// not two. Holding a family context therefore refuses all three with the exact same `Busy`
    /// before validation or device work, the public lease seam
    /// sees the same hold, and the family training context owns the family config's seed.
    /// (The pixel face's five entries are pinned by the sibling test in [`super::super::super::pixel`].)
    #[test]
    fn dqn_direct_entries_enter_through_the_runtime_context() {
        let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
        let config = DqnConfig {
            seed: 61,
            ..DqnConfig::default()
        };
        let context = family_context_eventually(config.seed);
        assert_eq!(
            context.seed(),
            Some(61),
            "the family training context owns the family config's seed"
        );

        let busy = train_dqn_resident(&config)
            .expect_err("a held context must refuse a second direct run");
        assert!(matches!(busy, crate::OniroError::Busy));
        assert_eq!(
            busy.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(matches!(
            run_dqn_resident(&config, Path::new("no-such-ckpt-dir"), None),
            Err(crate::OniroError::Busy)
        ));
        let ready = crate::WebGpuReady {
            adapter_name: "test".to_owned(),
            is_software: false,
            max_buffer_size: 1,
            max_storage_buffer_binding_size: 1,
        };
        let browser_busy = pollster::block_on(train_dqn_resident_browser(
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
            train_dqn_resident(&config),
            Err(crate::OniroError::Busy)
        ));
        drop(lease);
    }

    /// Everything in a family source file BEFORE its unit-test module. Tests legitimately reach
    /// for the public lease seam (`crate::try_acquire_runtime_lease`) to prove the reverse
    /// direction; production entry points must not take the private lease themselves.
    #[must_use]
    fn dqn_production_section(relative: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
        match source.find("\nmod tests {") {
            Some(index) => source[..index].to_string(),
            None => source,
        }
    }

    #[must_use]
    fn without_whitespace(source: &str) -> String {
        source.chars().filter(|ch| !ch.is_whitespace()).collect()
    }

    /// No DQN-family entry point may take a bare [`crate::runtime::RuntimeLease`]. The private
    /// [`crate::runtime::RuntimeContext`] adopts that same single guard, so a re-introduced bare
    /// acquisition would either be a second guard or bypass admission. The counts pin that every
    /// entry uses the shared context.
    ///
    /// `src/wedge/pixel.rs` is a MIXED-FAMILY file: its four training contexts are the two
    /// pixel-REINFORCE entries plus the two pixel-DQN entries, and its single evaluation context
    /// is the shared `eval_pixel_resident`. `src/wedge/dqn/trainer.rs` has no evaluation entry of
    /// its own — its greedy eval runs inside the admitted body.
    #[test]
    fn dqn_family_entry_points_admit_through_the_runtime_context_only() {
        for (relative, training, evaluation) in [
            ("src/wedge/dqn/trainer.rs", 3usize, 0usize),
            ("src/wedge/pixel.rs", 4, 1),
        ] {
            let production = dqn_production_section(relative);
            assert!(
                !production.contains("RuntimeLease::try_acquire"),
                "{relative} still takes a bare runtime lease; the `dqn` family admits through \
                 `RuntimeContext::for_family_training` / `for_evaluation`, which ADOPT that same \
                 single runtime-lease guard"
            );
            assert_eq!(
                (production
                    .matches("RuntimeContext::for_family_training")
                    .count()
                    + production
                        .matches("RuntimeContext::admit_family_training")
                        .count()),
                training,
                "{relative} must construct exactly {training} family training contexts — one per \
                 direct training entry point"
            );
            assert_eq!(
                (production.matches("RuntimeContext::for_evaluation").count()
                    + production
                        .matches("RuntimeContext::admit_evaluation")
                        .count()),
                evaluation,
                "{relative} must construct exactly {evaluation} evaluation contexts — one per \
                 direct evaluation entry point"
            );
        }
    }

    /// The resident DQN body has one implementation, reached through native and browser adapters.
    /// Structural assertions pin a single site for the iteration loop and learner update, so a
    /// correctness change cannot drift between adapters. Learner-owned rules are shared with pixel
    /// DQN and asserted in [`learner`]. Sealed A/B fixtures and parity tests pin behavior.
    #[test]
    fn resident_dqn_has_one_execution_body() {
        let production = dqn_production_section("src/wedge/dqn/trainer.rs");
        let learner = dqn_production_section("src/wedge/dqn/learner.rs");
        for (source, relative, marker, what) in [
            (
                &production,
                "src/wedge/dqn/trainer.rs",
                "for iteration in 0..config.iterations",
                "per-iteration loop",
            ),
            (
                &learner,
                "src/wedge/dqn/learner.rs",
                "fn epsilon_for_iteration(start: f32, iterations: usize, iteration: usize) -> f32",
                "the endpoint-aware ε-greedy schedule helper",
            ),
            (
                &learner,
                "src/wedge/dqn/learner.rs",
                "start + (EPS_FLOOR - start) * progress",
                "ε-greedy decay schedule",
            ),
            (
                &production,
                "src/wedge/dqn/trainer.rs",
                "learner.epsilon_at(iteration)",
                "the adapter's reach at the ε schedule",
            ),
            (
                &learner,
                "src/wedge/dqn/learner.rs",
                "filled < self.hyper.batch_size",
                "update-readiness condition",
            ),
            (
                &learner,
                "src/wedge/dqn/learner.rs",
                "rng.random_range(0..filled)",
                "replay-index draw",
            ),
            (
                &production,
                "src/wedge/dqn/trainer.rs",
                "learner.run_updates(",
                "the adapter's reach at the update schedule",
            ),
            (
                &learner,
                "src/wedge/dqn/learner.rs",
                "(iteration + 1).is_multiple_of(self.hyper.target_update_every)",
                "hard target-network sync",
            ),
            (
                &production,
                "src/wedge/dqn/trainer.rs",
                "learner.sync_target_if_due(",
                "the adapter's reach at the target sync",
            ),
            (
                &production,
                "src/wedge/dqn/trainer.rs",
                "super::super::eval_due(config.eval_every, iteration, config.iterations)",
                "eval schedule",
            ),
        ] {
            let source = without_whitespace(source);
            let marker = without_whitespace(marker);
            assert_eq!(
                source.matches(&marker).count(),
                1,
                "{relative} must implement the {what} exactly once. A second occurrence means \
                 the sync/browser TWIN is back, and a fix to {marker:?} would again have to be \
                 applied in more than one place"
            );
        }

        // The browser seam is the shared body with the UI hooks attached...
        assert!(
            production.contains("dqn_resident_body::<"),
            "the browser seam must delegate to the shared async body"
        );
        // ...and the native entry is the BLOCKING adapter over that same body, driven by cubecl's
        // own executor (`read_sync` IS `block_on(read_async)`), not a second implementation. The
        // trailing `(` keeps this a CALL-SITE count: the adapter's rustdoc references
        // `cubecl::future::block_on` without one.
        assert!(
            production.contains("use cubecl::future;"),
            "adapters must use cubecl's executor"
        );
        assert_eq!(
            production.matches("future::block_on(").count(),
            1,
            "the native entry must be a blocking adapter over the shared async body"
        );
    }

    /// The typed-dispatch contract: the resident discrete env table carries the
    /// `dqn_run` column alongside reinforce's, PPO's and SAC's; the family's admitted run entry
    /// dispatches from it; and its rows still carry the env types' OWN validated metadata — the
    /// shapes the shared body builds its Q-net, its ε-greedy exploration draw and its device replay
    /// from.
    ///
    /// The column pair is deliberately a column SINGLETON. Resident DQN has no evaluation entry
    /// point of its own: its checkpoint eval reloads the same `PolicyNet` REINFORCE's does, so
    /// `wedge_algo::policy_eval` routes it into `reinforce::eval_resident_admitted`, which already
    /// resolves through this table's `reinforce_eval` column. That indirection is asserted here so a
    /// future edit cannot quietly give DQN a second, divergent eval path without this test noticing.
    /// Host-only.
    #[test]
    fn resident_dqn_dispatches_from_the_typed_discrete_env_table() {
        let cartpole = exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)
            .expect("cartpole is the one production resident discrete env");
        assert_eq!(cartpole.obs_dim, WgpuResidentCartPole::OBS_DIM);
        assert_eq!(cartpole.n_actions, WgpuResidentCartPole::N_ACTIONS);
        let expected_dqn_run: DqnResidentRunFn =
            run_dqn_resident_admitted_on::<WgpuResidentCartPole>;
        let expected_reinforce_eval: ResidentEvalFn =
            wedge::eval_resident_admitted_on::<WgpuResidentCartPole>;
        // The row's DQN entry IS this family's monomorphized adapter, so the table — not a hardwired
        // `WgpuResidentCartPole::new` — is what the admitted entry point reaches.
        assert!(
            ptr::fn_addr_eq(cartpole.dqn_run, expected_dqn_run),
            "the cartpole row must dispatch DQN training into the shared body"
        );
        // The family's checkpoint eval is REINFORCE's, off the same row — not a DQN-owned column.
        assert!(
            ptr::fn_addr_eq(cartpole.reinforce_eval, expected_reinforce_eval),
            "DQN's checkpoint eval must stay the shared reinforce column of the same table"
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

    /// The shape-generality contract. The `gymnasium` crate ships one
    /// discrete state-observation resident env (CartPole; Flappy is pixel-only — it has no
    /// `obs_packed_buffer`), and DQN has no continuous face at all, so unlike `ppo`/`sac` this family
    /// has NO production cell of a second shape to run. That gap is reported, not papered over with a
    /// fabricated env; the test instead enforces that nothing in the shared body depends on
    /// CartPole's dimensions.
    ///
    /// Concretely: the production section must not name the module-level CartPole constants at
    /// all, and every shape it builds must come from the env type's associated metadata.
    /// `EPS_FLOOR` — the exploration floor, which is genuinely env-independent policy — lives with
    /// the ε schedule in [`learner`]. Host-only.
    ///
    /// The ε-greedy exploration draw uses `[n, Env::N_ACTIONS]` and lives in
    /// [`learner::epsilon_greedy_actions`], which reads the width off the Q tensor the net just
    /// produced. That is stronger than the metadata rule, not weaker: a shape derived from the net's
    /// own output CANNOT disagree with the net, whereas `Env::N_ACTIONS` merely happened to. Both
    /// halves are asserted below.
    #[test]
    fn resident_dqn_shapes_come_from_env_metadata_not_cartpole_constants() {
        let production = dqn_production_section("src/wedge/dqn/trainer.rs");
        for hardwired in [
            "PolicyNet::new(OBS_DIM",
            "TransitionReplay::new([config.replay_cap, OBS_DIM]",
            "WgpuResidentCartPole::new(",
            "cartpole_obs(",
        ] {
            assert!(
                !production.contains(hardwired),
                "src/wedge/dqn/trainer.rs still reaches a CartPole-hardwired construct: {hardwired:?}"
            );
        }
        for generic in [
            "PolicyNet::new(Env::OBS_DIM, config.hidden, Env::N_ACTIONS",
            "TransitionReplay::new([config.replay_cap, Env::OBS_DIM]",
            "Env::build(n, env_seed)",
        ] {
            assert!(
                production.contains(generic),
                "the shared body must size {generic:?} from the env type's validated metadata"
            );
        }
        let learner = dqn_production_section("src/wedge/dqn/learner.rs");
        assert!(
            learner.contains("let [n, n_actions] = q.dims();"),
            "the shared ε-greedy policy must size its exploration draw from the Q tensor's own \
             width, so it cannot disagree with the net that produced it"
        );
        assert!(
            !production.contains("Distribution::Uniform"),
            "src/wedge/dqn/trainer.rs must not re-implement the exploration draw: it belongs to \
             `learner::epsilon_greedy_actions`, which the pixel face reaches too"
        );
        // The guard itself is generic too, so a second shape would be range-checked on ITS width.
        assert!(
            dqn_production_section("src/wedge/dqn/dqn_config.rs")
                .contains("fn validate_dqn_resident_config<Env: ResidentDiscreteExt>"),
            "the config guard must validate the ENV TYPE's shape, not a module constant"
        );
    }

    /// The two adapters over the shared body agree elementwise. There is one
    /// [`dqn_resident_body`], so what this test proves is exactly the ADAPTER difference: the browser
    /// path attaches [`IterationHooks`] — the callback and its EXTRA post-eval obs snapshot read —
    /// and is driven by `pollster::block_on` here, while the native path attaches no callback, ticks
    /// the run orchestrator, and drives the same body through `cubecl::future::block_on`. A snapshot
    /// read or hook that perturbed device/RNG state, or a driver that resolved the awaited reads
    /// differently, would show up as a curve divergence. Both runs train INDEPENDENTLY and are
    /// compared point by point; it is not a self-comparison.
    ///
    /// This test checks adapter parity; the shared body establishes body equivalence by
    /// construction. The sealed resident A/B capture/compare pair (`tests/wedge_ab.rs`) pins the
    /// native path bit-exact to its reference. The
    /// `test_webgpu_ready` guard registers the cubecl server once; no-op `on_iteration` +
    /// `should_stop = || false` collect the full curve.
    #[test]
    fn dqn_resident_browser_matches_native() {
        let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
        let config = DqnConfig {
            seed: 7,
            num_envs: 16,
            hidden: 32,
            iterations: 24,
            replay_cap: 512,
            collect_steps: 8,
            batch_size: 32,
            updates_per_iter: 2,
            target_update_every: 4,
            eval_every: 4,
            eval_num_envs: 16,
            eval_steps: 40,
            ..Default::default()
        };
        let ready = wedge::test_webgpu_ready();
        let native = train_dqn_resident(&config).expect("native DQN training should succeed");
        let (measurement_callback, measurement_events, reporter) =
            exec::test_browser_measurement_callback("dqn", "cartpole", config.seed);
        let _lease = crate::try_acquire_runtime_lease()
            .expect("browser parity test owns the resident session lease");
        let browser = pollster::block_on(train_dqn_resident_browser_admitted(
            &config,
            &ready,
            |_it, _r, _obs| {},
            || false,
            Some(measurement_callback),
        ))
        .expect("async DQN browser training should succeed");
        exec::assert_test_browser_measurements(
            &measurement_events,
            &reporter,
            browser.len(),
            1,
            &[],
        );
        assert_eq!(
            native.len(),
            browser.len(),
            "async curve length must match the native trainer"
        );
        let curve_pairs = native.iter().zip(browser.iter()).enumerate();
        for (i, (a, b)) in curve_pairs {
            assert_eq!(
                a, b,
                "dqn async browser curve diverges from native at iteration {i}: native={a} browser={b}"
            );
        }
    }

    /// Pins the browser adapter's stop, callback and snapshot POLICY. Resident DQN fires its
    /// callback on the EVAL cadence (not every iteration), so this pins that the callback still
    /// rides the curve point: with `eval_every = 1` and `should_stop` firing after the first
    /// iteration's report, exactly one curve point is kept, exactly one callback carries that
    /// iteration's index and point, and the snapshot it saw is the `[min(n, 64) × OBS_DIM]` overlay
    /// slice of that cell's own observation width. It also pins that the browser adapter writes NO
    /// checkpoint: the shared body's `DqnLearner::save` is handed `None` and returns an empty name
    /// list, which is why this admitted seam still returns a bare curve. Runs on the local GPU.
    #[test]
    fn dqn_browser_stop_callback_and_snapshot_policy_holds() {
        let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
        let ready = wedge::test_webgpu_ready();
        let num_envs = 16;
        let config = DqnConfig {
            seed: 11,
            num_envs,
            hidden: 16,
            iterations: 5,
            replay_cap: 64,
            collect_steps: 2,
            batch_size: 8,
            updates_per_iter: 1,
            target_update_every: 2,
            eval_every: 1,
            eval_num_envs: 16,
            eval_steps: 8,
            ..DqnConfig::default()
        };

        let mut seen: Vec<(usize, f32, usize)> = Vec::new();
        let curve = pollster::block_on(train_dqn_resident_browser_admitted(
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
        let [seen] = seen.as_slice() else {
            panic!("exactly one callback before the stop");
        };
        let [curve_point] = curve.as_slice() else {
            panic!("should_stop after iteration 0 must keep exactly one point: {curve:?}");
        };
        assert_eq!(seen.0, 0, "the one callback reports iteration 0");
        assert_eq!(
            seen.1, *curve_point,
            "the callback point IS the curve point"
        );
        assert_eq!(
            seen.2,
            num_envs.min(64) * <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM,
            "the snapshot is the [min(n, 64) × OBS_DIM] overlay slice"
        );
    }
}
