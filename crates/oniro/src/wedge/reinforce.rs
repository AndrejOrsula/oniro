//! GPU-resident REINFORCE: resident rollouts at large `N` keep observations on-device.
//!
//! [`reinforce_resident_body`] shares per-iteration semantics across native and browser adapters
//! and is generic over [`super::exec::ResidentDiscreteExt`]. Validated environment metadata sizes
//! the policy and action shapes; native adapter [`run_reinforce_resident_admitted_on`] uses cubecl
//! `block_on`, browser adapter [`train_reinforce_resident_browser_admitted`] adds UI hooks, and
//! dispatch uses [`super::exec`].

use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Int, Tensor, TensorData};
use cubecl::server::Handle;
use std::path::Path;

use crate::toolkit::nets::PolicyNet;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{self, backend, returns};

use gymnasium::CubeClWgpuBuffer;
use gymnasium::envs::WgpuResidentCartPole;

use super::exec;
use super::exec::{
    ExecMode, IterationHooks, RESIDENT_DISCRETE_ENV, ResidentDiscreteExt, ResidentErrors,
};
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::progress;
use crate::wedge::ResidentRun;
use crate::{validation, wedge, wedge_algo};
use cubecl::future;

/// Hyper-parameters for [`train_reinforce_resident`].
#[derive(Debug)]
pub struct ResidentConfig {
    /// Number of policy updates (one K-step rollout collected per update).
    pub iterations: usize,
    /// Parallel env lanes stepped on-device per rollout (this is the "large N").
    pub num_envs: usize,
    /// Steps per rollout (truncated; autoreset stitches episodes within it — and, since the env
    /// persists across iterations, ACROSS rollouts too: a rollout is a window onto a lane's
    /// continuing episode, not a whole episode).
    pub rollout_steps: usize,
    /// Policy hidden width.
    pub hidden: usize,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// Discount factor.
    pub gamma: f32,
    /// RNG seed (weight init + the ONE resident env's seed, `seed + 1`).
    pub seed: u64,
    /// Run the policy-gradient update (`true`). `false` collects only and keeps the weights
    /// fixed; the collection tests use it so their curves depend on the collector alone.
    pub update: bool,
}

impl Default for ResidentConfig {
    fn default() -> Self {
        Self {
            iterations: 80,
            num_envs: 512,
            rollout_steps: 64,
            hidden: 64,
            learning_rate: 1e-2,
            gamma: 0.99,
            seed: 0,
            update: true,
        }
    }
}

fn validate_resident_config<Env: ResidentDiscreteExt>(
    config: &ResidentConfig,
) -> crate::Result<()> {
    wedge_algo::validate_resident_schedule(
        "reinforce",
        config.iterations,
        config.num_envs,
        config.rollout_steps,
    )?;
    validation::check_usize("resident.reinforce.hidden", config.hidden, 8, 512)?;
    validation::check_f64(
        "resident.reinforce.learning_rate",
        config.learning_rate,
        1.0e-5,
        1.0e-2,
    )?;
    validation::check_f32("resident.reinforce.gamma", config.gamma, 0.0, 0.999)?;
    // The action/model shape comes from the ENV TYPE's validated metadata, not from
    // module-level CartPole constants.
    wedge_algo::validate_resident_discrete_shape(
        "reinforce",
        Env::OBS_DIM,
        config.hidden,
        Env::N_ACTIONS,
    )
}

const ERRORS: ResidentErrors = ResidentErrors::new("REINFORCE");

/// Train REINFORCE where every rollout is collected by the GPU-resident env at `num_envs` parallel
/// lanes, with the observation kept device-resident through the update.
///
/// Returns the mean completed-episode return per iteration (approximately episode length for
/// CartPole). The environment persists across iterations, so an episode spanning several rollouts
/// contributes its full return when it ends.
///
/// If no lane completes an episode in a window, the curve uses the mean in-progress return
/// (`mean_episode_return_carry`), as the CPU trainer does when `completed.is_empty()`. When every
/// episode lasts longer than one rollout, each point uses this fallback and rises by exactly
/// `rollout_steps` per iteration. That ramp indicates the lanes are active, but does not measure
/// episode length. Use [`eval_resident`] for completed-episode returns.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment
/// cannot be built or a rollout or update step fails.
pub fn train_reinforce_resident(config: &ResidentConfig) -> crate::Result<Vec<f32>> {
    // The private runtime context guards every direct entry of this family — a second run is
    // refused with `Busy` before validation or any device work, and it owns the family seed at this
    // boundary; the terminal result maps through the shared typed outcome losslessly. See
    // [`crate::reinforce::train_reinforce`] for the full rationale.
    RuntimeContext::admit_family_training(config.seed, || train_reinforce_resident_admitted(config))
}

pub(crate) fn train_reinforce_resident_admitted(
    config: &ResidentConfig,
) -> crate::Result<Vec<f32>> {
    run_reinforce_resident_admitted(config, None, None, None).map(|ResidentRun { curve, .. }| curve)
}

/// [`train_reinforce_resident`] with optional checkpointing.
///
/// `resume` is a run root whose `checkpoints/` holds the policy and optimiser to restore before
/// training; `ckpt_dir` is the checkpoint directory itself, which receives the full state at the
/// end. Returns the learning curve + saved filenames.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, an error if `ckpt_dir` cannot be opened for
/// writing or the `resume` state cannot be loaded, and an error if the resident environment cannot
/// be built, a rollout or update step fails, or the checkpoint cannot be saved.
pub fn run_reinforce_resident(
    config: &ResidentConfig,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context holds the process-wide runtime lease — see [`train_reinforce_resident`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_resident_config::<WgpuResidentCartPole>(config)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_reinforce_resident_admitted(
        config,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

pub(crate) fn run_reinforce_resident_admitted(
    config: &ResidentConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // Dispatch through the ONE typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.reinforce_run)(
        config,
        ckpt_dir,
        resume,
        measurement_events,
    )
}

/// The native BLOCKING adapter over the ONE async body, and the `reinforce_run` entry each
/// typed env-table row monomorphizes. `cubecl::future::block_on` is the same executor cubecl's
/// own synchronous GPU reads are built from (`read_sync` IS `block_on(read_async)`), so this
/// adapter awaits exactly the reads synchronous callers expect — bit-exactness is pinned by
/// the sealed resident A/B capture/compare pair and by the parity test below.
///
/// A `Some` measurement sink (the managed opt-in) arms the action-measurement slot and
/// receives one `action.smoothness` event per iteration; `None` is the unmeasured A/B-pinned path.
pub(crate) fn run_reinforce_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &ResidentConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    let mut measurement_slot = match measurement_events {
        Some(_) => Some(ActionMeasurements::try_new(config.num_envs, None)?),
        None => None,
    };
    future::block_on(reinforce_resident_body::<Env>(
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

/// The ONE async implementation body behind every resident-REINFORCE cell. Adapters around
/// it differ only in the [`IterationHooks`] they attach, the checkpoint IO they request,
/// and the [`ExecMode`] error label. Wasm-safe by construction: every GPU→host read is
/// `.await`ed (synchronous reads panic on wasm), and on native those awaited reads resolve
/// on the same wgpu device through `read_async`.
///
/// Read strategy: one `read_async(Vec<_>)` round-trip per rollout carries the executed actions
/// (only while measuring) and the reward and first columns, so the browser maps buffers once per
/// rollout. The actions the update trains on stay on the device.
///
/// What each adapter preserves:
///   * native ([`run_reinforce_resident_admitted_on`]): warm-start `resume`, end-of-run
///     checkpoint via [`super::save_full_state`], and the run orchestrator's per-iteration
///     `resident_tick` seam (`hooks.tick`) — the crash-safe partial curve + clean Ctrl-C abort
///     boundary. No callback, so the browser's extra snapshot read never runs.
///   * browser ([`train_reinforce_resident_browser_admitted`]): the `on_iteration` UI callback
///     with its post-update `[M, OBS_DIM]` obs snapshot (an EXTRA read that neither samples RNG
///     nor feeds training — the parity test pins that the curve is identical without it), the
///     cooperative `should_stop` early break, and NO filesystem traffic (`ckpt_dir`/`resume`
///     stay `None`).
#[expect(
    clippy::cast_possible_wrap,
    reason = "Each collected row offset selects a resident frame tensor; the GPU gather consumes Burn `Int` (i32) indices in this update loop."
)]
#[expect(
    clippy::too_many_lines,
    reason = "runs resident reinforce collection, policy updates, and eval"
)]
async fn reinforce_resident_body<Env: ResidentDiscreteExt>(
    config: &ResidentConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    mode: ExecMode,
    mut hooks: IterationHooks<'_, '_>,
    measurement_slot: &mut Option<ActionMeasurements>,
) -> crate::Result<ResidentRun> {
    use cubecl::CubeElement;
    let mut action_measurements = measurement_slot.take();
    validate_resident_config::<Env>(config)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..config.num_envs {
            super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let dev = backend::device();
    dev.seed(config.seed);
    let n = config.num_envs;
    let k = config.rollout_steps;

    let mut policy = PolicyNet::new(Env::OBS_DIM, config.hidden, Env::N_ACTIONS, &dev);
    let mut optim = AdamConfig::new().init();
    if let Some(dir) = resume {
        (policy, optim) = super::load_full_state(policy, optim, &dir.join("checkpoints"))?;
    }

    let mut curve = Vec::with_capacity(config.iterations);

    // ONE resident env for the whole run, as the resident PPO and the off-policy residents already
    // do (`ppo`/`sac`/`dqn`) and as the CPU trainers do with their persistent `envs`/`obs_state`:
    // its lanes autoreset ACROSS iterations, so collection keeps sampling the policy's OWN state
    // distribution. A per-iteration env would restart every lane at an episode start, so no
    // episode could outlive one rollout — the reported return would be capped at `rollout_steps`
    // and the policy never trained on the late-episode states it has to handle to solve the task.
    let mut env = Env::build(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    // Device-only reset (no host read, so the browser runs it too); a provider failure stops the
    // run here.
    exec::reset_discrete_env(&mut env)?;
    // Per-lane accumulating episode return, persisting across iterations now that an episode can
    // span rollouts, so the curve reports WHOLE-episode returns (see
    // [`mean_episode_return_carry`]).
    let mut ep_ret = vec![0.0f32; n];

    for iteration in 0..config.iterations {
        // Collection: retain each step's obs handle (device, for the update forward) and the
        // reward / first device handles for a single end-of-rollout batch read. The action is
        // sampled on-device (Gumbel-max) and fed straight back in as a device handle.
        let mut obs_leases: Vec<CubeClWgpuBuffer> = Vec::with_capacity(k);
        let mut action_tensors: Vec<Tensor<2, Int>> = Vec::with_capacity(k);
        let mut reward_handles: Vec<Handle> = Vec::with_capacity(k);
        let mut first_handles: Vec<Handle> = Vec::with_capacity(k);

        let policy_valid = policy.valid();
        for _ in 0..k {
            let obs_lease =
                super::collect_result(env.obs_packed_buffer().map_err(super::bridge_error))?;
            let logits = policy_valid.forward(super::collect_result(super::bridge_obs_dim(
                obs_lease.clone(),
                n,
                Env::OBS_DIM,
                &env_device,
            ))?);
            // On-device categorical sample via the Gumbel-max trick, argmax(logits + Gumbel),
            // stepped through the unchecked door the sample proves in range.
            let (action_t, step) =
                super::collect_result(exec::sample_and_step_discrete_env(&mut env, logits, &dev))?;

            obs_leases.push(obs_lease);
            action_tensors.push(action_t);
            reward_handles.push(super::collect_result(super::step_reward_handle(&step))?);
            first_handles.push(super::collect_result(super::step_first_handle(&step))?);
        }

        // ONE batched end-of-rollout read (see the body docs above); observations stay on the
        // device. Actions are row `t·n + lane`, the order the update's flat rows use.
        let action_all = Tensor::cat(
            action_tensors.into_iter().map(|a| a.reshape([n])).collect(),
            0,
        );
        let mut handles = Vec::with_capacity(1 + 2 * k);
        if action_measurements.is_some() {
            handles.push(super::int_handle(action_all.clone()));
        }
        let head = handles.len();
        handles.extend(reward_handles);
        handles.extend(first_handles);
        let bytes = super::collect_result(
            client
                .read_async(handles)
                .await
                .map_err(|error| ERRORS.backend(mode, "rollout read", error)),
        )?;
        if bytes.len() != head + 2 * k {
            return Err(super::collect_error(ERRORS.component(
                mode,
                &format!(
                    "rollout read returned {} buffers, expected {}",
                    bytes.len(),
                    head + 2 * k
                ),
            )));
        }
        let rewards: Vec<Vec<f32>> = bytes[head..head + k]
            .iter()
            .map(|b| f32::from_bytes(b).to_vec())
            .collect();
        let firsts: Vec<Vec<u32>> = bytes[head + k..]
            .iter()
            .map(|b| u32::from_bytes(b).to_vec())
            .collect();
        if let Some(measurements) = action_measurements.as_mut() {
            let action_flat = i32::from_bytes(&bytes[0]);
            if action_flat.len() != k * n {
                return Err(super::collect_error(ERRORS.component(
                    mode,
                    &format!(
                        "action read returned {} values, expected {}",
                        action_flat.len(),
                        k * n
                    ),
                )));
            }
            let actions: Vec<Vec<i32>> = action_flat.chunks(n).map(<[i32]>::to_vec).collect();
            super::collect_result(super::record_resident_discrete_action_grid(
                "REINFORCE",
                measurements,
                &actions,
                &firsts,
                k,
                n,
                Env::N_ACTIONS,
            ))?;
            hooks.close_measurement_interval(measurements, iteration as u64)?;
        }

        // Discounted returns-to-go per lane, reset at episode boundaries. The target deliberately
        // stays the TRUNCATED Monte-Carlo return — the window horizon is credited as terminal — now
        // that the persistent env leaves a lane mid-episode at BOTH ends of the window.
        // Bootstrapping that boundary instead would need a value function to bootstrap WITH, and
        // vanilla REINFORCE has none (the resident PPO limb next door is the actor-critic that
        // does). Persisting the env changes WHICH states are sampled, not how a sampled window is
        // credited. Shared with the pixel wedge.
        let returns = returns::discounted_returns_to_go(&rewards, &firsts, config.gamma);

        // The rows the update may train on, in t-major order (row t*N + lane, matching the obs cat
        // order below): every row EXCEPT the kernel's autoreset launches (see [`training_rows`]).
        // Such a row holds the finished episode's TERMINAL obs, an action the kernel discarded and
        // r = 0, and `discounted_returns_to_go` credits it with γ × the NEXT episode's return — so
        // keeping it both diluted the mean gradient and dragged the normalisation statistics. The
        // model-based residents delete the same row on-device (`valid = alive · (1 - first)`).
        let rows = super::training_rows(&firsts, n, k);
        let mut row_returns: Vec<f32> = Vec::with_capacity(rows.len());
        for &row in &rows {
            row_returns.push(returns[row / n][row % n]);
        }
        returns::normalize_in_place(&mut row_returns);

        // Learning metric: mean return of the episodes that COMPLETE in this window, with every
        // lane's partial return CARRIED across windows — the env persists, so an episode spanning
        // several rollouts must be reported once, whole, by the window that closes it rather than
        // clipped to `rollout_steps`. See [`mean_episode_return_carry`].
        let point = super::mean_episode_return_carry(&rewards, &firsts, n, k, &mut ep_ret);

        // Policy-gradient update — observations sourced from the retained DEVICE handles (never
        // read to host), bridged and concatenated to one [K*N, OBS_DIM] batch on the autodiff
        // backend, then `select`ed down to the trained rows (the obs stay device-resident through
        // the gather). Math identical to `crate::reinforce`'s REINFORCE update. `update = false` skips
        // it and keeps the weights fixed.
        if config.update && !rows.is_empty() {
            let b = rows.len();
            let mut obs_parts: Vec<Tensor<2>> = Vec::with_capacity(obs_leases.len());
            for lease in obs_leases {
                obs_parts.push(Tensor::from_inner(super::update_result(
                    super::bridge_obs_dim(lease, n, Env::OBS_DIM, &env_device),
                )?));
            }
            let row_i: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
            let row_index = Tensor::<1, Int>::from_ints(row_i.as_slice(), &dev);
            let obs_batch = Tensor::cat(obs_parts, 0).select(0, row_index.clone());
            // The trained rows' actions, gathered on the device as an untracked constant.
            let action_index = Tensor::<1, Int>::from_inner(action_all.without_autodiff())
                .select(0, row_index)
                .reshape([b, 1]);
            let return_batch = Tensor::<1>::from_data(TensorData::new(row_returns, [b]), &dev);

            let loss =
                super::reinforce_policy_loss(policy.forward(obs_batch), action_index, return_batch);

            let gradients = loss.backward();
            let gradients = GradientsParams::from_grads(gradients, &policy);
            policy = optim.step(config.learning_rate, policy, gradients);
        }

        curve.push(point);

        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe
        // partial curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and
        // how a run killed mid-training still leaves the iterations it finished. No-op when nobody
        // observes. This path pushes a curve point EVERY iteration, so every tick carries one.
        // Native only: the browser adapter never ticks (its host is the UI callback below).
        if hooks.tick {
            progress::resident_tick(iteration as u64, Some(point))?;
        }

        // Overlay snapshot + UI callback (browser adapter only — the native adapter attaches no
        // callback, so the EXTRA read never runs there): async-read the env's CURRENT packed obs
        // and hand the FIRST M lanes (row-major [M, OBS_DIM]) to the callback for the N-lane
        // "ghost overlay". This read happens AFTER the update — it neither samples RNG nor feeds
        // training, so the curve stays bit-for-bit identical with or without it (the parity test
        // pins exactly that).
        if let Some(on_iteration) = hooks.on_iteration.as_mut() {
            let snapshot = exec::overlay_snapshot(
                super::bridge_obs_dim(
                    env.obs_packed_buffer().map_err(super::bridge_error)?,
                    n,
                    Env::OBS_DIM,
                    &env_device,
                )?,
                ERRORS,
                mode,
            )
            .await?;
            on_iteration(iteration, point, &snapshot);
        }
        hooks.publish_measurement()?;
        if hooks.should_stop.is_some_and(|should_stop| should_stop()) {
            break;
        }
    }

    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..n {
            super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let saved = super::save_full_state(policy, &optim, ckpt_dir)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    let result = ResidentRun {
        curve,
        checkpoints: saved,
    };
    *measurement_slot = action_measurements;
    Ok(result)
}

/// Async, wasm-safe REINFORCE-resident training loop for the browser: the SAME
/// `reinforce_resident_body` the native path blocks on, with the UI hooks attached.
///
/// Calls `on_iteration(iter, mean_return, obs_snapshot)` after each update (the frontend posts it
/// to the UI) and stops early if `should_stop()` returns true. `obs_snapshot` is a flattened
/// `[M, OBS_DIM]` (row-major) of the FIRST `M = n.min(64)` lanes' CURRENT observation at the end of
/// that iteration's rollout — an EXTRA async read for the N-lane "ghost overlay" that does NOT
/// touch training math or RNG (so native parity is preserved). Returns the full learning curve.
///
/// No checkpoint IO. On native the shared body's awaited reads resolve on the same wgpu device
/// the blocking adapter uses, so the returned curve is bit-for-bit equal to
/// `train_reinforce_resident(config)` — see the parity test in this module's `tests`, which
/// exercises exactly the adapter differences (hooks, snapshot read, reset flavour).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment
/// cannot be built or a rollout or update step fails.
pub async fn train_reinforce_resident_browser(
    config: &ResidentConfig,
    ready: &crate::WebGpuReady, // proof the wgpu device was init'd async
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds the process-wide runtime lease — see [`train_reinforce_resident`].
    // It is held across the await (the admitted seam below stays the lease-free entry the GPU
    // browser calls under its own externally-held lease).
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_reinforce_resident_browser_admitted(config, ready, on_iteration, should_stop, None)
            .await,
    )
    .into_result()
}

/// API policy: `unstable` hidden seam for the lease-holding GPU-browser backend
/// (`hatch:resident-browser-admitted` in `docs/api_policy.md`) — change or remove only in
/// lockstep with the detached `oniro_web_gpu` workspace.
#[doc(hidden)]
pub async fn train_reinforce_resident_browser_admitted<'a>(
    config: &ResidentConfig,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // The browser ADAPTER over the ONE shared async body — hooks on, no filesystem, no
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
    let ResidentRun { curve, .. } = reinforce_resident_body::<WgpuResidentCartPole>(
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

/// Load a resident REINFORCE policy checkpoint and run a greedy rollout, returning the
/// completed-episode returns (≈ episode lengths).
///
/// The checkpoint at `ckpt_path` is a `policy.safetensors` written by [`run_reinforce_resident`].
/// The `PolicyNet` is reconstructed from `config` (must match training).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `eval_steps` fails validation, an error if the checkpoint at
/// `ckpt_path` cannot be loaded into the configured network shape, and an error if the resident
/// environment cannot be built or the greedy rollout fails.
pub fn eval_resident(
    config: &ResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| eval_resident_admitted(config, ckpt_path, eval_steps, None))
}

pub(crate) fn eval_resident_admitted(
    config: &ResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    // Dispatch through the ONE typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.reinforce_eval)(
        config,
        ckpt_path,
        eval_steps,
        measurement_events,
    )
}

/// [`eval_resident_admitted`] generalized over the typed discrete env surface — the
/// `reinforce_eval` entry each typed env-table row monomorphizes. The `PolicyNet` is sized from
/// the ENV TYPE's validated metadata, so a checkpoint trained on one shape fails loudly against
/// another instead of silently loading.
pub(crate) fn eval_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &ResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    validate_resident_config::<Env>(config)?;
    wedge_algo::validate_resident_eval_steps("reinforce", eval_steps)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let mut policy = PolicyNet::new(Env::OBS_DIM, config.hidden, Env::N_ACTIONS, &dev);
    toolkit::load_module::<_>(&mut policy, ckpt_path)?;
    exec::greedy_episode_returns_on::<Env>(
        &policy.valid(),
        config.num_envs.min(512),
        eval_steps,
        eval_seed,
        measurement_events,
    )
}

#[cfg(test)]
mod tests;
