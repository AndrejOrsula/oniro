//! PPO through the GPU-resident collector — the on-device on-policy actor-critic (discrete
//! CartPole + continuous Pendulum/MountainCarContinuous/PointMass). Obs stay device-resident
//! through collection AND the clipped update; the loss math is the shared
//! [`crate::space::ppo_loss`].
//!
//! One async implementation body per action kind carries the per-iteration semantics —
//! [`discrete::ppo_resident_body`] over the typed discrete env surface
//! ([`super::super::exec::ResidentDiscreteExt`]), so the net/action shapes come from validated environment
//! metadata instead of hard-coded CartPole constants, and [`continuous::ppo_resident_continuous_body`] over
//! gymnasium's own `ResidentContinuousEnv` (already the production seam for three dispatched
//! environments: Pendulum, MountainCarContinuous and PointMass). Each native path is a BLOCKING
//! ADAPTER over its body ([`run_ppo_resident_admitted_on`],
//! [`run_ppo_resident_continuous_admitted`], driven by cubecl's own `block_on` — the same executor
//! its synchronous GPU reads are built from), each browser path is the same body with the UI hooks
//! attached, and discrete env dispatch comes from the ONE typed table in [`super::super::exec`].

use crate::toolkit::nets::GaussianParameters;
use crate::wedge_algo::RESIDENT_EVAL_LANES;
use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData, activation};
use std::path::Path;

use crate::space::{ActorCritic, ActorCriticC};
use crate::toolkit;
use crate::toolkit::backend;
use crate::toolkit::smoothness::ActionMeasurements;

use gymnasium::envs::{ResidentContinuousEnv, WgpuResidentCartPole};

use super::super::exec::{
    BatchedEpisodeColumns, ContinuousGate, ExecMode, IterationHooks, RESIDENT_DISCRETE_ENV,
    ResidentDiscreteExt, ResidentErrors,
};
use super::super::{bridge, exec, metrics};

// One async per-iteration body per action kind, each in its own child module; every entry
// point below is an adapter over one of them.
use super::{continuous, discrete};
use crate::ppo::PpoConfig;
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::wedge::ResidentRun;
use crate::{validation, wedge, wedge_algo};
use cubecl::future;

pub(in crate::wedge::ppo) fn validate_resident_discrete_config<Env: ResidentDiscreteExt>(
    config: &PpoConfig,
    num_envs: usize,
) -> crate::Result<()> {
    config.validate()?;
    wedge_algo::validate_resident_schedule(
        "ppo",
        config.iterations,
        num_envs,
        config.rollout_steps,
    )?;
    wedge_algo::validate_resident_eval_steps("ppo", config.eval_max_steps)?;
    let batch = wedge_algo::checked_resident_product(
        "ppo",
        "rollout_steps × num_envs",
        config.rollout_steps,
        num_envs,
    )?;
    if config.minibatches > batch {
        return Err(crate::OniroError::InvalidConfig(
            "resident.ppo.minibatches must not exceed rollout_steps × num_envs".into(),
        ));
    }
    // The action/model shape comes from the ENV TYPE's validated metadata, not from
    // module-level CartPole constants.
    wedge_algo::validate_resident_discrete_shape("ppo", Env::OBS_DIM, config.hidden, Env::N_ACTIONS)
}

pub(in crate::wedge::ppo) fn validate_resident_continuous_config<E: ResidentContinuousEnv>(
    config: &PpoConfig,
    num_envs: usize,
) -> crate::Result<()> {
    config.validate()?;
    wedge_algo::validate_resident_schedule(
        "ppo_continuous",
        config.iterations,
        num_envs,
        config.rollout_steps,
    )?;
    wedge_algo::validate_resident_eval_steps("ppo_continuous", config.eval_max_steps)?;
    // Per-dimension bounds support any action width; `ACT_DIM = 1` preserves the scalar path.
    wedge_algo::validate_resident_continuous_shape(
        "ppo_continuous",
        E::OBS_DIM,
        config.hidden,
        E::ACT_DIM,
        E::ACTION_LOW_PER_DIM,
        E::ACTION_HIGH_PER_DIM,
    )
}

pub(in crate::wedge::ppo) const ERRORS: ResidentErrors = ResidentErrors::new("PPO");

/// PPO on the GPU-resident CartPole collector.
///
/// Obs stay device-resident through collection AND the clipped update; only the small scalars
/// (reward / terminated / first / value / old log-prob / bootstrap) sync to host for host-side GAE.
/// Returns the per-iteration mean completed-episode return (the env persists across iterations, so
/// an episode spanning rollouts is reported whole).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if the resident
/// environment cannot be built or a collection, update or evaluation step fails.
pub fn train_ppo_resident(config: &PpoConfig, num_envs: usize) -> crate::Result<Vec<f32>> {
    // The PPO family: the private runtime context guards every direct entry of this family — a
    // second run is refused with `Busy` before validation or any device work, and it owns the
    // family seed at this boundary; the terminal result maps through the shared typed outcome
    // losslessly. See [`crate::ppo::train_ppo`] for the full rationale.
    RuntimeContext::admit_family_training(config.seed, || {
        train_ppo_resident_admitted(config, num_envs)
    })
}

pub(crate) fn train_ppo_resident_admitted(
    config: &PpoConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    run_ppo_resident_admitted(config, num_envs, None, None, None)
        .map(|ResidentRun { curve, .. }| curve)
}

/// [`train_ppo_resident`] with optional full-state checkpointing (see
/// [`crate::wedge::reinforce::run_reinforce_resident`]).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if the resident
/// environment cannot be built, a collection, update or evaluation step fails, or the checkpoint
/// cannot be saved.
pub fn run_ppo_resident(
    config: &PpoConfig,
    num_envs: usize,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context holds the process-wide runtime lease — see [`train_ppo_resident`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_resident_discrete_config::<WgpuResidentCartPole>(config, num_envs)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_ppo_resident_admitted(
        config,
        num_envs,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

pub(crate) fn run_ppo_resident_admitted(
    config: &PpoConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // Dispatch through the ONE typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.ppo_run)(
        config,
        num_envs,
        ckpt_dir,
        resume,
        measurement_events,
    )
}

/// The native BLOCKING adapter over the ONE shared discrete body, and the `ppo_run` entry each
/// typed env-table row monomorphizes. `cubecl::future::block_on` is the same executor cubecl's own
/// synchronous GPU reads are built from (`read_sync` IS `block_on(read_async)`), so native and
/// browser runs perform the same reads; the sealed resident A/B capture/compare pair and the
/// parity test below pin the native numerics.
///
/// A `Some` measurement sink (the managed opt-in) arms the action-measurement slot and
/// receives one `action.smoothness` event per iteration; `None` is the unmeasured A/B-pinned path.
pub(crate) fn run_ppo_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &PpoConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    let mut measurement_slot = match measurement_events {
        Some(_) => Some(ActionMeasurements::try_new(num_envs, None)?),
        None => None,
    };
    future::block_on(discrete::ppo_resident_body::<Env>(
        config,
        num_envs,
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

/// Async, wasm-safe PPO-resident training for the browser: the SAME `ppo_resident_body` the native
/// path blocks on, with the UI hooks attached.
///
/// Enforces the SAME `PpoConfig::validate` bounds as the native adapter (the shared body validates
/// first, ahead of `device()`), so an out-of-range config is a typed error rather than a
/// `minibatch_size` `div_ceil` panic — which on wasm aborts the whole worker rather than unwinding.
/// Calls `on_iteration(it, mean_return, obs_snapshot)` after each update (a `[M, OBS_DIM]`
/// row-major snapshot of the first `M = num_envs.min(64)` lanes for the swarm overlay — an EXTRA
/// read that touches no training math or RNG) and stops early if `should_stop()` returns true. No
/// checkpoint IO. On native the shared body's awaited reads resolve on the same wgpu device the
/// blocking adapter uses, so the returned curve is bit-for-bit equal to
/// `train_ppo_resident(config, num_envs)` — see `ppo_resident_browser_matches_native`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if the resident
/// environment cannot be built or a collection, update or evaluation step fails.
pub async fn train_ppo_resident_browser(
    config: &PpoConfig,
    num_envs: usize,
    ready: &crate::WebGpuReady,
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds the process-wide runtime lease — see [`train_ppo_resident`]. It is
    // held across the await (the admitted seam below stays the lease-free entry the GPU browser
    // calls under its own externally-held lease).
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_ppo_resident_browser_admitted(
            config,
            num_envs,
            ready,
            on_iteration,
            should_stop,
            None,
        )
        .await,
    )
    .into_result()
}

/// API policy: `unstable` hidden seam for the lease-holding GPU-browser backend
/// (`hatch:resident-browser-admitted` in `docs/api_policy.md`) — change or remove only in
/// lockstep with the detached `oniro_web_gpu` workspace.
#[doc(hidden)]
pub async fn train_ppo_resident_browser_admitted<'a>(
    config: &PpoConfig,
    num_envs: usize,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // the browser ADAPTER over the ONE shared discrete body — hooks on, no filesystem, no
    // orchestrator tick, the same CartPole cell the roster admits.
    let mut action_measurements = if measurement_callback.is_some() {
        Some(ActionMeasurements::try_new(num_envs, None)?)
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
    let ResidentRun { curve, .. } = Box::pin(discrete::ppo_resident_body::<WgpuResidentCartPole>(
        config,
        num_envs,
        None,
        None,
        ExecMode::Browser,
        hooks,
        &mut action_measurements,
    ))
    .await?;
    Ok(curve)
}

/// Load a resident PPO checkpoint (`policy.safetensors`, a `ActorCritic`) and run a greedy rollout
/// on the resident CartPole with the ACTOR, returning the completed-episode returns (≈ episode
/// lengths).
///
/// `config` must match training.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `eval_steps` fails validation, an error if the checkpoint at
/// `ckpt_path` cannot be loaded into the configured network shape, and an error if the resident
/// environment cannot be built or the greedy rollout fails.
pub fn eval_ppo_resident(
    config: &PpoConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // an evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_ppo_resident_admitted(config, ckpt_path, eval_steps, None)
    })
}

pub(crate) fn eval_ppo_resident_admitted(
    config: &PpoConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    // dispatch through the ONE typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.ppo_eval)(
        config,
        ckpt_path,
        eval_steps,
        measurement_events,
    )
}

/// [`eval_ppo_resident_admitted`] generalized over the typed discrete env surface — the `ppo_eval`
/// entry each typed env-table row monomorphizes. The `ActorCritic` is sized from the ENV TYPE's
/// validated metadata, so a checkpoint trained on one shape fails loudly against another instead
/// of silently loading.
pub(crate) fn eval_ppo_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &PpoConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    validate_resident_discrete_config::<Env>(config, RESIDENT_EVAL_LANES)?;
    wedge_algo::validate_resident_eval_steps("ppo", eval_steps)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let mut net: ActorCritic = ActorCritic::new(Env::OBS_DIM, config.hidden, Env::N_ACTIONS, &dev);
    toolkit::load_module::<_>(&mut net, ckpt_path)?;
    let valid = net.valid();
    exec::greedy_episode_returns_on::<Env>(
        &valid.actor,
        RESIDENT_EVAL_LANES,
        eval_steps,
        eval_seed,
        measurement_events,
    )
}

/// Continuous PPO on a GPU-resident continuous collector.
///
/// Observations stay device-resident. The action is sampled on-device from the tanh-bounded
/// Gaussian and passed back as an `f32` handle. As in the CPU continuous space (`space.rs`), the
/// environment executes the sample clipped to `E`'s action box, while the log-probability and
/// surrogate ratio use the raw sample. Returns the mean completed-episode return per iteration. The
/// environment persists across iterations, so episodes spanning rollouts are reported whole.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if the resident
/// environment cannot be built or a collection, update or evaluation step fails.
pub fn train_ppo_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &PpoConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds the process-wide runtime lease — see [`train_ppo_resident`].
    RuntimeContext::admit_family_training(config.seed, || {
        train_ppo_resident_continuous_admitted::<E>(config, num_envs)
    })
}

pub(crate) fn train_ppo_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &PpoConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    run_ppo_resident_continuous_admitted::<E>(config, num_envs, None, None, None)
        .map(|ResidentRun { curve, .. }| curve)
}

/// [`train_ppo_resident_continuous`] with optional full-state checkpointing.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if the resident
/// environment cannot be built, a collection, update or evaluation step fails, or the checkpoint
/// cannot be saved.
pub fn run_ppo_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &PpoConfig,
    num_envs: usize,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context holds the process-wide runtime lease — see [`train_ppo_resident`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_resident_continuous_config::<E>(config, num_envs)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_ppo_resident_continuous_admitted::<E>(
        config,
        num_envs,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

/// The `[1, ACT_DIM]` box affine rows for a per-dimension action box: `half = (high − low)/2` and
/// `mid = (low + high)/2` per dim — `mid` is `None` when every entry is exactly `0.0`, so
/// [`bounded_mean`] keeps the PURE multiply for a symmetric box (adding an all-zero `+ mid` would
/// insert a new op into the fp path the byte-neutrality contract pins).
/// At `ACT_DIM = 1`, symmetric bounds give `mid = 0` and `half = high` exactly in f32.
#[must_use]
pub(in crate::wedge::ppo) fn action_box_rows(
    low: &[f32],
    high: &[f32],
    device: &Device,
) -> (Tensor<2>, Option<Tensor<2>>) {
    let action_dim = low.len();
    let half: Vec<f32> = low.iter().zip(high).map(|(&l, &h)| (h - l) * 0.5).collect();
    let mid: Vec<f32> = low.iter().zip(high).map(|(&l, &h)| (l + h) * 0.5).collect();
    let half_row = Tensor::from_data(TensorData::new(half, [1, action_dim]), device);
    let mid_row = mid
        .iter()
        .any(|&m| m != 0.0)
        .then(|| Tensor::from_data(TensorData::new(mid, [1, action_dim]), device));
    (half_row, mid_row)
}

/// Tanh-bounded mean into the per-dimension action box: `mid + half·tanh(mean_raw)` with the
/// `[1, ACT_DIM]` affine rows from [`action_box_rows`].
/// At `ACT_DIM = 1`, the broadcast multiply matches the scalar multiply. Symmetric boxes skip
/// the midpoint add, preserving the floating-point path described by [`action_box_rows`].
#[must_use]
pub(in crate::wedge::ppo) fn bounded_mean(
    mean_raw: Tensor<2>,
    action_half: &Tensor<2>,
    action_mid: Option<&Tensor<2>>,
) -> Tensor<2> {
    let scaled = activation::tanh(mean_raw).mul(action_half.clone());
    match action_mid {
        Some(mid) => scaled.add(mid.clone()),
        None => scaled,
    }
}

pub(crate) fn run_ppo_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &PpoConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // a `Some` sink arms the measurement slot over the env's own action box and receives
    // one `action.smoothness` event per iteration; `None` is the unmeasured A/B-pinned path.
    let mut measurement_slot = match measurement_events {
        Some(_) => {
            let bounds = bridge::action_bounds::<E>();
            Some(ActionMeasurements::try_new(num_envs, Some(&bounds))?)
        }
        None => None,
    };
    // The native BLOCKING adapter over the ONE shared continuous body; see
    // [`run_ppo_resident_admitted_on`] for the `cubecl::future::block_on` contract.
    future::block_on(continuous::ppo_resident_continuous_body::<E>(
        config,
        num_envs,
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

/// Async, wasm-safe continuous PPO-resident training for the browser: the SAME
/// `ppo_resident_continuous_body` the native path blocks on, with the UI hooks attached.
///
/// Enforces the SAME `PpoConfig::validate` bounds as the native adapter (the shared body validates
/// first, ahead of `device()`), so an out-of-range config is a typed error rather than a panic that
/// on wasm would abort the whole worker. The curve pushes the SAME per-iteration collection mean
/// episode return the native trainer does (NOT a greedy eval), so it matches elementwise.
/// `on_iteration(iter, mean_return, obs_snapshot)` fires once per curve point with a
/// `[M, E::OBS_DIM]` (`M = num_envs.min(64)`, row-major) swarm snapshot of the collection env (an
/// EXTRA read that touches no training math or RNG); stops early if `should_stop()`. No checkpoint
/// IO. On native the shared body's awaited reads resolve on the same wgpu device the blocking
/// adapter uses, so the returned curve is bit-for-bit equal to
/// `train_ppo_resident_continuous::<E>(config, num_envs)` — see
/// `ppo_resident_continuous_browser_matches_native`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if the resident
/// environment cannot be built or a collection, update or evaluation step fails.
pub async fn train_ppo_resident_continuous_browser<E: ResidentContinuousEnv + 'static>(
    config: &PpoConfig,
    num_envs: usize,
    ready: &crate::WebGpuReady,
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds the process-wide runtime lease — see [`train_ppo_resident`]. It is
    // held across the await.
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_ppo_resident_continuous_browser_admitted::<E>(
            config,
            num_envs,
            ready,
            on_iteration,
            should_stop,
            None,
        )
        .await,
    )
    .into_result()
}

/// API policy: `unstable` hidden seam for the lease-holding GPU-browser backend
/// (`hatch:resident-browser-admitted` in `docs/api_policy.md`) — change or remove only in
/// lockstep with the detached `oniro_web_gpu` workspace.
#[doc(hidden)]
pub async fn train_ppo_resident_continuous_browser_admitted<
    'a,
    E: ResidentContinuousEnv + 'static,
>(
    config: &PpoConfig,
    num_envs: usize,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // the browser ADAPTER over the ONE shared continuous body — hooks on, no filesystem, no
    // orchestrator tick, the same env type the caller selected.
    let mut action_measurements = if measurement_callback.is_some() {
        let bounds = bridge::action_bounds::<E>();
        Some(ActionMeasurements::try_new(num_envs, Some(&bounds))?)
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
    let ResidentRun { curve, .. } = continuous::ppo_resident_continuous_body::<E>(
        config,
        num_envs,
        None,
        None,
        ExecMode::Browser,
        hooks,
        &mut action_measurements,
    )
    .await?;
    Ok(curve)
}

/// Load a continuous resident PPO checkpoint (`policy.safetensors`, a `ActorCriticC`) and run a
/// GREEDY (policy-mean action) rollout on the resident continuous env `E`.
///
/// Returns the completed-episode returns. `config` must match training.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `eval_steps` fails validation, an error if the checkpoint at
/// `ckpt_path` cannot be loaded into the configured network shape, and an error if the resident
/// environment cannot be built or the greedy rollout fails.
pub fn eval_ppo_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &PpoConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // an evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_ppo_resident_continuous_admitted::<E>(config, ckpt_path, eval_steps, None)
    })
}

pub(crate) fn eval_ppo_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &PpoConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    validate_resident_continuous_config::<E>(config, RESIDENT_EVAL_LANES)?;
    wedge_algo::validate_resident_eval_steps("ppo_continuous", eval_steps)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let mut net: ActorCriticC = ActorCriticC::new(E::OBS_DIM, E::ACT_DIM, config.hidden, &dev);
    toolkit::load_module::<_>(&mut net, ckpt_path)?;
    let valid = net.valid();
    let n = 256usize;
    let mut env = bridge::build_continuous_env::<E>(n, eval_seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    // opt-in only; the action box matches collection's continuous tap.
    let mut measurements = match measurement_events {
        Some(_) => {
            let bounds = bridge::action_bounds::<E>();
            Some(metrics::resident_eval_measurements(n, Some(&bounds))?)
        }
        None => None,
    };
    let mut pending_actions = Vec::new();
    env.try_reset().map_err(bridge::bridge_error)?;
    // `[1, action_dim]` box affine rows are run constants, built outside the loop without RNG or fp math.
    let (half_row, mid_row) = action_box_rows(E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM, &dev);
    let mut columns = BatchedEpisodeColumns::new(&client, "PPO continuous", n, eval_steps);
    let mut gate = ContinuousGate::new::<E>(n, &dev);
    // Each step's attached observation is the next step's input.
    let mut obs_t = bridge::resident_obs(&env, n, E::OBS_DIM, &env_device)?;
    for step_index in 0..eval_steps {
        let GaussianParameters { mean: mean_raw, .. } = valid.actor.forward(obs_t);
        // Use [`bounded_mean`] and flatten to the `[n * action_dim]` action the gate admits.
        // At `action_dim = 1`, the bridge receives `[n]`.
        let action = bounded_mean(mean_raw, &half_row, mid_row.as_ref()).reshape([n * E::ACT_DIM]);
        if measurements.is_some() {
            pending_actions.push(action.clone().reshape([n, E::ACT_DIM]));
        }
        let action = gate.admit(action)?;
        // SAFETY: this thread built `action` and `env`.
        let step = unsafe { exec::step_admitted(&mut env, action) }?;
        obs_t = bridge::step_obs(&step, n, E::OBS_DIM, &env_device)?;
        if columns.push_admitted(&step, step_index + 1 == eval_steps, &mut gate)?
            && let Some(measurements) = measurements.as_mut()
        {
            metrics::record_greedy_continuous_actions(
                "PPO continuous evaluation",
                measurements,
                &mut pending_actions,
                columns.first(),
                n,
                E::ACTION_LOW_PER_DIM,
                E::ACTION_HIGH_PER_DIM,
            )?;
        }
    }
    let returns = columns.returns();
    if let (Some(measurements), Some(events)) = (measurements, measurement_events) {
        metrics::finish_resident_eval_measurements(measurements, events)?;
    }
    Ok(returns)
}

#[cfg(test)]
mod tests;
