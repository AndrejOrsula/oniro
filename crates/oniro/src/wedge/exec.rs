//! The GPU-resident execution seam shared by wedge families: typed resident env surfaces with their
//! dispatch tables, and the small adapter vocabulary (mode label + per-iteration hooks) that lets
//! one async trainer body serve both the native blocking path and the async browser path.
//!
//! All resident tiers resolve a `[train] env` selector through a typed table:
//!
//! | surface | table | resolution | env trait | rows |
//! | --- | --- | --- | --- | --- |
//! | discrete state | [`RESIDENT_DISCRETE_ENVS`] | [`resident_discrete_env`] | `gymnasium::envs::ResidentDiscreteEnv` with [`ResidentDiscreteExt`] | `cartpole` |
//! | pixel | [`RESIDENT_PIXEL_ENVS`] | [`resident_pixel_env`] | `gymnasium::envs::ResidentPixelEnv` | `cartpole`, `flappy` |
//! | continuous state | [`RESIDENT_CONTINUOUS_ENVS`] | [`resident_continuous_env`] | `gymnasium::envs::ResidentContinuousEnv` | `pendulum`, `mountaincarcontinuous`, `pointmass` |
//!
//! Env types are selected from table rows, and every refusal is built by
//! `unknown_resident_selector`.
//!
//! [`RESIDENT_DISCRETE_ENVS`]: crate::wedge::exec::RESIDENT_DISCRETE_ENVS
//! [`RESIDENT_PIXEL_ENVS`]: crate::wedge::exec::RESIDENT_PIXEL_ENVS
//! [`RESIDENT_CONTINUOUS_ENVS`]: crate::wedge::exec::RESIDENT_CONTINUOUS_ENVS
//! [`resident_discrete_env`]: crate::wedge::exec::resident_discrete_env
//! [`resident_pixel_env`]: crate::wedge::exec::resident_pixel_env
//! [`resident_continuous_env`]: crate::wedge::exec::resident_continuous_env
//! [`ResidentDiscreteExt`]: crate::wedge::exec::ResidentDiscreteExt

use crate::toolkit::nets::PolicyNet;
use crate::toolkit::smoothness::ActionMeasurements;
use burn::tensor::{Bool, Int, Tensor, TensorData};
use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuDevice;
use cubecl::{CubeElement, future};
use std::path::Path;

#[cfg(test)]
use crate::browser_measurement::{
    BrowserMeasurementIdentity, BrowserMeasurementStatus, BrowserMeasurementTier,
    BrowserSmoothnessReporter,
};
use crate::ppo::PpoConfig;
use crate::run_metadata::WriteDirectory;
use crate::sac_continuous::SacConfig;
use crate::toolkit::backend;
use crate::toolkit::backend::Device;
use crate::toolkit::obs_layout::ObsLayout;
use crate::wedge;
use gymnasium::envs::{
    DeviceStep, ResidentContinuousEnv, ResidentDiscreteEnv, ResidentPixelEnv, WgpuResidentCartPole,
    WgpuResidentFlappy, WgpuResidentMountainCarContinuous, WgpuResidentPendulum,
    WgpuResidentPointMass,
};
use gymnasium::{CubeClWgpuBuffer, DeviceDType, GymnasiumError};
use std::any::Any;
#[cfg(test)]
use std::cell::RefCell;
use std::fmt::Debug;
use std::mem;
#[cfg(test)]
use std::rc::Rc;

/// What a resident run returns: its greedy-evaluation (or per-iteration) curve and the checkpoint
/// files it wrote, named relative to the checkpoint directory.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ResidentRun {
    /// The run's curve, one point per evaluation (or per iteration for families that do not
    /// evaluate during training).
    pub curve: Vec<f32>,
    /// Filenames of the checkpoint set, relative to the checkpoint directory.
    pub checkpoints: Vec<String>,
}

/// The ONE refusal every resident env table produces for a selector it has no row for — the
/// fail-closed boundary all three tiers share (never a silent fallback to some default env).
///
/// `surface_noun` and `roster_label` are the tier's own two message fragments:
/// `("discrete state", "resident-discrete")`, `("pixel", "resident-pixel")` and
/// `("continuous state", "resident-continuous")`. `roster` is rendered FROM the table's rows, so a
/// row that is added or removed cannot leave the refusal advertising a stale roster.
#[must_use]
fn unknown_resident_selector(
    name: &str,
    surface_noun: &str,
    roster_label: &str,
    roster: impl Iterator<Item = String>,
) -> crate::OniroError {
    crate::OniroError::InvalidConfig(format!(
        "env {name:?} has no resident {surface_noun} env ({roster_label} envs: {})",
        roster.collect::<Vec<_>>().join(", ")
    ))
}

/// Oniro's extension of gymnasium's [`ResidentDiscreteEnv`], the DISCRETE state-observation
/// surface the shared family bodies monomorphize over: construction on the process Burn selector,
/// plus the environment's inherent unchecked step door, which gymnasium keeps off its trait. Every
/// trainer revalidates the shape metadata through `wedge_algo::validate_resident_discrete_shape`
/// before allocation.
pub(crate) trait ResidentDiscreteExt: ResidentDiscreteEnv {
    /// Build on the process Burn selector, returning provider/configuration failures to the caller.
    fn build(num_envs: usize, seed: u64) -> crate::Result<Self>
    where
        Self: Sized,
    {
        Self::try_new_on(num_envs, seed, super::burn_wgpu_device()?).map_err(super::bridge_error)
    }

    /// One resident step with no action validation and no host readback.
    ///
    /// # Safety
    ///
    /// `action` must be a `[N]` `u32` lease minted by [`super::action_lease`] over a fresh Burn
    /// tensor of this crate's default device client, aliasing no environment buffer, with every
    /// value in `[0, N_ACTIONS)`. It stays unmodified until the step runs; an action built on
    /// another thread than the environment stays alive until a read of this step's output has
    /// submitted the step (gymnasium's `step_device_unchecked` contract).
    ///
    /// Defaults to the checked [`ResidentDiscreteEnv::step_device`], which accepts every lease
    /// this contract admits but reads its validation back synchronously, a read that panics on
    /// wasm. An implementation without an unchecked door therefore serves native callers only.
    unsafe fn step_device_unchecked(
        &mut self,
        action: CubeClWgpuBuffer,
    ) -> Result<DeviceStep, GymnasiumError> {
        self.step_device(action)
    }
}

impl ResidentDiscreteExt for WgpuResidentCartPole {
    unsafe fn step_device_unchecked(
        &mut self,
        action: CubeClWgpuBuffer,
    ) -> Result<DeviceStep, GymnasiumError> {
        // SAFETY: forwarded to this method's caller contract, which is gymnasium's.
        unsafe { Self::step_device_unchecked(self, action) }
    }
}

/// Reset every lane on the device, surfacing a provider failure as a typed bridge error.
pub(crate) fn reset_discrete_env<E: ResidentDiscreteEnv>(env: &mut E) -> crate::Result<()> {
    env.try_reset_device().map_err(super::bridge_error)
}

/// Step with a discrete action whose values lie in `[0, N_ACTIONS)` by construction, through the
/// environment's unchecked door: no validation launch and no host readback, natively or in the
/// browser. `action` holds one index per lane (`[N]` or `[N, 1]`); its shape is checked here.
///
/// # Safety
///
/// Every value of `action` must lie in `[0, E::N_ACTIONS)`, and `action` must be a kernel output
/// built on this crate's default device (never a view of an environment buffer). An `argmax` over
/// `[N, E::N_ACTIONS]` scores proves the range: cubek's argmax always yields an index of its
/// reduced axis. A Gumbel-max sample is such an argmax, a lane-wise `mask_where` of two such
/// tensors keeps every value in range, and so does a `select` from a table of in-range actions.
/// `action` is built on the thread that built `env`, whose CubeCL stream runs the step before
/// any later reuse of its memory, or it stays alive until a read of this step's output.
pub(crate) unsafe fn step_discrete_in_range<E: ResidentDiscreteExt, const D: usize>(
    env: &mut E,
    action: &Tensor<D, Int>,
) -> crate::Result<DeviceStep> {
    let n = env.num_envs();
    let dims = action.dims();
    if dims[0] != n || dims[1..].iter().any(|&dim| dim != 1) {
        return Err(crate::OniroError::Component(format!(
            "resident discrete step: action {dims:?} does not hold one index for each of {n} lanes"
        )));
    }
    // SAFETY (`action_lease` contract): `action` is the primitive of a Burn tensor this crate
    // built on its default device, which `action_lease` pins before its conversion.
    let lease = super::action_lease(
        super::int_handle(action.clone()),
        vec![n],
        DeviceDType::U32,
        env.device(),
    )?;
    // SAFETY: `step_device_unchecked`'s contract holds: the lease is `[N]` `u32` (shape checked
    // above) over a kernel output of the default device client, so it aliases no environment
    // buffer; the caller proved every value lies in `[0, N_ACTIONS)` and the thread rule.
    unsafe { env.step_device_unchecked(lease) }.map_err(super::bridge_error)
}

/// Sample a `[N, 1]` action from `logits` by Gumbel-max and step the env with it, skipping the
/// checked door's per-step validation readback. The sample is the proof the unchecked door
/// needs: `logits` is refused unless it is exactly `[N, N_ACTIONS]`, so every `argmax` index lies
/// in `[0, N_ACTIONS)`, and the returned action tensor is the fresh allocation the step reads,
/// which the caller keeps until it reads the step's outputs. Native and browser alike: no readback
/// to await.
pub(crate) fn sample_and_step_discrete_env<E: ResidentDiscreteExt>(
    env: &mut E,
    logits: Tensor<2>,
    device: &Device,
) -> crate::Result<(Tensor<2, Int>, DeviceStep)> {
    let dims = logits.dims();
    if dims != [env.num_envs(), E::N_ACTIONS] {
        return Err(crate::OniroError::Component(format!(
            "resident sampled step: logits {dims:?} are not [{}, {}]",
            env.num_envs(),
            E::N_ACTIONS
        )));
    }
    let action = super::gumbel_max_sample(logits, device);
    // SAFETY: a Gumbel-max sample over `[N, N_ACTIONS]` logits (checked above) is an `argmax`
    // kernel output, so every value lies in `[0, N_ACTIONS)`; it is built on the env's thread.
    let step = unsafe { step_discrete_in_range(env, &action) }?;
    Ok((action, step))
}

/// `env` as the concrete env type `T` when `E` is `T`. The bundled env types keep their unchecked
/// step doors as inherent methods, off gymnasium's traits, so a trainer generic over a trait
/// reaches them through this downcast.
fn downcast_env<T: 'static, E: 'static>(env: &mut E) -> Option<&mut T> {
    let env: &mut dyn Any = env;
    env.downcast_mut()
}

/// Pass `[n, N_ACTIONS]` pixel action scores through unchanged after checking their shape, so an
/// `argmax` over them (greedy, Gumbel-max or ε-greedy) is an in-range action for
/// [`step_pixel_in_range`].
pub(crate) fn pixel_action_scores<E: ResidentPixelEnv>(
    scores: Tensor<2>,
    n: usize,
) -> crate::Result<Tensor<2>> {
    let dims = scores.dims();
    if dims != [n, E::N_ACTIONS] {
        return Err(crate::OniroError::Component(format!(
            "resident pixel step: action scores {dims:?} are not [{n}, {}]",
            E::N_ACTIONS
        )));
    }
    Ok(scores)
}

/// Step a resident pixel env with a discrete action whose values lie in `[0, N_ACTIONS)` by
/// construction. The bundled pixel envs take their unchecked door: no validation launch and no
/// host readback. Any other env type takes its checked door, whose synchronous readback limits it
/// to native callers, as the pixel trainers are. `action` holds one index per lane (`[N]` or
/// `[N, 1]`); its shape is checked here.
///
/// # Safety
///
/// The contract of [`step_discrete_in_range`]: every value of `action` lies in
/// `[0, E::N_ACTIONS)`, and `action` is a kernel output built on this crate's default device on
/// the thread that built `env`, or it stays alive until a read of this step's output.
pub(crate) unsafe fn step_pixel_in_range<E: ResidentPixelEnv + 'static, const D: usize>(
    env: &mut E,
    action: &Tensor<D, Int>,
) -> crate::Result<DeviceStep> {
    let n = env.num_envs();
    let dims = action.dims();
    if dims[0] != n || dims[1..].iter().any(|&dim| dim != 1) {
        return Err(crate::OniroError::Component(format!(
            "resident pixel step: action {dims:?} does not hold one index for each of {n} lanes"
        )));
    }
    // SAFETY (`action_lease` contract): `action` is the primitive of a Burn tensor this crate
    // built on its default device, which `action_lease` pins before its conversion.
    let lease = super::action_lease(
        super::int_handle(action.clone()),
        vec![n],
        DeviceDType::U32,
        env.device(),
    )?;
    // Both unchecked arms meet gymnasium's `step_device_unchecked` contract: the lease is `[N]`
    // `u32` (shape checked above) over a kernel output of the default device client, so it
    // aliases no environment buffer, and the caller proved every value lies in `[0, N_ACTIONS)`
    // and the thread rule.
    if let Some(env) = downcast_env::<WgpuResidentCartPole, E>(env) {
        // SAFETY: the contract stated above these arms.
        return unsafe { env.step_device_unchecked(lease) }.map_err(super::bridge_error);
    }
    if let Some(env) = downcast_env::<WgpuResidentFlappy, E>(env) {
        // SAFETY: the contract stated above these arms.
        return unsafe { env.step_device_unchecked(lease) }.map_err(super::bridge_error);
    }
    env.step_device(lease).map_err(super::bridge_error)
}

/// A continuous action the bundled envs' unchecked step doors may read: a flat lane-major
/// `[N * ACT_DIM]` `f32` Burn tensor of this crate's default device whose values are finite and
/// inside the env's inclusive per-dimension box. Only [`ContinuousGate::admit`] (on the device)
/// and [`AdmittedAction::from_host`] build one.
pub(crate) struct AdmittedAction(Tensor<1>);

impl AdmittedAction {
    /// Upload a host-built flat `[N * ACT_DIM]` action of `E`, refusing it when a value is not
    /// finite or lies outside its dimension's bounds.
    pub(crate) fn from_host<E: ResidentContinuousEnv>(
        values: Vec<f32>,
        device: &Device,
    ) -> crate::Result<Self> {
        for (index, &value) in values.iter().enumerate() {
            let dim = index % E::ACT_DIM;
            let (low, high) = (E::ACTION_LOW_PER_DIM[dim], E::ACTION_HIGH_PER_DIM[dim]);
            if !(value.is_finite() && (low..=high).contains(&value)) {
                return Err(crate::OniroError::Component(format!(
                    "resident continuous action at flat index {index} is not finite or is outside \
                     [{low}, {high}] for dimension {dim}"
                )));
            }
        }
        let len = values.len();
        Ok(Self(Tensor::from_data(
            TensorData::new(values, [len]),
            device,
        )))
    }

    /// The admitted values.
    pub(crate) const fn tensor(&self) -> &Tensor<1> {
        &self.0
    }
}

/// The failure a set NaN flag reports.
const NAN_ACTION: &str = "policy produced a NaN action";

/// Check a read-back [`ContinuousGate::take_flag`] value, returning the failure to report.
const fn check_nan_flag(values: &[f32]) -> Result<(), &'static str> {
    match values {
        [flag] if *flag == 0.0 => Ok(()),
        [_] => Err(NAN_ACTION),
        _ => Err("NaN flag read returned an unexpected width"),
    }
}

/// Admits device-built continuous actions without a per-step host read. [`Self::admit`] maps NaN
/// values to the lower bound and clamps the rest into the env's box, so finite in-box values pass
/// bit for bit, and records on the device whether an action held a NaN. The trainer reads that
/// flag with a read it already makes ([`Self::fold`], [`BatchedEpisodeColumns::push_admitted`],
/// [`ResidentErrors::read_admitted_episode_columns`]), or once at the end of the run
/// ([`Self::finish`]), and stops when it is set.
pub(crate) struct ContinuousGate {
    low: Tensor<1>,
    high: Tensor<1>,
    nan_seen: Option<Tensor<1, Bool>>,
}

impl ContinuousGate {
    /// A gate for `lanes` lanes of `E`, its bounds tiled lane-major over `[lanes * E::ACT_DIM]`.
    /// The bounds carry no autodiff, so admitting an action without autodiff registers no graph
    /// step: an evaluation runs no backward pass that would release one.
    pub(crate) fn new<E: ResidentContinuousEnv>(lanes: usize, device: &Device) -> Self {
        let len = lanes * E::ACT_DIM;
        let device = backend::inference_device(device);
        let tile = |bounds: &[f32]| -> Tensor<1> {
            let values: Vec<f32> = bounds.iter().copied().cycle().take(len).collect();
            Tensor::from_data(TensorData::new(values, [len]), &device)
        };
        Self {
            low: tile(E::ACTION_LOW_PER_DIM),
            high: tile(E::ACTION_HIGH_PER_DIM),
            nan_seen: None,
        }
    }

    /// Admit a flat `[lanes * ACT_DIM]` action: NaN values become the lower bound and every other
    /// value is clamped into the box.
    pub(crate) fn admit(&mut self, action: Tensor<1>) -> crate::Result<AdmittedAction> {
        let dims = action.dims();
        if dims != self.low.dims() {
            return Err(crate::OniroError::Component(format!(
                "resident continuous step: action {dims:?} is not {:?}",
                self.low.dims()
            )));
        }
        let nan = action.clone().is_nan();
        let admitted = action
            .mask_where(nan.clone(), self.low.clone())
            .max_pair(self.low.clone())
            .min_pair(self.high.clone());
        self.nan_seen = Some(match self.nan_seen.take() {
            Some(seen) => seen.bool_or(nan),
            None => nan,
        });
        Ok(AdmittedAction(admitted))
    }

    /// The `[1]` NaN flag of the actions admitted since the last call: `1` when one held a NaN,
    /// else `0`; `None` when no action was admitted since.
    pub(crate) fn take_flag(&mut self) -> Option<Tensor<1>> {
        self.nan_seen.take().map(|seen| seen.any().float())
    }

    /// Append the [`Self::take_flag`] flag to `values`, a 1-D tensor the trainer is about to read,
    /// and report whether it did; [`Self::unfold`] checks and strips it from the read values.
    pub(crate) fn fold(&mut self, values: Tensor<1>) -> (Tensor<1>, bool) {
        match self.take_flag() {
            // Both parts leave autodiff: the read needs no graph.
            Some(flag) => (
                Tensor::cat(vec![values.without_autodiff(), flag.without_autodiff()], 0),
                true,
            ),
            None => (values, false),
        }
    }

    /// `values`, read back from a [`Self::fold`] tensor, without the flag it appended when
    /// `folded`; fails when that flag is set.
    pub(crate) fn unfold(
        values: &[f32],
        folded: bool,
        errors: ResidentErrors,
        mode: ExecMode,
    ) -> crate::Result<&[f32]> {
        if !folded {
            return Ok(values);
        }
        let Some((values, flag)) = values.split_last_chunk::<1>() else {
            return Err(errors.component(mode, "read returned no NaN flag"));
        };
        check_nan_flag(flag).map_err(|context| errors.component(mode, context))?;
        Ok(values)
    }

    /// Read and check the flag of the actions admitted since the last read, for the end of a run
    /// whose last steps no read has carried.
    pub(crate) async fn finish(
        &mut self,
        errors: ResidentErrors,
        mode: ExecMode,
    ) -> crate::Result<()> {
        let Some(flag) = self.take_flag() else {
            return Ok(());
        };
        let values = flag
            .into_data_async()
            .await
            .map_err(|error| errors.backend(mode, "NaN flag read failed", error))?
            .try_to_vec::<f32>()
            .map_err(|error| errors.component_with(mode, "NaN flag conversion failed", error))?;
        check_nan_flag(&values).map_err(|context| errors.component(mode, context))
    }
}

/// Step a resident continuous env with an admitted action. The bundled continuous envs take their
/// unchecked door: no validation launch and no host readback, natively or in the browser. Any
/// other env type takes its checked door, synchronous natively and awaited in the browser.
///
/// # Safety
///
/// `action` is built on the thread that built `env`, whose CubeCL stream then runs the step before
/// any later reuse of the action's memory, or it stays alive until a read of this step's output.
pub(crate) async unsafe fn step_admitted_on<E: ResidentContinuousEnv + 'static>(
    env: &mut E,
    action: AdmittedAction,
    mode: ExecMode,
) -> crate::Result<DeviceStep> {
    // SAFETY (`action_lease` contract): an admitted action is a Burn tensor this crate built on its
    // default device, which `action_lease` pins before its conversion.
    let lease = super::action_lease(
        super::float_handle(action.0),
        vec![env.num_envs(), E::ACT_DIM],
        DeviceDType::F32,
        env.device(),
    )?;
    // Every unchecked arm meets gymnasium's `step_device_unchecked` contract: minting the lease
    // checked its byte extent against `[N, ACT_DIM]` `f32`; it holds a kernel output or upload of
    // the default device client, so it aliases no environment buffer; an admitted action holds
    // only values inside the env's inclusive per-dimension box, which are finite because the
    // bundled envs' bounds are; and the caller proved the thread rule.
    if let Some(env) = downcast_env::<WgpuResidentPendulum, E>(env) {
        // SAFETY: the contract stated above these arms.
        return unsafe { env.step_device_unchecked(lease) }.map_err(super::bridge_error);
    }
    if let Some(env) = downcast_env::<WgpuResidentMountainCarContinuous, E>(env) {
        // SAFETY: the contract stated above these arms.
        return unsafe { env.step_device_unchecked(lease) }.map_err(super::bridge_error);
    }
    if let Some(env) = downcast_env::<WgpuResidentPointMass, E>(env) {
        // SAFETY: the contract stated above these arms.
        return unsafe { env.step_device_unchecked(lease) }.map_err(super::bridge_error);
    }
    match mode {
        ExecMode::Native => env.step_device(lease).map_err(super::bridge_error),
        ExecMode::Browser => env
            .step_device_async(lease)
            .await
            .map_err(super::bridge_error),
    }
}

/// [`step_admitted_on`] for a native caller.
///
/// # Safety
///
/// The contract of [`step_admitted_on`].
pub(crate) unsafe fn step_admitted<E: ResidentContinuousEnv + 'static>(
    env: &mut E,
    action: AdmittedAction,
) -> crate::Result<DeviceStep> {
    // SAFETY: forwarded to this function's caller contract.
    future::block_on(unsafe { step_admitted_on(env, action, ExecMode::Native) })
}

/// Which adapter is driving the ONE shared async body.
///
/// Failure messages name the adapter through [`Self::surface`] or [`Self::label`], so reports
/// identify the failing surface.
///
/// Its second job is the one adapter difference that is neither a hook nor a label: the opt-in
/// per-update PHASE MEASUREMENT ([`super::measuring`]) is a browser performance facility, and
/// reading the flag on the native path would add `client.sync()` barriers and `log::info!` lines
/// to native runs. A shared body therefore asks `mode == ExecMode::Browser && measuring()`, which
/// is exactly `measuring()` on the browser adapter and exactly `false` on the native one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ExecMode {
    /// The native blocking adapter (checkpoint IO + the run orchestrator's tick seam).
    Native,
    /// The async browser adapter (UI callback + snapshot + cooperative stop + opt-in phase
    /// measurement, no filesystem).
    Browser,
}

impl ExecMode {
    /// The error-label fragment for this adapter.
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Native => "resident",
            Self::Browser => "browser",
        }
    }

    /// The surface name failures and traces report: `native` or `browser`.
    #[must_use]
    pub(crate) const fn surface(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Browser => "browser",
        }
    }
}

/// One resident family's surface-labelled failures, so error attribution names the surface that
/// actually failed. A device read or sync the transport refuses is a [`Self::backend`] failure; a
/// host-side conversion or shape refusal is a component failure.
#[derive(Clone, Copy)]
pub(crate) struct ResidentErrors {
    family: &'static str,
}

/// Per-step episode data read back from a resident evaluation.
pub(crate) struct EpisodeColumns {
    /// Rewards indexed by step and lane.
    pub(crate) rewards: Vec<Vec<f32>>,
    /// Flags indexed by step and lane, indicating the first step of an episode.
    pub(crate) first: Vec<Vec<u32>>,
}

/// Deferred reward and reset columns plus their expected rollout shape.
pub(crate) struct EpisodeColumnRequest<'a> {
    pub(crate) eval: &'a str,
    pub(crate) reward_handles: Vec<Handle>,
    pub(crate) first_handles: Vec<Handle>,
    pub(crate) lanes: usize,
    pub(crate) steps: usize,
}

impl ResidentErrors {
    pub(crate) const fn new(family: &'static str) -> Self {
        Self { family }
    }

    /// BACKEND-ADAPTER failure (a device read/export the transport seam refused):
    /// `resident <family> <surface> <context>: <error>`.
    #[must_use]
    pub(crate) fn backend(
        self,
        mode: ExecMode,
        context: &str,
        error: impl Debug,
    ) -> crate::OniroError {
        crate::OniroError::BackendAdapter(format!(
            "resident {} {} {context}: {error:?}",
            self.family,
            mode.surface()
        ))
    }

    /// COMPONENT failure (a device read that returned an unexpected shape):
    /// `resident <family> <surface> <context>`.
    #[must_use]
    pub(crate) fn component(self, mode: ExecMode, context: &str) -> crate::OniroError {
        crate::OniroError::Component(format!(
            "resident {} {} {context}",
            self.family,
            mode.surface()
        ))
    }

    /// [`Self::component`] carrying a `{error:?}` payload, for a host-side data-CONVERSION site:
    /// a `TensorData::to_vec` refusal is a component fault, not a transport one, so it is
    /// deliberately not a [`Self::backend`] failure.
    #[must_use]
    pub(crate) fn component_with(
        self,
        mode: ExecMode,
        context: &str,
        error: impl Debug,
    ) -> crate::OniroError {
        crate::OniroError::Component(format!(
            "resident {} {} {context}: {error:?}",
            self.family,
            mode.surface()
        ))
    }

    /// Read a greedy evaluation's deferred per-step reward and first-flag columns in ONE
    /// round-trip each, refusing a count other than `steps` or a column narrower or wider than
    /// `n`. `eval` names the evaluator in the errors (`<eval> eval reward read failed`).
    pub(crate) async fn read_episode_columns(
        self,
        client: &Client,
        mode: ExecMode,
        request: EpisodeColumnRequest<'_>,
    ) -> crate::Result<EpisodeColumns> {
        self.read_columns(client, mode, request, None).await
    }

    /// [`Self::read_episode_columns`] for a rollout whose actions `gate` admitted: the reward read
    /// also carries the gate's NaN flag, and a set flag fails the read.
    pub(crate) async fn read_admitted_episode_columns(
        self,
        client: &Client,
        mode: ExecMode,
        request: EpisodeColumnRequest<'_>,
        gate: &mut ContinuousGate,
    ) -> crate::Result<EpisodeColumns> {
        let flag = gate.take_flag().map(super::float_handle);
        self.read_columns(client, mode, request, flag).await
    }

    async fn read_columns(
        self,
        client: &Client,
        mode: ExecMode,
        request: EpisodeColumnRequest<'_>,
        flag: Option<Handle>,
    ) -> crate::Result<EpisodeColumns> {
        let EpisodeColumnRequest {
            eval,
            mut reward_handles,
            first_handles,
            lanes: n,
            steps,
        } = request;
        let folded = flag.is_some();
        if reward_handles.len() != steps || first_handles.len() != steps {
            return Err(self.component(
                mode,
                &format!("{eval} eval returned an unexpected number of device columns"),
            ));
        }
        // One read for every column: rewards, the folded flag, then first-flags.
        let flag_end = steps + usize::from(folded);
        reward_handles.extend(flag);
        reward_handles.extend(first_handles);
        let mut reward_bytes = client.read_async(reward_handles).await.map_err(|error| {
            self.backend(mode, &format!("{eval} eval column read failed"), error)
        })?;
        if reward_bytes.len() != flag_end + steps {
            return Err(self.component(
                mode,
                &format!("{eval} eval returned an unexpected number of device columns"),
            ));
        }
        let first_bytes = reward_bytes.split_off(flag_end);
        let flag_bytes = reward_bytes.pop_if(|_| folded);
        if reward_bytes.len() != steps || first_bytes.len() != steps {
            return Err(self.component(
                mode,
                &format!("{eval} eval returned an unexpected number of device columns"),
            ));
        }
        if let Some(flag) = flag_bytes {
            check_nan_flag(f32::from_bytes(&flag))
                .map_err(|context| self.component(mode, &format!("{eval} eval {context}")))?;
        }
        let rew: Vec<Vec<f32>> = reward_bytes
            .iter()
            .map(|bytes| f32::from_bytes(bytes).to_vec())
            .collect();
        let first: Vec<Vec<u32>> = first_bytes
            .iter()
            .map(|bytes| u32::from_bytes(bytes).to_vec())
            .collect();
        if rew.iter().any(|column| column.len() != n)
            || first.iter().any(|column| column.len() != n)
        {
            return Err(self.component(
                mode,
                &format!("{eval} eval returned a device column with an unexpected width"),
            ));
        }
        Ok(EpisodeColumns {
            rewards: rew,
            first,
        })
    }
}

/// The reward and first-flag columns of a native greedy rollout, read back in batches of
/// [`super::MEASURED_READ_STEPS`] steps: two device reads per batch instead of two per step. A
/// rollout records measured actions at the same boundaries, against the rows read so far.
pub(crate) struct BatchedEpisodeColumns<'c> {
    client: &'c Client,
    eval: &'static str,
    lanes: usize,
    reward_handles: Vec<Handle>,
    first_handles: Vec<Handle>,
    rewards: Vec<Vec<f32>>,
    first: Vec<Vec<u32>>,
}

impl<'c> BatchedEpisodeColumns<'c> {
    /// An empty reader for a `steps`-long rollout over `lanes` lanes; `eval` names the rollout in
    /// read failures.
    pub(crate) fn new(client: &'c Client, eval: &'static str, lanes: usize, steps: usize) -> Self {
        Self {
            client,
            eval,
            lanes,
            reward_handles: Vec::with_capacity(super::MEASURED_READ_STEPS),
            first_handles: Vec::with_capacity(super::MEASURED_READ_STEPS),
            rewards: Vec::with_capacity(steps),
            first: Vec::with_capacity(steps),
        }
    }

    /// Queue `step`'s reward and first-flag columns, then read every queued column once
    /// [`super::MEASURED_READ_STEPS`] steps are queued or `last` is set. Returns whether this
    /// call read.
    pub(crate) fn push(&mut self, step: &DeviceStep, last: bool) -> crate::Result<bool> {
        self.push_with(step, last, None)
    }

    /// [`Self::push`] for a rollout whose actions `gate` admitted: each read also carries the
    /// gate's NaN flag and fails when it is set.
    pub(crate) fn push_admitted(
        &mut self,
        step: &DeviceStep,
        last: bool,
        gate: &mut ContinuousGate,
    ) -> crate::Result<bool> {
        self.push_with(step, last, Some(gate))
    }

    fn push_with(
        &mut self,
        step: &DeviceStep,
        last: bool,
        gate: Option<&mut ContinuousGate>,
    ) -> crate::Result<bool> {
        self.reward_handles.push(super::step_reward_handle(step)?);
        self.first_handles.push(super::step_first_handle(step)?);
        if self.reward_handles.len() < super::MEASURED_READ_STEPS && !last {
            return Ok(false);
        }
        let mut reward_handles = mem::take(&mut self.reward_handles);
        let first_handles = mem::take(&mut self.first_handles);
        let flag = gate.and_then(ContinuousGate::take_flag);
        let folded = flag.is_some();
        reward_handles.extend(flag.map(super::float_handle));
        // One read for every column: rewards, the folded flag, then first-flags.
        let flag_end = reward_handles.len();
        reward_handles.extend(first_handles);
        let mut rewards = self.read("reward and first", reward_handles)?;
        let first = rewards.split_off(flag_end);
        // `read` checked the count, so a folded flag is the last reward buffer.
        if let Some(flag) = rewards.pop_if(|_| folded) {
            check_nan_flag(f32::from_bytes(&flag)).map_err(|context| {
                crate::OniroError::Component(format!("resident {} evaluation {context}", self.eval))
            })?;
        }
        for (reward, first) in rewards.iter().zip(&first) {
            let reward = f32::from_bytes(reward).to_vec();
            let first = u32::from_bytes(first).to_vec();
            if reward.len() != self.lanes || first.len() != self.lanes {
                return Err(crate::OniroError::Component(format!(
                    "resident {} evaluation returned a device column with an unexpected width",
                    self.eval
                )));
            }
            self.rewards.push(reward);
            self.first.push(first);
        }
        Ok(true)
    }

    fn read(&self, column: &str, handles: Vec<Handle>) -> crate::Result<Vec<Bytes>> {
        let expected = handles.len();
        let bytes = self.client.read(handles).map_err(|error| {
            crate::OniroError::BackendAdapter(format!(
                "resident {} evaluation {column} read failed: {error:?}",
                self.eval
            ))
        })?;
        if bytes.len() != expected {
            return Err(crate::OniroError::Component(format!(
                "resident {} evaluation returned an unexpected number of device columns",
                self.eval
            )));
        }
        Ok(bytes)
    }

    /// The first-flag rows read so far, indexed by step and lane.
    pub(crate) fn first(&self) -> &[Vec<u32>] {
        &self.first
    }

    /// The completed-episode returns of the rows read so far ([`super::episode_returns_from`]).
    pub(crate) fn returns(&self) -> Vec<f32> {
        super::episode_returns_from(&self.rewards, &self.first, self.lanes, self.rewards.len())
    }
}

/// A browser UI iteration callback: `(iteration, curve point, obs snapshot rows)`.
pub(crate) type OnIteration<'a> = &'a mut (dyn FnMut(usize, f32, &[f32]) + 'a);

/// The per-iteration adapter seam of a shared async body: everything the native and browser
/// paths legitimately do DIFFERENTLY, reduced to data so the loop itself exists once.
pub(crate) struct IterationHooks<'a, 'm> {
    /// Browser UI callback ([`OnIteration`]). When set, the body performs the EXTRA post-update
    /// obs snapshot read the browser overlay needs (an RNG-neutral read — the parity test pins
    /// that the curve is identical without it).
    pub(crate) on_iteration: Option<OnIteration<'a>>,
    /// Cooperative early stop, polled after the callback — the browser's stop button.
    pub(crate) should_stop: Option<&'a (dyn Fn() -> bool + 'a)>,
    /// Whether to drive the run orchestrator's per-iteration seam
    /// (`crate::toolkit::progress::resident_tick`): the native path runs under `run_training` and
    /// must keep its crash-safe partial curve + Ctrl-C abort boundary; the browser never ticks.
    pub(crate) tick: bool,
    /// Managed measurement sink. With an armed measurement slot, the body closes one
    /// action-measurement interval per iteration into it, stepped by the iteration index; without
    /// one the slot keeps a single whole-run interval. Only the managed native adapters set it.
    pub(crate) measurement_events: Option<&'a mut Vec<crate::MetricEvent>>,
    /// Browser-only bounded event delivery. The callback is invoked only after the enclosing
    /// resident update/evaluation succeeds; it replaces, never accompanies, the native Vec sink.
    pub(crate) measurement_callback:
        Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()> + 'm>>,
    /// A browser interval is held until the iteration has passed all later fallible work.
    pub(crate) pending_measurement: Option<crate::MetricEvent>,
}

impl IterationHooks<'_, '_> {
    /// Close one per-iteration interval into whichever sink is attached. Without a sink the slot
    /// keeps accumulating its single whole-run interval for the owner that restores it, so the
    /// interval is left open rather than finished and dropped.
    pub(crate) fn close_measurement_interval(
        &mut self,
        measurements: &mut ActionMeasurements,
        step: u64,
    ) -> crate::Result<()> {
        if self.measurement_events.is_none() && self.measurement_callback.is_none() {
            return Ok(());
        }
        let event = super::collect_result(measurements.finish_interval(step))?;
        self.stage_measurement(event)
    }

    pub(crate) fn stage_measurement(&mut self, event: crate::MetricEvent) -> crate::Result<()> {
        if let Some(events) = self.measurement_events.as_deref_mut() {
            events.push(event);
        } else if self.measurement_callback.is_some() {
            if self.pending_measurement.is_some() {
                return Err(crate::OniroError::Component(
                    "browser smoothness interval slot is already occupied".into(),
                ));
            }
            self.pending_measurement = Some(event);
        }
        Ok(())
    }

    pub(crate) fn publish_measurement(&mut self) -> crate::Result<()> {
        if let Some(event) = self.pending_measurement.take()
            && let Some(callback) = self.measurement_callback.as_deref_mut()
        {
            callback(event)?;
        }
        Ok(())
    }
}

#[cfg(test)]
type TestBrowserMeasurementCallback = (
    Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>,
    Rc<RefCell<Vec<crate::MetricEvent>>>,
    Rc<RefCell<BrowserSmoothnessReporter>>,
);

#[cfg(test)]
#[must_use]
pub(super) fn test_browser_measurement_callback(
    family: &str,
    env: &str,
    seed: u64,
) -> TestBrowserMeasurementCallback {
    let identity =
        BrowserMeasurementIdentity::try_new(1, family, env, seed, BrowserMeasurementTier::Gpu)
            .expect("BrowserMeasurementIdentity::try_new succeeds");
    let events = Rc::new(RefCell::new(Vec::new()));
    let reporter = Rc::new(RefCell::new(BrowserSmoothnessReporter::new(identity)));
    let callback_events = events.clone();
    let callback_reporter = reporter.clone();
    let callback = Box::new(move |event: crate::MetricEvent| {
        callback_reporter
            .borrow_mut()
            .record_interval(event.clone())
            .map_err(|error| crate::OniroError::Component(error.to_string()))?;
        callback_events.borrow_mut().push(event);
        Ok(())
    });
    (callback, events, reporter)
}

#[cfg(test)]
pub(super) fn assert_test_browser_measurements(
    events: &Rc<RefCell<Vec<crate::MetricEvent>>>,
    reporter: &Rc<RefCell<BrowserSmoothnessReporter>>,
    expected: usize,
    expected_dimensions: usize,
    expected_empty_steps: &[u64],
) {
    assert!(
        expected > 0,
        "browser measurement intervals must be nonzero"
    );
    assert!(
        expected_dimensions > 0,
        "browser action dimensions must be nonzero"
    );
    let events = events.borrow();
    assert_eq!(events.len(), expected, "one event per reported curve point");
    let mut total_decisions = 0.0;
    let mut total_windows = 0.0;
    for (index, event) in events.iter().enumerate() {
        let values = event.values();
        let decisions = values.get("decisions").copied().unwrap_or_default();
        let windows = values.get("windows").copied().unwrap_or_default();
        let expected_empty = expected_empty_steps.get(index).copied();
        let valid = event.phase() == "train"
            && event.name() == "action.smoothness"
            && values.get("dimensions").copied() == Some(expected_dimensions as f64)
            && match expected_empty {
                Some(step) => {
                    event.step() == step
                        && decisions == 0.0
                        && windows == 0.0
                        && values.get("spectral_decisions").copied() == Some(0.0)
                        && values.get("first_differences").copied() == Some(0.0)
                        && values.get("third_differences").copied() == Some(0.0)
                        && values.get("saturation_decisions").copied() == Some(0.0)
                        && [
                            "spectral_sm",
                            "mean_abs_first_difference",
                            "mean_abs_third_difference",
                            "saturation_fraction",
                            "dimension.0.spectral_sm",
                            "dimension.0.mean_abs_first_difference",
                            "dimension.0.mean_abs_third_difference",
                            "dimension.0.saturation_fraction",
                        ]
                        .iter()
                        .all(|name| !values.contains_key(*name))
                }
                None => decisions > 0.0 && windows > 0.0,
            };
        assert!(
            valid,
            "browser interval at index {index} has unexpected payload: step={}, values={values:?}, expected empty step={expected_empty:?}",
            event.step()
        );
        total_decisions += decisions;
        total_windows += windows;
    }
    assert_eq!(
        events
            .iter()
            .filter(|event| event.values().get("decisions") == Some(&0.0))
            .map(crate::MetricEvent::step)
            .collect::<Vec<_>>(),
        expected_empty_steps,
        "empty prefill intervals must match the configured steps"
    );
    assert!(
        total_decisions > 0.0 && total_windows > 0.0,
        "browser run must include measured decisions and windows: decisions={total_decisions}, windows={total_windows}"
    );
    drop(events);
    let summary = reporter
        .borrow_mut()
        .finish(BrowserMeasurementStatus::Completed)
        .expect("finish succeeds");
    let value: serde_json::Value = serde_json::from_str(&summary).expect("from_str succeeds");
    assert_eq!(value["intervals"].as_u64(), Some(expected as u64));
    assert_eq!(value["status"], "completed");
    assert_eq!(
        value["event"]["values"]["dimensions"].as_f64(),
        Some(expected_dimensions as f64)
    );
    assert!(
        value["event"]["values"]["decisions"]
            .as_f64()
            .expect("the value is a number")
            > 0.0
    );
    assert!(
        value["event"]["values"]["windows"]
            .as_f64()
            .expect("the value is a number")
            > 0.0
    );
}

#[cfg(test)]
mod measurement_tests {
    use super::*;
    use crate::toolkit::smoothness;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[must_use]
    fn event() -> crate::MetricEvent {
        crate::MetricEvent::new(7, "train", smoothness::EVENT)
    }

    #[test]
    fn browser_sink_is_staged_until_commit_and_propagates_errors() {
        let received = Rc::new(RefCell::new(Vec::new()));
        let captured = received.clone();
        let callback = move |event| {
            captured.borrow_mut().push(event);
            Ok(())
        };
        let mut hooks = IterationHooks::native();
        hooks.tick = false;
        hooks.measurement_callback = Some(Box::new(callback));
        hooks
            .stage_measurement(event())
            .expect("stage_measurement succeeds");
        assert!(
            received.borrow().is_empty(),
            "staging must not publish the interval"
        );
        hooks
            .publish_measurement()
            .expect("publish_measurement succeeds");
        assert_eq!(received.borrow().len(), 1);
        assert_eq!(received.borrow()[0].step(), 7);

        let failing = |_event| Err(crate::OniroError::Component("sink failed".into()));
        let mut hooks = IterationHooks::native();
        hooks.measurement_callback = Some(Box::new(failing));
        hooks
            .stage_measurement(event())
            .expect("stage_measurement succeeds");
        assert!(hooks.publish_measurement().is_err());
        assert!(hooks.pending_measurement.is_none());
    }

    #[test]
    fn browser_pending_slot_refuses_overflow_without_replacing_first_event() {
        let received = Rc::new(RefCell::new(Vec::new()));
        let captured = received.clone();
        let callback = move |event| {
            captured.borrow_mut().push(event);
            Ok(())
        };
        let first = event();
        let second = crate::MetricEvent::new(8, "train", smoothness::EVENT);
        let mut hooks = IterationHooks::native();
        hooks.measurement_callback = Some(Box::new(callback));
        hooks
            .stage_measurement(first.clone())
            .expect("stage_measurement succeeds");
        assert!(hooks.stage_measurement(second).is_err());
        hooks
            .publish_measurement()
            .expect("publish_measurement succeeds");
        assert_eq!(*received.borrow(), [first]);
    }

    #[test]
    fn native_vector_sink_keeps_immediate_event_order() {
        let mut events = Vec::new();
        let mut hooks = IterationHooks::native();
        hooks.measurement_events = Some(&mut events);
        hooks
            .stage_measurement(event())
            .expect("stage_measurement succeeds");
        assert_eq!(
            hooks
                .measurement_events
                .as_deref()
                .expect("as_deref succeeds")
                .len(),
            1
        );
        assert!(hooks.pending_measurement.is_none());
    }
}

impl IterationHooks<'_, '_> {
    /// The native adapter's hooks: no callback, no stop, orchestrator tick on, no measurement.
    pub(crate) fn native() -> Self {
        Self {
            on_iteration: None,
            should_stop: None,
            tick: true,
            measurement_events: None,
            measurement_callback: None,
            pending_measurement: None,
        }
    }
}

/// A family's native run entry monomorphized over one concrete env row:
/// `(config, checkpoint dir, resume dir, measurement sink) → (curve, saved files)`. A row without
/// an action-measurement tap refuses a `Some` sink.
pub(crate) type ResidentRunFn = fn(
    &super::ResidentConfig,
    Option<&WriteDirectory>,
    Option<&Path>,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun>;

/// A family's greedy checkpoint-eval entry monomorphized over one concrete env row:
/// `(config, policy checkpoint path, eval steps) → per-episode returns`.
///
/// The trailing sink follows [`crate::registry::Algo::eval`]'s contract: an entry with an
/// evaluation action tap pushes exactly one `action.smoothness` event plus its per-episode
/// records, one without pushes nothing.
pub(crate) type ResidentEvalFn = fn(
    &super::ResidentConfig,
    &Path,
    usize,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>>;

/// The PPO family's native run entry monomorphized over one concrete env row. Its shape differs
/// from [`ResidentRunFn`] for two reasons, both part of the family's own contract: it carries the
/// shared `[ppo]` [`crate::ppo::PpoConfig`] (the CPU tier's, so the loss and minibatch bounds are
/// validated once for both tiers), and it takes its lane count as an explicit argument, because
/// `num_envs` is root `[run]` configuration for this family rather than a field of its algorithm
/// section.
///
/// The trailing measurement sink follows [`ResidentRunFn`]'s contract.
pub(crate) type PpoResidentRunFn = fn(
    &PpoConfig,
    usize,
    Option<&WriteDirectory>,
    Option<&Path>,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun>;

/// The PPO family's greedy checkpoint-eval entry monomorphized over one concrete env row:
/// `(config, policy checkpoint path, eval steps) → per-episode returns`. The eval reconstructs its
/// own lane count from the family's fixed eval width, so unlike [`PpoResidentRunFn`] it takes no
/// `num_envs`. The trailing sink follows [`ResidentEvalFn`]'s contract.
pub(crate) type PpoResidentEvalFn =
    fn(&PpoConfig, &Path, usize, Option<&mut Vec<crate::MetricEvent>>) -> crate::Result<Vec<f32>>;

/// The SAC family's native run entry monomorphized over one concrete env row. It has
/// [`PpoResidentRunFn`]'s shape rather than [`ResidentRunFn`]'s for the same family-contract reason:
/// resident SAC carries the shared `[sac]` [`crate::sac_continuous::SacConfig`] (the CPU tier's, so
/// the replay/update/temperature bounds are validated once for both tiers) and takes its lane count
/// as an explicit argument, because `num_envs` is root `[run]` configuration for this family instead
/// of a field of its algorithm section. It stays a SEPARATE alias from PPO's because the config type
/// differs — the two are not interchangeable fn pointers.
///
/// The trailing measurement sink follows [`ResidentRunFn`]'s contract, except that intervals close
/// on the evaluation cadence the returned curve uses rather than every iteration (one SAC
/// iteration is one environment step per lane).
pub(crate) type SacResidentRunFn = fn(
    &SacConfig,
    usize,
    Option<&WriteDirectory>,
    Option<&Path>,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun>;

/// The SAC family's greedy checkpoint-eval entry monomorphized over one concrete env row:
/// `(config, actor checkpoint path, eval steps) → per-episode returns`. Like [`PpoResidentEvalFn`]
/// it takes no `num_envs`: the eval reconstructs its own lane count from the family's fixed eval
/// width. The trailing sink follows [`ResidentEvalFn`]'s contract.
pub(crate) type SacResidentEvalFn =
    fn(&SacConfig, &Path, usize, Option<&mut Vec<crate::MetricEvent>>) -> crate::Result<Vec<f32>>;

/// The DQN family's native run entry monomorphized over one concrete env row:
/// `(config, checkpoint dir, resume dir) → (curve, saved files)`.
///
/// Structurally [`ResidentRunFn`]'s shape, but a SEPARATE alias because the config type differs —
/// resident DQN is the one family with no CPU trainer, so it carries its own
/// [`super::DqnConfig`] (lane count included, unlike PPO's and SAC's `num_envs` argument) and the
/// two are not interchangeable fn pointers.
///
/// There is deliberately NO `dqn_eval` column beside it: the DQN family has no evaluation entry
/// point of its own. Its checkpoint eval reloads the same `PolicyNet` REINFORCE's does, so
/// `wedge_algo::policy_eval` dispatches it into `super::reinforce::eval_resident_admitted` — which
/// already resolves through the [`ResidentDiscreteEnvEntry::reinforce_eval`] column of this table.
/// Minting a second, unreachable eval column to make the family's pair look symmetric would add a
/// seam with no caller.
///
/// The trailing measurement sink follows [`ResidentRunFn`]'s contract (the pixel rows refuse a
/// `Some` sink), except that the state row closes intervals on the evaluation cadence the returned
/// curve uses rather than every iteration.
pub(crate) type DqnResidentRunFn = fn(
    &super::DqnConfig,
    Option<&WriteDirectory>,
    Option<&Path>,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun>;

/// The Dreamer family's native run entry monomorphized over one concrete env row. It has
/// [`PpoResidentRunFn`]'s `(config, num_envs, ckpt, resume)` SHAPE for the same family-contract
/// reason — `num_envs` is root `[run]` configuration for this family rather than a field of its
/// algorithm section, so the lane count arrives as an explicit argument — but stays a SEPARATE
/// alias because the config type differs: resident Dreamer carries its own
/// [`super::DreamerResidentConfig`] (the resident collector schedule plus the CPU tier's
/// `RssmConfig` and `DreamerConfig`), and the two are not interchangeable fn pointers.
///
/// The trailing measurement sink follows [`ResidentRunFn`]'s contract, except that intervals close
/// on the evaluation cadence the returned curve uses rather than every iteration.
pub(crate) type DreamerResidentRunFn = fn(
    &super::DreamerResidentConfig,
    usize,
    Option<&WriteDirectory>,
    Option<&Path>,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun>;

/// Continuous Dreamer run entry with crate-internal per-iteration optimizer-step accounting.
pub(crate) type DreamerContinuousResidentRunFn = fn(
    &super::DreamerResidentConfig,
    usize,
    Option<&WriteDirectory>,
    Option<&Path>,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<(
    Vec<f32>,
    Vec<String>,
    Vec<super::dreamer_continuous::OptimizerStepCounts>,
)>;

/// The Dreamer family's greedy checkpoint-eval entry monomorphized over one concrete env row:
/// `(config, policy checkpoint path, eval steps) → per-episode returns`. Like [`PpoResidentEvalFn`]
/// it takes no `num_envs`: the eval reconstructs its own lane count from the family's fixed eval
/// width.
///
/// Unlike [`DqnResidentRunFn`], this family's columns are a genuine PAIR. Resident Dreamer OWNS an
/// evaluation entry point (`wedge_algo::dreamer_eval_resident_discrete` calls
/// `super::dreamer::eval_dreamer_resident_admitted`, and its test pins it as that file's
/// one evaluation context), because its checkpoint is a combined RSSM + actor + critic and its
/// rollout is RECURRENT — it carries GRU state across steps, so it cannot borrow the
/// [`ResidentEvalFn`] column the way DQN's `PolicyNet` eval does.
///
/// The trailing sink follows [`ResidentEvalFn`]'s contract.
pub(crate) type DreamerResidentEvalFn = fn(
    &super::DreamerResidentConfig,
    &Path,
    usize,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>>;

/// The TD-MPC2 family's native run entry monomorphized over one concrete env row. It has
/// [`PpoResidentRunFn`]'s `(config, num_envs, ckpt, resume)` SHAPE — the lane count arrives as an
/// explicit argument because `num_envs` is root `[run]` configuration for this family — but stays a
/// SEPARATE alias because the config type differs: resident TD-MPC2 carries its own
/// [`super::TdMpc2ResidentConfig`] (the latent world model, the enumerated MPC planner, the
/// four-term window loss and the resident collector schedule), and the two are not interchangeable
/// fn pointers.
///
/// The trailing measurement sink follows [`ResidentRunFn`]'s contract, except that intervals close
/// on the evaluation cadence the returned curve uses rather than every iteration.
pub(crate) type TdMpc2ResidentRunFn = fn(
    &super::TdMpc2ResidentConfig,
    usize,
    Option<&WriteDirectory>,
    Option<&Path>,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun>;

/// The TD-MPC2 family's greedy PLANNED checkpoint-eval entry monomorphized over one concrete env
/// row: `(config, checkpoint path, eval steps) → per-episode returns`. Like [`PpoResidentEvalFn`]
/// it takes no `num_envs`: the eval reconstructs its own lane count from the family's fixed eval
/// width.
///
/// Like Dreamer's and unlike DQN's, this family's columns are a genuine PAIR, and for the same
/// mechanical reason: `wedge_algo::tdmpc2_eval_resident_discrete` calls the TD-MPC2-owned
/// `super::tdmpc2::eval_tdmpc2_resident_admitted`, whose checkpoint is a combined
/// `TdMpc2Nets` (latent model + Q-ensemble) and whose rollout PLANS each action by enumerating
/// `N_ACTIONS ^ plan_horizon` latent rollouts. It therefore cannot borrow the [`ResidentEvalFn`]
/// column DQN's `PolicyNet` argmax eval reuses — there is no policy head in the artefact at all.
///
/// The trailing sink follows [`ResidentEvalFn`]'s contract.
pub(crate) type TdMpc2ResidentEvalFn = fn(
    &super::TdMpc2ResidentConfig,
    &Path,
    usize,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>>;

/// One row of the typed resident DISCRETE env dispatch table: the `[train] env` selector, the
/// env type's own validated shape metadata, and each family's entry points
/// monomorphized over that concrete env type (necessary monomorphization is KEPT — each fn
/// pointer is a compile-time instantiation of the one generic body, not a dynamic trainer).
///
/// Growth rule: one column pair per family and one row per resident discrete env. The pairs are NOT
/// uniform, because each family's shape was derived from its own call graph rather than copied —
/// `dqn` contributes a single `dqn_run` (its checkpoint eval reloads the same `PolicyNet`
/// REINFORCE's does and routes into `reinforce_eval`), while `dreamer` and `tdmpc2` contribute
/// genuine pairs (their artefacts are combined recurrent/latent models no `PolicyNet` argmax
/// rollout can evaluate).
#[derive(Debug)]
pub(crate) struct ResidentDiscreteEnvEntry {
    /// The `[train] env` selector this row serves.
    pub(crate) name: &'static str,
    /// [`ResidentDiscreteEnv::OBS_DIM`] of the row's env type.
    pub(crate) obs_dim: usize,
    /// [`ResidentDiscreteEnv::N_ACTIONS`] of the row's env type.
    pub(crate) n_actions: usize,
    /// The reinforce family's native run entry (train + optional checkpoint/resume).
    pub(crate) reinforce_run: ResidentRunFn,
    /// The reinforce family's greedy checkpoint eval entry.
    pub(crate) reinforce_eval: ResidentEvalFn,
    /// The PPO family's native run entry (train + optional checkpoint/resume).
    pub(crate) ppo_run: PpoResidentRunFn,
    /// The PPO family's greedy checkpoint eval entry (the ACTOR half of the reloaded critic pair).
    pub(crate) ppo_eval: PpoResidentEvalFn,
    /// The SAC family's native run entry (train + optional checkpoint/resume of the whole learner).
    pub(crate) sac_run: SacResidentRunFn,
    /// The SAC family's greedy checkpoint eval entry (the ACTOR reloaded from `policy.safetensors`).
    pub(crate) sac_eval: SacResidentEvalFn,
    /// The DQN family's native run entry (train + optional checkpoint/resume). It has no eval
    /// sibling — see [`DqnResidentRunFn`] for why the family's checkpoint eval is `reinforce_eval`.
    pub(crate) dqn_run: DqnResidentRunFn,
    /// The Dreamer family's native run entry (train + optional checkpoint/resume of the RSSM,
    /// actor, critic and their three Adam moment records).
    pub(crate) dreamer_run: DreamerResidentRunFn,
    /// The Dreamer family's greedy RECURRENT checkpoint eval entry (the RSSM + actor reloaded from
    /// the combined `policy.safetensors`).
    pub(crate) dreamer_eval: DreamerResidentEvalFn,
    /// The TD-MPC2 family's native run entry (train + optional checkpoint/resume of the latent
    /// world model, the Q-ensemble and their shared Adam moments).
    pub(crate) tdmpc2_run: TdMpc2ResidentRunFn,
    /// The TD-MPC2 family's greedy PLANNED checkpoint eval entry (the latent model + Q-ensemble
    /// reloaded from the combined `policy.safetensors`, rolled through the enumerated MPC planner).
    pub(crate) tdmpc2_eval: TdMpc2ResidentEvalFn,
}

/// The ONE typed table mapping a `[train] env` name onto concrete resident discrete env types —
/// the discrete counterpart of `wedge_algo.rs`'s pixel/continuous match blocks, as DATA so every
/// family dispatches from the same rows. Exactly one production row exists because the
/// `gymnasium` crate ships exactly one discrete state-observation resident env (Flappy is
/// pixel-only); adding an env = one row here (+ a resident env in gymnasium), not a new trainer.
pub(crate) static RESIDENT_DISCRETE_ENVS: &[ResidentDiscreteEnvEntry] =
    &[ResidentDiscreteEnvEntry {
        name: "cartpole",
        obs_dim: WgpuResidentCartPole::OBS_DIM,
        n_actions: WgpuResidentCartPole::N_ACTIONS,
        reinforce_run: super::reinforce::run_reinforce_resident_admitted_on::<WgpuResidentCartPole>,
        reinforce_eval: super::reinforce::eval_resident_admitted_on::<WgpuResidentCartPole>,
        ppo_run: super::ppo::run_ppo_resident_admitted_on::<WgpuResidentCartPole>,
        ppo_eval: super::ppo::eval_ppo_resident_admitted_on::<WgpuResidentCartPole>,
        sac_run: super::sac::run_sac_resident_admitted_on::<WgpuResidentCartPole>,
        sac_eval: super::sac::eval_sac_resident_admitted_on::<WgpuResidentCartPole>,
        dqn_run: super::dqn::run_dqn_resident_admitted_on::<WgpuResidentCartPole>,
        dreamer_run: super::dreamer::run_dreamer_resident_admitted_on::<WgpuResidentCartPole>,
        dreamer_eval: super::dreamer::eval_dreamer_resident_admitted_on::<WgpuResidentCartPole>,
        tdmpc2_run: super::tdmpc2::run_tdmpc2_resident_admitted_on::<WgpuResidentCartPole>,
        tdmpc2_eval: super::tdmpc2::eval_tdmpc2_resident_admitted_on::<WgpuResidentCartPole>,
    }];

/// The `[train] env` selector behind every family's env-less DISCRETE resident entry points. Those
/// entries take no env selection and stay fixed to the one discrete state env the registry admits
/// for each resident discrete cell; they still route through [`RESIDENT_DISCRETE_ENVS`], so the
/// table, not a hardwired constructor, is each family's single discrete dispatch source. One
/// constant for all six families, so they cannot disagree on it, and
/// `one_constructor_per_admitted_resident_cell` keeps it equal to the table's only row and to the
/// registry's admitted discrete state cells. (The CONTINUOUS and PIXEL faces take their env as a
/// type parameter resolved from `[train] env` through their own tables.)
pub(crate) const RESIDENT_DISCRETE_ENV: &str = "cartpole";

/// Resolve a `[train] env` selector against [`RESIDENT_DISCRETE_ENVS`]. Unknown selectors are
/// refused through the shared [`unknown_resident_selector`] with the table-generated roster, never
/// a silent fallback. This tier is the one that describes each row with its validated shape
/// metadata — the roster reads `cartpole (obs 4, actions 2)` — because those two consts are what a
/// misrouted discrete trainer would have got wrong.
pub(crate) fn resident_discrete_env(
    name: &str,
) -> crate::Result<&'static ResidentDiscreteEnvEntry> {
    RESIDENT_DISCRETE_ENVS
        .iter()
        .find(|entry| entry.name == name)
        .ok_or_else(|| {
            unknown_resident_selector(
                name,
                "discrete state",
                "resident-discrete",
                RESIDENT_DISCRETE_ENVS.iter().map(|entry| {
                    format!(
                        "{} (obs {}, actions {})",
                        entry.name, entry.obs_dim, entry.n_actions
                    )
                }),
            )
        })
}

/// Lanes whose observations an overlay snapshot hands to the browser callback.
const OVERLAY_SNAPSHOT_LANES: usize = 64;

/// The first [`OVERLAY_SNAPSHOT_LANES`] rows of a `[n, dim]` observation tensor, read to the host
/// row-major for the browser overlay. An extra read that samples no RNG and feeds no training.
pub(crate) async fn overlay_snapshot(
    obs: Tensor<2>,
    errors: ResidentErrors,
    mode: ExecMode,
) -> crate::Result<Vec<f32>> {
    let [n, dim] = obs.dims();
    let lanes = n.min(OVERLAY_SNAPSHOT_LANES);
    let snapshot = obs
        .slice([0..lanes, 0..dim])
        .into_data_async()
        .await
        .map_err(|error| errors.backend(mode, "overlay snapshot read failed", error))?
        .try_to_vec::<f32>()
        .map_err(|error| {
            errors.component_with(mode, "overlay snapshot conversion failed", error)
        })?;
    if snapshot.len() != lanes * dim {
        return Err(errors.component(mode, "overlay snapshot has an unexpected width"));
    }
    Ok(snapshot)
}

/// A resident DISCRETE env's CURRENT packed `[N, E::OBS_DIM]` observation, leased and bridged —
/// the [`super::resident_obs`] sibling for envs reached through [`ResidentDiscreteEnv`].
pub(crate) fn resident_discrete_obs<E: ResidentDiscreteEnv>(
    env: &E,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<2>> {
    super::bridge_obs_dim(
        env.obs_packed_buffer().map_err(super::bridge_error)?,
        n,
        E::OBS_DIM,
        device,
    )
}

/// The async greedy evaluation behind the discrete SAC and DQN adapters: the mean
/// completed-episode return of a greedy `policy` rollout in a fresh `E`. The env is built and
/// reset device-only, every step takes the unchecked door, and rewards and first-flags come back
/// in one read at the end, so the rollout performs no other host read and runs on wasm.
pub(crate) async fn greedy_mean_return<E: ResidentDiscreteExt>(
    policy: &PolicyNet,
    n: usize,
    steps: usize,
    seed: u64,
    errors: ResidentErrors,
    mode: ExecMode,
) -> crate::Result<f32> {
    let mut env = E::build(n, seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    reset_discrete_env(&mut env)?;
    let mut reward_handles: Vec<Handle> = Vec::with_capacity(steps);
    let mut first_handles: Vec<Handle> = Vec::with_capacity(steps);
    for _ in 0..steps {
        let obs = resident_discrete_obs(&env, n, &env_device)?;
        let action = action_scores::<E>(policy.forward(obs), n)?.argmax(1);
        // SAFETY: a greedy `argmax` over `[n, N_ACTIONS]` scores (checked above) lies in
        // `[0, N_ACTIONS)`; this thread built both `action` and `env`.
        let step = unsafe { step_discrete_in_range(&mut env, &action) }?;
        reward_handles.push(wedge::step_reward_handle(&step)?);
        first_handles.push(wedge::step_first_handle(&step)?);
    }
    let EpisodeColumns { rewards, first } = errors
        .read_episode_columns(
            &client,
            mode,
            EpisodeColumnRequest {
                eval: "discrete",
                reward_handles,
                first_handles,
                lanes: n,
                steps,
            },
        )
        .await?;
    Ok(wedge::mean_or_zero(&wedge::episode_returns_from(
        &rewards, &first, n, steps,
    )))
}

/// Greedy rollout of `policy` (argmax, no exploration) for `steps` in a FRESH resident env of
/// type `E`; returns each COMPLETED episode's return (a never-terminating lane contributes its
/// full window, so a solved policy reads ~`steps`). This is the discrete greedy rollout. Each
/// step takes the unchecked door, and the reward and first-flag columns are read back in one
/// batched read per `MEASURED_READ_STEPS` steps, so the rollout never waits on the device per
/// step.
///
/// A `Some` sink measures every lane's greedy action over the WHOLE rollout (including
/// lanes and episodes past the returns a managed caller keeps) and pushes exactly one
/// `action.smoothness` event plus the per-episode records aligned with the returned episodes
/// ([`super::finish_resident_eval_measurements`]). The measured path retains the argmax tensors
/// and reads them back with each batch of columns; `None` retains nothing and adds no read.
pub(crate) fn greedy_episode_returns_on<E: ResidentDiscreteExt>(
    policy: &PolicyNet,
    n: usize,
    steps: usize,
    seed: u64,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    let mut measurements = measurement_events
        .as_ref()
        .map(|_| super::resident_eval_measurements(n, None))
        .transpose()?;
    let mut env = E::build(n, seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    reset_discrete_env(&mut env)?;
    let mut columns = BatchedEpisodeColumns::new(&client, "discrete", n, steps);
    let mut pending: Vec<Tensor<2, Int>> = Vec::new();
    for t in 0..steps {
        let obs = resident_discrete_obs(&env, n, &env_device)?;
        let action = action_scores::<E>(policy.forward(obs), n)?.argmax(1);
        // SAFETY: an `argmax` over `[n, N_ACTIONS]` scores (checked above) lies in
        // `[0, N_ACTIONS)`, and this thread built both `action` and `env`.
        let step = unsafe { step_discrete_in_range(&mut env, &action) }?;
        if measurements.is_some() {
            pending.push(action);
        }
        if columns.push(&step, t + 1 == steps)?
            && let Some(measurements) = measurements.as_mut()
        {
            record_greedy_discrete_actions::<E>(measurements, &mut pending, columns.first(), n)?;
        }
    }
    if let (Some(measurements), Some(events)) = (measurements, measurement_events) {
        super::finish_resident_eval_measurements(measurements, events)?;
    }
    Ok(columns.returns())
}

/// Pass `[n, N_ACTIONS]` action scores through unchanged after checking their shape, so an
/// `argmax` over them (greedy, Gumbel-max or ε-greedy) is an in-range action for
/// [`step_discrete_in_range`].
pub(crate) fn action_scores<E: ResidentDiscreteEnv>(
    scores: Tensor<2>,
    n: usize,
) -> crate::Result<Tensor<2>> {
    let dims = scores.dims();
    if dims != [n, E::N_ACTIONS] {
        return Err(crate::OniroError::Component(format!(
            "resident discrete step: action scores {dims:?} are not [{n}, {}]",
            E::N_ACTIONS
        )));
    }
    Ok(scores)
}

/// Read back the pending `[n, 1]` greedy argmax tensors of [`greedy_episode_returns_on`] in
/// one stacked read and record them against the matching (already read) trailing first-flag rows.
fn record_greedy_discrete_actions<E: ResidentDiscreteEnv>(
    measurements: &mut ActionMeasurements,
    pending: &mut Vec<Tensor<2, Int>>,
    first: &[Vec<u32>],
    n: usize,
) -> crate::Result<()> {
    let steps = pending.len();
    if steps == 0 {
        return Ok(());
    }
    let flat = backend::host_vec::<i32, _, _>(
        Tensor::stack::<3>(mem::take(pending), 0),
        "resident discrete evaluation measured action",
    )?;
    let actions: Vec<Vec<i32>> = flat.chunks(n).map(<[i32]>::to_vec).collect();
    super::record_resident_discrete_action_grid(
        "discrete evaluation",
        measurements,
        &actions,
        &first[first.len() - steps..],
        steps,
        n,
        E::N_ACTIONS,
    )
}

// ---- Resident-PIXEL env dispatch: the ONE place a `[train] env` name is mapped onto a
// concrete `gymnasium::envs::ResidentPixelEnv` to monomorphize the generic pixel trainers. The
// registry already validated the env is resident-pixel-capable, so an unresolved selector here is
// defensive. Add an env = one ROW (+ an ENVS row + a resident env in gymnasium), never a new arm in
// a family's entry point.

/// One row of the typed resident PIXEL env dispatch table: the `[train] env` selector plus the two
/// pixel families' entry points monomorphized over that concrete env type (necessary
/// monomorphization is KEPT — each fn pointer is a compile-time instantiation of the one generic
/// body, not a dynamic trainer).
///
/// The columns are NOT a per-family pair the way [`ResidentDiscreteEnvEntry`]'s mostly are. The
/// pixel tier has exactly one evaluator: `wedge_algo::policy_eval` sends BOTH `reinforce` and `dqn`
/// checkpoint evals into `super::pixel::eval_pixel_resident_admitted`, because both families
/// checkpoint the same `PixelNet` and evaluate it with the same greedy conv rollout. So the row
/// carries two run columns and ONE shared [`Self::eval`], mirroring the discrete table's decision
/// to route `dqn`'s eval into `reinforce_eval` rather than mint an unreachable second column.
///
/// The row's one shape column is [`Self::obs_layout`], the stacked observation a run records as its
/// `obs_layout_fingerprint`. There are no raw `RENDER_C`/`RENDER_H`/`RENDER_W`/`FRAME_STACK`/
/// `N_ACTIONS` columns: each generic trainer revalidates its own env's render shape through
/// `pixel::validate_pixel_reinforce_config::<E>` before allocating, and this tier's refusal names
/// its rows by selector alone.
#[derive(Debug)]
pub(crate) struct ResidentPixelEnvEntry {
    /// The `[train] env` selector this row serves.
    pub(crate) name: &'static str,
    /// The reinforce family's native pixel run entry (train + optional checkpoint/resume).
    pub(crate) reinforce_run: ResidentRunFn,
    /// The DQN family's native pixel run entry (train + optional checkpoint/resume).
    pub(crate) dqn_run: DqnResidentRunFn,
    /// The greedy conv checkpoint-eval entry SHARED by both pixel families — see the type doc.
    pub(crate) eval: ResidentEvalFn,
    /// The stacked observation the trainers see (`super::pixel::obs_layout`).
    pub(crate) obs_layout: fn() -> crate::Result<ObsLayout>,
}

/// The ONE typed table mapping a `[train] env` name onto concrete resident PIXEL env types.
/// Two production rows, because the `gymnasium` crate ships two envs that render on-device.
/// Row ORDER is the roster order of the refusal in [`resident_pixel_env`].
pub(crate) static RESIDENT_PIXEL_ENVS: &[ResidentPixelEnvEntry] = &[
    ResidentPixelEnvEntry {
        name: "cartpole",
        reinforce_run: super::pixel::run_reinforce_resident_pixel_admitted::<WgpuResidentCartPole>,
        dqn_run: super::pixel::run_dqn_resident_pixel_admitted::<WgpuResidentCartPole>,
        eval: super::pixel::eval_pixel_resident_admitted::<WgpuResidentCartPole>,
        obs_layout: super::pixel::obs_layout::<WgpuResidentCartPole>,
    },
    ResidentPixelEnvEntry {
        name: "flappy",
        reinforce_run: super::pixel::run_reinforce_resident_pixel_admitted::<WgpuResidentFlappy>,
        dqn_run: super::pixel::run_dqn_resident_pixel_admitted::<WgpuResidentFlappy>,
        eval: super::pixel::eval_pixel_resident_admitted::<WgpuResidentFlappy>,
        obs_layout: super::pixel::obs_layout::<WgpuResidentFlappy>,
    },
];

/// Resolve a `[train] env` selector against [`RESIDENT_PIXEL_ENVS`], refusing an unknown one with
/// the table-generated roster.
pub(crate) fn resident_pixel_env(name: &str) -> crate::Result<&'static ResidentPixelEnvEntry> {
    RESIDENT_PIXEL_ENVS
        .iter()
        .find(|entry| entry.name == name)
        .ok_or_else(|| {
            unknown_resident_selector(
                name,
                "pixel",
                "resident-pixel",
                RESIDENT_PIXEL_ENVS
                    .iter()
                    .map(|entry| entry.name.to_string()),
            )
        })
}

// ---- Resident-CONTINUOUS env dispatch: the ONE place a `[train] env` name is mapped onto
// a concrete `gymnasium::envs::ResidentContinuousEnv` to monomorphize the generic continuous
// resident trainers (SAC / PPO / Dreamer / TD-MPC2). The registry already validated the env has a
// resident state env, so an unresolved selector here is defensive. Add an env = one ROW (+ flip the
// ENVS `resident_state` row + add a resident env in gymnasium).

/// The TD-MPC2 family's CONTINUOUS run entry monomorphized over one concrete env row. It has
/// [`PpoResidentRunFn`]'s `(config, num_envs, ckpt, resume, sink)` SHAPE, and stays a SEPARATE
/// alias from the discrete [`TdMpc2ResidentRunFn`] for the same reason every other pair in this
/// module is separate: the config type differs. The continuous face carries
/// [`super::TdMpc2ResidentContinuousConfig`] (a Gaussian policy prior and the MPPI planner) where
/// the discrete face carries `TdMpc2ResidentConfig` (enumerated planning), and the two are not
/// interchangeable fn pointers.
///
/// The trailing measurement sink follows [`ResidentRunFn`]'s contract, except that intervals close
/// on the evaluation cadence the returned curve uses rather than every iteration.
pub(crate) type TdMpc2ResidentContinuousRunFn = fn(
    &super::TdMpc2ResidentContinuousConfig,
    usize,
    Option<&WriteDirectory>,
    Option<&Path>,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun>;

/// The TD-MPC2 family's CONTINUOUS greedy PLANNED checkpoint-eval entry monomorphized over one
/// concrete env row: `(config, checkpoint DIRECTORY, eval steps) → per-episode returns`.
///
/// The middle argument is this crate's one eval entry that takes the checkpoint DIRECTORY rather
/// than a `policy.safetensors` path — the continuous TD-MPC2 artefact is a multi-file record the
/// callee assembles itself; normalizing it would change a checkpoint layout.
///
/// The trailing sink follows [`ResidentEvalFn`]'s contract.
pub(crate) type TdMpc2ResidentContinuousEvalFn = fn(
    &super::TdMpc2ResidentContinuousConfig,
    &Path,
    usize,
    Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>>;

/// One row of the typed resident CONTINUOUS env dispatch table: the `[train] env` selector and the
/// four continuous families' entry points monomorphized over that concrete env type.
///
/// A SEPARATE type from [`ResidentPixelEnvEntry`] rather than one union-shaped row for both
/// non-discrete tiers, for three independent reasons: the env universes are disjoint
/// (`cartpole`/`flappy` render pixels, `pendulum`/`mountaincarcontinuous`/`pointmass` emit packed
/// state), and the env traits are disjoint (`ResidentPixelEnv` versus `ResidentContinuousEnv`, so no
/// one type could fill both column sets). A merged row would be eight unusable columns wide on every
/// pixel env and three on every continuous one.
///
/// All four families contribute a genuine run/eval PAIR here — unlike the discrete tier, where
/// `dqn` borrows `reinforce`'s eval — because each continuous checkpoint needs its own reload:
/// SAC's and PPO's squashed Gaussian actors, Dreamer's recurrent RSSM-plus-actor, and TD-MPC2's
/// latent model rolled through MPPI.
#[derive(Debug)]
pub(crate) struct ResidentContinuousEnvEntry {
    /// The `[train] env` selector this row serves.
    pub(crate) name: &'static str,
    /// The SAC family's continuous run entry (train + optional checkpoint/resume).
    pub(crate) sac_run: SacResidentRunFn,
    /// The SAC family's continuous greedy checkpoint eval entry.
    pub(crate) sac_eval: SacResidentEvalFn,
    /// The PPO family's continuous run entry (train + optional checkpoint/resume).
    pub(crate) ppo_run: PpoResidentRunFn,
    /// The PPO family's continuous greedy checkpoint eval entry.
    pub(crate) ppo_eval: PpoResidentEvalFn,
    /// The Dreamer family's continuous run entry (train + optional checkpoint/resume).
    pub(crate) dreamer_run: DreamerContinuousResidentRunFn,
    /// The Dreamer family's continuous greedy RECURRENT checkpoint eval entry.
    pub(crate) dreamer_eval: DreamerResidentEvalFn,
    /// The TD-MPC2 family's continuous run entry (train + optional checkpoint/resume).
    pub(crate) tdmpc2_run: TdMpc2ResidentContinuousRunFn,
    /// The TD-MPC2 family's continuous greedy PLANNED checkpoint eval entry (takes the checkpoint
    /// DIRECTORY — see [`TdMpc2ResidentContinuousEvalFn`]).
    pub(crate) tdmpc2_eval: TdMpc2ResidentContinuousEvalFn,
}

/// The ONE typed table mapping a `[train] env` name onto concrete resident CONTINUOUS env types.
/// Row ORDER is the roster order of the refusal in [`resident_continuous_env`].
pub(crate) static RESIDENT_CONTINUOUS_ENVS: &[ResidentContinuousEnvEntry] = &[
    ResidentContinuousEnvEntry {
        name: "pendulum",
        sac_run: super::sac::run_sac_resident_continuous_admitted::<WgpuResidentPendulum>,
        sac_eval: super::sac::eval_sac_resident_continuous_admitted::<WgpuResidentPendulum>,
        ppo_run: super::ppo::run_ppo_resident_continuous_admitted::<WgpuResidentPendulum>,
        ppo_eval: super::ppo::eval_ppo_resident_continuous_admitted::<WgpuResidentPendulum>,
        dreamer_run: super::dreamer_continuous::run_dreamer_resident_continuous_admitted::<
            WgpuResidentPendulum,
        >,
        dreamer_eval: super::dreamer_continuous::eval_dreamer_resident_continuous_admitted::<
            WgpuResidentPendulum,
        >,
        tdmpc2_run: super::tdmpc2_continuous::run_tdmpc2_resident_continuous_admitted::<
            WgpuResidentPendulum,
        >,
        tdmpc2_eval: super::tdmpc2_continuous::eval_tdmpc2_resident_continuous_admitted::<
            WgpuResidentPendulum,
        >,
    },
    ResidentContinuousEnvEntry {
        name: "mountaincarcontinuous",
        sac_run: super::sac::run_sac_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >,
        sac_eval: super::sac::eval_sac_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >,
        ppo_run: super::ppo::run_ppo_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >,
        ppo_eval: super::ppo::eval_ppo_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >,
        dreamer_run: super::dreamer_continuous::run_dreamer_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >,
        dreamer_eval: super::dreamer_continuous::eval_dreamer_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >,
        tdmpc2_run: super::tdmpc2_continuous::run_tdmpc2_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >,
        tdmpc2_eval: super::tdmpc2_continuous::eval_tdmpc2_resident_continuous_admitted::<
            WgpuResidentMountainCarContinuous,
        >,
    },
    // The THIRD continuous row, and the first with `ACT_DIM > 1` (2-dim thrust with
    // per-dimension-differing bounds) — the row that keeps the families' `E::ACT_DIM`
    // generalization meaningful. Native resident tier ONLY: pointmass deliberately has no
    // resident-BROWSER cell (see the families' `BrowserCaps::resident_cells`).
    ResidentContinuousEnvEntry {
        name: "pointmass",
        sac_run: super::sac::run_sac_resident_continuous_admitted::<WgpuResidentPointMass>,
        sac_eval: super::sac::eval_sac_resident_continuous_admitted::<WgpuResidentPointMass>,
        ppo_run: super::ppo::run_ppo_resident_continuous_admitted::<WgpuResidentPointMass>,
        ppo_eval: super::ppo::eval_ppo_resident_continuous_admitted::<WgpuResidentPointMass>,
        dreamer_run: super::dreamer_continuous::run_dreamer_resident_continuous_admitted::<
            WgpuResidentPointMass,
        >,
        dreamer_eval: super::dreamer_continuous::eval_dreamer_resident_continuous_admitted::<
            WgpuResidentPointMass,
        >,
        tdmpc2_run: super::tdmpc2_continuous::run_tdmpc2_resident_continuous_admitted::<
            WgpuResidentPointMass,
        >,
        tdmpc2_eval: super::tdmpc2_continuous::eval_tdmpc2_resident_continuous_admitted::<
            WgpuResidentPointMass,
        >,
    },
];

/// Resolve a `[train] env` selector against [`RESIDENT_CONTINUOUS_ENVS`], refusing an unknown one
/// with the table-generated roster.
pub(crate) fn resident_continuous_env(
    name: &str,
) -> crate::Result<&'static ResidentContinuousEnvEntry> {
    RESIDENT_CONTINUOUS_ENVS
        .iter()
        .find(|entry| entry.name == name)
        .ok_or_else(|| {
            unknown_resident_selector(
                name,
                "continuous state",
                "resident-continuous",
                RESIDENT_CONTINUOUS_ENVS
                    .iter()
                    .map(|entry| entry.name.to_string()),
            )
        })
}

#[cfg(test)]
mod tests;
