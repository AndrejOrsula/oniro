use crate::toolkit::backend::Device;
use burn::backend::DispatchDevice;
use burn::backend::wgpu::{CubeTensor, Wgpu};
use burn::tensor::{DType, Distribution, Int, Shape, Tensor};
use cubecl::client::Client;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuDevice;
#[cfg(test)]
use gymnasium::envs::WgpuResidentCartPole;
use gymnasium::envs::{DeviceStep, ResidentContinuousEnv, ResidentPixelEnv};
use gymnasium::{CubeClWgpuBuffer, DeviceDType, GymnasiumError};

use crate::toolkit::backend;
#[cfg(test)]
use crate::webgpu;
#[cfg(test)]
use crate::webgpu::tests;

#[cfg(test)]
pub(super) const OBS_DIM: usize = WgpuResidentCartPole::OBS_DIM;

/// A rejected device lease (mismatched shape / dtype / device selector, or a byte extent that does
/// not match its declared metadata) is a BACKEND ADAPTER fault: the transport seam between
/// gymnasium's resident environments and Burn refused to move a buffer, before any kernel ran.
#[expect(
    clippy::needless_pass_by_value,
    reason = "a `map_err` adapter receives the error by value"
)]
#[must_use]
pub(super) fn bridge_error(error: GymnasiumError) -> crate::OniroError {
    crate::OniroError::BackendAdapter(format!("resident device bridge: {error}"))
}

/// Classify a fallible operation executed inside a resident collection boundary.
#[must_use]
pub(super) fn collect_error(error: crate::OniroError) -> crate::OniroError {
    error.at_phase(crate::TrainerPhase::Collect)
}

pub(super) fn collect_result<T>(result: crate::Result<T>) -> crate::Result<T> {
    result.map_err(collect_error)
}

/// Classify a fallible operation executed inside a resident learner update boundary.
#[must_use]
pub(super) fn update_error(error: crate::OniroError) -> crate::OniroError {
    error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner)
}

pub(super) fn update_result<T>(result: crate::Result<T>) -> crate::Result<T> {
    result.map_err(update_error)
}

/// The wgpu selector behind the wedge's Burn device, [`crate::toolkit::backend::device`].
///
/// Burn 0.22 names devices at run time, so the selector is read out of the dispatch device rather
/// than being the device type itself. The `wedge` feature implies `gpu`, whose training device is
/// always a wgpu one (the native default selector, or the `Existing` selector `webgpu::try_init`
/// publishes on wasm); any other device is refused as an adapter fault instead of letting a
/// resident env and the Burn tensors land on different runtimes.
pub(super) fn burn_wgpu_device() -> crate::Result<WgpuDevice> {
    let device = backend::device().without_autodiff();
    match device.as_dispatch() {
        DispatchDevice::Cube(cubecl::Device::Wgpu(selector)) => Ok(selector.clone()),
        other => Err(crate::OniroError::BackendAdapter(format!(
            "resident device bridge: the wedge needs a wgpu Burn device, not {other:?}"
        ))),
    }
}

/// The CubeCL client serving a wgpu selector. CubeCL 0.11 keeps its `Runtime` trait out of its
/// public API, so the client comes from the runtime-erased [`cubecl::Device`], whose `client`
/// resolves a wgpu selector through `<WgpuRuntime>::client`: the same per-selector server that
/// every resident env and Burn tensor on that selector uses.
#[must_use]
pub(crate) fn wgpu_client(device: &WgpuDevice) -> Client {
    cubecl::Device::Wgpu(device.clone()).client()
}

/// Build a resident pixel environment on the same selector as every Burn tensor in this process.
pub(super) fn build_pixel_env<E: ResidentPixelEnv>(num_envs: usize, seed: u64) -> crate::Result<E> {
    E::try_new_on(num_envs, seed, burn_wgpu_device()?).map_err(bridge_error)
}

/// Build a resident continuous environment on the same selector as every Burn tensor in this
/// process. This is load-bearing on wasm, where WebGPU setup publishes an `Existing` selector.
pub(super) fn build_continuous_env<E: ResidentContinuousEnv>(
    num_envs: usize,
    seed: u64,
) -> crate::Result<E> {
    E::try_new_on(num_envs, seed, burn_wgpu_device()?).map_err(bridge_error)
}

/// The bridge refusal message for the test oracles, whose signatures cannot carry an error. Every
/// lease they bridge is minted from the env they just constructed, on that env's own device, so a
/// refusal there is a wedge bug rather than a runtime condition a caller could handle. Trainers and
/// evaluations return the error instead.
#[cfg(test)]
pub(super) const BRIDGE_INVARIANT: &str =
    "a resident env's own lease must match that env's own metadata";

/// The one place a typed resident lease becomes a Burn inner tensor.
///
/// Two checks happen here. First the lease is
/// CHECKED against `device` — the env's own selector, read once per collector — so a lease minted
/// on a different WGPU device is refused instead of being handed to the wrong runtime client.
/// Second the runtime client is acquired from that same selector rather than a hardcoded
/// `WgpuDevice::default()`, so an env constructed via `try_new_on(non-default-device)` bridges onto
/// the device it actually lives on. Still zero-copy: the same wgpu buffer moves through
/// `into_handle` (cubecl-core unifies at 0.11, so gymnasium's `Handle` IS Burn's).
///
/// SCOPE — this holds for the ENV→BURN direction only (observations, renders, and the reward /
/// terminated / first signals), which is what this function serves. The BURN→ENV direction (the
/// action handle) still assumes the DEFAULT device, because every Burn tensor the wedge builds is
/// allocated on `crate::toolkit::backend::device()`. Native builds use the default selector; wasm
/// resident builds use the `WgpuDeviceKind::Existing` selector published by `webgpu::try_init`.
/// [`action_lease`] enforces equality in every build mode before its unsafe conversion.
///
/// `lease_dtype` is the ELEMENT REPRESENTATION gymnasium declares; `tensor_dtype` is how Burn is
/// asked to read those same bytes. They differ for the 0/1 flag channels, which gymnasium declares
/// `u32` and the wedge reads as `i32` (a bit-identical reinterpretation of a 0/1 word).
pub(super) fn bridge_lease<const D: usize>(
    buffer: CubeClWgpuBuffer,
    shape: [usize; D],
    lease_dtype: DeviceDType,
    device: &WgpuDevice,
    tensor_dtype: DType,
) -> crate::Result<CubeTensor> {
    buffer
        .expect(&shape, lease_dtype, device)
        .map_err(bridge_error)?;
    // `expect` above already proved `buffer.device() == device`, so use the caller's selector.
    let device = cubecl::Device::Wgpu(device.clone());
    let client = device.client();
    Ok(CubeTensor::new_contiguous(
        client,
        device,
        Shape::from(shape),
        buffer.into_handle(),
        tensor_dtype,
    ))
}

/// Mint a typed lease over a raw CubeCL handle, the single producer adapter for the one direction
/// oniro still hands gymnasium a bare `Handle`.
///
/// This function is SAFE but its `unsafe` core is not: a `Handle` carries no runtime or device
/// identity, so labelling one with the wrong selector can make a later provider kernel bind foreign
/// memory. The obligation is therefore pushed onto the caller and discharged at each call site.
///
/// # Caller contract
///
/// `handle` MUST have been produced by `wgpu_client(device)` — the same runtime client
/// whose selector is `device`. Half of that claim is checked here in every build mode:
/// [`ensure_action_device_is_the_burn_device`] refuses any `device` that is not the wedge's Burn
/// selector BEFORE the conversion. The residual trust is handle PROVENANCE only — that `handle` is the
/// primitive of a `Tensor<_>` this crate built — which each call site's SAFETY note
/// discharges. The byte extent against `shape`/`dtype` is checked by `try_from_handle` itself.
pub(super) fn action_lease(
    handle: Handle,
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: &WgpuDevice,
) -> crate::Result<CubeClWgpuBuffer> {
    ensure_action_device_is_the_burn_device(device)?;
    // SAFETY: the check above proved `device` IS the wedge's own default Burn device, and the
    // caller guarantees `handle` came from a Burn tensor this crate built — i.e. from
    // `wgpu_client(&toolkit::backend::device())`, the client whose selector `device` was
    // just proven to be. See the "Caller contract" and the proof at each call site.
    unsafe { CubeClWgpuBuffer::try_from_handle(handle, shape, dtype, device.clone()) }
        .map_err(bridge_error)
}

/// The wedge's Burn tensors and environments all live on one wgpu selector.
///
/// `crate::toolkit::backend::device()` chooses the native default or the wasm initialized selector,
/// and the construction helpers above pass that same value to gymnasium. A foreign-device env would
/// otherwise receive a Burn handle labelled with its selector.
///
/// This check runs in all build modes before [`action_lease`]'s unsafe conversion, and a mismatch
/// returns a typed [`crate::OniroError::BackendAdapter`] refusal. Cost per call: building the
/// Burn device and reading its selector (no device or adapter query) plus one derived struct
/// compare; the message allocates on the mismatch path only.
pub(super) fn ensure_action_device_is_the_burn_device(device: &WgpuDevice) -> crate::Result<()> {
    let burn_device = burn_wgpu_device()?;
    if *device == burn_device {
        return Ok(());
    }
    Err(crate::OniroError::BackendAdapter(format!(
        "resident device bridge: the wedge builds its action tensors on wgpu device \
         ({burn_device:?}), so it cannot drive a resident env on {device:?}"
    )))
}

/// Typed `[N]` `u32` discrete-action step of a resident pixel-capable env, through its checked
/// door.
#[cfg(test)]
pub(super) fn step_discrete<E: ResidentPixelEnv>(
    env: &mut E,
    action: Handle,
) -> crate::Result<DeviceStep> {
    // SAFETY (the `action_lease` contract): `action` is the primitive of a `Tensor<_>`
    // this crate just built, i.e. allocated by `wgpu_client(&toolkit::backend::device())`
    // — which `action_lease` itself pins to `device` by refusing any non-default selector before
    // its unsafe conversion, in every build mode.
    let lease = action_lease(action, vec![env.num_envs()], DeviceDType::U32, env.device())?;
    env.step_device(lease).map_err(bridge_error)
}

/// Typed `[N, ACT_DIM]` `f32` continuous-action step of a resident continuous env, through its
/// checked door.
#[cfg(test)]
pub(super) fn step_continuous<E: ResidentContinuousEnv>(
    env: &mut E,
    action: Handle,
) -> crate::Result<DeviceStep> {
    // SAFETY (the `action_lease` contract): as in `step_discrete` — `action` is a Burn tensor
    // primitive from this crate's default-device client, which `action_lease` pins to `device`
    // by its own always-on check.
    let lease = action_lease(
        action,
        vec![env.num_envs(), E::ACT_DIM],
        DeviceDType::F32,
        env.device(),
    )?;
    env.step_device(lease).map_err(bridge_error)
}

/// Bridge a resident obs lease (`[N, OBS_DIM]` f32, device) into a Burn inner tensor — zero-copy
/// (the same wgpu buffer, per the cubecl↔Burn bridge; cubecl-core unifies at 0.11), after checking
/// the lease against the ENV's device selector. See [`bridge_lease`].
#[cfg(test)]
pub(super) fn bridge_obs(
    buffer: CubeClWgpuBuffer,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<2>> {
    Ok(Tensor::from_primitive::<Wgpu>(bridge_lease(
        buffer,
        [n, OBS_DIM],
        DeviceDType::F32,
        device,
        DType::F32,
    )?))
}

/// On-device categorical sample from policy `logits [n, k]` via the Gumbel-max trick:
/// `argmax(logits + Gumbel(0,1))`, returning `[n, 1]` Int action indices. Equivalent to sampling
/// from `softmax(logits)` but entirely on-device (no host round-trip) — the exploration primitive
/// shared by the resident policy-gradient / actor collectors.
#[must_use]
pub(super) fn gumbel_max_sample(logits: Tensor<2>, device: &Device) -> Tensor<2, Int> {
    let [n, k] = logits.dims();
    let u = Tensor::<2>::random([n, k], Distribution::Uniform(1e-9, 1.0), device);
    (logits + gumbel_noise(u)).argmax(1)
}

/// Gumbel(0, 1) noise `-ln(-ln u)` from uniform draws `u`. A draw that rounds up to exactly 1.0
/// would give `+inf` and force that action, so `u` is clamped to the largest f32 below 1; every
/// draw already below 1 keeps its exact noise.
#[must_use]
fn gumbel_noise(u: Tensor<2>) -> Tensor<2> {
    u.clamp_max(1.0 - f32::EPSILON / 2.0)
        .log()
        .neg()
        .log()
        .neg()
}

/// Resident CartPole's packed `[N, OBS_DIM]` STATE observation, leased and bridged.
#[cfg(test)]
pub(super) fn cartpole_obs(
    env: &WgpuResidentCartPole,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<2>> {
    bridge_obs(env.obs_packed_buffer().map_err(bridge_error)?, n, device)
}

/// A resident continuous env's per-dimension `(low, high)` action box, the action-smoothness
/// measurement bounds.
#[must_use]
pub(super) fn action_bounds<E: ResidentContinuousEnv>() -> Vec<(f32, f32)> {
    E::ACTION_LOW_PER_DIM
        .iter()
        .copied()
        .zip(E::ACTION_HIGH_PER_DIM.iter().copied())
        .collect()
}

/// A resident continuous env's packed `[N, dim]` observation, leased and bridged.
pub(super) fn resident_obs<E: ResidentContinuousEnv>(
    env: &E,
    n: usize,
    dim: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<2>> {
    bridge_obs_dim(
        env.obs_packed_buffer().map_err(bridge_error)?,
        n,
        dim,
        device,
    )
}

/// A resident continuous transition's post-step `[N, dim]` observation, bridged. It holds the
/// values a fresh observation lease of the stepped env packs.
pub(super) fn step_obs(
    step: &DeviceStep,
    n: usize,
    dim: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<2>> {
    bridge_obs_dim(
        step.observation_buffer().map_err(bridge_error)?,
        n,
        dim,
        device,
    )
}

/// The `[N]` f32 reward of a resident transition, bridged against the env's device.
pub(super) fn step_reward(
    step: &DeviceStep,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<1>> {
    bridge_f1(step.reward_buffer().map_err(bridge_error)?, n, device)
}

/// The `[N]` termination flags of a resident transition, bridged against the env's device.
pub(super) fn step_terminated(
    step: &DeviceStep,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<1, Int>> {
    bridge_i1(step.terminated_buffer().map_err(bridge_error)?, n, device)
}

/// The `[N]` TRUNCATION flags of a resident transition, bridged against the env's device.
///
/// Continuous envs expose truncation separately because their device kernels enforce the episode
/// cap. Discrete residents can use `done = terminated`: CartPole's 500-step cap is in the host
/// `TimeLimit` wrapper, so its resident flag marks only a pole drop. Pendulum has no terminal state,
/// so it sets `terminated` to zero and reports every boundary as truncated. MountainCarContinuous
/// distinguishes a goal terminal from a time-limit truncation for each lane.
///
/// A capped transition still has a valid next observation; the kernel resets on the following
/// step. Treating a cap as termination would discard TD-MPC2's bootstrap, zero PPO's
/// `γ·V(s_final)` at every cap (every Pendulum boundary), and train Dreamer's continuation head as
/// though the episode ended. In Dreamer, predicted continuation scales the discounted blend of the
/// next critic value and next λ-return in each imagination update. The CPU paths preserve the same
/// distinction: `crate::tdmpc2_continuous` marks only the final transition of a terminated episode,
/// PPO records [`crate::toolkit::returns::Boundary::Truncated`] at its cap, and
/// [`crate::toolkit::replay`] stores `continue = 0` only at a real terminal.
///
/// Collectors therefore use `terminated` directly as the real-terminal flag. Only PPO reads this
/// truncation channel to label boundaries
/// ([`crate::wedge::training_support::boundaries_from_terminated_continuous`]); off-policy and
/// model-based trainers store `terminated` alone.
pub(super) fn step_truncated(
    step: &DeviceStep,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<1, Int>> {
    bridge_i1(step.truncated_buffer().map_err(bridge_error)?, n, device)
}

/// The `[N]` episode-start flags of a resident transition, bridged against the env's device.
pub(super) fn step_first(
    step: &DeviceStep,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<1, Int>> {
    bridge_i1(step.first_buffer().map_err(bridge_error)?, n, device)
}

/// The reward channel as a raw provider handle, for the host-read / batched-read eval paths that
/// hand a `Vec<Handle>` straight to `read_async`. The lease is still what the env hands out; only
/// the last step down to cubecl's own API is raw.
pub(super) fn step_reward_handle(step: &DeviceStep) -> crate::Result<Handle> {
    Ok(step.reward_buffer().map_err(bridge_error)?.into_handle())
}

/// The episode-start channel as a raw provider handle. See [`step_reward_handle`].
pub(super) fn step_first_handle(step: &DeviceStep) -> crate::Result<Handle> {
    Ok(step.first_buffer().map_err(bridge_error)?.into_handle())
}

/// The termination channel as a raw provider handle. See [`step_reward_handle`].
pub(super) fn step_terminated_handle(step: &DeviceStep) -> crate::Result<Handle> {
    Ok(step
        .terminated_buffer()
        .map_err(bridge_error)?
        .into_handle())
}

/// Bridge a resident obs lease of arbitrary width (`[N, dim]` f32) into a Burn inner tensor,
/// zero-copy, after checking the lease against the env's device selector.
pub(super) fn bridge_obs_dim(
    buffer: CubeClWgpuBuffer,
    n: usize,
    dim: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<2>> {
    Ok(Tensor::from_primitive::<Wgpu>(bridge_lease(
        buffer,
        [n, dim],
        DeviceDType::F32,
        device,
        DType::F32,
    )?))
}

/// The raw device `Handle` backing an `f32` tensor — the continuous action seam feeding a resident
/// env's `step_device`, and the source of every float read.
///
/// Burn 0.22 downcasts only a tensor without autodiff to its concrete CubeCL primitive, so the
/// autodiff association is dropped first; that changes no bytes and moves no buffer.
#[must_use]
pub(super) fn float_handle<const D: usize>(t: Tensor<D>) -> Handle {
    t.without_autodiff()
        .try_into_primitive::<Wgpu>()
        .expect(WGPU_TENSOR_INVARIANT)
        .handle
}

/// The raw device `Handle` backing an `Int` tensor — the discrete action seam (an `argmax` or
/// Gumbel-max sample) feeding a resident env's `step_device`. See [`float_handle`].
#[must_use]
pub(super) fn int_handle<const D: usize>(t: Tensor<D, Int>) -> Handle {
    t.without_autodiff()
        .try_into_primitive::<Wgpu>()
        .expect(WGPU_TENSOR_INVARIANT)
        .handle
}

/// The refusal message of [`float_handle`] and [`int_handle`]. The `wedge` feature implies `gpu`,
/// whose training device is a wgpu one, so every tensor the wedge builds downcasts to a CubeCL
/// primitive; a failure is a wedge bug.
pub(super) const WGPU_TENSOR_INVARIANT: &str = "a wedge tensor lives on the wgpu training device";

/// f32 `[N]` device vector from a resident scalar lease (e.g. reward).
pub(super) fn bridge_f1(
    buffer: CubeClWgpuBuffer,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<1>> {
    Ok(Tensor::from_primitive::<Wgpu>(bridge_lease(
        buffer,
        [n],
        DeviceDType::F32,
        device,
        DType::F32,
    )?))
}

/// i32 `[N]` device vector from a resident scalar lease (u32 bytes read as i32; 0/1 flags).
pub(super) fn bridge_i1(
    buffer: CubeClWgpuBuffer,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<1, Int>> {
    Ok(Tensor::from_primitive::<Wgpu>(bridge_lease(
        buffer,
        [n],
        DeviceDType::U32,
        device,
        DType::I32,
    )?))
}

/// Shared one-time WebGPU init for the browser-trainer parity tests: probe once per process and hand
/// every `*_resident_browser_matches_native` test in this lib-test binary the same
/// [`crate::WebGpuReady`] token, instead of each paying for its own adapter enumeration.
///
/// Convenience only: `try_init` probes the adapter, while wedge bridges lazily create the runtime
/// client through `wgpu_client(&device)`.
///
/// This token is ONLY a statement that a device exists — it is not a lock, and holding it grants no
/// exclusivity. Every wedge test that seeds the backend or trains must ALSO hold
/// [`crate::test_rng_guard`]: `Backend::seed` writes cubecl's single process-global `SEED` here, so
/// without that guard a concurrent test reseeds the stream mid-run and the parity tests' two arms
/// disagree (a flake that reports different numbers on every run).
#[cfg(test)]
#[must_use]
pub(crate) fn test_webgpu_ready() -> crate::WebGpuReady {
    use std::sync::OnceLock;
    static READY: OnceLock<crate::WebGpuReady> = OnceLock::new();
    // Clone the owned adapter name out of the `OnceLock` cell.
    READY
        .get_or_init(|| {
            let _serial = tests::serial();
            pollster::block_on(webgpu::try_init())
                .expect("native WebGPU setup only probes the adapter")
                .expect("a wgpu adapter is available")
        })
        .clone()
}

#[cfg(test)]
mod gumbel_tests {
    use super::*;
    use crate::toolkit::backend;
    use burn::tensor::TensorData;

    /// A uniform draw that rounds up to exactly 1.0 must still give finite noise: `-ln(-ln 1)` is
    /// `+inf`, which would force that action for the row.
    #[test]
    fn gumbel_noise_is_finite_at_both_ends_of_the_uniform_range() {
        let device = backend::cpu_device();
        let u = Tensor::<2>::from_data(
            TensorData::new(vec![1.0f32, 1.0 - f32::EPSILON / 2.0, 0.5, 1e-9], [1, 4]),
            &device,
        );
        let noise = gumbel_noise(u.clone())
            .into_data()
            .try_to_vec::<f32>()
            .expect("f32 noise");
        assert!(noise.iter().all(|v| v.is_finite()), "{noise:?}");
        // Draws strictly below 1 keep their exact noise.
        let unguarded = u
            .slice([0..1, 1..4])
            .log()
            .neg()
            .log()
            .neg()
            .into_data()
            .try_to_vec::<f32>()
            .expect("f32 noise");
        let kept: Vec<u32> = noise[1..].iter().map(|v| v.to_bits()).collect();
        let expected: Vec<u32> = unguarded.iter().map(|v| v.to_bits()).collect();
        assert_eq!(kept, expected);
    }
}
