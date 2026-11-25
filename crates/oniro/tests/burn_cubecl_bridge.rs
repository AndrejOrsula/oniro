//! Prove a cubecl `Handle` — created the way `gymnasium_rs`'s on-device env writes its device
//! state — bridges into a Burn wgpu `Tensor`, feeds a real Burn `Linear` forward, and the resulting
//! logits/actions come back out as a cubecl `Handle`, all on the shared wgpu device with no host
//! round-trip in the middle (one verifying read at the very end).
//!
//! Why it works: oniro's Burn 0.22 wgpu backend and gymnasium's cubecl 0.11 both resolve to the
//! same `cubecl-core` 0.11 in the dep graph, so `cubecl::server::Handle` is one type; and oniro
//! builds Burn with fusion off (`burn` declares `burn-wgpu` with `default-features = false`, and
//! oniro enables only `burn/wgpu`), so `burn::backend::Wgpu` is a bare `CubeBackend` —
//! `Tensor::try_into_primitive::<Wgpu>()` on a tensor without autodiff is a plain `CubeTensor`
//! whose public `handle` field is the cubecl buffer. No copy, no host transfer.
//!
//! A hand-built obs `Handle` and a fresh `Linear` stand in for `WgpuResidentCartPole`'s obs handles
//! and a trained oniro policy net. This mirrors the env-side pattern.
//!
//! Only under `--features gpu`.
#![cfg(feature = "gpu")]

use burn::backend::Wgpu;
use burn::backend::wgpu::{CubeTensor, WgpuDevice};
use burn::nn::LinearConfig;
use burn::tensor::{DType, Device, Shape, Tensor};
use cubecl::CubeElement;
use cubecl::server::Handle;

#[test]
fn cubecl_handle_bridges_to_burn_tensor_forward_and_back() {
    let device = WgpuDevice::default();
    let cube_device = cubecl::Device::Wgpu(device.clone());
    let client = cube_device.client();

    let n = 4usize; // lanes (as if N parallel envs)
    let d = 3usize; // observation dimensionality
    let obs: Vec<f32> = vec![
        1.0, 0.0, -1.0, //
        0.5, 0.5, 0.5, //
        -1.0, 2.0, 0.0, //
        0.25, -0.5, 1.0,
    ];
    // Mint the observation as a cubecl `Handle` — exactly how the on-device env writes state.
    let obs_handle = client.create_from_slice(f32::as_bytes(&obs));

    // BRIDGE (cubecl `Handle` -> Burn wgpu `Tensor`): reuse the buffer, no copy.
    let cube = CubeTensor::new_contiguous(
        client.clone(),
        cube_device,
        Shape::from([n, d]),
        obs_handle,
        DType::F32,
    );
    let obs_t: Tensor<2> = Tensor::from_primitive::<Wgpu>(cube);

    // Burn must see the SAME bytes cubecl uploaded (shared buffer + correct row-major layout).
    let seen: Vec<f32> = obs_t
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    assert_eq!(seen, obs, "Burn tensor must read the cubecl handle's bytes");

    // A REAL Burn net forward, on-device: Linear(d -> n_actions).
    let n_actions = 2usize;
    let linear = LinearConfig::new(d, n_actions).init(&Device::from(device));
    let logits: Tensor<2> = linear.forward(obs_t);

    // REVERSE BRIDGE (Burn `Tensor` -> cubecl `Handle`): the zero-host-sync action path.
    let logits_handle: Handle = logits
        .clone()
        .try_into_primitive::<Wgpu>()
        .expect("a wgpu tensor without autodiff downcasts to its CubeCL primitive")
        .handle;
    let raw: Vec<f32> = f32::from_bytes(&client.read_one_unchecked(logits_handle)).to_vec();
    assert_eq!(raw.len(), n * n_actions, "logits buffer shape");
    assert!(raw.iter().all(|v| v.is_finite()), "logits must be finite");

    // Argmax action per lane, in the valid discrete range.
    let actions: Vec<i32> = logits
        .argmax(1)
        .into_data()
        .try_to_vec::<i32>()
        .expect("try_to_vec succeeds");
    assert_eq!(actions.len(), n);
    assert!(
        actions.iter().all(|&a| a == 0 || a == 1),
        "action out of range: {actions:?}"
    );

    println!(
        "burn<->cubecl bridge ok: {n}x{d} cubecl Handle -> Burn Linear({d}->{n_actions}) -> argmax {actions:?}; \
         reverse-bridged logits Handle read {} finite values (shared wgpu device, cubecl-core 0.11 unified)",
        raw.len()
    );
}

/// The wedge takes the gymnasium-owned typed lease ([`CubeClWgpuBuffer`]) instead of a raw
/// `Handle`, then validates it against the env's own device
/// selector, and only then builds the Burn tensor from `buffer.into_handle()`.
///
/// Two properties, both of which the raw-handle path could not express:
///
/// 1. A lease bridged into a Burn tensor reads back exactly the bytes an owned export of the SAME
///    lease reads — i.e. the typed wrapper is transport-transparent (still the same buffer, no
///    copy, same row-major layout).
/// 2. A deliberately wrong expectation is refused by `expect` BEFORE any runtime client is
///    acquired or any tensor is built — the mismatch guard is a metadata check, not a kernel
///    failure. This is what makes a non-default-device env impossible to mis-bridge.
#[cfg(feature = "wedge")]
#[test]
fn resident_lease_bridges_to_burn_tensor_and_refuses_a_wrong_expectation() {
    use cubecl::wgpu::WgpuDeviceKind;
    use gymnasium::DeviceDType;
    use gymnasium::envs::{ResidentContinuousEnv, WgpuResidentPendulum};

    let n = 4usize;
    let dim = WgpuResidentPendulum::OBS_DIM;
    let mut env = WgpuResidentPendulum::new(n, 11);
    env.reset();

    let buffer = env
        .obs_packed_buffer()
        .expect("a resident env hands out a typed observation lease");

    // (2) Wrong shape is refused up front — no client, no CubeTensor, no kernel.
    let error = buffer
        .expect(&[n, dim + 1], DeviceDType::F32, env.device())
        .expect_err("a wrong-shape expectation must be refused");
    assert!(
        error.to_string().contains("shape"),
        "the refusal must name the shape mismatch: {error}"
    );
    // A wrong dtype and a wrong device are refused on the same path.
    assert!(
        buffer
            .expect(&[n, dim], DeviceDType::U32, env.device())
            .is_err()
    );
    assert!(
        buffer
            .expect(
                &[n, dim],
                DeviceDType::F32,
                &WgpuDevice::new(WgpuDeviceKind::Cpu)
            )
            .is_err()
    );

    // The bridge's own precondition: shape + dtype + the ENV's device selector.
    buffer
        .expect(&[n, dim], DeviceDType::F32, env.device())
        .expect("the env's own lease must satisfy the env's own expectation");

    // (1) Bridge exactly as the migrated wedge helpers do: client from the LEASE's device (never
    // `WgpuDevice::default()`), tensor from `into_handle()`.
    let lease_device = buffer.device().clone();
    assert_eq!(
        &lease_device,
        env.device(),
        "the lease must carry the env's device selector"
    );
    let lease_device = cubecl::Device::Wgpu(lease_device);
    let client = lease_device.client();
    let owned: Vec<f32> =
        f32::from_bytes(&client.read_one_unchecked(buffer.clone_handle())).to_vec();

    let cube = CubeTensor::new_contiguous(
        client,
        lease_device,
        Shape::from([n, dim]),
        buffer.into_handle(),
        DType::F32,
    );
    let bridged: Vec<f32> = Tensor::<2>::from_primitive::<Wgpu>(cube)
        .into_data()
        .try_to_vec::<f32>()
        .expect("bridged observation export");

    assert_eq!(owned.len(), n * dim, "owned export covers every lane");
    assert_eq!(
        bridged, owned,
        "a lease bridged into Burn must read back the same bytes as an owned export"
    );
}
