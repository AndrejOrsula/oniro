//! The Burn-net bridge's full wedge, END-TO-END: a REAL Burn policy net
//! drives gymnasium's GPU-resident `WgpuResidentCartPole` entirely on-device. Each step the
//! env's packed obs LEASE bridges into a wgpu `Tensor` (shared buffer, no copy), a Burn
//! `Linear` forward + argmax pick the action, and that action — leased with the shape/dtype/device
//! metadata gymnasium validates — feeds `step_device` directly, never touching the host. The whole
//! K-step rollout runs on the GPU, and the host reads the collected rewards/terminations only
//! after it, one read per lease.
//!
//! This is the shape real on-policy GPU-resident collection takes: swap the fresh `Linear`
//! for a trained oniro policy net and this loop is the collector. (`burn_cubecl_bridge`,
//! proved the bridge primitive with a hand-built obs buffer; this proves it against the real
//! env + its `obs_packed_buffer` / `step_device` typed seam — the ONLY device seam gymnasium
//! exposes.)
//!
//! The argmax action tensor is `Int` (i32); its buffer bytes are read by the env kernel as
//! u32 — identical bit patterns for the discrete actions {0, 1}, so it feeds straight in once
//! it is labelled `u32` at the lease.
//!
//! Only under `--features wedge` (gpu + gymnasium/cubecl-wgpu).
#![cfg(feature = "wedge")]

use burn::backend::Wgpu;
use burn::backend::wgpu::{CubeTensor, WgpuDevice};
use burn::nn::LinearConfig;
use burn::tensor::{DType, Device, Shape, Tensor};
use cubecl::CubeElement;
use cubecl::server::Handle;
use gymnasium::envs::{ResidentPixelEnv, WgpuResidentCartPole};
use gymnasium::{CubeClWgpuBuffer, DeviceDType};

/// Mint a typed `u32` action lease over a device handle — the ONE `unsafe` in this test, mirroring
/// the single producer adapter (`wedge::action_lease`) the crate itself keeps for the one direction
/// oniro hands gymnasium a bare `Handle`.
///
/// # Safety
///
/// `handle` must have been allocated by `device`'s CubeCL wgpu client (`cubecl::Device::Wgpu`),
/// because CubeCL's raw [`Handle`] carries no runtime or device identity and `try_from_handle`
/// cannot verify its provenance.
unsafe fn action_lease(
    handle: Handle,
    shape: Vec<usize>,
    device: &WgpuDevice,
) -> Result<CubeClWgpuBuffer, gymnasium::GymnasiumError> {
    // SAFETY: guaranteed by the caller per this function's `# Safety` contract.
    unsafe { CubeClWgpuBuffer::try_from_handle(handle, shape, DeviceDType::U32, device.clone()) }
}

#[test]
fn burn_policy_drives_resident_env_fully_on_device() {
    let device = WgpuDevice::default();
    let cube_device = cubecl::Device::Wgpu(device.clone());
    let client = cube_device.client();

    let n = 8usize;
    let obs_dim = WgpuResidentCartPole::OBS_DIM;
    let n_actions = WgpuResidentCartPole::N_ACTIONS;

    let mut env = WgpuResidentCartPole::new(n, 11);
    let _ = env.reset();

    // A real Burn policy net (an untrained stand-in for a trained oniro agent's policy head).
    let policy = LinearConfig::new(obs_dim, n_actions).init(&Device::from(device.clone()));

    // Fully on-device rollout: obs lease -> Burn tensor -> policy -> action lease -> env.
    let k = 60usize;
    let mut reward_leases: Vec<CubeClWgpuBuffer> = Vec::with_capacity(k);
    let mut term_leases: Vec<CubeClWgpuBuffer> = Vec::with_capacity(k);
    for _ in 0..k {
        // 1) resident obs as a typed [N, obs_dim] f32 device lease, bridged into Burn (shared).
        //    The lease carries the shape/dtype/device the raw handle never did, so the bridge is
        //    checked rather than asserted.
        let obs_lease = env
            .obs_packed_buffer()
            .expect("resident CartPole hands out a typed obs lease");
        assert_eq!(obs_lease.shape(), &[n, obs_dim]);
        assert_eq!(obs_lease.dtype(), DeviceDType::F32);
        assert_eq!(obs_lease.device(), env.device());
        let cube = CubeTensor::new_contiguous(
            client.clone(),
            cube_device.clone(),
            Shape::from([n, obs_dim]),
            obs_lease.into_handle(),
            DType::F32,
        );
        let obs_t: Tensor<2> = Tensor::from_primitive::<Wgpu>(cube);

        // 2) policy forward + argmax, all on-device -> [N, 1] Int action tensor.
        let action_t = policy.forward(obs_t).argmax(1);

        // 3) action tensor -> a typed [N] u32 action lease (the Int primitive IS a CubeTensor;
        //    its bytes are read as u32) -> step the resident env with it. No host round-trip.
        let action_handle = action_t
            .try_into_primitive::<Wgpu>()
            .expect("a wgpu Int tensor without autodiff downcasts to its CubeCL primitive")
            .handle;
        // SAFETY: `action_handle` is the primitive handle of `action_t`, produced by `policy` and
        // `obs_t` on `device`'s Burn `Wgpu` backend client (`cube_device.client()`).
        let action = unsafe { action_lease(action_handle, vec![n], &device) }
            .expect("the argmax primitive is [N] contiguous u32-width bytes");
        let step = env
            .step_device(action)
            .expect("the typed action matches the resident env's [N] u32 contract");
        reward_leases.push(step.reward_buffer().expect("typed reward lease"));
        term_leases.push(step.terminated_buffer().expect("typed terminated lease"));
    }

    // Host reads only after the rollout: pull each step's reward/termination lease.
    let mut total_reward = 0.0f32;
    for lease in reward_leases {
        assert_eq!(lease.shape(), [n]);
        total_reward += f32::from_bytes(&client.read_one_unchecked(lease.into_handle()))
            .iter()
            .sum::<f32>();
    }
    let mut terminations = 0usize;
    for lease in term_leases {
        terminations += u32::from_bytes(&client.read_one_unchecked(lease.into_handle()))
            .iter()
            .filter(|&&t| t == 1)
            .count();
    }

    // A live step scores reward 1 per lane, so any surviving steps accrue positive reward.
    assert!(
        total_reward > 0.0,
        "the on-device policy rollout must accrue live reward"
    );
    // Sanity: no more terminations than lane-steps.
    assert!(terminations <= n * k, "termination count out of range");
    println!(
        "full wedge: a Burn Linear({obs_dim}->{n_actions}) policy drove {n} GPU-resident \
         CartPole lanes for {k} steps fully on-device (one host sync); total live reward \
         {total_reward}, {terminations} on-device terminations"
    );
}

/// The typed action door is the ONLY door into a resident step, and it is CHECKED: an action
/// labelled with the wrong shape is refused before any kernel launch, so a bridge bug cannot
/// silently bind foreign memory into the env's kernel.
#[test]
fn resident_step_refuses_a_mislabelled_action_lease() {
    let device = WgpuDevice::default();
    let client = cubecl::Device::Wgpu(device.clone()).client();

    let n = 4usize;
    let mut env = WgpuResidentCartPole::new(n, 5);
    let _ = env.reset();
    let before: Vec<f32> = f32::from_bytes(
        &client.read_one_unchecked(
            env.obs_packed_buffer()
                .expect("typed obs lease")
                .into_handle(),
        ),
    )
    .to_vec();

    // Right byte extent, wrong SHAPE: `[2, 2]` instead of `[N]`.
    // SAFETY: the handle is allocated directly from `client`, which is `device`'s CubeCL wgpu
    // client (`cubecl::Device::Wgpu(device.clone()).client()`).
    let mislabelled = unsafe {
        action_lease(
            client.create_from_slice(u32::as_bytes(&vec![1u32; n])),
            vec![2, 2],
            &device,
        )
    }
    .expect("metadata matches the raw byte extent");
    let error = env
        .step_device(mislabelled)
        .expect_err("a mis-shaped action must be refused before any launch");
    assert!(
        error.to_string().contains("shape"),
        "the refusal must name the shape mismatch: {error}"
    );

    let after: Vec<f32> = f32::from_bytes(
        &client.read_one_unchecked(
            env.obs_packed_buffer()
                .expect("typed obs lease")
                .into_handle(),
        ),
    )
    .to_vec();
    assert_eq!(
        before, after,
        "a refused action must leave the resident state untouched"
    );
}
