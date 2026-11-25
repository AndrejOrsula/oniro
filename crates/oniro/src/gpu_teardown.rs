//! Native GPU teardown: join CubeCL's wgpu device runners before the process
//! exits.
//!
//! CubeCL caches each device's client state in a process-wide registry and serves it from a
//! background runner thread, so a process that returns from `main` with a device acquired tears the
//! wgpu device down inside `exit()`, racing the driver. Every native wgpu device Oniro uses comes
//! from [`crate::toolkit::backend::device`] (the wedge takes its selector from there too, and
//! refuses an env on any other device), which records it here; [`release_gpu_devices`] shuts every
//! recorded one down through CubeCL's `DeviceHandle::shutdown`.
//!
//! Native only: on wasm the page owns the device for its whole life (`crate::webgpu`).

use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};

use burn::backend::DispatchDevice;
use burn::tensor::Device;
use cubecl::device::DeviceId;
use cubecl::device_handle::DeviceHandle;
use cubecl::wgpu::{AutoCompiler, WgpuServer};
use std::mem;

/// The CubeCL device ids of every wgpu device this process acquired and has not released.
static ACQUIRED_DEVICES: Mutex<BTreeSet<DeviceId>> = Mutex::new(BTreeSet::new());

/// Recording is infallible at its call sites; a poisoned registry is terminal for this process.
fn acquired_devices() -> MutexGuard<'static, BTreeSet<DeviceId>> {
    ACQUIRED_DEVICES
        .lock()
        .expect("acquired GPU devices mutex poisoned: thread panicked while holding it")
}

/// Record the wgpu device behind a Burn device; any other device is not CubeCL's wgpu runtime's.
#[cfg_attr(
    not(feature = "gymnasium"),
    expect(
        dead_code,
        reason = "the training device acquires a device only with `gymnasium`"
    )
)]
pub(crate) fn record_device(device: &Device) {
    if let DispatchDevice::Cube(device @ cubecl::Device::Wgpu(_)) = device.as_dispatch() {
        // CubeCL's wgpu runtime keys a device's runner by the runtime's own id
        // (`WgpuRuntime::client` loads `WgpuDevice::to_id()`): the runtime-erased id with its
        // runtime tag stripped.
        acquired_devices().insert(cubecl::RuntimeId::strip(device.to_id()));
    }
}

/// Shut down every wgpu device this process recorded, and return how many recorded devices this
/// call went through.
///
/// Each device goes through CubeCL's `DeviceHandle::shutdown`, which drops the device's cached
/// client state, asks its runner threads to stop and joins each one. The count is of recorded
/// devices, not of joined runners: a device recorded but never started has nothing to stop, and
/// a runner CubeCL gave up on (below) still counts. A second call, or a call before any device
/// was recorded, returns 0. A device is recorded again only when it is next taken from
/// `toolkit::backend::device`; a trainer or stepper still holding its device would
/// restart a runner nothing records.
///
/// Call it once, at process end, after every training, evaluation and stepper has returned and
/// every tensor and model is dropped:
///
/// - The shutdown is device-wide: it stops every CubeCL service on the device, including ones a
///   host or another library in this process started on it.
/// - A live client (a tensor, a model or a stepper still held) keeps its device's runner
///   alive; CubeCL then gives up on that runner after 30 seconds, logs a warning and leaks the
///   thread, so the call never hangs but the teardown is partial.
/// - Calling it from a CubeCL device runner thread panics.
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:release-gpu-devices`).
#[must_use]
pub fn release_gpu_devices() -> usize {
    // Taken out before the shutdowns, so the lock is not held while runner threads are joined.
    let Ok(mut acquired) = ACQUIRED_DEVICES.lock() else {
        // Teardown must not inspect or recover a registry left by a panicking thread.
        return 0;
    };
    let devices = mem::take(&mut *acquired);
    drop(acquired);
    for &device in &devices {
        // The shutdown ignores its service type, which only selects the handle implementation;
        // `WgpuServer<AutoCompiler>` is the server CubeCL's default wgpu runtime registers.
        DeviceHandle::<WgpuServer<AutoCompiler>>::shutdown(device);
    }
    devices.len()
}
