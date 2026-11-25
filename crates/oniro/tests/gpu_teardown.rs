//! The native GPU teardown seam: `oniro::release_gpu_devices` shuts down, through
//! CubeCL's device-wide `DeviceHandle::shutdown`, every wgpu device this process acquired, so the
//! device runner threads are joined before `main` returns instead of racing the driver at `exit()`.
//!
//! Its own test binary, with one test: the shutdown is device-wide, so it must not run beside
//! another test that still holds the device. Linux-only, because it counts threads in
//! `/proc/self/task`. Only under `--features wedge`.
//!
//! Debug builds pass only because the root `Cargo.toml` turns off wgpu-core's debug assertions:
//! its debug-only snatch-lock trace reads an already destroyed thread-local when the shut-down
//! runner drops its wgpu device, and the process aborts.
#![cfg(all(feature = "wedge", target_os = "linux"))]

use std::time::{Duration, Instant};

use oniro::wedge;
use oniro::wedge::ResidentConfig;
use std::fs;

/// CubeCL joins each device runner with this timeout, then leaks it with a warning. A release
/// that takes this long means something still holds a client for the device.
const RUNNER_JOIN_TIMEOUT: Duration = Duration::from_secs(30);

#[must_use]
fn thread_count() -> usize {
    fs::read_dir("/proc/self/task")
        .expect("/proc/self/task lists this process's threads")
        .count()
}

#[test]
fn release_gpu_devices_joins_the_acquired_device_runners_once() {
    let at_start = thread_count();

    // A tiny real resident training run: Oniro's own device path acquires the wgpu device, its
    // runner thread and wgpu's workers. Every tensor and model is dropped when it returns.
    let curve = wedge::train_reinforce_resident(&ResidentConfig {
        iterations: 2,
        num_envs: 16,
        rollout_steps: 16,
        hidden: 16,
        ..ResidentConfig::default()
    })
    .expect("a tiny resident REINFORCE run should succeed on the wgpu device");
    assert!(!curve.is_empty(), "the resident run must report a curve");

    let before = thread_count();
    let started = Instant::now();
    let released = oniro::release_gpu_devices();
    let elapsed = started.elapsed();
    let after = thread_count();
    println!(
        "gpu_teardown: threads at start {at_start}, after training {before}, after release \
         {after}; released {released} device(s) in {elapsed:?}"
    );

    assert!(
        released >= 1,
        "the training run acquired a wgpu device, so the release must shut one down"
    );
    assert!(
        elapsed < RUNNER_JOIN_TIMEOUT,
        "the release took {elapsed:?}: a live client held a device runner until CubeCL's join \
         timeout"
    );
    assert!(
        after < before,
        "the release must join the device's threads: {before} before, {after} after"
    );

    let again = Instant::now();
    assert_eq!(
        oniro::release_gpu_devices(),
        0,
        "a second release finds no device left to shut down"
    );
    println!("gpu_teardown: second release took {:?}", again.elapsed());
}
