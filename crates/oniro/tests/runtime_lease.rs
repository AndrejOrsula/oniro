//! Deterministic admission and release coverage for the native and public seams.
#![cfg(feature = "gymnasium")]
#[path = "support/serial.rs"]
mod serial;

use std::sync::atomic::{AtomicUsize, Ordering};

use oniro::env::{CartPole, Pendulum};
use oniro::ppo::{self, PpoConfig};
use oniro::realtime::{self, RealtimeConfig};
use oniro::reinforce_continuous::{self, ReinforceContinuousConfig};
use oniro::sac_continuous::{self, SacConfig};
use oniro::tdmpc2::{self, TdMpc2Config};
#[cfg(feature = "wedge")]
use oniro::wedge;
#[cfg(feature = "wedge")]
use oniro::wedge::DreamerResidentConfig;
use oniro::world_model::{DreamerConfig, WorldModelConfig};
use oniro::{OniroError, RunConfig, world_model};

static TEST_GUARD: serial::SerialLock = serial::SerialLock::new();

#[test]
fn step_trainer_owns_the_runtime_until_drop_and_other_native_entries_fail_fast() {
    let _test_guard = TEST_GUARD.lock();
    let config = RunConfig::default();
    let trainer =
        oniro::build_step_trainer(&config).expect("the default step trainer should build");

    assert!(matches!(
        oniro::build_step_trainer(&config),
        Err(OniroError::Busy)
    ));
    assert!(matches!(
        oniro::run_training(&config),
        Err(OniroError::Busy)
    ));
    assert!(matches!(
        oniro::evaluate_run("runtime-lease-test-missing-run", 1),
        Err(OniroError::Busy)
    ));
    assert!(matches!(
        realtime::train_realtime_sac::<CartPole, _>(&RealtimeConfig::default(), &CartPole::try_new,),
        Err(OniroError::Busy)
    ));

    drop(trainer);
    oniro::build_step_trainer(&config).expect("build_step_trainer succeeds");

    let lease = oniro::try_acquire_runtime_lease().expect("the public seam should acquire");
    assert!(matches!(
        oniro::build_step_trainer(&config),
        Err(OniroError::Busy)
    ));
    drop(lease);
}

#[test]
fn direct_cpu_entrypoints_fail_before_constructing_envs_when_busy() {
    let _test_guard = TEST_GUARD.lock();
    let lease = oniro::try_acquire_runtime_lease().expect("the test must own the runtime lease");
    let constructed = AtomicUsize::new(0);

    let make_cartpole = |seed| {
        constructed.fetch_add(1, Ordering::Relaxed);
        CartPole::try_new(seed)
    };
    let make_pendulum = |seed| {
        constructed.fetch_add(1, Ordering::Relaxed);
        Pendulum::try_new(seed)
    };

    // One discrete model-free, one continuous model-free, and both model-based CPU families are
    // exercised with real env factories. Busy must be returned before any factory is invoked, so
    // these calls do not spend time training.
    assert!(matches!(
        ppo::train_ppo::<CartPole, _>(&PpoConfig::default(), &make_cartpole, 1),
        Err(OniroError::Busy)
    ));
    assert!(matches!(
        sac_continuous::train_sac_continuous::<Pendulum, _>(
            &SacConfig::default(),
            &make_pendulum,
            1,
        ),
        Err(OniroError::Busy)
    ));
    assert!(matches!(
        reinforce_continuous::train_reinforce_continuous::<Pendulum, _>(
            &ReinforceContinuousConfig::default(),
            &make_pendulum,
        ),
        Err(OniroError::Busy)
    ));
    assert!(matches!(
        tdmpc2::train_tdmpc2::<CartPole, _>(&TdMpc2Config::default(), &make_cartpole),
        Err(OniroError::Busy)
    ));
    assert!(matches!(
        world_model::train_dreamer::<CartPole, _>(&DreamerConfig::default(), &make_cartpole),
        Err(OniroError::Busy)
    ));

    // The fixed CartPole diagnostic owns its factory internally; the same admission rule still
    // makes it fail before model/replay work begins.
    assert!(matches!(
        world_model::train_world_model_cartpole(&WorldModelConfig::default()),
        Err(OniroError::Busy)
    ));
    assert_eq!(
        constructed.load(Ordering::Relaxed),
        0,
        "Busy must precede env construction"
    );

    drop(lease);
}

#[cfg(feature = "wedge")]
#[test]
fn direct_resident_entrypoint_fails_busy_before_device_initialisation() {
    let _test_guard = TEST_GUARD.lock();
    let lease = oniro::try_acquire_runtime_lease().expect("the test must own the runtime lease");
    let error = wedge::train_dreamer_resident(&DreamerResidentConfig::default())
        .expect_err("direct resident training must not overlap another owner");
    assert!(matches!(error, OniroError::Busy));
    drop(lease);
}
