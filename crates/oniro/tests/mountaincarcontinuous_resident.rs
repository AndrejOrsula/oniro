//! End-to-end checks for SAC, PPO, and TD-MPC2 on the continuous GPU-resident
//! `WgpuResidentMountainCarContinuous` environment. The environment has two observations and action
//! bounds `[-1, 1]`, unlike Pendulum's three observations and `[-2, 2]` bounds. The tests check that
//! each trainer returns finite evaluation values; they do not check whether training solves this
//! sparse-reward task. Run with `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::ppo::PpoConfig;
use oniro::sac_continuous::SacConfig;
use oniro::wedge::{self, TdMpc2ResidentContinuousConfig, WgpuResidentMountainCarContinuous};
use std::sync::{Mutex, MutexGuard, PoisonError};

type MountainCarContinuous = WgpuResidentMountainCarContinuous;

/// One resident run at a time: a second run in the process is refused with `Busy`.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A finite, non-empty curve confirms the whole trainer pipeline ran on MCC without a shape/action
/// mismatch (a wrong `obs_dim` or action box would panic or produce NaNs).
fn assert_runs(curve: &[f32], algo: &str) {
    assert!(!curve.is_empty(), "{algo}: eval curve must be non-empty");
    assert!(
        curve.iter().all(|r| r.is_finite()),
        "{algo}: every eval return must be finite, got {curve:?}"
    );
}

#[test]
fn sac_resident_continuous_runs_on_mountaincarcontinuous() {
    let _serial = serial();
    let config = SacConfig {
        iterations: 30,
        hidden: 64,
        reward_scale: 1.0,
        warmup_steps: 64,
        updates_per_iter: 1,
        eval_every: 15,
        ..SacConfig::default()
    };
    let curve = wedge::train_sac_resident_continuous::<MountainCarContinuous>(&config, 16)
        .expect("resident SAC MountainCarContinuous training should succeed");
    assert_runs(&curve, "resident SAC on MountainCarContinuous");
    println!("resident SAC MCC evaluation curve: {curve:?}");
}

/// This config runs 384 steps, below MountainCarContinuous's 999-step cap, so no episode ends.
/// `tests/ppo_resident_continuous.rs` checks truncation bootstrap when Pendulum reaches its
/// 200-step cap.
#[test]
fn ppo_resident_continuous_runs_on_mountaincarcontinuous() {
    let _serial = serial();
    let config = PpoConfig {
        iterations: 6,
        rollout_steps: 64,
        hidden: 64,
        ..PpoConfig::default()
    };
    let curve = wedge::train_ppo_resident_continuous::<MountainCarContinuous>(&config, 16)
        .expect("resident PPO MountainCarContinuous training should succeed");
    assert_runs(&curve, "resident PPO on MountainCarContinuous");
    println!("resident PPO MCC evaluation curve: {curve:?}");
}

#[test]
fn tdmpc2_resident_continuous_runs_on_mountaincarcontinuous() {
    let _serial = serial();
    let config = TdMpc2ResidentContinuousConfig {
        iterations: 6,
        num_envs: 8,
        rollout_steps: 8,
        prefill_steps: 64,
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 3,
        train_horizon: 1,
        batch_size: 32,
        updates_per_iter: 2,
        plan_samples: 24,
        plan_pi_samples: 6,
        plan_elites: 8,
        plan_iters: 2,
        replay_cap: 8 * 64,
        eval_every: 3,
        eval_steps: 32,
        seed: 0,
        ..Default::default()
    };
    let curve = wedge::train_tdmpc2_resident_continuous::<MountainCarContinuous>(&config)
        .expect("resident TD-MPC2 MountainCarContinuous training should succeed");
    assert_runs(&curve, "resident TD-MPC2 on MountainCarContinuous");
    println!("resident TD-MPC2 MCC evaluation curve: {curve:?}");
}
