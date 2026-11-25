//! The three continuous GPU-resident trainers (SAC, PPO, TD-MPC2) run end-to-end on the THIRD
//! continuous resident env, `WgpuResidentPointMass` — the first resident env with `ACT_DIM > 1`
//! (2-dim thrust, `obs_dim` 4) and PER-DIMENSION-DIFFERING action bounds (`ax ∈ [-1, 1]`,
//! `ay ∈ [-2, 2]`), so this is the suite that proves the trainers' `E::ACT_DIM` generalization is
//! genuine rather than accidentally 1-dim (the second env, MountainCarContinuous, varied `obs_dim`
//! and bounds but kept a scalar action). Like `tests/mountaincarcontinuous_resident.rs`, these
//! tests check that the pipeline runs and produces a finite evaluation curve; they do not check for
//! a solved task. Requires `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::ppo::PpoConfig;
use oniro::sac_continuous::SacConfig;
use oniro::wedge::{self, TdMpc2ResidentContinuousConfig, WgpuResidentPointMass};
use std::sync::{Mutex, MutexGuard, PoisonError};

type PointMass = WgpuResidentPointMass;

/// One resident run at a time: a second run in the process is refused with `Busy`.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A finite, non-empty curve confirms the whole trainer pipeline ran on PointMass without a
/// shape/action mismatch (a wrong `obs_dim`, a 1-dim action assumption, or bounds broadcast from a
/// single scalar would panic or produce NaNs).
fn assert_runs(curve: &[f32], algo: &str) {
    assert!(!curve.is_empty(), "{algo}: eval curve must be non-empty");
    assert!(
        curve.iter().all(|r| r.is_finite()),
        "{algo}: every eval return must be finite, got {curve:?}"
    );
}

#[test]
fn sac_resident_continuous_runs_on_pointmass() {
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
    let curve = wedge::train_sac_resident_continuous::<PointMass>(&config, 16)
        .expect("resident SAC PointMass training should succeed");
    assert_runs(&curve, "resident SAC on PointMass");
    println!("resident SAC PointMass short-run curve: {curve:?}");
}

#[test]
fn ppo_resident_continuous_runs_on_pointmass() {
    let _serial = serial();
    let config = PpoConfig {
        iterations: 6,
        rollout_steps: 64,
        hidden: 64,
        ..PpoConfig::default()
    };
    let curve = wedge::train_ppo_resident_continuous::<PointMass>(&config, 16)
        .expect("resident PPO PointMass training should succeed");
    assert_runs(&curve, "resident PPO on PointMass");
    println!("resident PPO PointMass short-run curve: {curve:?}");
}

#[test]
fn tdmpc2_resident_continuous_runs_on_pointmass() {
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
    let curve = wedge::train_tdmpc2_resident_continuous::<PointMass>(&config)
        .expect("resident TD-MPC2 PointMass training should succeed");
    assert_runs(&curve, "resident TD-MPC2 on PointMass");
    println!("resident TD-MPC2 PointMass short-run curve: {curve:?}");
}
