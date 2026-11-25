//! Shared config and curve producers for the three headline resident model-based "does it
//! LEARN" demonstrations. Each `examples/{tdmpc2_resident_solve,tdmpc2_resident_continuous_solve,
//! dreamer_resident_solve}.rs`'s `main()` and the mirroring `#[ignore]`d test in
//! `tests/wedge_solves.rs` call the SAME function here with the SAME config, so both places check
//! the SAME assert bar against a curve produced by the SAME path (the examples become tests
//! and the examples stay as thin wrappers calling the same helper the test calls). The example
//! keeps its own printing + its own `assert!` (duplicating ~2 lines, not the config or the training
//! call), so `cargo run --example ...` remains a standalone, human-readable demo.

use super::{
    DreamerResidentConfig, TdMpc2ResidentConfig, TdMpc2ResidentContinuousConfig,
    WgpuResidentPendulum,
};

/// The exact config `tdmpc2_resident_solve` trains: 400 iters x 128 envs on resident CartPole.
#[must_use]
pub fn tdmpc2_resident_solve_config() -> TdMpc2ResidentConfig {
    TdMpc2ResidentConfig {
        iterations: 400,
        num_envs: 128,
        rollout_steps: 16,
        prefill_steps: 4000,
        latent: 50,
        hidden: 128,
        num_q: 2,
        plan_horizon: 5,
        train_horizon: 1,
        learning_rate: 3e-4,
        batch_size: 128,
        updates_per_iter: 16,
        gamma: 0.99,
        q_ema_tau: 0.99,
        continue_pos_weight: 5.0,
        explore_start: 0.5,
        explore_end: 0.05,
        replay_cap: 128 * 512,
        eval_every: 20,
        eval_steps: 512,
        seed: 0,
        ..Default::default()
    }
}

/// Trains [`tdmpc2_resident_solve_config`] and returns the greedy planned-eval curve.
///
/// # Errors
///
/// Returns any error [`super::train_tdmpc2_resident`] returns: [`crate::OniroError::Busy`] if
/// another run holds the process-wide runtime lease, an invalid-config error if the config fails
/// validation, or a failure of the resident training itself.
pub fn tdmpc2_resident_solve_curve() -> crate::Result<Vec<f32>> {
    let config = tdmpc2_resident_solve_config();
    super::train_tdmpc2_resident(&config)
}

/// The exact config `tdmpc2_resident_continuous_solve` trains: 300 iters x 64 envs on resident
/// Pendulum.
#[must_use]
pub fn tdmpc2_resident_continuous_solve_config() -> TdMpc2ResidentContinuousConfig {
    TdMpc2ResidentContinuousConfig {
        iterations: 300,
        num_envs: 64,
        rollout_steps: 16,
        prefill_steps: 4000,
        latent: 50,
        hidden: 128,
        num_q: 2,
        plan_horizon: 5,
        train_horizon: 1,
        learning_rate: 3e-4,
        policy_lr: 3e-4,
        grad_clip: Some(1.0),
        batch_size: 128,
        updates_per_iter: 40,
        gamma: 0.99,
        q_ema_tau: 0.99,
        entropy_coef: 1e-3,
        reward_scale: 1.0,
        continue_pos_weight: 5.0,
        plan_samples: 256,
        plan_pi_samples: 24,
        plan_elites: 32,
        plan_iters: 4,
        plan_temperature: 0.5,
        plan_init_std: 0.5,
        plan_min_std: 0.05,
        explore_std: 0.3,
        replay_cap: 64 * 512,
        eval_every: 15,
        eval_steps: 200,
        seed: 0,
        update: true,
        ..Default::default()
    }
}

/// Trains [`tdmpc2_resident_continuous_solve_config`] and returns the greedy planned-eval curve.
///
/// # Errors
///
/// Returns any error [`super::train_tdmpc2_resident_continuous`] returns:
/// [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if the config fails validation, or a failure of the resident training
/// itself.
pub fn tdmpc2_resident_continuous_solve_curve() -> crate::Result<Vec<f32>> {
    let config = tdmpc2_resident_continuous_solve_config();
    super::train_tdmpc2_resident_continuous::<WgpuResidentPendulum>(&config)
}

/// The exact config `dreamer_resident_solve` trains: 400 iters x 128 envs on resident CartPole.
#[must_use]
pub fn dreamer_resident_solve_config() -> DreamerResidentConfig {
    DreamerResidentConfig {
        iterations: 400,
        num_envs: 128,
        rollout_steps: 16,
        prefill_steps: 4000,
        wm_steps_per_round: 8,
        ac_steps_per_round: 8,
        batch_size: 64,
        window: 20,
        warmup: 5,
        replay_cap: 128 * 512,
        eval_every: 20,
        eval_steps: 512,
        seed: 0,
        ..Default::default()
    }
}

/// Trains [`dreamer_resident_solve_config`] and returns the greedy recurrent-eval curve.
///
/// # Errors
///
/// Returns any error [`super::train_dreamer_resident`] returns: [`crate::OniroError::Busy`] if
/// another run holds the process-wide runtime lease, an invalid-config error if the config fails
/// validation, or a failure of the resident training itself.
pub fn dreamer_resident_solve_curve() -> crate::Result<Vec<f32>> {
    let config = dreamer_resident_solve_config();
    super::train_dreamer_resident(&config)
}
