//! Exercises continuous-action REINFORCE training on Pendulum with the
//! `gymnasium` feature enabled. Checks finite, Pendulum-valid metrics,
//! repeatability for fixed seeds in both scalar and vectorized collection,
//! divergence across seeds, and policy checkpoint save/load evaluation.
#![cfg(feature = "gymnasium")]

//! Short end-to-end tests for the continuous REINFORCE Gaussian-policy trainer.
//! end-to-end on Pendulum, produces finite metrics, and is deterministic
//! run-to-run for a fixed seed (process-serial, like every trainer test —
//! burn's Flex init RNG is process-global).

#[path = "support/serial.rs"]
mod serial;

use oniro::env::Pendulum;
use oniro::reinforce_continuous::ReinforceContinuousConfig;
use oniro::{FamilyRun, reinforce_continuous};

// burn's Flex backend keeps a process-global init RNG; serialize the trainings.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[must_use]
fn tiny_config() -> ReinforceContinuousConfig {
    ReinforceContinuousConfig {
        seed: 7,
        hidden: 16,
        episodes_per_update: 2,
        iterations: 3,
        max_episode_steps: 30,
        eval_every: 2,
        eval_episodes: 1,
        ..ReinforceContinuousConfig::default()
    }
}

#[test]
fn continuous_reinforce_trains_on_pendulum_and_is_deterministic() {
    let _guard = train_guard();
    let config = tiny_config();

    let first =
        reinforce_continuous::train_reinforce_continuous(&config, &|s| Pendulum::try_new(s))
            .expect("train_reinforce_continuous succeeds");
    assert_eq!(first.losses.len(), 3); // one per iteration
    assert!(first.losses.iter().all(|l| l.is_finite()));
    assert!(!first.real_returns.is_empty());
    // Pendulum rewards are always <= 0, so every return must be too.
    assert!(
        first
            .real_returns
            .iter()
            .all(|r| r.is_finite() && *r <= 0.0)
    );
    assert!(
        first
            .mean_returns
            .iter()
            .all(|r| r.is_finite() && *r <= 0.0)
    );

    let second =
        reinforce_continuous::train_reinforce_continuous(&config, &|s| Pendulum::try_new(s))
            .expect("train_reinforce_continuous succeeds");
    assert_eq!(first.losses, second.losses);
    assert_eq!(first.real_returns, second.real_returns);
    assert_eq!(first.mean_returns, second.mean_returns);
}

// Vectorized collection: the SAME Gaussian-policy REINFORCE, transitions from N
// parallel envs with ONE batched policy forward per step. Must stay finite,
// Pendulum-valid (rewards ≤ 0), and reproduce bit-for-bit for a fixed (seed, N).
#[test]
fn continuous_reinforce_vectorized_is_deterministic() {
    let _guard = train_guard();
    let config = tiny_config();

    let first = reinforce_continuous::train_reinforce_continuous_vectorized(
        &config,
        &|s| Pendulum::try_new(s),
        4,
    )
    .expect("train_reinforce_continuous_vectorized succeeds");
    assert_eq!(first.losses.len(), 3); // one per iteration
    assert!(first.losses.iter().all(|l| l.is_finite()));
    assert!(!first.real_returns.is_empty());
    assert!(
        first
            .real_returns
            .iter()
            .all(|r| r.is_finite() && *r <= 0.0)
    );
    assert!(
        first
            .mean_returns
            .iter()
            .all(|r| r.is_finite() && *r <= 0.0)
    );

    let second = reinforce_continuous::train_reinforce_continuous_vectorized(
        &config,
        &|s| Pendulum::try_new(s),
        4,
    )
    .expect("train_reinforce_continuous_vectorized succeeds");
    assert_eq!(first.losses, second.losses);
    assert_eq!(first.real_returns, second.real_returns);
    assert_eq!(first.mean_returns, second.mean_returns);
}

#[test]
fn continuous_reinforce_different_seeds_diverge() {
    let _guard = train_guard();
    let base = tiny_config();
    let other = ReinforceContinuousConfig { seed: 8, ..base };

    let a = reinforce_continuous::train_reinforce_continuous(&base, &|s| Pendulum::try_new(s))
        .expect("train_reinforce_continuous succeeds");
    let b = reinforce_continuous::train_reinforce_continuous(&other, &|s| Pendulum::try_new(s))
        .expect("train_reinforce_continuous succeeds");
    assert_ne!(a.losses, b.losses);
}

// Checkpoint round-trip: a run_ writes the policy safetensors; a FRESH agent
// reloads it via eval_ and reproduces the trained run's final greedy metric
// EXACTLY (weights actually applied — a random init would score ~ -1000s, and
// load_module errors on a missing/mismatched tensor rather than no-op'ing).
#[test]
fn continuous_reinforce_checkpoint_round_trips() {
    let _guard = train_guard();
    let config = tiny_config();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let ckpt = tmp.path();

    let FamilyRun {
        checkpoints: files,
        final_metric,
        ..
    } = reinforce_continuous::run_reinforce_continuous(
        &config,
        &|s| Pendulum::try_new(s),
        ckpt,
        None,
        1,
    )
    .expect("run_reinforce_continuous succeeds");
    assert!(files.contains(&"policy.safetensors".to_string()));

    let loaded = reinforce_continuous::eval_reinforce_continuous(
        &config,
        &|s| Pendulum::try_new(s),
        ckpt,
        config.eval_episodes,
    )
    .expect("eval_reinforce_continuous succeeds");
    assert_eq!(loaded.len(), config.eval_episodes);
    assert!(loaded.iter().all(|r| r.is_finite() && *r <= 0.0));
    let loaded_mean = loaded.iter().sum::<f32>() / config.eval_episodes as f32;
    assert!(
        (loaded_mean - final_metric as f32).abs() < 1e-3,
        "checkpoint eval {loaded_mean} must reproduce trained final {final_metric}"
    );
}
