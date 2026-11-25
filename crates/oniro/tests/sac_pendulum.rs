//! End-to-end: SAC (off-policy max-entropy actor-critic — tanh-squashed Gaussian + twin Q with a
//! Polyak target + auto-tuned entropy temperature, off-policy from a replay) must LEARN Pendulum.
//! SAC is sample-efficient, so a modest step budget should drive the greedy return far past random
//! (~ -1300) — a task the REINFORCE baseline never solves and continuous PPO only improves. Needs
//! `gymnasium`.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::Pendulum;
use oniro::sac_continuous;
use oniro::sac_continuous::SacConfig;

static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[test]
fn sac_continuous_pendulum_learns() {
    let _guard = train_guard();
    let config = SacConfig {
        iterations: 10_000,
        eval_every: 1000,
        reward_scale: 0.1,
        ..SacConfig::default()
    };
    let outcome = sac_continuous::train_sac_continuous(&config, &|seed| Pendulum::try_new(seed), 1)
        .expect("train_sac_continuous succeeds");

    let best_eval = outcome
        .real_returns
        .iter()
        .copied()
        .fold(f32::MIN, f32::max);
    println!("SAC pendulum greedy eval: {:?}", outcome.real_returns);
    println!(
        "final_alpha={:.4} best_eval={best_eval:.1}",
        outcome.final_alpha
    );

    // Random Pendulum ~ -1300; SAC's off-policy sample efficiency SOLVES the swing-up (a good
    // policy reaches ~ -150..-250 — a measured run hit -193). Assert a solid solve margin, well
    // past random and past continuous PPO (which only improves).
    assert!(
        best_eval > -500.0,
        "SAC should solve Pendulum (best_eval={best_eval:.1})"
    );
}

#[test]
fn sac_continuous_is_deterministic() {
    let _guard = train_guard();
    let config = SacConfig {
        iterations: 2000,
        eval_every: 2000,
        warmup_steps: 500,
        ..SacConfig::default()
    };
    let a = sac_continuous::train_sac_continuous(&config, &|seed| Pendulum::try_new(seed), 1)
        .expect("train_sac_continuous succeeds");
    let b = sac_continuous::train_sac_continuous(&config, &|seed| Pendulum::try_new(seed), 1)
        .expect("train_sac_continuous succeeds");
    assert_eq!(
        a.mean_returns, b.mean_returns,
        "seeded SAC returns must reproduce exactly"
    );
    assert_eq!(
        a.losses, b.losses,
        "seeded SAC losses must reproduce exactly"
    );
}
