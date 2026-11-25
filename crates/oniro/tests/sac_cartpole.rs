//! End-to-end: discrete SAC (off-policy max-entropy actor-critic — categorical actor + twin Q(s)
//! with an exact action expectation + Polyak target + auto entropy temperature) must SOLVE
//! CartPole from off-policy replay. The off-policy discrete actor-critic counterpart to the
//! resident DQN / on-policy PPO. Needs `gymnasium`.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::CartPole;
use oniro::sac;
use oniro::sac_continuous::SacConfig;

static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[test]
fn sac_cartpole_learns() {
    let _guard = train_guard();
    let config = SacConfig {
        iterations: 15_000,
        eval_every: 1000,
        max_episode_steps: 500,
        eval_max_steps: 500,
        ..SacConfig::default()
    };
    let outcome =
        sac::train_sac(&config, &|seed| CartPole::try_new(seed), 1).expect("train_sac succeeds");

    let best_eval = outcome
        .real_returns
        .iter()
        .copied()
        .fold(f32::MIN, f32::max);
    println!("SAC cartpole greedy eval: {:?}", outcome.real_returns);
    println!(
        "final_alpha={:.4} best_eval={best_eval:.1}",
        outcome.final_alpha
    );

    // Random CartPole ~ 20; off-policy discrete SAC should solve it (toward 500). Assert a solid
    // solve margin.
    assert!(
        best_eval > 300.0,
        "discrete SAC should solve CartPole (best_eval={best_eval:.1})"
    );
}

#[test]
fn sac_is_deterministic() {
    let _guard = train_guard();
    let config = SacConfig {
        iterations: 2000,
        eval_every: 2000,
        warmup_steps: 500,
        max_episode_steps: 500,
        ..SacConfig::default()
    };
    let a =
        sac::train_sac(&config, &|seed| CartPole::try_new(seed), 1).expect("train_sac succeeds");
    let b =
        sac::train_sac(&config, &|seed| CartPole::try_new(seed), 1).expect("train_sac succeeds");
    assert_eq!(
        a.mean_returns, b.mean_returns,
        "seeded discrete SAC returns must reproduce exactly"
    );
    assert_eq!(
        a.losses, b.losses,
        "seeded discrete SAC losses must reproduce exactly"
    );
}
