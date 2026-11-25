//! End-to-end: PPO (on-policy actor-critic — clipped surrogate + GAE-λ advantages + a learned
//! value baseline, K-epoch minibatch updates over a fixed-length vectorised rollout) must LEARN
//! CartPole: the greedy eval return climbs well past random. The step-based actor-critic upgrade of
//! the episode-based REINFORCE. Needs the `gymnasium` feature.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::CartPole;
use oniro::ppo;
use oniro::ppo::PpoConfig;

// Burn's Flex backend keeps a process-global seed RNG; serialise training tests so each runs
// against an uncontended global RNG (reproducibility).
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[test]
fn ppo_cartpole_learns() {
    let _guard = train_guard();
    let config = PpoConfig {
        iterations: 80,
        ..PpoConfig::default()
    };
    let outcome =
        ppo::train_ppo(&config, &|seed| CartPole::try_new(seed), 8).expect("train_ppo succeeds");

    let n = outcome.mean_returns.len();
    let window = (n / 5).max(1);
    let early: f32 = outcome.mean_returns[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = outcome.mean_returns[n - window..].iter().sum::<f32>() / window as f32;
    let best_eval = outcome
        .real_returns
        .iter()
        .copied()
        .fold(f32::MIN, f32::max);
    println!(
        "PPO cartpole collection mean_returns: {:?}",
        outcome.mean_returns
    );
    println!("PPO cartpole greedy eval: {:?}", outcome.real_returns);
    println!("early={early:.1} late={late:.1} best_eval={best_eval:.1}");

    // Random CartPole ~ 20 steps; a learning PPO climbs the collection return AND its greedy eval
    // reaches a solid balance (solved is 500). Assert clear learning, not an exact solve level.
    assert!(
        late > early + 30.0,
        "PPO collection return must climb: early={early:.1} late={late:.1}"
    );
    assert!(
        best_eval > 150.0,
        "PPO greedy eval must reach a solid return (best={best_eval:.1})"
    );
}

#[test]
fn ppo_is_deterministic() {
    let _guard = train_guard();
    let config = PpoConfig {
        iterations: 15,
        ..PpoConfig::default()
    };
    let a =
        ppo::train_ppo(&config, &|seed| CartPole::try_new(seed), 4).expect("train_ppo succeeds");
    let b =
        ppo::train_ppo(&config, &|seed| CartPole::try_new(seed), 4).expect("train_ppo succeeds");
    assert_eq!(
        a.mean_returns, b.mean_returns,
        "seeded PPO returns must reproduce exactly"
    );
    assert_eq!(
        a.losses, b.losses,
        "seeded PPO losses must reproduce exactly"
    );
}
