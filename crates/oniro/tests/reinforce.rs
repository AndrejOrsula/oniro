//! End-to-end proof that oniro learns: REINFORCE on CartPole over Burn must make
//! the episode return climb, deterministically. Needs the `gymnasium` feature.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::CartPole;
use oniro::reinforce;
use oniro::reinforce::ReinforceConfig;

// Burn's Flex backend keeps a process-global seed RNG, so training in two
// parallel test threads would clobber each other's reproducibility. Serialize
// the training tests so each runs against an uncontended global RNG.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[test]
fn reinforce_cartpole_reward_climbs() {
    let _guard = train_guard();
    let outcome =
        reinforce::train_reinforce(&ReinforceConfig::default(), &|seed| CartPole::try_new(seed))
            .expect("train_reinforce succeeds");
    let n = outcome.mean_returns.len();
    let window = n / 5;
    let early: f32 = outcome.mean_returns[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = outcome.mean_returns[n - window..].iter().sum::<f32>() / window as f32;
    assert!(
        late > early + 15.0,
        "REINFORCE should improve the CartPole return: early={early:.1} late={late:.1}\ncurve={:?}",
        outcome.mean_returns
    );
}

#[test]
fn reinforce_is_deterministic() {
    let _guard = train_guard();
    let config = ReinforceConfig {
        iterations: 20,
        ..ReinforceConfig::default()
    };
    let first = reinforce::train_reinforce(&config, &|seed| CartPole::try_new(seed))
        .expect("train_reinforce succeeds");
    let second = reinforce::train_reinforce(&config, &|seed| CartPole::try_new(seed))
        .expect("train_reinforce succeeds");
    assert_eq!(
        first.mean_returns, second.mean_returns,
        "seeded returns must reproduce exactly"
    );
    assert_eq!(
        first.losses, second.losses,
        "seeded losses must reproduce exactly"
    );
}

// Vectorized collection: the SAME REINFORCE rule, but transitions come from N
// envs stepped in parallel with ONE batched policy forward pass per step. Must
// still make the return climb — proves the batched-collection path learns.
#[test]
fn reinforce_vectorized_learns() {
    let _guard = train_guard();
    let outcome = reinforce::train_reinforce_vectorized(
        &ReinforceConfig::default(),
        &|seed| CartPole::try_new(seed),
        4,
    )
    .expect("train_reinforce_vectorized succeeds");
    let n = outcome.mean_returns.len();
    assert!(n > 0, "vectorized run should produce updates");
    let window = (n / 5).max(1);
    let early: f32 = outcome.mean_returns[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = outcome.mean_returns[n - window..].iter().sum::<f32>() / window as f32;
    assert!(
        late > early + 15.0,
        "vectorized REINFORCE should improve the CartPole return: early={early:.1} late={late:.1}\ncurve={:?}",
        outcome.mean_returns
    );
}

// The vectorized path is deterministic: a fixed (seed, num_envs) reproduces the
// whole run bit-for-bit (the N per-step action draws happen in env-index order).
#[test]
fn reinforce_vectorized_is_deterministic() {
    let _guard = train_guard();
    let config = ReinforceConfig {
        iterations: 20,
        ..ReinforceConfig::default()
    };
    let first = reinforce::train_reinforce_vectorized(&config, &|seed| CartPole::try_new(seed), 4)
        .expect("train_reinforce_vectorized succeeds");
    let second = reinforce::train_reinforce_vectorized(&config, &|seed| CartPole::try_new(seed), 4)
        .expect("train_reinforce_vectorized succeeds");
    assert_eq!(
        first.mean_returns, second.mean_returns,
        "seeded vectorized returns must reproduce exactly"
    );
    assert_eq!(
        first.losses, second.losses,
        "seeded vectorized losses must reproduce exactly"
    );
}
