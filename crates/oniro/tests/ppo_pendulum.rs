//! End-to-end: continuous PPO (Gaussian-policy actor-critic — clipped surrogate + GAE + value
//! baseline) must IMPROVE on Pendulum, a dense-reward continuous-control task. Pendulum swing-up is
//! genuinely hard for model-free methods (the REINFORCE baseline never solves it), so this asserts
//! clear LEARNING — the collection return climbing — not a solve level, and averaged over several
//! seeds because a single run's early/late gap swings by more than the bound. Needs `gymnasium`.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::Pendulum;
use oniro::ppo::PpoConfig;
use oniro::ppo_continuous;

static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

/// Fixed seeds for averaging the early/late gap. Averaging independent runs reduces seed noise
/// while keeping the comparison windows and `+100.0` threshold unchanged.
const SEEDS: [u64; 3] = [0, 1, 2];

#[test]
fn ppo_continuous_pendulum_learns() {
    let _guard = train_guard();
    // Averaging window for the early/late comparison: the FIRST and LAST fifth of the run.
    //
    // Keep n/5 fixed: widening to n/3 is not variance reduction but the arg-max over the n/5..n/2
    // windows, and it would hide the truncation-bootstrap fix's ~8.6-point cost on seed 0. Average
    // independent seeds instead, which reduces noise without re-selecting the statistic.
    let mut gaps = Vec::with_capacity(SEEDS.len());
    for seed in SEEDS {
        let config = PpoConfig {
            iterations: 150,
            max_episode_steps: 200, // Pendulum-v1 is a 200-step episode; it never self-terminates.
            seed,
            ..PpoConfig::default()
        };
        let outcome = ppo_continuous::train_ppo_continuous(&config, &|s| Pendulum::try_new(s), 8)
            .expect("train_ppo_continuous succeeds");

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
            "PPO pendulum seed {seed} collection mean_returns: {:?}",
            outcome.mean_returns
        );
        println!(
            "PPO pendulum seed {seed} greedy eval: {:?}",
            outcome.real_returns
        );
        println!("seed={seed} early={early:.1} late={late:.1} best_eval={best_eval:.1}");
        gaps.push(late - early);
    }

    // Random Pendulum return ~ -1300 (200 steps × dense negative reward). A learning PPO drives it
    // up markedly. Assert improvement, not a solve level (model-free swing-up is hard).
    let mean_gap = gaps.iter().sum::<f32>() / gaps.len() as f32;
    assert!(
        mean_gap > 100.0,
        "continuous PPO should improve the Pendulum return: mean early→late gap {mean_gap:.1} over \
         seeds {SEEDS:?} (per-seed {gaps:?})"
    );
}

#[test]
fn ppo_continuous_is_deterministic() {
    let _guard = train_guard();
    let config = PpoConfig {
        iterations: 12,
        ..PpoConfig::default()
    };
    let a = ppo_continuous::train_ppo_continuous(&config, &|seed| Pendulum::try_new(seed), 4)
        .expect("train_ppo_continuous succeeds");
    let b = ppo_continuous::train_ppo_continuous(&config, &|seed| Pendulum::try_new(seed), 4)
        .expect("train_ppo_continuous succeeds");
    assert_eq!(
        a.mean_returns, b.mean_returns,
        "seeded continuous PPO returns must reproduce exactly"
    );
    assert_eq!(
        a.losses, b.losses,
        "seeded continuous PPO losses must reproduce exactly"
    );
}
