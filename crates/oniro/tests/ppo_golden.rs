//! Reference traces record exact PPO training and evaluation outputs for fixed configurations.
//! They catch bit-level changes in both discrete and continuous trainers.
//! The ignored capture test prints `f32` literals for intentional updates.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

mod common;
use common::architecture::TraceComparison;

use oniro::env::{CartPole, Pendulum};
use oniro::ppo::PpoConfig;
use oniro::{ppo, ppo_continuous};

static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[must_use]
fn discrete_config() -> PpoConfig {
    PpoConfig {
        iterations: 15,
        ..PpoConfig::default()
    }
}

#[must_use]
fn continuous_config() -> PpoConfig {
    PpoConfig {
        iterations: 12,
        max_episode_steps: 200,
        ..PpoConfig::default()
    }
}

// --- Expected values ---
// These literals pin exact training and evaluation traces for the fixed configurations below.
const GOLDEN_DISCRETE_MEAN: &[f32] = &[
    20.714285, 19.777779, 24.736841, 24.869566, 23.6, 25.857143, 23.4, 27.11111, 37.357143,
    28.473684, 30.055555, 26.210526, 30.5, 25.526316, 35.5,
];
const GOLDEN_DISCRETE_LOSS: &[f32] = &[
    39.501587, 31.770752, 49.268345, 38.988167, 43.85054, 39.860435, 45.382824, 48.76507,
    51.007706, 49.930725, 46.417183, 46.80765, 57.71248, 43.640408, 56.807446,
];
const GOLDEN_DISCRETE_EVAL: &[f32] = &[117.4, 125.6];
const GOLDEN_CONTINUOUS_MEAN: &[f32] = &[
    -950.4121, -1508.2456, -1260.4513, -1380.7947, -1389.7864, -1242.3484, -1513.2659, -1271.417,
    -971.6391, -1348.8052, -1434.5499, -1002.3218,
];
const GOLDEN_CONTINUOUS_LOSS: &[f32] = &[
    7003.3027, 4609.925, 6330.776, 4757.67, 4670.001, 7242.5786, 3939.609, 5017.525, 5691.105,
    4767.021, 6104.0156, 6269.876,
];
const GOLDEN_CONTINUOUS_EVAL: &[f32] = &[-3488.5903, -3368.868];

#[test]
fn ppo_discrete_matches_golden() {
    let _guard = train_guard();
    let out = common::repeatable("ppo_discrete_matches_golden", || {
        ppo::train_ppo(&discrete_config(), &|seed| CartPole::try_new(seed), 4)
            .expect("train_ppo succeeds")
    });
    // Evaluates EVERY trace before the sequenced assert_eq!s below can abort on the first one —
    // `assert_traces_match` validates all traces before the exact-value assertions.
    common::assert_traces_match(
        "ppo_discrete_matches_golden",
        discrete_config().seed,
        &[
            TraceComparison::new("mean_returns", &out.mean_returns, GOLDEN_DISCRETE_MEAN),
            TraceComparison::new("losses", &out.losses, GOLDEN_DISCRETE_LOSS),
            TraceComparison::new(
                "real_returns (eval)",
                &out.real_returns,
                GOLDEN_DISCRETE_EVAL,
            ),
        ],
    );
    common::assert_golden_eq(
        &out.mean_returns,
        GOLDEN_DISCRETE_MEAN,
        "discrete mean_returns drifted",
    );
    common::assert_golden_eq(&out.losses, GOLDEN_DISCRETE_LOSS, "discrete losses drifted");
    common::assert_golden_eq(
        &out.real_returns,
        GOLDEN_DISCRETE_EVAL,
        "discrete eval drifted",
    );
}

#[test]
fn ppo_continuous_matches_golden() {
    let _guard = train_guard();
    let out = common::repeatable("ppo_continuous_matches_golden", || {
        ppo_continuous::train_ppo_continuous(
            &continuous_config(),
            &|seed| Pendulum::try_new(seed),
            4,
        )
        .expect("train_ppo_continuous succeeds")
    });
    common::assert_traces_match(
        "ppo_continuous_matches_golden",
        continuous_config().seed,
        &[
            TraceComparison::new("mean_returns", &out.mean_returns, GOLDEN_CONTINUOUS_MEAN),
            TraceComparison::new("losses", &out.losses, GOLDEN_CONTINUOUS_LOSS),
            TraceComparison::new(
                "real_returns (eval)",
                &out.real_returns,
                GOLDEN_CONTINUOUS_EVAL,
            ),
        ],
    );
    common::assert_golden_eq(
        &out.mean_returns,
        GOLDEN_CONTINUOUS_MEAN,
        "continuous mean_returns drifted",
    );
    common::assert_golden_eq(
        &out.losses,
        GOLDEN_CONTINUOUS_LOSS,
        "continuous losses drifted",
    );
    common::assert_golden_eq(
        &out.real_returns,
        GOLDEN_CONTINUOUS_EVAL,
        "continuous eval drifted",
    );
}

#[test]
#[ignore = "capture harness — prints expected values for byte-for-byte comparisons"]
fn capture_golden() {
    let _guard = train_guard();
    let d = ppo::train_ppo(&discrete_config(), &|seed| CartPole::try_new(seed), 4)
        .expect("train_ppo succeeds");
    println!("GOLDEN_DISCRETE_MEAN = {:?}", d.mean_returns);
    println!("GOLDEN_DISCRETE_LOSS = {:?}", d.losses);
    println!("GOLDEN_DISCRETE_EVAL = {:?}", d.real_returns);
    let c = ppo_continuous::train_ppo_continuous(
        &continuous_config(),
        &|seed| Pendulum::try_new(seed),
        4,
    )
    .expect("train_ppo_continuous succeeds");
    println!("GOLDEN_CONTINUOUS_MEAN = {:?}", c.mean_returns);
    println!("GOLDEN_CONTINUOUS_LOSS = {:?}", c.losses);
    println!("GOLDEN_CONTINUOUS_EVAL = {:?}", c.real_returns);
}
