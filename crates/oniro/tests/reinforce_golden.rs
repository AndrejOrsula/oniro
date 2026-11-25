//! Reference traces record the exact loss and return sequences that the discrete
//! ([`oniro::reinforce`]) and continuous ([`oniro::reinforce_continuous`]) REINFORCE trainers
//! produce for fixed configs (single-env and vectorized). A 1-ULP drift fails these tests.
//!
//! Expected values come from `capture_golden`. To print them, run
//! `cargo test --test reinforce_golden capture_golden -- --ignored --nocapture`.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

mod common;
use common::architecture::TraceComparison;

use oniro::env::{CartPole, Pendulum};
use oniro::reinforce::ReinforceConfig;
use oniro::reinforce_continuous::ReinforceContinuousConfig;
use oniro::{reinforce, reinforce_continuous};

static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[must_use]
fn discrete_config() -> ReinforceConfig {
    ReinforceConfig {
        iterations: 20,
        ..ReinforceConfig::default()
    }
}

#[must_use]
fn continuous_config() -> ReinforceContinuousConfig {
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

// Expected training results.
const GOLDEN_DISC_MEAN: &[f32] = &[
    16.7, 25.8, 31.1, 23.5, 34.1, 27.9, 31.4, 40.5, 49.3, 49.1, 48.9, 45.5, 55.0, 55.1, 54.4, 72.6,
    77.4, 99.6, 86.2, 81.1,
];
const GOLDEN_DISC_LOSS: &[f32] = &[
    0.008261621,
    -0.0035527323,
    -0.009518946,
    -0.020472936,
    0.0020657487,
    -0.014756528,
    -0.004835932,
    -0.018702934,
    -0.016120289,
    -0.009561287,
    -0.00368354,
    -0.035890285,
    -0.015533461,
    -0.014496533,
    -0.008425656,
    0.009771876,
    -0.0045354213,
    -0.016206384,
    0.0030227087,
    0.0014954833,
];
// Vectorized discrete results.
const GOLDEN_DISCVEC_MEAN: &[f32] = &[
    21.1, 23.4, 29.7, 30.4, 32.0, 57.3, 29.0, 34.5, 48.7, 26.0, 46.0, 50.9, 68.2, 53.4, 72.7, 45.2,
    79.3, 55.9, 102.4, 75.0,
];
const GOLDEN_DISCVEC_LOSS: &[f32] = &[
    0.003489008,
    -0.006339957,
    -0.0093152085,
    -0.0012862069,
    -0.014638504,
    -0.02230054,
    -0.020251693,
    -0.036850646,
    -0.010850231,
    -0.031615213,
    -0.006717398,
    0.0035495674,
    0.0004952316,
    -0.011408354,
    -0.028071405,
    0.009152064,
    -0.0069178664,
    0.007398299,
    -0.02380376,
    -0.007871344,
];
const GOLDEN_CONT_MEAN: &[f32] = &[-237.67133, -140.17618, -195.11609];
const GOLDEN_CONT_LOSS: &[f32] = &[-0.14789073, 0.06112234, -0.22929193];
const GOLDEN_CONT_EVAL: &[f32] = &[-166.85205, -167.7754];
// Vectorized runs include every lane completed in the final sweep and its reset.
const GOLDEN_CONTVEC_MEAN: &[f32] = &[-180.83359, -153.26831, -180.85292];
const GOLDEN_CONTVEC_LOSS: &[f32] = &[0.0769564, 0.034084003, -0.18646964];

#[test]
fn reinforce_discrete_matches_golden() {
    let _guard = train_guard();
    let out = common::repeatable("reinforce_discrete_matches_golden", || {
        reinforce::train_reinforce(&discrete_config(), &|s| CartPole::try_new(s))
            .expect("train_reinforce succeeds")
    });
    // Report every differing trace before the value assertions stop at the first one.
    common::assert_traces_match(
        "reinforce_discrete_matches_golden (single)",
        discrete_config().seed,
        &[
            TraceComparison::new("mean_returns", &out.mean_returns, GOLDEN_DISC_MEAN),
            TraceComparison::new("losses", &out.losses, GOLDEN_DISC_LOSS),
        ],
    );
    common::assert_golden_eq(
        &out.mean_returns,
        GOLDEN_DISC_MEAN,
        "discrete mean_returns drifted",
    );
    common::assert_golden_eq(&out.losses, GOLDEN_DISC_LOSS, "discrete losses drifted");
    let outv = common::repeatable("reinforce_discrete_matches_golden", || {
        reinforce::train_reinforce_vectorized(&discrete_config(), &|s| CartPole::try_new(s), 4)
            .expect("train_reinforce_vectorized succeeds")
    });
    common::assert_traces_match(
        "reinforce_discrete_matches_golden (vectorized)",
        discrete_config().seed,
        &[
            TraceComparison::new("mean_returns", &outv.mean_returns, GOLDEN_DISCVEC_MEAN),
            TraceComparison::new("losses", &outv.losses, GOLDEN_DISCVEC_LOSS),
        ],
    );
    common::assert_golden_eq(
        &outv.mean_returns,
        GOLDEN_DISCVEC_MEAN,
        "discrete-vec mean_returns drifted",
    );
    common::assert_golden_eq(
        &outv.losses,
        GOLDEN_DISCVEC_LOSS,
        "discrete-vec losses drifted",
    );
}

#[test]
fn reinforce_continuous_matches_golden() {
    let _guard = train_guard();
    let out = common::repeatable("reinforce_continuous_matches_golden", || {
        reinforce_continuous::train_reinforce_continuous(&continuous_config(), &|s| {
            Pendulum::try_new(s)
        })
        .expect("train_reinforce_continuous succeeds")
    });
    common::assert_traces_match(
        "reinforce_continuous_matches_golden (single)",
        continuous_config().seed,
        &[
            TraceComparison::new("mean_returns", &out.mean_returns, GOLDEN_CONT_MEAN),
            TraceComparison::new("losses", &out.losses, GOLDEN_CONT_LOSS),
            TraceComparison::new("real_returns (eval)", &out.real_returns, GOLDEN_CONT_EVAL),
        ],
    );
    common::assert_golden_eq(
        &out.mean_returns,
        GOLDEN_CONT_MEAN,
        "continuous mean_returns drifted",
    );
    common::assert_golden_eq(&out.losses, GOLDEN_CONT_LOSS, "continuous losses drifted");
    common::assert_golden_eq(
        &out.real_returns,
        GOLDEN_CONT_EVAL,
        "continuous eval drifted",
    );
    let outv = common::repeatable("reinforce_continuous_matches_golden", || {
        reinforce_continuous::train_reinforce_continuous_vectorized(
            &continuous_config(),
            &|s| Pendulum::try_new(s),
            2,
        )
        .expect("train_reinforce_continuous_vectorized succeeds")
    });
    common::assert_traces_match(
        "reinforce_continuous_matches_golden (vectorized)",
        continuous_config().seed,
        &[
            TraceComparison::new("mean_returns", &outv.mean_returns, GOLDEN_CONTVEC_MEAN),
            TraceComparison::new("losses", &outv.losses, GOLDEN_CONTVEC_LOSS),
        ],
    );
    common::assert_golden_eq(
        &outv.mean_returns,
        GOLDEN_CONTVEC_MEAN,
        "continuous-vec mean_returns drifted",
    );
    common::assert_golden_eq(
        &outv.losses,
        GOLDEN_CONTVEC_LOSS,
        "continuous-vec losses drifted",
    );
}

#[test]
#[ignore = "prints expected values"]
fn capture_golden() {
    let _guard = train_guard();
    let d = reinforce::train_reinforce(&discrete_config(), &|s| CartPole::try_new(s))
        .expect("train_reinforce succeeds");
    println!("GOLDEN_DISC_MEAN = {:?}", d.mean_returns);
    println!("GOLDEN_DISC_LOSS = {:?}", d.losses);
    let dv =
        reinforce::train_reinforce_vectorized(&discrete_config(), &|s| CartPole::try_new(s), 4)
            .expect("train_reinforce_vectorized succeeds");
    println!("GOLDEN_DISCVEC_MEAN = {:?}", dv.mean_returns);
    println!("GOLDEN_DISCVEC_LOSS = {:?}", dv.losses);
    let c = reinforce_continuous::train_reinforce_continuous(&continuous_config(), &|s| {
        Pendulum::try_new(s)
    })
    .expect("train_reinforce_continuous succeeds");
    println!("GOLDEN_CONT_MEAN = {:?}", c.mean_returns);
    println!("GOLDEN_CONT_LOSS = {:?}", c.losses);
    println!("GOLDEN_CONT_EVAL = {:?}", c.real_returns);
    let cv = reinforce_continuous::train_reinforce_continuous_vectorized(
        &continuous_config(),
        &|s| Pendulum::try_new(s),
        2,
    )
    .expect("train_reinforce_continuous_vectorized succeeds");
    println!("GOLDEN_CONTVEC_MEAN = {:?}", cv.mean_returns);
    println!("GOLDEN_CONTVEC_LOSS = {:?}", cv.losses);
}
