//! Fixed-seed SAC training results for small discrete and continuous configs.
//!
//! The tests check single and vectorized training through evaluation. To print expected values,
//! run `cargo test --test sac_golden capture_golden -- --ignored --nocapture`.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

mod common;
use common::architecture::TraceComparison;

use oniro::env::{CartPole, Pendulum};
use oniro::sac_continuous::SacConfig;
use oniro::{sac, sac_continuous};
use std::slice;

// Burn's Flex backend keeps a PROCESS-GLOBAL seed RNG that the training path consumes, so a
// concurrent trainer on another thread would desync these — serialise the whole suite on one guard.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

/// A tiny, fast, deterministic SAC config shared by the discrete + continuous traces. Small enough to
/// run in well under a second while still crossing the warmup boundary into real actor/critic/α
/// updates and hitting a few eval points.
#[must_use]
fn tiny_config() -> SacConfig {
    SacConfig {
        seed: 7,
        hidden: 16,
        batch_size: 8,
        warmup_steps: 8,
        replay_cap: 200,
        updates_per_iter: 1,
        iterations: 18,
        max_episode_steps: 25,
        eval_every: 6,
        eval_episodes: 1,
        eval_max_steps: 25,
        ..SacConfig::default()
    }
}

// Expected values from `capture_golden`.
const GOLDEN_DISC_MEAN: &[f32] = &[
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
];
const GOLDEN_DISC_LOSS: &[f32] = &[
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5026611, 1.4906498, 1.6688449, 1.6439731, 1.4802892,
    1.5453398, 1.815173, 1.6223075, 1.4089918, 1.7420676, 1.3041319,
];
const GOLDEN_DISC_EVAL: &[f32] = &[9.0, 9.0, 9.0];
const GOLDEN_DISC_ALPHA: f32 = 0.19999656;
const GOLDEN_DISCVEC_MEAN: &[f32] = &[
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
];
const GOLDEN_DISCVEC_LOSS: &[f32] = &[
    0.0, 0.0, 0.0, 1.5280575, 1.6633251, 1.5467222, 1.5414407, 1.3554063, 1.4668351, 1.5337579,
    1.7046074, 1.654443, 1.7909601, 1.5956097, 1.6523724, 1.6301, 1.6577232, 1.6669114,
];
const GOLDEN_DISCVEC_EVAL: &[f32] = &[9.0, 9.0, 9.0];
const GOLDEN_DISCVEC_ALPHA: f32 = 0.19999239;
const GOLDEN_CONT_MEAN: &[f32] = &[
    -0.864341,
    -1.7154629,
    -2.755714,
    -4.214178,
    -6.307502,
    -9.444747,
    -14.011898,
    -20.104492,
    -28.136375,
    -38.856857,
    -52.559772,
    -68.00834,
    -81.236465,
    -92.42035,
    -101.576294,
    -108.867455,
    -114.490074,
    -118.961845,
];
const GOLDEN_CONT_LOSS: &[f32] = &[
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 18.205853, 10.490776, 82.666985, 15.408852, 247.7461,
    106.70265, 125.55058, 165.34468, 152.06897, 51.224796, 109.509445,
];
const GOLDEN_CONT_EVAL: &[f32] = &[-133.41144, -133.06784, -133.0315];
const GOLDEN_CONT_ALPHA: f32 = 0.19911936;
const GOLDEN_CONTVEC_MEAN: &[f32] = &[
    -0.9016739,
    -1.7425268,
    -2.646173,
    -3.770084,
    -5.2154837,
    -7.3100567,
    -10.278969,
    -14.477013,
    -20.266207,
    -27.794804,
    -37.5838,
    -50.09817,
    -63.01104,
    -76.40713,
    -88.22879,
    -97.910095,
    -105.58808,
    -111.730064,
];
const GOLDEN_CONTVEC_LOSS: &[f32] = &[
    0.0, 0.0, 0.0, 2.7469363, 2.4306567, 6.7782173, 3.4082947, 10.863788, 10.850424, 25.370152,
    43.293644, 73.45227, 104.96628, 93.425705, 161.5634, 32.46491, 129.39946, 116.50797,
];
const GOLDEN_CONTVEC_EVAL: &[f32] = &[-133.25449, -132.65436, -131.92877];
const GOLDEN_CONTVEC_ALPHA: f32 = 0.1986601;

#[test]
fn sac_discrete_matches_golden() {
    let _guard = train_guard();
    let out = common::repeatable("sac_discrete_matches_golden", || {
        sac::train_sac(&tiny_config(), &|s| CartPole::try_new(s), 1).expect("train_sac succeeds")
    });
    // Evaluates EVERY trace of this run before the sequenced assert_eq!s can abort on the first —
    // See tests/common/mod.rs. `final_alpha` rides along as a one-element trace so a
    // drift in the α head is reported beside the curves instead of being unreachable behind them.
    common::assert_traces_match(
        "sac_discrete_matches_golden (single)",
        tiny_config().seed,
        &[
            TraceComparison::new("mean_returns", &out.mean_returns, GOLDEN_DISC_MEAN),
            TraceComparison::new("critic losses", &out.losses, GOLDEN_DISC_LOSS),
            TraceComparison::new("real_returns (eval)", &out.real_returns, GOLDEN_DISC_EVAL),
            TraceComparison::new(
                "final_alpha",
                slice::from_ref(&out.final_alpha),
                &[GOLDEN_DISC_ALPHA],
            ),
        ],
    );
    common::assert_golden_eq(
        &out.mean_returns,
        GOLDEN_DISC_MEAN,
        "discrete mean_returns drifted",
    );
    common::assert_golden_eq(
        &out.losses,
        GOLDEN_DISC_LOSS,
        "discrete critic losses drifted",
    );
    common::assert_golden_eq(&out.real_returns, GOLDEN_DISC_EVAL, "discrete eval drifted");
    common::assert_golden_eq(
        &[out.final_alpha],
        &[GOLDEN_DISC_ALPHA],
        "discrete final_alpha drifted",
    );
    let outv = common::repeatable("sac_discrete_matches_golden", || {
        sac::train_sac(&tiny_config(), &|s| CartPole::try_new(s), 2).expect("train_sac succeeds")
    });
    common::assert_traces_match(
        "sac_discrete_matches_golden (vectorized)",
        tiny_config().seed,
        &[
            TraceComparison::new("mean_returns", &outv.mean_returns, GOLDEN_DISCVEC_MEAN),
            TraceComparison::new("critic losses", &outv.losses, GOLDEN_DISCVEC_LOSS),
            TraceComparison::new(
                "real_returns (eval)",
                &outv.real_returns,
                GOLDEN_DISCVEC_EVAL,
            ),
            TraceComparison::new(
                "final_alpha",
                slice::from_ref(&outv.final_alpha),
                &[GOLDEN_DISCVEC_ALPHA],
            ),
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
        "discrete-vec critic losses drifted",
    );
    common::assert_golden_eq(
        &outv.real_returns,
        GOLDEN_DISCVEC_EVAL,
        "discrete-vec eval drifted",
    );
    common::assert_golden_eq(
        &[outv.final_alpha],
        &[GOLDEN_DISCVEC_ALPHA],
        "discrete-vec final_alpha drifted",
    );
}

#[test]
fn sac_continuous_matches_golden() {
    let _guard = train_guard();
    let out = common::repeatable("sac_continuous_matches_golden", || {
        sac_continuous::train_sac_continuous(&tiny_config(), &|s| Pendulum::try_new(s), 1)
            .expect("train_sac_continuous succeeds")
    });
    common::assert_traces_match(
        "sac_continuous_matches_golden (single)",
        tiny_config().seed,
        &[
            TraceComparison::new("mean_returns", &out.mean_returns, GOLDEN_CONT_MEAN),
            TraceComparison::new("critic losses", &out.losses, GOLDEN_CONT_LOSS),
            TraceComparison::new("real_returns (eval)", &out.real_returns, GOLDEN_CONT_EVAL),
            TraceComparison::new(
                "final_alpha",
                slice::from_ref(&out.final_alpha),
                &[GOLDEN_CONT_ALPHA],
            ),
        ],
    );
    common::assert_golden_eq(
        &out.mean_returns,
        GOLDEN_CONT_MEAN,
        "continuous mean_returns drifted",
    );
    common::assert_golden_eq(
        &out.losses,
        GOLDEN_CONT_LOSS,
        "continuous critic losses drifted",
    );
    common::assert_golden_eq(
        &out.real_returns,
        GOLDEN_CONT_EVAL,
        "continuous eval drifted",
    );
    common::assert_golden_eq(
        &[out.final_alpha],
        &[GOLDEN_CONT_ALPHA],
        "continuous final_alpha drifted",
    );
    let outv = common::repeatable("sac_continuous_matches_golden", || {
        sac_continuous::train_sac_continuous(&tiny_config(), &|s| Pendulum::try_new(s), 2)
            .expect("train_sac_continuous succeeds")
    });
    common::assert_traces_match(
        "sac_continuous_matches_golden (vectorized)",
        tiny_config().seed,
        &[
            TraceComparison::new("mean_returns", &outv.mean_returns, GOLDEN_CONTVEC_MEAN),
            TraceComparison::new("critic losses", &outv.losses, GOLDEN_CONTVEC_LOSS),
            TraceComparison::new(
                "real_returns (eval)",
                &outv.real_returns,
                GOLDEN_CONTVEC_EVAL,
            ),
            TraceComparison::new(
                "final_alpha",
                slice::from_ref(&outv.final_alpha),
                &[GOLDEN_CONTVEC_ALPHA],
            ),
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
        "continuous-vec critic losses drifted",
    );
    common::assert_golden_eq(
        &outv.real_returns,
        GOLDEN_CONTVEC_EVAL,
        "continuous-vec eval drifted",
    );
    common::assert_golden_eq(
        &[outv.final_alpha],
        &[GOLDEN_CONTVEC_ALPHA],
        "continuous-vec final_alpha drifted",
    );
}

#[test]
#[ignore = "capture harness — prints expected values for byte-for-byte comparisons"]
fn capture_golden() {
    let _guard = train_guard();
    let d =
        sac::train_sac(&tiny_config(), &|s| CartPole::try_new(s), 1).expect("train_sac succeeds");
    println!("GOLDEN_DISC_MEAN = {:?}", d.mean_returns);
    println!("GOLDEN_DISC_LOSS = {:?}", d.losses);
    println!("GOLDEN_DISC_EVAL = {:?}", d.real_returns);
    println!("GOLDEN_DISC_ALPHA = {:?}", d.final_alpha);
    let dv =
        sac::train_sac(&tiny_config(), &|s| CartPole::try_new(s), 2).expect("train_sac succeeds");
    println!("GOLDEN_DISCVEC_MEAN = {:?}", dv.mean_returns);
    println!("GOLDEN_DISCVEC_LOSS = {:?}", dv.losses);
    println!("GOLDEN_DISCVEC_EVAL = {:?}", dv.real_returns);
    println!("GOLDEN_DISCVEC_ALPHA = {:?}", dv.final_alpha);
    let c = sac_continuous::train_sac_continuous(&tiny_config(), &|s| Pendulum::try_new(s), 1)
        .expect("train_sac_continuous succeeds");
    println!("GOLDEN_CONT_MEAN = {:?}", c.mean_returns);
    println!("GOLDEN_CONT_LOSS = {:?}", c.losses);
    println!("GOLDEN_CONT_EVAL = {:?}", c.real_returns);
    println!("GOLDEN_CONT_ALPHA = {:?}", c.final_alpha);
    let cv = sac_continuous::train_sac_continuous(&tiny_config(), &|s| Pendulum::try_new(s), 2)
        .expect("train_sac_continuous succeeds");
    println!("GOLDEN_CONTVEC_MEAN = {:?}", cv.mean_returns);
    println!("GOLDEN_CONTVEC_LOSS = {:?}", cv.losses);
    println!("GOLDEN_CONTVEC_EVAL = {:?}", cv.real_returns);
    println!("GOLDEN_CONTVEC_ALPHA = {:?}", cv.final_alpha);
}
