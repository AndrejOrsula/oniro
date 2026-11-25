//! Fixed metric traces for TD-MPC2 and Dreamer training. The exact `f32` values catch numeric
//! changes, including a one-ULP difference.
//!
//! This file checks the public TD-MPC2 discrete (CartPole) and continuous (Pendulum) entry points,
//! plus Dreamer discrete (CartPole). Dreamer continuous is tested beside its determinism test in
//! `world_model/continuous.rs`.
//!
//! To print expected values, run
//! `cargo test --test model_based_golden capture_golden -- --ignored --nocapture`. These small
//! configs check repeatability and wiring; they do not show that the algorithms learn.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::{CartPole, Pendulum};
use oniro::reinforce::ReinforceConfig;
use oniro::tdmpc2::TdMpc2Config;
use oniro::tdmpc2_continuous::TdMpc2ContinuousConfig;
use oniro::world_model::{DreamerConfig, WorldModelConfig};
use oniro::{tdmpc2, tdmpc2_continuous, world_model};

// Report every differing trace before value assertions stop at the first mismatch.
mod common;
use common::architecture::TraceComparison;

// burn's Flex backend keeps a process-global init RNG; serialize the trainings.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

/// Means of the first and last `n` entries, used by the training trend assertions below.
#[must_use]
fn head_tail_mean(values: &[f32], n: usize) -> (f32, f32) {
    let n = n.min(values.len());
    assert!(n > 0, "cannot take the ends of an empty trace");
    let mean = |xs: &[f32]| xs.iter().sum::<f32>() / xs.len() as f32;
    (
        mean(&values[..n]),
        mean(&values[values.len().saturating_sub(n)..]),
    )
}

// Small complete configs run quickly and record metrics; they do not measure solve performance.
#[must_use]
fn tdmpc2_discrete_config() -> TdMpc2Config {
    TdMpc2Config {
        prefill_episodes: 8,
        rounds: 6,
        episodes_per_round: 2,
        updates_per_round: 5,
        horizon: 3,
        batch_size: 32,
        max_episode_steps: 100,
        eval_every: 2,
        eval_episodes: 2,
        ..TdMpc2Config::default()
    }
}

#[must_use]
fn tdmpc2_continuous_config() -> TdMpc2ContinuousConfig {
    TdMpc2ContinuousConfig {
        seed: 11,
        latent: 16,
        hidden: 32,
        batch_size: 16,
        plan_samples: 32,
        plan_pi_samples: 8,
        plan_elites: 8,
        plan_iters: 2,
        prefill_episodes: 2,
        rounds: 2,
        episodes_per_round: 1,
        updates_per_round: 2,
        max_episode_steps: 50,
        eval_every: 2,
        eval_episodes: 1,
        ..TdMpc2ContinuousConfig::default()
    }
}

#[must_use]
fn dreamer_discrete_config() -> DreamerConfig {
    DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    }
}

// Expected metric traces printed by `capture_golden`.
const GOLDEN_TDMPC2_D_RET: &[f32] = &[10.0, 9.0, 9.0, 9.0];
const GOLDEN_TDMPC2_D_LOSS: &[f32] = &[
    3.818254, 3.6792283, 3.747689, 3.7486897, 3.625765, 3.5368583, 3.5508635, 3.4913745, 3.7688107,
    3.5437083, 3.3090155, 3.276688, 3.2367032, 3.0915341, 3.014878, 3.0624506, 2.9051936,
    3.1250763, 2.7671053, 2.830933, 2.6754456, 2.5713239, 2.5567303, 2.8978772, 2.7880807,
    2.5320823, 2.3160481, 2.8012414, 2.2166529, 2.3775072,
];
const GOLDEN_TDMPC2_C_RET: &[f32] = &[-398.3851, -398.54395];
const GOLDEN_TDMPC2_C_LOSS: &[f32] = &[129.78815, 167.94592, 165.19757, 153.13083];
// Dreamer results recorded with Burn 0.22.
//
// Dreamer baseline configuration:
// - Imagined actor and critic losses are weighted by cumulative predicted continuation
// (`continuation_weighted`).
// - Reward and continuation heads consume the executed current action `[h_t, z_t, a_t]` in both
// world-model training and discrete imagination.
// - `[dreamer] imag_root_prefix` defaults to `0` (zero-depth path).
// - `[world_model.rssm]` recipe knobs (`unimix`, `reward_bins`, `reward_symlog_range`) are off.
const GOLDEN_DREAMER_D_ACTOR: &[f32] = &[
    0.07276377,
    0.07393395,
    0.07419888,
    0.07557415,
    0.048953064,
    0.047893796,
    0.049685497,
    0.04903171,
    0.021253722,
    0.023987435,
    0.022932846,
    0.025917452,
    -0.0004605034,
    -0.00062332023,
    0.0014682517,
    0.0039905775,
];
const GOLDEN_DREAMER_D_CRITIC: &[f32] = &[
    0.13233292,
    0.12469234,
    0.118741155,
    0.11212318,
    0.17487097,
    0.16839024,
    0.16103491,
    0.1540841,
    0.23190774,
    0.22720659,
    0.21808614,
    0.2125632,
    0.31026924,
    0.30084527,
    0.2942424,
    0.28237355,
];
const GOLDEN_DREAMER_D_IMAG: &[f32] = &[
    0.4048677, 0.40508583, 0.40625072, 0.40515208, 0.52440166, 0.5246737, 0.52464104, 0.52523154,
    0.6509935, 0.6547527, 0.6541818, 0.65653276, 0.78753155, 0.7883513, 0.7908016, 0.7870707,
];
const GOLDEN_DREAMER_D_RET: &[f32] = &[10.0, 9.0, 9.0];

#[test]
fn tdmpc2_discrete_matches_golden() {
    let _guard = train_guard();
    let config = tdmpc2_discrete_config();
    let out = common::repeatable("tdmpc2_discrete_matches_golden", || {
        tdmpc2::train_tdmpc2(&config, &|s| CartPole::try_new(s)).expect("train_tdmpc2 succeeds")
    });
    common::assert_traces_match(
        "tdmpc2_discrete_matches_golden",
        config.seed,
        &[
            TraceComparison::new("real_returns", &out.real_returns, GOLDEN_TDMPC2_D_RET),
            TraceComparison::new("losses", &out.losses, GOLDEN_TDMPC2_D_LOSS),
        ],
    );
    common::assert_golden_eq(
        &out.real_returns,
        GOLDEN_TDMPC2_D_RET,
        "tdmpc2-D real_returns drifted",
    );
    common::assert_golden_eq(&out.losses, GOLDEN_TDMPC2_D_LOSS, "tdmpc2-D losses drifted");

    // The loss trend checks that training reduces model loss. A zero learning rate gives head5
    // 3.8250 and tail5 3.8526, so it fails this assertion even after recapturing the trace.
    let (head, tail) = head_tail_mean(&out.losses, 5);
    assert!(
        tail < head - 0.5,
        "tdmpc2-D model loss must fall over training: head5 {head:.4} tail5 {tail:.4}\n\
         losses = {:?}",
        out.losses
    );
}

// Four loss values are too few for a useful trend check. The ignored
// `continuous_tdmpc2_solves_pendulum` test checks whether this trainer solves Pendulum.
#[test]
fn tdmpc2_continuous_matches_golden() {
    let _guard = train_guard();
    let config = tdmpc2_continuous_config();
    let out = common::repeatable("tdmpc2_continuous_matches_golden", || {
        tdmpc2_continuous::train_tdmpc2_continuous(&config, &|s| Pendulum::try_new(s))
            .expect("train_tdmpc2_continuous succeeds")
    });
    // Compare returns and losses separately to identify which trace changed.
    common::assert_traces_match(
        "tdmpc2_continuous_matches_golden",
        config.seed,
        &[
            TraceComparison::new("real_returns", &out.real_returns, GOLDEN_TDMPC2_C_RET),
            TraceComparison::new("losses", &out.losses, GOLDEN_TDMPC2_C_LOSS),
        ],
    );
    common::assert_golden_eq(
        &out.real_returns,
        GOLDEN_TDMPC2_C_RET,
        "tdmpc2-C real_returns drifted",
    );
    common::assert_golden_eq(&out.losses, GOLDEN_TDMPC2_C_LOSS, "tdmpc2-C losses drifted");
}

#[test]
fn dreamer_discrete_matches_golden() {
    let _guard = train_guard();
    let config = dreamer_discrete_config();
    let out = common::repeatable("dreamer_discrete_matches_golden", || {
        world_model::train_dreamer(&config, &|s| CartPole::try_new(s))
            .expect("train_dreamer succeeds")
    });
    common::assert_traces_match(
        "dreamer_discrete_matches_golden",
        config.seed,
        &[
            TraceComparison::new("actor_losses", &out.actor_losses, GOLDEN_DREAMER_D_ACTOR),
            TraceComparison::new("critic_losses", &out.critic_losses, GOLDEN_DREAMER_D_CRITIC),
            TraceComparison::new(
                "imagined_returns",
                &out.imagined_returns,
                GOLDEN_DREAMER_D_IMAG,
            ),
            TraceComparison::new("real_returns", &out.real_returns, GOLDEN_DREAMER_D_RET),
        ],
    );
    common::assert_golden_eq(
        &out.actor_losses,
        GOLDEN_DREAMER_D_ACTOR,
        "dreamer-D actor_losses drifted",
    );
    common::assert_golden_eq(
        &out.critic_losses,
        GOLDEN_DREAMER_D_CRITIC,
        "dreamer-D critic_losses drifted",
    );
    common::assert_golden_eq(
        &out.imagined_returns,
        GOLDEN_DREAMER_D_IMAG,
        "dreamer-D imagined_returns drifted",
    );
    common::assert_golden_eq(
        &out.real_returns,
        GOLDEN_DREAMER_D_RET,
        "dreamer-D real_returns drifted",
    );

    // This return trend checks the world-model update. It does not detect a dead actor gradient;
    // the ignored learning test covers that behavior.
    let (head, tail) = head_tail_mean(&out.imagined_returns, 4);
    assert!(
        tail > head + 0.15,
        "dreamer-D imagined return must climb under imagination-only training: head4 {head:.4} \
         tail4 {tail:.4}\nimagined_returns = {:?}",
        out.imagined_returns
    );
}

#[test]
#[ignore = "prints expected metric traces for review"]
fn capture_golden() {
    let _guard = train_guard();
    let td = tdmpc2::train_tdmpc2(&tdmpc2_discrete_config(), &|s| CartPole::try_new(s))
        .expect("train_tdmpc2 succeeds");
    println!("GOLDEN_TDMPC2_D_RET = {:?}", td.real_returns);
    println!("GOLDEN_TDMPC2_D_LOSS = {:?}", td.losses);
    let tc = tdmpc2_continuous::train_tdmpc2_continuous(&tdmpc2_continuous_config(), &|s| {
        Pendulum::try_new(s)
    })
    .expect("train_tdmpc2_continuous succeeds");
    println!("GOLDEN_TDMPC2_C_RET = {:?}", tc.real_returns);
    println!("GOLDEN_TDMPC2_C_LOSS = {:?}", tc.losses);
    let dd = world_model::train_dreamer(&dreamer_discrete_config(), &|s| CartPole::try_new(s))
        .expect("train_dreamer succeeds");
    println!("GOLDEN_DREAMER_D_ACTOR = {:?}", dd.actor_losses);
    println!("GOLDEN_DREAMER_D_CRITIC = {:?}", dd.critic_losses);
    println!("GOLDEN_DREAMER_D_IMAG = {:?}", dd.imagined_returns);
    println!("GOLDEN_DREAMER_D_RET = {:?}", dd.real_returns);
}
