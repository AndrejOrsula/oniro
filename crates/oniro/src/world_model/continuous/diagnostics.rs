//! Manual continuous-Dreamer diagnostics, kept out of the unit-test module: the env-var tuning
//! harness that sweeps the solve recipe without a recompile, and the replay-coverage probe. Both
//! are `#[ignore]`d and do not affect test results. CI runs
//! `tests::dreamer_continuous_pendulum_solves` to check whether training solves Pendulum.
#![expect(
    clippy::field_reassign_with_default,
    reason = "Test config builders assign fields sequentially."
)]

use super::super::DreamerConfig;
use super::entry;
use crate::toolkit::env::Pendulum;
use std::env;

// Full continuous train → eval → (implicit checkpoint-shape) pipeline on Pendulum with the
// DreamerV3 critic (two-hot symlog value head + return-spread-EMA advantage + 8-env batched
// collection). Asserts the pipeline RUNS end-to-end and produces finite, non-divergent eval
// returns.
//
// This harness's default recipe (score-function actor, two-hot symlog critic) does not solve the
// swing-up: greedy eval stays near the zero-torque return (≈ -1350), because imagination starts
// from the replay's bottom-heavy states and the critic never values the upright region. It checks
// only a finite, deterministic end-to-end run; `tests::dreamer_continuous_pendulum_solves` is the
// solve proof. Run: `cargo test -p oniro --lib dreamer_continuous_pendulum_pipeline -- --ignored
// --nocapture`.
#[test]
#[ignore = "dreamer continuous pendulum tuning harness; run manually"]
fn dreamer_continuous_pendulum_pipeline() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    // Tuning harness: env-var overridable so the DreamerV3 solve recipe can be swept
    // without a recompile. Defaults reproduce the baseline config.
    let uz = |k: &str, d: usize| env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let f32v = |k: &str, d: f32| env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let f64v = |k: &str, d: f64| env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let u64v = |k: &str, d: u64| env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let boolv = |k: &str, d: bool| env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);

    let mut c = DreamerConfig::default();
    c.seed = u64v("DR_SEED", 0);
    c.rounds = uz("DR_ROUNDS", 12);
    c.episodes_per_round = uz("DR_EPR", 8);
    c.pretrain_wm_steps = uz("DR_PREWM", 200);
    c.wm_steps_per_round = uz("DR_WMS", 30);
    c.ac_steps_per_round = uz("DR_ACS", 20);
    c.imag_batch = uz("DR_IB", 32);
    c.imag_horizon = uz("DR_IH", 15);
    c.gamma = f32v("DR_GAMMA", 0.99);
    c.lambda = f32v("DR_LAMBDA", 0.95);
    c.actor_lr = f64v("DR_ALR", 4e-4);
    c.critic_lr = f64v("DR_CLR", 4e-4);
    c.entropy_coef = f32v("DR_ENT", 1e-2);
    c.entropy_coef_end = env::var("DR_ENT_END").ok().and_then(|v| v.parse().ok());
    c.critic_ema_tau = f32v("DR_TAU", 0.98);
    c.eval_every = uz("DR_EVAL_EVERY", 4);
    c.eval_episodes_real = uz("DR_EVAL_EP", 4);
    // DreamerV3 critic + advantage (robust to Pendulum's large negative returns).
    c.value_bins = uz("DR_VBINS", 41);
    c.value_symlog_range = f32v("DR_VRANGE", 8.0);
    c.adv_return_ema = boolv("DR_EMA", true);
    c.return_ema_decay = f32v("DR_EMA_DECAY", 0.99);
    // DreamerV3 world-model machinery: unimix on the latent + free-bits floor.
    c.world_model.rssm.unimix = f32v("DR_UNIMIX", 0.0);
    c.world_model.rssm.free_bits = f64v("DR_FREEBITS", c.world_model.rssm.free_bits);
    c.world_model.rssm.reward_bins = uz("DR_REWARD_BINS", 0);
    c.world_model.rssm.reward_symlog_range = f32v("DR_REWARD_RANGE", 6.0);
    // Imagination actor + latent distribution. `boolv` parses "true"/"false".
    c.pathwise = boolv("DR_PATHWISE", false);
    c.imagine_hard_latent = boolv("DR_HARD_IMAG", false);
    c.actor_grad_clip = env::var("DR_GCLIP").ok().and_then(|v| v.parse().ok());
    c.verbose = env::var_os("DREAMER_VERBOSE").is_some();
    c.world_model.reinforce.max_episode_steps = uz("DR_MAXSTEPS", 200);
    c.world_model.snapshot_count = uz("DR_SNAP", 2);
    c.world_model.episodes_per_snapshot = uz("DR_SNAP_EP", 8);
    let num_envs = uz("DR_NENV", 8);

    // N-env batched collection: one actor forward per step over all lanes (fast on CPU).
    let out = entry::train_dreamer_continuous(&c, &|seed| Pendulum::try_new(seed), num_envs)
        .expect("continuous dreamer trains on pendulum");
    let best = out
        .real_returns
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let last = out.real_returns.last().copied().unwrap_or(f32::NAN);
    println!(
        "DR_RESULT best={best:.1} last={last:.1} curve={:?}",
        out.real_returns
    );
    assert!(
        !out.real_returns.is_empty() && out.real_returns.iter().all(|r| r.is_finite()),
        "eval returns must be finite"
    );
    // WORSE-THAN-RANDOM floor. A 200-step Pendulum episode bottoms out near -3300 (per-step
    // cost floor ≈ -16.3), so the previous `-3000` threshold admitted ~92% of the achievable
    // range, so even a policy worse than random passed. Random / zero-torque is ~ -1200..-1600
    // and this harness's DEFAULT config measures ~ -1350, so -1800 sits just below the random
    // band. A run can fail to solve and still pass this check, while a degraded run fails. The
    // full curve prints either way. The solve threshold is checked by
    // `dreamer_continuous_pendulum_solves`: best > -250.
    assert!(
        best > -1800.0,
        "continuous Dreamer eval must stay above random (~ -1200..-1600); best={best}"
    );
}

// DIAGNOSTIC: does the collection (uniform-random prefill + exploring-policy rounds) ever
// reach the UPRIGHT region? Prints the max `symlog(cos θ)` stored (upright ≈ 0.693) and the
// fraction of near-upright states. If max stays low + frac ~0, imagination-Dreamer faces a
// DATA wall (no WM machinery can help), which is the crux of the Pendulum-solve difficulty.
// Run: `cargo test -p oniro --lib dreamer_continuous_replay_coverage -- --ignored --nocapture`.
#[test]
#[ignore = "dreamer continuous replay coverage diagnostic; run manually when investigating data coverage"]
fn dreamer_continuous_replay_coverage() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let mut c = DreamerConfig::default();
    c.seed = 0;
    c.rounds = 30; // prefill (uniform random) + 30 exploring-policy collection rounds
    c.episodes_per_round = 8;
    c.pretrain_wm_steps = 50;
    c.wm_steps_per_round = 10;
    c.ac_steps_per_round = 5;
    c.imag_batch = 16;
    c.imag_horizon = 15;
    c.value_bins = 41;
    c.value_symlog_range = 8.0;
    c.world_model.rssm.unimix = 0.01;
    c.world_model.reinforce.max_episode_steps = 200;
    c.world_model.snapshot_count = 4;
    c.world_model.episodes_per_snapshot = 16; // sizeable uniform-random prefill
    let (_out, dreamer) =
        entry::dreamer_continuous_run(&c, &|seed| Pendulum::try_new(seed), None, None, 8)
            .expect("continuous dreamer collects on pendulum");
    let (total, max_c, frac) = dreamer.replay_upright_stats();
    let approx_cos = max_c.signum() * (max_c.abs().exp() - 1.0); // symexp -> cos θ
    println!(
        "REPLAY_COVERAGE total={total} max_symlog_cos={max_c:.3} (cos≈{approx_cos:.3}, upright=0.693) upright_frac={frac:.4}"
    );
    assert!(total > 0, "replay must be populated");
}
