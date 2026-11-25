//! Tests the restacked vector pixel collector, which had no direct coverage.
//!
//! # Why there is no Gym-versus-Native comparison
//!
//! The six `gym_and_native_lane_sources_train_identically` unit tests (one per algo family, e.g.
//! `oniro::reinforce::tests::gym_and_native_lane_sources_train_identically`) pin the CLI's gym-backed
//! `Lanes` path against the native one for every *vector* env. `PixelCartPole` cannot join that
//! comparison: it is an oniro composite (render + 2-frame stack over `CartPoleEnv`), not a gymnasium
//! `Env`, so `Lanes::gym_discrete` cannot construct it —
//! `crate::algo_env::discrete_lanes` routes `[train] pixel = Some(_)` straight to `Lanes::native`
//! (see `crates/oniro/src/algo_env.rs`, the `discrete_lanes` doc comment: "Pixel observations
//! route to the native backend — `PixelCartPole` is an oniro composite, not a gymnasium `Env`").
//! `Lanes::native` itself documents the same thing and additionally refuses any normalization
//! layer for this backend (construction fails rather than silently dropping it), because
//! normalization state is vector-level and gymnasium owns it. This path has only one backend.
//!
//! # Checks used instead
//!
//! Two tests check the properties a Gym-versus-Native comparison would otherwise cover:
//!
//! 1. [`pixel_native_lane_collection_is_byte_exact_reproducible`] — same-seed, same-script
//!    determinism: two independently constructed `Lanes::native` pixel lane sets, driven by the
//!    identical scripted action stream, must produce bit-identical `SweepRow` streams. This is
//!    the reproducibility half of what the six differentials check (their OTHER half, agreement
//!    with a second backend, has no counterpart here).
//! 2. [`pixel_native_lane_collection_matches_hand_derived_rows`] — a short, fixed rollout whose
//!    `SweepRow` fields are checked element-by-element against an INDEPENDENT re-derivation: the
//!    same seeds are replayed through the plain 4-dim `oniro::env::CartPole` wrapper (identical
//!    `CartPoleConfig::default().with_seed(seed)` construction, so the same env-RNG stream and
//!    physics), and this file's own copy of the render + 2-frame-stack formula (transcribed from
//!    `PixelCartPole::render`/`PixelCartPole::stacked`'s doc comments, not called) is applied to
//!    those raw observations by hand. Matching bit-for-bit shows the `Lanes::native` wiring around
//!    `PixelCartPole` — reset and step order, immediate reset on completion, the distinction
//!    between `step_observation` and `next_observation`, and per-lane ordering are correct. It does
//!    not check the render formula: this file's copy could share a bug with the original. This
//!    change covers the restacked collector, not the renderer.
//!
//! The rollout is short enough (3 sweeps) that CartPole does not terminate for the chosen seeds —
//! confirmed empirically when this test was written, and asserted explicitly below so a future
//! seed/physics change that WOULD terminate fails loudly here instead of silently exercising the
//! untested autoreset-during-hand-derivation branch.
#![cfg(feature = "gymnasium")]

use oniro::env::{CartPole, DiscreteEnv, PixelCartPole};
use oniro::lanes_support::{Discrete, Lanes};

const HEIGHT: usize = 4;
const WIDTH: usize = 4;
const SEEDS: [u64; 2] = [11, 22];
const SWEEPS: usize = 3;

#[must_use]
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Scripted action for `(sweep, lane)` — fixed, not a policy, so both tests compare pure env
/// stepping with no RNG shared between construction and script.
#[must_use]
const fn action_for(sweep: usize, lane: usize) -> usize {
    (sweep + lane) % 2
}

#[must_use]
fn build_pixel_lanes() -> Lanes<Discrete> {
    let envs: Vec<PixelCartPole> = SEEDS
        .iter()
        .map(|seed| {
            PixelCartPole::with_size(*seed, HEIGHT, WIDTH).expect("test fixture operation succeeds")
        })
        .collect();
    Lanes::native(envs, None).expect("test fixture operation succeeds")
}

/// Transcribed from `PixelCartPole::render`'s documented formula (see
/// `crates/oniro/src/toolkit/env.rs`): a 3-wide cart mark on the bottom row, plus the pole as a
/// line rising from the cart, swaying by `sin(theta)`. NOT calling the original — see module doc.
#[expect(
    clippy::cast_sign_loss,
    reason = "The pole length comes from nonnegative image dimensions; preserve Rust's saturating float-to-usize geometry conversion."
)]
#[must_use]
fn expected_render(raw: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut img = vec![0.0f32; h * w];
    let mut put = |r: f32, c: f32| {
        let (r, c) = (r.round() as i32, c.round() as i32);
        if let (Ok(r), Ok(c)) = (usize::try_from(r), usize::try_from(c))
            && r < h
            && c < w
        {
            img[r * w + c] = 1.0;
        }
    };
    let x = raw[0];
    let theta = raw[2];
    let cart_col = ((x + 2.4) / 4.8).clamp(0.0, 1.0) * (w as f32 - 1.0);
    let bottom = h as f32 - 1.0;
    for dc in -1..=1 {
        put(bottom, cart_col + dc as f32);
    }
    let pole_len = h as f32 - 2.0;
    let steps = (pole_len.ceil() as usize).max(1);
    for s in 0..=steps {
        let f = s as f32 / steps as f32;
        put(bottom - f * pole_len, cart_col + theta.sin() * f * pole_len);
    }
    img
}

#[must_use]
fn expected_stack(prev: &[f32], current: &[f32]) -> Vec<f32> {
    let mut obs = prev.to_vec();
    obs.extend_from_slice(current);
    obs
}

/// Test 1: same-seed, same-script reproducibility of the native pixel lane collector.
#[test]
fn pixel_native_lane_collection_is_byte_exact_reproducible() {
    let run = || -> Vec<Vec<u32>> {
        let mut lanes = build_pixel_lanes();
        let mut trace: Vec<Vec<u32>> = lanes
            .reset_all()
            .expect("reset_all succeeds")
            .iter()
            .map(|obs| bits(obs))
            .collect();
        for sweep in 0..SWEEPS {
            let actions: Vec<usize> = (0..SEEDS.len())
                .map(|lane| action_for(sweep, lane))
                .collect();
            let rows = lanes.step_all(&actions).expect("step_all succeeds");
            for row in &rows {
                trace.push(bits(&row.step_observation));
                trace.push(bits(&row.next_observation));
                trace.push(vec![
                    row.reward.to_bits(),
                    u32::from(row.terminated),
                    u32::from(row.truncated),
                ]);
            }
        }
        trace
    };

    let first = run();
    let second = run();
    assert_eq!(
        first, second,
        "the native pixel lane collector must be byte-exact reproducible for the same seeds \
         and action script"
    );
}

/// Test 2: a short fixed rollout checked element-by-element against an independent re-derivation.
#[test]
fn pixel_native_lane_collection_matches_hand_derived_rows() {
    let mut lanes = build_pixel_lanes();
    let mut raw_envs: Vec<CartPole> = SEEDS
        .iter()
        .map(|seed| CartPole::try_new(*seed).expect("CartPole::try_new succeeds"))
        .collect();

    // Reset: PixelCartPole's first frame has no motion, so `prev == current`.
    let lane_reset = lanes.reset_all().expect("reset_all succeeds");
    let mut prev_frames: Vec<Vec<f32>> = Vec::with_capacity(SEEDS.len());
    for (lane, raw_env) in raw_envs.iter_mut().enumerate() {
        let raw_obs = raw_env.reset().expect("reset succeeds");
        let current = expected_render(&raw_obs, HEIGHT, WIDTH);
        let expected = expected_stack(&current, &current);
        assert_eq!(
            bits(&lane_reset[lane]),
            bits(&expected),
            "lane {lane}: reset observation mismatch vs the hand-derived render+stack"
        );
        prev_frames.push(current);
    }

    for sweep in 0..SWEEPS {
        let actions: Vec<usize> = (0..SEEDS.len())
            .map(|lane| action_for(sweep, lane))
            .collect();
        let rows = lanes.step_all(&actions).expect("step_all succeeds");
        assert_eq!(rows.len(), SEEDS.len());
        for (lane, raw_env) in raw_envs.iter_mut().enumerate() {
            let raw_step = raw_env.step(actions[lane]).expect("step succeeds");
            assert!(
                !raw_step.terminated && !raw_step.truncated,
                "sweep {sweep} lane {lane}: rollout was assumed short enough not to terminate \
                 for seed {} — it did; shorten SWEEPS or pick different seeds and re-derive by \
                 hand instead of silently falling into the untested autoreset branch",
                SEEDS[lane]
            );
            assert_eq!(
                raw_step.reward, 1.0,
                "sweep {sweep} lane {lane}: CartPole pays +1 for every surviving step"
            );

            let current = expected_render(&raw_step.observation, HEIGHT, WIDTH);
            let expected_step_obs = expected_stack(&prev_frames[lane], &current);

            let row = &rows[lane];
            assert_eq!(
                bits(&row.step_observation),
                bits(&expected_step_obs),
                "sweep {sweep} lane {lane}: step_observation mismatch vs hand-derived render+stack"
            );
            assert_eq!(
                bits(&row.next_observation),
                bits(&expected_step_obs),
                "sweep {sweep} lane {lane}: not done, so next_observation must equal step_observation"
            );
            assert_eq!(row.reward, 1.0);
            assert!(!row.terminated);
            assert!(!row.truncated);

            prev_frames[lane] = current;
        }
    }
}
