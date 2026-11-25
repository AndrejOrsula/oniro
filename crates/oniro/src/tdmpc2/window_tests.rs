//! TD-MPC2's window sampler semantics, kept beside `tdmpc2.rs` so that file stays under its
//! architecture line budget.

use super::collection::sample_windows;
use super::tests;
use rand::SeedableRng;
use rand::rngs::StdRng;

// Window/mask semantics: the genuine CPU/resident difference the module doc flags —
// a window running past an episode boundary is PADDED (valid=0), a TERMINATED boundary zeroes the
// TD bootstrap (done=1) while a TRUNCATED (step-cap) boundary keeps bootstrapping (done=0), and a
// boundary with no stored next obs is excluded from the consistency term (cmask=0). Exact fixtures
// (1-step episodes have a single window start g0=0, so the asserts are rng-independent).
//
// The GPU-resident sampler (`toolkit/ring_window.rs`) does NOT itself mask post-boundary steps —
// by its own doc, that is the consuming trainer's job (mirroring this CPU update). What it DOES
// own and unit-test is the strided-ring index layout underneath: ring wrap (a window never
// straddles the write seam) and window fit (only a bounded range of start rows admits a full
// window) — see that module's doc comment for the strided-ring analogue of the padding this test
// pins on the flat per-episode replay.
#[test]
fn sample_windows_masks_terminal_vs_truncated_boundaries() {
    let (obs_dim, n_actions, horizon) = (2, 2, 3);
    let mut rng = StdRng::seed_from_u64(0);

    // 1-step TERMINATED episode: step 0 valid + done=1; steps 1..2 padded; no next obs -> cmask=0.
    let term = vec![tests::ep(1, true, obs_dim, n_actions)];
    let w = sample_windows(&term, 4, horizon, obs_dim, n_actions, false, &mut rng);
    for b in 0..4 {
        assert_eq!(w.valid[0][b], 1.0, "the single real step is valid");
        assert_eq!(w.valid[1][b], 0.0, "past the 1-step episode -> padded");
        assert_eq!(w.valid[2][b], 0.0);
        assert_eq!(
            w.done[0][b], 1.0,
            "terminated boundary -> done=1 (no TD bootstrap)"
        );
        assert_eq!(
            w.cmask[0][b], 0.0,
            "no stored next obs -> excluded from consistency"
        );
        // Post-boundary steps are padding: `aidx` must stay at its zero-init, never an
        // out-of-range or stale index — this is what keeps the gather safe (module doc).
        assert_eq!(
            w.aidx[1][b], 0,
            "aidx must stay in range (0) on a padded step"
        );
        assert_eq!(
            w.aidx[2][b], 0,
            "aidx must stay in range (0) on a padded step"
        );
    }

    // 1-step TRUNCATED episode: done MUST be 0 (the step-cap still bootstraps), cmask still 0.
    let trunc = vec![tests::ep(1, false, obs_dim, n_actions)];
    let w = sample_windows(&trunc, 4, horizon, obs_dim, n_actions, false, &mut rng);
    for b in 0..4 {
        assert_eq!(w.valid[0][b], 1.0);
        assert_eq!(
            w.done[0][b], 0.0,
            "truncated boundary -> done=0 (bootstraps, not terminal)"
        );
        assert_eq!(w.cmask[0][b], 0.0);
        assert_eq!(
            w.aidx[1][b], 0,
            "aidx must stay in range (0) on a padded step"
        );
        assert_eq!(
            w.aidx[2][b], 0,
            "aidx must stay in range (0) on a padded step"
        );
    }
}

/// `horizon == 1` degenerates the multi-step window sampler to single-transition sampling:
/// `g0` is always drawn from `0..ep.len`, so the lone step is always a real, in-range
/// transition — there is no padding to hit and thus no cross-step structure (a horizon-1
/// window IS the transition mask). Mixed terminated/truncated replay, batch large enough to
/// exercise every episode.
#[test]
fn sample_windows_horizon_one_reduces_to_single_transition() {
    let (obs_dim, n_actions) = (2, 2);
    let mut rng = StdRng::seed_from_u64(3);
    let replay = vec![
        tests::ep(1, true, obs_dim, n_actions),  // terminated, 1-step
        tests::ep(4, false, obs_dim, n_actions), // truncated, longer
    ];
    let w = sample_windows(&replay, 32, 1, obs_dim, n_actions, true, &mut rng);
    assert_eq!(w.valid.len(), 1, "horizon=1 -> exactly one row");
    for b in 0..32 {
        assert_eq!(
            w.valid[0][b], 1.0,
            "the single sampled step is always a real, in-range transition"
        );
        // done/cmask are exactly the single-transition mask: no window ever pads at horizon=1.
        // Exact per-row expectations, computed from the fixed seed=3 draw sequence (episode pick,
        // then g0) via `sample_windows`' length-weighted selection: episode 0 (1-step,
        // terminated) always yields done=1,cmask=0; episode 1 (4-step, truncated) always yields
        // done=0, with cmask=0 only when g0==3 (its last step, no stored next obs) and cmask=1
        // otherwise. These are tautology-free (they pin the exact value, not just "0 or 1") and
        // were captured once via an instrumented run against this fixed seed.
        let expected_done = [
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let expected_cmask = [
            1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0,
            1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
        ];
        assert_eq!(
            w.done[0][b], expected_done[b],
            "done at b={b} must match the exact terminated/truncated draw for seed=3"
        );
        assert_eq!(
            w.cmask[0][b], expected_cmask[b],
            "cmask at b={b} must match the exact stored-next-obs draw for seed=3"
        );
    }
}

// Structural invariants that hold for EVERY sampled window regardless of the random start g0:
// valid is a contiguous prefix (once padded, stays padded); done/cmask imply valid; and done can
// only fire at the LAST valid step (the terminal boundary sets `alive=false`).
#[test]
fn sample_windows_valid_is_contiguous_prefix_with_boundary_only_done() {
    let (obs_dim, n_actions, horizon) = (2, 2, 5);
    let mut rng = StdRng::seed_from_u64(7);
    let replay = vec![
        tests::ep(4, true, obs_dim, n_actions),  // terminated
        tests::ep(3, false, obs_dim, n_actions), // truncated
    ];
    let batch = 64;
    let w = sample_windows(&replay, batch, horizon, obs_dim, n_actions, true, &mut rng);
    for b in 0..batch {
        let mut seen_pad = false;
        let mut last_valid: Option<usize> = None;
        for t in 0..horizon {
            if w.valid[t][b] == 1.0 {
                assert!(
                    !seen_pad,
                    "valid step {t} after a pad -> not a contiguous prefix"
                );
                last_valid = Some(t);
            } else {
                seen_pad = true;
            }
            if w.cmask[t][b] == 1.0 {
                assert_eq!(w.valid[t][b], 1.0, "cmask=1 must imply valid=1");
            }
            if w.done[t][b] == 1.0 {
                assert_eq!(w.valid[t][b], 1.0, "done=1 must imply valid=1");
            }
        }
        let last_valid = last_valid.expect("every window starts at a real transition");
        for t in 0..last_valid {
            assert_eq!(
                w.done[t][b], 0.0,
                "done can only fire at the last valid (boundary) step"
            );
        }
    }
}
