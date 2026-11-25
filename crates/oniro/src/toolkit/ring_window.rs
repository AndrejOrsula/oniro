//! Pure host-side index math for sampling `[batch, window]` SEQUENCE windows out of a
//! step-major device replay ring (the substrate for the GPU-resident model-based trainers —
//! e.g. `tdmpc2_resident` — which train on multi-step latent rollouts rather than the single
//! transitions the model-free wedge samples).
//!
//! The device ring stores each collection step's `N`-lane batch in `N` contiguous slots, so its
//! physical layout is STEP-MAJOR: slot `= row * n + lane`, where `row` advances once per
//! collection step and `lane` indexes the parallel env. A single lane's timeline is therefore
//! STRIDED by `n` across rows. A length-`w` window for one lane is the `w+1` observations (and
//! `w` transitions) at consecutive rows of that lane — a strided gather.
//!
//! Two subtleties this module gets right (and unit-tests on the CPU build, so the correctness
//! core is exercised without a GPU):
//!   1. **Ring wrap.** Once full, the physical write head `pos` splits the ring into "newest just
//!      before `pos`" and "oldest at `pos`". Logical rows (oldest -> newest) map to physical rows
//!      `(oldest_row + r) % rows`, so a window is contiguous in LOGICAL time and never straddles
//!      the write seam (which would stitch two unrelated episodes with no boundary marker).
//!   2. **Window fit.** A `w`-transition window spans `w + 1` rows, so only logical start rows in
//!      `[0, filled_rows - 1 - w]` are valid.
//!
//! Episode boundaries WITHIN a valid window are NOT rejected here: the trainer gathers the ring's
//! per-step terminal flags alongside the window and masks post-terminal steps in the loss (as the
//! CPU TD-MPC2 update does), so a window that spans an autoreset contributes only its pre-terminal
//! steps. This module's job is purely the seam-free strided index layout.

use rand::rngs::StdRng;

/// A bookkeeping snapshot of a step-major ring, enough to compute window gather indices.
/// `cap` MUST be a positive multiple of `n` (the per-push lane count) — the ring guarantees this
/// so a push never straddles the wrap boundary, which also makes every row fully populated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RingLayout {
    /// Total slot capacity (a multiple of `n`).
    pub cap: usize,
    /// Parallel env lanes per collection step (the push batch); `>= 1`.
    pub n: usize,
    /// Physical write head in slots (a multiple of `n`); next push overwrites from here.
    pub pos: usize,
    /// Total slots ever written, saturated at `cap` (a multiple of `n`).
    pub filled: usize,
}

impl RingLayout {
    /// Total rows the ring holds (`cap / n`).
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.cap / self.n
    }

    /// Rows currently populated (`filled / n`).
    #[must_use]
    pub const fn filled_rows(&self) -> usize {
        self.filled / self.n
    }

    /// The physical row of the OLDEST live step. Before the ring wraps this is row 0; once full,
    /// the write head `pos` sits on the oldest row (the next to be overwritten).
    #[must_use]
    pub const fn oldest_row(&self) -> usize {
        if self.filled < self.cap {
            0
        } else {
            self.pos / self.n
        }
    }

    /// The number of valid LOGICAL start rows for a window of `w` transition steps (which spans
    /// `w + 1` observation rows). `0` when fewer than `w + 1` rows are populated.
    #[must_use]
    pub const fn valid_start_count(&self, w: usize) -> usize {
        // Valid starts are logical rows `[0, filled_rows - 1 - w]`, i.e. `filled_rows - w` of them.
        self.filled_rows().saturating_sub(w)
    }

    /// The physical slot index for a lane's step at LOGICAL row `logical_row` (relative to the
    /// oldest live row). Wraps around the physical ring; callers keep `logical_row < filled_rows`
    /// so the result is always live data.
    #[must_use]
    pub const fn slot(&self, logical_row: usize, lane: usize) -> usize {
        ((self.oldest_row() + logical_row) % self.rows()) * self.n + lane
    }
}

/// The gather indices for one batch of windows, WINDOW-MAJOR (window `i` occupies the contiguous
/// block `[i * stride, (i + 1) * stride)`), so a device `select(0, .)` + reshape yields
/// `[batch, w + 1, ..]` (obs) and `[batch, w, ..]` (per-step) directly.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct WindowIndices {
    /// `batch * (w + 1)` slots — the `s_0 .. s_w` observation rows of each window.
    pub obs: Vec<i32>,
    /// `batch * w` slots — the `w` transition rows (action / reward / terminal) of each window.
    pub step: Vec<i32>,
    /// The window length `w` (transition steps) these indices were planned for.
    pub w: usize,
    /// The batch size (number of windows).
    pub batch: usize,
}

/// Plan `batch` random length-`w` windows over `layout`, drawing each window's (start row, lane)
/// with `rng` (so sampling is deterministic under a seeded [`StdRng`], matching the wedge's
/// host-side minibatch RNG). Returns `None` when no window fits (fewer than `w + 1` populated
/// rows) or the request/layout is degenerate (`w == 0`, `batch == 0`, or a lane-less `n == 0`
/// ring) — the caller skips the update.
///
/// Each window picks a logical start row uniformly in `[0, valid_start_count(w))` and a lane
/// uniformly in `[0, n)`, then lays out the `w + 1` obs slots and `w` step slots in logical order.
#[cfg_attr(
    not(any(feature = "wedge", test)),
    expect(dead_code, reason = "only the `wedge` feature and tests use this item")
)]
pub fn plan_windows(
    layout: &RingLayout,
    w: usize,
    batch: usize,
    rng: &mut StdRng,
) -> Option<WindowIndices> {
    use rand::RngExt;
    // The degenerate REQUEST/LAYOUT checks must come FIRST: `valid_start_count` divides by
    // `layout.n` (through `filled_rows`), so evaluating `starts` before them turns an `n == 0`
    // layout into a divide-by-zero panic instead of the `None` this function's contract promises.
    if w == 0 || batch == 0 || layout.n == 0 {
        return None;
    }
    let max_slot = layout.cap.checked_sub(1)?;
    if i32::try_from(max_slot).is_err() {
        return None;
    }
    let starts = layout.valid_start_count(w);
    if starts == 0 {
        return None;
    }
    let obs_width = w.checked_add(1)?;
    let obs_len = batch.checked_mul(obs_width)?;
    let step_len = batch.checked_mul(w)?;
    let max_i32_capacity = isize::MAX as usize / size_of::<i32>();
    if obs_len > max_i32_capacity || step_len > max_i32_capacity {
        return None;
    }
    let mut obs = Vec::with_capacity(obs_len);
    let mut step = Vec::with_capacity(step_len);
    for _ in 0..batch {
        let start = rng.random_range(0..starts);
        let lane = rng.random_range(0..layout.n);
        for k in 0..=w {
            obs.push(
                i32::try_from(layout.slot(start + k, lane))
                    .expect("validated ring slot fits tensor index"),
            );
        }
        for k in 0..w {
            step.push(
                i32::try_from(layout.slot(start + k, lane))
                    .expect("validated ring slot fits tensor index"),
            );
        }
    }
    Some(WindowIndices {
        obs,
        step,
        w,
        batch,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    // --- Layout arithmetic (no RNG): the correctness core. ---

    #[test]
    fn rows_and_fill_track_the_ring_geometry() {
        let l = RingLayout {
            cap: 12,
            n: 3,
            pos: 6,
            filled: 9,
        };
        assert_eq!(l.rows(), 4);
        assert_eq!(l.filled_rows(), 3);
        // Not full -> oldest row is 0.
        assert_eq!(l.oldest_row(), 0);
    }

    #[test]
    fn oldest_row_follows_write_head_once_full() {
        // Full ring, write head advanced two rows past the start.
        let l = RingLayout {
            cap: 8,
            n: 2,
            pos: 4,
            filled: 8,
        };
        assert_eq!(l.rows(), 4);
        assert_eq!(l.filled_rows(), 4);
        assert_eq!(l.oldest_row(), 2); // pos / n
    }

    #[test]
    fn valid_start_count_needs_w_plus_one_rows() {
        let l = RingLayout {
            cap: 100,
            n: 10,
            pos: 0,
            filled: 50,
        }; // 5 filled rows
        assert_eq!(l.filled_rows(), 5);
        assert_eq!(l.valid_start_count(0), 5); // trivially, but plan rejects w==0
        assert_eq!(l.valid_start_count(4), 1); // rows 0..=4 -> one start (row 0)
        assert_eq!(l.valid_start_count(5), 0); // needs 6 rows, only 5
        assert_eq!(l.valid_start_count(9), 0);
    }

    #[test]
    fn slot_is_strided_and_seam_free_when_not_full() {
        let l = RingLayout {
            cap: 12,
            n: 3,
            pos: 9,
            filled: 9,
        }; // 3 rows, oldest 0
        // lane 1: rows 0,1,2 -> slots 1, 4, 7 (stride n=3).
        assert_eq!(l.slot(0, 1), 1);
        assert_eq!(l.slot(1, 1), 4);
        assert_eq!(l.slot(2, 1), 7);
    }

    #[test]
    fn slot_wraps_physical_ring_but_stays_logically_contiguous_when_full() {
        // Full ring, oldest_row = 2 (pos/n). Logical rows map physical (2 + r) % 4.
        let l = RingLayout {
            cap: 8,
            n: 2,
            pos: 4,
            filled: 8,
        };
        // lane 0: logical 0->phys2->slot4, 1->phys3->slot6, 2->phys0->slot0, 3->phys1->slot2.
        assert_eq!(l.slot(0, 0), 4);
        assert_eq!(l.slot(1, 0), 6);
        assert_eq!(l.slot(2, 0), 0); // crosses the physical wrap ...
        assert_eq!(l.slot(3, 0), 2); // ... but is the logically-next live row
    }

    // --- Planning (with a seeded RNG): shapes + validity of the emitted indices. ---

    #[test]
    fn plan_rejects_degenerate_and_too_small() {
        let mut rng = StdRng::seed_from_u64(0);
        let small = RingLayout {
            cap: 20,
            n: 4,
            pos: 8,
            filled: 8,
        }; // 2 rows
        assert!(plan_windows(&small, 2, 8, &mut rng).is_none()); // needs 3 rows
        let ok = RingLayout {
            cap: 40,
            n: 4,
            pos: 0,
            filled: 40,
        };
        assert!(plan_windows(&ok, 0, 8, &mut rng).is_none()); // w == 0
        assert!(plan_windows(&ok, 2, 0, &mut rng).is_none()); // batch == 0

        // A lane-less layout must take the SAME `None` exit. `valid_start_count` divides by `n`, so
        // ordering the guard after that arithmetic made this a divide-by-zero panic instead.
        let laneless = RingLayout {
            cap: 0,
            n: 0,
            pos: 0,
            filled: 0,
        };
        assert!(plan_windows(&laneless, 4, 8, &mut rng).is_none()); // n == 0
    }

    #[test]
    fn review_cpu_plan_windows_rejects_byte_capacity_overflow_without_panicking() {
        let max_i32_capacity = isize::MAX as usize / size_of::<i32>();
        let batch = max_i32_capacity / 2 + 1;
        let layout = RingLayout {
            cap: 2,
            n: 1,
            pos: 0,
            filled: 2,
        };
        let mut rng = StdRng::seed_from_u64(0);
        assert!(plan_windows(&layout, 1, batch, &mut rng).is_none());

        assert!(plan_windows(&layout, 1, 0, &mut rng).is_none());
        assert!(plan_windows(&layout, 1, 1, &mut rng).is_some());
    }

    #[test]
    fn review_cpu_plan_windows_rejects_unrepresentable_slots_before_rng_draw() {
        let max_i32_slot = i32::MAX as usize;
        let too_large = RingLayout {
            cap: max_i32_slot + 2,
            n: 1,
            pos: 0,
            filled: max_i32_slot + 2,
        };
        let mut rng = StdRng::seed_from_u64(17);
        let mut untouched_rng = StdRng::seed_from_u64(17);
        assert!(plan_windows(&too_large, 1, 1, &mut rng).is_none());
        assert_eq!(rng.next_u64(), untouched_rng.next_u64());

        let largest_representable = RingLayout {
            cap: max_i32_slot + 1,
            n: 1,
            pos: 0,
            filled: max_i32_slot + 1,
        };
        assert!(plan_windows(&largest_representable, 1, 1, &mut rng).is_some());
    }

    #[test]
    fn plan_emits_window_major_valid_indices() {
        let mut rng = StdRng::seed_from_u64(7);
        let l = RingLayout {
            cap: 40,
            n: 4,
            pos: 0,
            filled: 40,
        }; // 10 rows, full, oldest 0
        let w = 3;
        let batch = 16;
        let idx = plan_windows(&l, w, batch, &mut rng).expect("fits");
        assert_eq!(idx.obs.len(), batch * (w + 1));
        assert_eq!(idx.step.len(), batch * w);
        // Every slot is in range, and within each window the obs slots are one lane, strided by n,
        // logically contiguous (consecutive rows), and the step slots are the obs slots sans last.
        for win in 0..batch {
            let obs = &idx.obs[win * (w + 1)..(win + 1) * (w + 1)];
            let step = &idx.step[win * w..(win + 1) * w];
            let lane = usize::try_from(obs[0]).expect("sampled ring slot is nonnegative") % l.n;
            for (k, &slot) in obs.iter().enumerate() {
                let slot = usize::try_from(slot).expect("sampled ring slot is nonnegative");
                assert!(slot < l.cap);
                assert_eq!(slot % l.n, lane, "same lane across the window");
                // physical row for step k must be the logically-next row of the previous step.
                if k > 0 {
                    let prev_row = usize::try_from(obs[k - 1])
                        .expect("sampled ring slot is nonnegative")
                        / l.n;
                    let this_row = slot / l.n;
                    assert_eq!(this_row, (prev_row + 1) % l.rows(), "logically contiguous");
                }
            }
            assert_eq!(step, &obs[..w], "step slots are the window's first w rows");
        }
    }

    #[test]
    fn plan_windows_do_not_cross_the_write_seam_when_full() {
        // Full, wrapped ring: oldest_row = 3. The seam is between logical row (filled_rows-1) and 0,
        // i.e. physical rows 2 (newest) and 3 (oldest). No planned window may contain both.
        let mut rng = StdRng::seed_from_u64(3);
        let l = RingLayout {
            cap: 8,
            n: 2,
            pos: 6,
            filled: 8,
        }; // rows 4, oldest_row 3
        assert_eq!(l.oldest_row(), 3);
        let w = 2; // 3-row windows
        let idx = plan_windows(&l, w, 64, &mut rng).expect("fits");
        // The forbidden adjacency is physical row 2 immediately followed by physical row 3 within a
        // window (that is the newest->oldest seam). Logical indexing must never produce it.
        for win in 0..idx.batch {
            let obs = &idx.obs[win * (w + 1)..(win + 1) * (w + 1)];
            for pair in obs.windows(2) {
                let a = usize::try_from(pair[0]).expect("sampled ring slot is nonnegative") / l.n;
                let b = usize::try_from(pair[1]).expect("sampled ring slot is nonnegative") / l.n;
                assert!(
                    !(a == 2 && b == 3),
                    "window crossed the write seam: rows {a}->{b}"
                );
            }
        }
    }
}
