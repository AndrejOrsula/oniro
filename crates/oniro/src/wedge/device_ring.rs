use crate::toolkit::backend::Device;
use crate::toolkit::ring_window;
use crate::toolkit::ring_window::RingLayout;
#[cfg(test)]
use crate::wedge::OBS_DIM;
use burn::tensor::kind::Basic;
use burn::tensor::{Int, Tensor};
use rand::RngExt;
use rand::rngs::StdRng;
use std::ops::Range;

/// Write `value` into rows `rows` of `column` in place. Moving the column out of its field first
/// leaves its buffer a single owner, so `slice_assign` writes the rows directly instead of copying
/// the whole column on every push.
fn assign_rows<const D: usize, K: Basic>(
    column: &mut Tensor<D, K>,
    rows: Range<usize>,
    value: Tensor<D, K>,
) {
    column.inplace(|column| column.slice_assign(rows, value));
}

/// The TD `done` mask of one step's transitions: a real terminal (`terminated = 1`) or the
/// autoreset step that follows it (`first = 1`). The two land on consecutive steps, never the same
/// one (the kernel's reset and live branches are mutually exclusive: reset sets `terminated = 0`,
/// `first = 1`; live sets `first = 0`), so the sum is already in {0, 1}. Marking the autoreset's
/// terminal-to-fresh-init transition done gives it target `r = 0` (no bootstrap across the reset),
/// teaching Q(terminal) = 0 rather than storing a cross-episode edge. The clamp keeps the
/// `(1 - done)` target mask correct even if that kernel invariant ever changes.
pub(super) fn transition_done(terminated: Tensor<1>, first: Tensor<1>) -> Tensor<1> {
    (terminated + first).clamp(0.0, 1.0)
}

/// Device-resident replay of single transitions for the off-policy learners: the observation
/// (`[cap, obs_dim]` state rows or `[cap, C, H, W]` frames), the action (`Int [cap]` or
/// `Float [cap, act_dim]`), reward, next observation and TD `done` mask. Fixed capacity; each push
/// writes its `n` lanes into `n` contiguous slots, and `cap` is a multiple of `n`, so a push never
/// wraps mid-batch. Sampling gathers a flat minibatch by on-device row [`Tensor::select`].
pub(super) struct TransitionReplay<const O: usize, const A: usize, K: Basic = Int> {
    obs: Tensor<O>,
    action: Tensor<A, K>,
    reward: Tensor<1>,
    next_obs: Tensor<O>,
    done: Tensor<1>,
    cap: usize,
    pos: usize,
    filled: usize,
}

/// One sampled minibatch of a [`TransitionReplay`]: `(obs, action, reward, next_obs, done)`.
pub(super) type TransitionBatch<const O: usize, const A: usize, K> =
    (Tensor<O>, Tensor<A, K>, Tensor<1>, Tensor<O>, Tensor<1>);

impl<const O: usize, const A: usize, K: Basic> TransitionReplay<O, A, K> {
    /// An empty replay whose observation rows have shape `obs_shape` (leading `cap`) and whose
    /// action rows have shape `action_shape` (leading `cap`).
    pub(super) fn new(obs_shape: [usize; O], action_shape: [usize; A], device: &Device) -> Self {
        let cap = obs_shape[0];
        assert_eq!(
            action_shape[0], cap,
            "the action column holds one row per replay slot"
        );
        Self {
            obs: Tensor::zeros(obs_shape, device),
            action: Tensor::zeros(action_shape, device),
            reward: Tensor::zeros([cap], device),
            next_obs: Tensor::zeros(obs_shape, device),
            done: Tensor::zeros([cap], device),
            cap,
            pos: 0,
            filled: 0,
        }
    }

    /// Number of populated slots, which gates the learner's updates.
    #[must_use]
    pub(super) const fn filled(&self) -> usize {
        self.filled
    }

    /// Write one step's `n` transitions at the write head, in place.
    pub(super) fn push(
        &mut self,
        obs: Tensor<O>,
        action: Tensor<A, K>,
        reward: Tensor<1>,
        next_obs: Tensor<O>,
        done: Tensor<1>,
    ) {
        let n = obs.dims()[0];
        let rows = self.pos..self.pos + n;
        assert!(
            rows.end <= self.cap,
            "a push of {n} rows at slot {} overruns the {}-slot replay; its capacity must be a \
             multiple of the lane count",
            self.pos,
            self.cap
        );
        assign_rows(&mut self.obs, rows.clone(), obs);
        assign_rows(&mut self.action, rows.clone(), action);
        assign_rows(&mut self.reward, rows.clone(), reward);
        assign_rows(&mut self.next_obs, rows.clone(), next_obs);
        assign_rows(&mut self.done, rows, done);
        self.pos = (self.pos + n) % self.cap;
        self.filled = (self.filled + n).min(self.cap);
    }

    /// Gather the transitions at slots `idx`.
    #[must_use]
    pub(super) fn sample(&self, idx: Tensor<1, Int>) -> TransitionBatch<O, A, K> {
        (
            self.obs.clone().select(0, idx.clone()),
            self.action.clone().select(0, idx.clone()),
            self.reward.clone().select(0, idx.clone()),
            self.next_obs.clone().select(0, idx.clone()),
            self.done.clone().select(0, idx),
        )
    }
}

/// The rank-identical columns + wrap bookkeeping shared by the window rings [`DeviceRing`]
/// (discrete `Int [cap]` action) and [`ContinuousDeviceRing`] (continuous `Float [cap, act_dim]`
/// action) — everything EXCEPT the action buffer, whose rank/dtype is the one genuine difference.
/// Each ring embeds a `RingCore` and keeps its OWN action column, because the window gather
/// reshapes the action to a rank a generic over the action tensor cannot name. A window reads its
/// `w + 1` observations from consecutive rows of one lane, so the rings store no next observation.
/// STEP-MAJOR; `cap` a multiple of the per-push lane count `n`.
struct RingCore {
    obs: Tensor<2>,
    reward: Tensor<1>,
    /// Per-slot terminal flag (0/1): the step ended its episode by a real terminal.
    terminated: Tensor<1>,
    /// Per-slot episode-start flag (0/1): the step is the first of a (possibly autoreset) episode.
    first: Tensor<1>,
    obs_dim: usize,
    cap: usize,
    pos: usize,
    filled: usize,
    /// Per-push lane count (`num_envs`); `cap` is a multiple of this and every push writes exactly `n`.
    n: usize,
}

impl RingCore {
    fn new(cap: usize, n: usize, obs_dim: usize, device: &Device) -> Self {
        assert!(
            cap.is_multiple_of(n),
            "ring capacity {cap} must be a multiple of the {n} lanes each push writes, so a push \
             never wraps mid-batch"
        );
        Self {
            obs: Tensor::zeros([cap, obs_dim], device),
            reward: Tensor::zeros([cap], device),
            terminated: Tensor::zeros([cap], device),
            first: Tensor::zeros([cap], device),
            obs_dim,
            cap,
            pos: 0,
            filled: 0,
            n,
        }
    }

    /// Write the four shared columns for a push of `n` lanes at the current `pos`, in place,
    /// returning the write range `[pos, pos + n)`. Does NOT advance the bookkeeping — the embedding
    /// ring writes its own action column into the SAME range, then calls [`Self::advance`].
    fn push_shared(
        &mut self,
        obs: Tensor<2>,
        reward: Tensor<1>,
        terminated: Tensor<1>,
        first: Tensor<1>,
    ) -> Range<usize> {
        let n = obs.dims()[0];
        let rows = self.pos..self.pos + n; // never wraps mid-push: cap is a multiple of n
        assign_rows(&mut self.obs, rows.clone(), obs);
        assign_rows(&mut self.reward, rows.clone(), reward);
        assign_rows(&mut self.terminated, rows.clone(), terminated);
        assign_rows(&mut self.first, rows.clone(), first);
        rows
    }

    /// Advance the wrap bookkeeping after a push of `n` lanes (called AFTER the action write).
    fn advance(&mut self, n: usize) {
        self.pos = (self.pos + n) % self.cap;
        self.filled = (self.filled + n).min(self.cap);
    }

    /// Gather `batch` random single obs rows from the populated region — the device analogue of
    /// the CPU Dreamer's imagination-start obs draw. Returns `None` when the ring is empty. Rows
    /// are drawn uniformly over the `filled` populated slots.
    #[expect(
        clippy::cast_possible_wrap,
        reason = "Each `0..filled` ring draw becomes a Burn `Int` for resident tensor selection; this sampling loop uses the backend's i32 index representation."
    )]
    fn sample_obs(&self, batch: usize, rng: &mut StdRng) -> Option<Tensor<2>> {
        if self.filled == 0 || batch == 0 {
            return None;
        }
        let device = self.obs.device();
        let idx: Vec<i32> = (0..batch)
            .map(|_| (rng.random_range(0..self.filled)) as i32)
            .collect();
        let idx = Tensor::<1, Int>::from_ints(idx.as_slice(), &device);
        Some(self.obs.clone().select(0, idx))
    }

    /// The current bookkeeping as a [`RingLayout`] for the pure window-index planner.
    #[must_use]
    const fn layout(&self) -> RingLayout {
        RingLayout {
            cap: self.cap,
            n: self.n,
            pos: self.pos,
            filled: self.filled,
        }
    }

    /// Gather the shared columns of `batch` length-`w` windows given the planned index tensors: obs
    /// `[batch, w + 1, obs_dim]`, and reward/terminated/first `[batch, w]`. The embedding ring reuses
    /// `step_idx` for its own action gather.
    #[must_use]
    fn gather_windows_shared(
        &self,
        obs_idx: &Tensor<1, Int>,
        step_idx: &Tensor<1, Int>,
        batch: usize,
        w: usize,
    ) -> (Tensor<3>, Tensor<2>, Tensor<2>, Tensor<2>) {
        (
            self.obs
                .clone()
                .select(0, obs_idx.clone())
                .reshape([batch, w + 1, self.obs_dim]),
            self.reward
                .clone()
                .select(0, step_idx.clone())
                .reshape([batch, w]),
            self.terminated
                .clone()
                .select(0, step_idx.clone())
                .reshape([batch, w]),
            self.first
                .clone()
                .select(0, step_idx.clone())
                .reshape([batch, w]),
        )
    }
}

/// Device-resident sequence ring for the discrete model-based trainers (TD-MPC2, Dreamer): every
/// column is a wgpu tensor so observations never leave the GPU. Fixed-capacity, STEP-MAJOR (each
/// push writes its `n` lanes into `n` contiguous slots, row = write-count, lane = env).
/// [`sample_windows`](Self::sample_windows) gathers `batch` length-`w` per-lane SEQUENCE windows,
/// seam-free and strided, via the pure index math in [`crate::toolkit::ring_window`];
/// [`sample_obs`](Self::sample_obs) draws single observation rows.
///
/// `cap` must be a multiple of the per-push lane count `n` so a push never straddles the wrap
/// boundary (which keeps every row fully populated and windows seam-free — see `ring_window`). The
/// same-rank columns + bookkeeping live in the embedded [`RingCore`]; only the `Int [cap]` action
/// is this ring's own.
pub(super) struct DeviceRing {
    core: RingCore,
    /// The discrete action index per slot (`Int [cap]`) — this ring's own action column.
    action: Tensor<1, Int>,
}

/// One batch of length-`w` SEQUENCE windows gathered from a [`DeviceRing`] (window mode), device
/// resident. `obs` holds the `w + 1` observation rows per window, the per-step columns the `w`
/// transitions; `terminated`/`first` are the raw per-step flags so the model-based trainer can mask
/// post-terminal steps in its multi-step loss (this ring does NOT reject windows spanning a reset).
pub(super) struct WindowBatch {
    pub(super) obs: Tensor<3>,
    pub(super) action: Tensor<2, Int>,
    pub(super) reward: Tensor<2>,
    pub(super) terminated: Tensor<2>,
    pub(super) first: Tensor<2>,
    pub(super) batch: usize,
    pub(super) w: usize,
}

impl DeviceRing {
    /// A ring over the CartPole-shaped observation, equivalent to [`Self::with_obs_dim`] at
    /// [`OBS_DIM`]. Test fixtures only; production callers use the environment's width.
    #[cfg(test)]
    pub(super) fn new(cap: usize, n: usize, device: &Device) -> Self {
        Self::with_obs_dim(cap, n, OBS_DIM, device)
    }

    /// A ring over an observation of the env type's `OBS_DIM` width; the continuous sibling
    /// [`ContinuousDeviceRing::new`] takes `obs_dim` the same way.
    pub(super) fn with_obs_dim(cap: usize, n: usize, obs_dim: usize, device: &Device) -> Self {
        Self {
            core: RingCore::new(cap, n, obs_dim, device),
            action: Tensor::zeros([cap], device),
        }
    }

    /// Number of populated slots, used to decide whether resident trainers can update.
    #[must_use]
    pub(super) const fn filled(&self) -> usize {
        self.core.filled
    }

    /// Write one step's `n` lanes at the write head, in place.
    pub(super) fn push(
        &mut self,
        obs: Tensor<2>,
        action: Tensor<1, Int>,
        reward: Tensor<1>,
        terminated: Tensor<1>,
        first: Tensor<1>,
    ) {
        let rows = self.core.push_shared(obs, reward, terminated, first);
        let n = rows.len();
        assign_rows(&mut self.action, rows, action);
        self.core.advance(n);
    }

    /// Draw `batch` random populated obs rows (see [`RingCore::sample_obs`]).
    pub(super) fn sample_obs(&self, batch: usize, rng: &mut StdRng) -> Option<Tensor<2>> {
        self.core.sample_obs(batch, rng)
    }

    /// Gather `batch` random length-`w` per-lane SEQUENCE windows (window mode). Returns `None`
    /// when no window fits (fewer than `w + 1` populated rows) or the request is degenerate;
    /// otherwise a [`WindowBatch`] whose obs is `[batch, w + 1, OBS_DIM]` and per-step columns are
    /// `[batch, w]`. Windows are seam-free and lane-consistent by construction (see `ring_window`).
    pub(super) fn sample_windows(
        &self,
        batch: usize,
        w: usize,
        rng: &mut StdRng,
    ) -> Option<WindowBatch> {
        let plan = ring_window::plan_windows(&self.core.layout(), w, batch, rng)?;
        let device = self.core.obs.device();
        let obs_idx = Tensor::<1, Int>::from_ints(plan.obs.as_slice(), &device);
        let step_idx = Tensor::<1, Int>::from_ints(plan.step.as_slice(), &device);
        let (obs, reward, terminated, first) = self
            .core
            .gather_windows_shared(&obs_idx, &step_idx, batch, w);
        Some(WindowBatch {
            obs,
            action: self.action.clone().select(0, step_idx).reshape([batch, w]),
            reward,
            terminated,
            first,
            batch,
            w,
        })
    }
}

/// Device-resident experience ring for CONTINUOUS actions — the `Float [cap, act_dim]` action
/// analogue of [`DeviceRing`] (whose action is a discrete `Int [cap]`). Identical STEP-MAJOR
/// storage + wrap discipline; obs never leave the GPU. Serves the model-based continuous resident
/// (resident continuous TD-MPC2) via [`sample_windows`](Self::sample_windows), which reuses the
/// same action-type-AGNOSTIC index math ([`ring_window::plan_windows`]) as the discrete ring — only
/// the action gather differs (a `[cap, act_dim]` `select` + reshape instead of a `[cap]` one).
pub(super) struct ContinuousDeviceRing {
    core: RingCore,
    /// `[cap, act_dim]` continuous actions (the discrete ring's `Int [cap]` becomes `Float`) — this
    /// ring's own action column.
    action: Tensor<2>,
    act_dim: usize,
}

/// One batch of length-`w` SEQUENCE windows from a [`ContinuousDeviceRing`] — the continuous-action
/// analogue of [`WindowBatch`] (`action` is `[batch, w, act_dim]` Float instead of `[batch, w]` Int).
pub(super) struct ContinuousWindowBatch {
    pub(super) obs: Tensor<3>,
    pub(super) action: Tensor<3>,
    pub(super) reward: Tensor<2>,
    pub(super) terminated: Tensor<2>,
    pub(super) first: Tensor<2>,
    pub(super) batch: usize,
    pub(super) w: usize,
    pub(super) act_dim: usize,
}

impl ContinuousDeviceRing {
    pub(super) fn new(
        cap: usize,
        n: usize,
        obs_dim: usize,
        act_dim: usize,
        device: &Device,
    ) -> Self {
        Self {
            core: RingCore::new(cap, n, obs_dim, device),
            action: Tensor::zeros([cap, act_dim], device),
            act_dim,
        }
    }

    /// Number of populated slots, used to decide whether resident trainers can update.
    #[must_use]
    pub(super) const fn filled(&self) -> usize {
        self.core.filled
    }

    /// Draw `batch` random populated obs rows `[batch, obs_dim]` (see [`RingCore::sample_obs`]);
    /// the resident continuous Dreamer seeds imagination from these.
    pub(super) fn sample_obs(&self, batch: usize, rng: &mut StdRng) -> Option<Tensor<2>> {
        self.core.sample_obs(batch, rng)
    }

    /// Write one step's `n` lanes at the write head, in place.
    pub(super) fn push(
        &mut self,
        obs: Tensor<2>,
        action: Tensor<2>,
        reward: Tensor<1>,
        terminated: Tensor<1>,
        first: Tensor<1>,
    ) {
        let rows = self.core.push_shared(obs, reward, terminated, first);
        let n = rows.len();
        assign_rows(&mut self.action, rows, action);
        self.core.advance(n);
    }

    /// Gather `batch` random length-`w` per-lane SEQUENCE windows (window mode). Returns `None`
    /// when no window fits or the request is degenerate; otherwise a [`ContinuousWindowBatch`]
    /// whose obs is `[batch, w + 1, obs_dim]` and action is `[batch, w, act_dim]`. Reuses the
    /// SAME action-type-agnostic index math + shared column gather as [`DeviceRing::sample_windows`].
    pub(super) fn sample_windows(
        &self,
        batch: usize,
        w: usize,
        rng: &mut StdRng,
    ) -> Option<ContinuousWindowBatch> {
        let plan = ring_window::plan_windows(&self.core.layout(), w, batch, rng)?;
        let device = self.core.obs.device();
        let action_dim = self.act_dim;
        let obs_idx = Tensor::<1, Int>::from_ints(plan.obs.as_slice(), &device);
        let step_idx = Tensor::<1, Int>::from_ints(plan.step.as_slice(), &device);
        let (obs, reward, terminated, first) = self
            .core
            .gather_windows_shared(&obs_idx, &step_idx, batch, w);
        Some(ContinuousWindowBatch {
            obs,
            action: self
                .action
                .clone()
                .select(0, step_idx)
                .reshape([batch, w, action_dim]),
            reward,
            terminated,
            first,
            batch,
            w,
            act_dim: action_dim,
        })
    }
}
