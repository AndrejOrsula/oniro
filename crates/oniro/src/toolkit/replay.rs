//! The replay / curriculum data layer: collected episodes, behavioural-curriculum
//! rollouts under frozen policies, and windowed batch sampling for sequence
//! training. Generic over any [`crate::env::DiscreteEnv`]; observation / action dimensionality
//! is supplied at runtime (by the env for collection, as explicit arguments for
//! the tensor-stacking helpers).
use burn::tensor::{Device, Tensor, TensorData};
use rand::RngExt;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};

use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::transitions;
use crate::{OniroError, validation};
#[cfg(test)]
use std::cell::Cell;
use std::slice;

/// One sampled window batch of observations, actions, rewards, continuation targets, and mask.
#[derive(Debug)]
#[non_exhaustive]
pub struct WindowBatch {
    pub obs: Tensor<3>,
    pub act: Tensor<3>,
    pub rew: Tensor<3>,
    pub cont: Tensor<3>,
    pub mask: Tensor<2>,
}

/// A policy that can choose an action for one observation — the curriculum source
/// (decouples the data layer from any specific agent: REINFORCE snapshots, a
/// scripted controller, etc. all qualify).
pub trait Policy {
    fn act(&self, observation: &[f32], rng: &mut StdRng) -> crate::Result<usize>;
}

/// A full collected episode (reset → terminal/cap): the raw material for both
/// windowed training and the long-horizon eval. `observations` is `len*obs_dim`
/// and `actions` is `len*n_actions` (one-hot), both row-major. `Serialize`/
/// `Deserialize` let the replay buffer be checkpointed for full-state resume.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EpisodeData {
    pub observations: Vec<f32>,
    pub actions: Vec<f32>,
    pub rewards: Vec<f32>,
    pub len: usize,
    /// Ended by a real termination (a fall / goal), not truncation / the step cap.
    pub terminated: bool,
}

/// Upper bound on the conservatively ESTIMATED retained episodic-replay footprint a native
/// training run may plan for.
///
/// The four episodic replays are bare `Vec<EpisodeData>`, UNCAPPED BY DEFAULT — that default
/// is the byte-exactness contract, and bounding growth is the opt-in per-family
/// `replay_capacity_episodes` FIFO cap enforced by [`push_replay_capped`] for live collection and
/// [`apply_replay_cap`] after wholesale replacement. Before this budget, a
/// runaway configuration had nothing to refuse it: it simply grew until the host ran out of memory,
/// with no diagnostic naming the cause. Call sites pass the CAPPED episode count when a cap is set
/// (`min(total, cap)`), so a capped run is admitted for the window it actually holds resident.
///
/// **Why 16 GiB, and why a fixed constant.** The limit has to admit everything that ships, so it was
/// derived from the largest shipped recipes rather than chosen: `continuous_tdmpc2_solves_pendulum`
/// (80 episodes x 200 steps, `obs_dim` 3, `action_width` 1) estimates ~639 KiB, and
/// `dreamer_learns_to_control_cartpole` (240 episodes x 200 steps, `obs_dim` 4, `action_width` 2)
/// estimates ~2.6 MiB. 16 GiB clears the larger of those by three orders of magnitude while still
/// refusing the runaway case this budget exists for. A fixed constant with no override is
/// deliberate: it is exactly the shape `tdmpc2::model::planner::MAX_PLAN_TABLE_BYTES` uses
/// for the planner table, and one idiom for resource budgets is worth more than a tunable. **If a
/// legitimate configuration is ever refused, RAISE THIS CONSTANT — do not weaken the estimate to
/// fit.**
pub(crate) const MAX_REPLAY_BYTES: u64 = 16_u64 << 30;

/// Capacity reserve for every replay-owned `Vec`: push growth can retain nearly twice the logical
/// length. This factor also applies to the outer `Vec<EpisodeData>`.
const REPLAY_VEC_CAPACITY_FACTOR: u64 = 2;

/// Fixed allocation-size-class quantum used by admission accounting. This is a portable reserve,
/// not a claim about a particular process allocator; each inner payload and the outer header block
/// is rounded up independently.
const REPLAY_ALLOCATION_QUANTUM_BYTES: u64 = 64;

/// The estimated episodic-replay footprint of one training configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReplayBudget {
    pub(crate) episodes: usize,
    pub(crate) bytes: u64,
}

/// One family's episodic-data estimate for a run's cold start: the admitted replay
/// ([`replay_budget`]) plus the per-lane in-progress episode buffers that estimate excludes.
///
/// Only the CPU trainers that retain a `Vec<EpisodeData>` replay (Dreamer and TD-MPC2, both
/// action spaces) produce one; it feeds the public [`crate::ResourceEstimate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EpisodicReplayEstimate {
    pub(crate) replay: ReplayBudget,
    pub(crate) lane_buffer_bytes: u64,
}

impl EpisodicReplayEstimate {
    /// Pair an admitted `replay` with `num_envs` in-progress lane buffers, each priced as one
    /// `max_episode_steps` episode by the same pricing as [`replay_budget`] but without its
    /// budget verdict: the run never refuses its lane buffers, so neither does the estimate.
    /// `family` prefixes an (unreachable in practice) overflow refusal like the family's own
    /// replay refusals.
    pub(crate) fn with_lane_buffers(
        replay: ReplayBudget,
        num_envs: usize,
        max_episode_steps: usize,
        obs_dim: usize,
        action_width: usize,
        family: &str,
    ) -> crate::Result<Self> {
        let lane_buffer_bytes =
            replay_estimate_bytes(num_envs, max_episode_steps, obs_dim, action_width).map_err(
                |detail| {
                    OniroError::InvalidConfig(format!(
                        "{family}: in-progress lane buffers: {detail}"
                    ))
                },
            )?;
        Ok(Self {
            replay,
            lane_buffer_bytes,
        })
    }
}

/// Report a refusal on the telemetry seam and hand the detail back to the caller.
///
/// One event per DECISION, never per episode or per step: a run reaches this a fixed handful of
/// times, at config validation, so the target and fields stay bounded.
#[must_use]
fn refuse_replay(detail: String) -> String {
    tracing::warn!(
        target: "oniro::replay",
        byte_budget = MAX_REPLAY_BYTES,
        "replay budget refused: {detail}"
    );
    detail
}

/// Estimate an episodic replay's retained footprint and refuse it if it exceeds
/// [`MAX_REPLAY_BYTES`].
///
/// `action_width` is `n_actions` for a discrete env (actions are stored ONE-HOT — see
/// [`EpisodeData`]) and `act_dim` for a continuous one. Passing 1 for a discrete env understates the
/// footprint in proportion to the action count, which is precisely where a naive estimate fails
/// worst, so callers must resolve it from the action space rather than assume.
///
/// The estimate prices three worst-case per-step payloads (`observations`, `actions` and
/// `rewards`), reserves twice their logical length, rounds every payload allocation to a
/// 64-byte quantum, and reserves twice the logical outer `Vec<EpisodeData>` headers. It is a
/// conservative retained-data admission estimate, not a measurement of allocator metadata or
/// transient checkpoint serialization buffers.
///
/// `Err` carries the refusal detail, which always names the ESTIMATE and the BUDGET it broke, so
/// each family can wrap it in its own error vocabulary while the numbers and the verdict stay
/// identical across them.
fn replay_allocation_bytes(elements: u64, element_bytes: u64, label: &str) -> Result<u64, String> {
    if elements == 0 {
        return Ok(0);
    }
    let reserved = elements
        .checked_mul(element_bytes)
        .and_then(|bytes| bytes.checked_mul(REPLAY_VEC_CAPACITY_FACTOR))
        .ok_or_else(|| {
            format!(
                "{label} allocation overflows while reserving {REPLAY_VEC_CAPACITY_FACTOR}x Vec capacity"
            )
        })?;
    reserved
        .checked_add(REPLAY_ALLOCATION_QUANTUM_BYTES - 1)
        .map(|bytes| {
            (bytes / REPLAY_ALLOCATION_QUANTUM_BYTES) * REPLAY_ALLOCATION_QUANTUM_BYTES
        })
        .ok_or_else(|| {
            format!(
                "{label} allocation overflows while rounding to {REPLAY_ALLOCATION_QUANTUM_BYTES} bytes"
            )
        })
}

/// The conservative retained-bytes price of `episodes` episodes of up to `max_episode_steps`
/// steps, with no budget verdict and no telemetry: the pricing half of [`replay_budget`], shared
/// with the in-progress lane-buffer estimate
/// ([`EpisodicReplayEstimate::with_lane_buffers`]). `Err` carries the overflow detail that
/// [`replay_budget`] reports as its refusal.
fn replay_estimate_bytes(
    episodes: usize,
    max_episode_steps: usize,
    obs_dim: usize,
    action_width: usize,
) -> Result<u64, String> {
    let max_episode_steps_wide = u64::try_from(max_episode_steps).map_err(|_| {
        format!("maximum episode length {max_episode_steps} cannot be represented as u64")
    })?;
    let obs_dim_wide = u64::try_from(obs_dim)
        .map_err(|_| format!("observation dimension {obs_dim} cannot be represented as u64"))?;
    let action_width_wide = u64::try_from(action_width)
        .map_err(|_| format!("action width {action_width} cannot be represented as u64"))?;
    let episode_header = u64::try_from(size_of::<EpisodeData>())
        .map_err(|_| "EpisodeData header size cannot be represented as u64".to_string())?;
    let f32_bytes = u64::try_from(size_of::<f32>())
        .map_err(|_| "f32 size cannot be represented as u64".to_string())?;
    let observation_elements = max_episode_steps_wide
        .checked_mul(obs_dim_wide)
        .ok_or_else(|| "replay observation element count overflows".to_string())?;
    let action_elements = max_episode_steps_wide
        .checked_mul(action_width_wide)
        .ok_or_else(|| "replay action element count overflows".to_string())?;
    let observation_bytes =
        replay_allocation_bytes(observation_elements, f32_bytes, "observations")?;
    let action_bytes = replay_allocation_bytes(action_elements, f32_bytes, "actions")?;
    let reward_bytes = replay_allocation_bytes(max_episode_steps_wide, f32_bytes, "rewards")?;
    let per_episode = observation_bytes
        .checked_add(action_bytes)
        .and_then(|bytes| bytes.checked_add(reward_bytes))
        .ok_or_else(|| "per-episode replay allocations overflow".to_string())?;
    let episodes_wide = u64::try_from(episodes)
        .map_err(|_| format!("episode count {episodes} cannot be represented as u64"))?;
    let payload_bytes = episodes_wide
        .checked_mul(per_episode)
        .ok_or_else(|| format!("{episodes} episodes of {per_episode} bytes each overflow usize"))?;
    let outer_header_bytes =
        replay_allocation_bytes(episodes_wide, episode_header, "episode headers")?;
    payload_bytes
        .checked_add(outer_header_bytes)
        .ok_or_else(|| "replay payload plus outer headers overflow".to_string())
}

pub(crate) fn replay_budget(
    episodes: usize,
    max_episode_steps: usize,
    obs_dim: usize,
    action_width: usize,
) -> Result<ReplayBudget, String> {
    let bytes = replay_estimate_bytes(episodes, max_episode_steps, obs_dim, action_width)
        .map_err(refuse_replay)?;
    if bytes > MAX_REPLAY_BYTES {
        return Err(refuse_replay(format!(
            "{episodes} episodes of up to {max_episode_steps} steps at observation dimension \
             {obs_dim} and action width {action_width} estimate {bytes} bytes of episodic replay \
             resident at once, above the {MAX_REPLAY_BYTES}-byte budget; without a \
             `replay_capacity_episodes` cap the run grows monotonically until it exhausts available \
             memory, and with one this cap is itself too large for the budget"
        )));
    }
    let budget = ReplayBudget { episodes, bytes };
    // Report the ADMITTED estimate too, not just refusals. Symmetric with `refuse_replay` on the
    // same target, and still one event per DECISION rather than per episode or per step: an
    // operator who wants to know what a configuration will cost should not have to breach the budget
    // to find out. The families' validators return this value; training discards it, and
    // `crate::estimate_resources` publishes it as the run's replay estimate.
    tracing::debug!(
        target: "oniro::replay",
        episodes = budget.episodes,
        estimated_bytes = budget.bytes,
        byte_budget = MAX_REPLAY_BYTES,
        "replay budget admitted"
    );
    Ok(budget)
}

/// Enforce an optional episode-count cap by evicting the OLDEST episodes first.
///
/// `None` is every family's default and preserves byte-exact output by retaining all episodes.
/// `Some(cap)` drains from the front (collection order)
/// until at most `cap` episodes remain: FIFO, deterministic, and independent of episode CONTENT,
/// so a capped run is still bit-reproducible for a fixed seed — it just trains on a sliding window
/// instead of the full history, which is why turning it on is an explicit, per-config decision and
/// never a default.
///
/// Use this after a wholesale buffer replacement. Live collection must use
/// [`push_replay_capped`], which evicts before insertion and therefore avoids transient `Vec`
/// growth past the retained window. Deliberately NO telemetry here: the discipline is one
/// event per DECISION, and the decision (the capped episode budget) is already reported by
/// [`replay_budget`] at config validation.
pub(crate) fn apply_replay_cap(replay: &mut Vec<EpisodeData>, cap: Option<usize>) {
    let Some(cap) = cap else { return };
    if replay.len() > cap {
        let excess = replay.len() - cap;
        replay.drain(..excess);
    }
    if replay.capacity() > cap {
        replay.shrink_to(cap);
    }
}

/// Insert one episode without transiently growing a capped replay past its retained window.
/// Uncapped insertion is the original `Vec::push` path. A zero cap is tolerated defensively by
/// retaining nothing; every public trainer rejects it during validation.
pub(crate) fn push_replay_capped(
    replay: &mut Vec<EpisodeData>,
    episode: EpisodeData,
    cap: Option<usize>,
) {
    if let Some(cap) = cap {
        if cap == 0 {
            replay.clear();
            replay.shrink_to_fit();
            return;
        }
        if replay.len() >= cap {
            let excess = replay.len() - cap + 1;
            replay.drain(..excess);
        }
    }
    replay.push(episode);
    if let Some(cap) = cap
        && replay.capacity() > cap
    {
        replay.shrink_to(cap);
    }
}

/// A flat off-policy transition replay `(s, a, r, s', done)` for SAC — a fixed-capacity ring buffer
/// held host-side.
///
/// The action is stored as flat f32 (`act_dim` values for a continuous action, or a single
/// index-as-f32 for a discrete one), so ONE buffer serves both SAC variants. `Self::sample` returns
/// host arrays the agent tensorises on its backend, keeping the buffer backend-agnostic.
#[derive(Debug)]
pub struct TransitionReplay {
    obs: Vec<f32>,      // [cap * obs_dim]
    act: Vec<f32>,      // [cap * act_dim]
    rew: Vec<f32>,      // [cap]
    next_obs: Vec<f32>, // [cap * obs_dim]
    done: Vec<f32>,     // [cap] (1.0 = real termination)
    obs_dim: usize,
    act_dim: usize,
    cap: usize,
    pos: usize,
    filled: usize,
}

/// One sampled minibatch of transitions, host-side row-major flats + `batch` count — ready to
/// tensorise on the agent's backend.
#[derive(Debug)]
#[non_exhaustive]
pub struct TransitionBatch {
    pub obs: Vec<f32>,      // [batch * obs_dim]
    pub act: Vec<f32>,      // [batch * act_dim]
    pub rew: Vec<f32>,      // [batch]
    pub next_obs: Vec<f32>, // [batch * obs_dim]
    pub done: Vec<f32>,     // [batch]
}

fn validate_vec_capacity<T>(len: usize, column: &str) -> crate::Result<()> {
    let max_len = isize::MAX as usize / size_of::<T>();
    if len > max_len {
        return Err(OniroError::Replay(format!(
            "replay {column} exceeds Vec byte capacity"
        )));
    }
    Ok(())
}

impl TransitionReplay {
    /// Unchecked-call convenience over [`Self::try_new`] for tests.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::try_new`] refuses the dimensions.
    #[cfg(test)]
    #[must_use]
    pub fn new(cap: usize, obs_dim: usize, act_dim: usize) -> Self {
        Self::try_new(cap, obs_dim, act_dim)
            .expect("TransitionReplay dimensions must be preflighted before allocation")
    }

    /// Checked constructor for caller-controlled replay dimensions. All
    /// Products and backing-vector byte capacities are checked before allocation.
    ///
    /// # Errors
    ///
    /// Returns an error if `cap`, `obs_dim` or `act_dim` is zero, if a capacity × width product overflows, or if a backing vector would exceed
    /// `isize::MAX` bytes.
    pub fn try_new(cap: usize, obs_dim: usize, act_dim: usize) -> crate::Result<Self> {
        Self::validate_dimensions(cap, obs_dim, act_dim)?;
        let obs_len = cap.checked_mul(obs_dim).ok_or_else(|| {
            OniroError::Replay("replay capacity × observation dimension overflows".to_string())
        })?;
        let act_len = cap.checked_mul(act_dim).ok_or_else(|| {
            OniroError::Replay("replay capacity × action dimension overflows".to_string())
        })?;
        Ok(Self {
            obs: vec![0.0; obs_len],
            act: vec![0.0; act_len],
            rew: vec![0.0; cap],
            next_obs: vec![0.0; obs_len],
            done: vec![0.0; cap],
            obs_dim,
            act_dim,
            cap,
            pos: 0,
            filled: 0,
        })
    }

    /// Check replay dimensions without allocating.
    ///
    /// # Errors
    ///
    /// Returns an error if `cap`, `obs_dim` or `act_dim` is zero, if a capacity × width product overflows, or if a backing vector would exceed
    /// `isize::MAX` bytes.
    pub fn validate_dimensions(cap: usize, obs_dim: usize, act_dim: usize) -> crate::Result<()> {
        if cap == 0 || obs_dim == 0 || act_dim == 0 {
            return Err(OniroError::Replay(
                "replay capacity and observation/action dimensions must be greater than zero"
                    .to_string(),
            ));
        }
        let obs_len = cap.checked_mul(obs_dim).ok_or_else(|| {
            OniroError::Replay("replay capacity × observation dimension overflows".to_string())
        })?;
        let act_len = cap.checked_mul(act_dim).ok_or_else(|| {
            OniroError::Replay("replay capacity × action dimension overflows".to_string())
        })?;
        validate_vec_capacity::<f32>(obs_len, "observation allocation")?;
        validate_vec_capacity::<f32>(act_len, "action allocation")?;
        validate_vec_capacity::<f32>(cap, "scalar allocation")?;
        Ok(())
    }

    /// Checked transition insertion for direct trainer integrations.
    ///
    /// # Errors
    ///
    /// Returns an error if `obs`, `next_obs` or `act` has the wrong width, or if any of their
    /// values or `rew` is non-finite.
    pub fn try_push(
        &mut self,
        obs: &[f32],
        act: &[f32],
        rew: f32,
        next_obs: &[f32],
        done: bool,
    ) -> crate::Result<()> {
        if obs.len() != self.obs_dim || next_obs.len() != self.obs_dim {
            return Err(OniroError::Replay(format!(
                "replay observation width mismatch: expected {}, got {} and {}",
                self.obs_dim,
                obs.len(),
                next_obs.len()
            )));
        }
        if act.len() != self.act_dim {
            return Err(OniroError::Replay(format!(
                "replay action width mismatch: expected {}, got {}",
                self.act_dim,
                act.len()
            )));
        }
        if !rew.is_finite()
            || obs
                .iter()
                .chain(next_obs)
                .chain(act)
                .any(|value| !value.is_finite())
        {
            return Err(OniroError::Replay(
                "replay transition contains a non-finite scalar".to_string(),
            ));
        }
        let (obs_dim, action_dim, p) = (self.obs_dim, self.act_dim, self.pos);
        self.obs[p * obs_dim..(p + 1) * obs_dim].copy_from_slice(obs);
        self.act[p * action_dim..(p + 1) * action_dim].copy_from_slice(act);
        self.next_obs[p * obs_dim..(p + 1) * obs_dim].copy_from_slice(next_obs);
        self.rew[p] = rew;
        self.done[p] = if done { 1.0 } else { 0.0 };
        self.pos = (self.pos + 1) % self.cap;
        self.filled = (self.filled + 1).min(self.cap);
        Ok(())
    }

    /// Checked sampling wrapper. It rejects empty/zero batches and checks the
    /// host output capacities before allocation.
    ///
    /// # Errors
    ///
    /// Returns an error if `batch` is zero, if the buffer is empty, if a batch × width product
    /// overflows, or if an output vector would exceed `isize::MAX` bytes.
    pub fn try_sample(&self, batch: usize, rng: &mut StdRng) -> crate::Result<TransitionBatch> {
        if batch == 0 {
            return Err(OniroError::Replay(
                "replay sample batch must be greater than zero".to_string(),
            ));
        }
        if self.filled == 0 {
            return Err(OniroError::Replay(
                "cannot sample an empty replay buffer".to_string(),
            ));
        }
        let obs_len = batch.checked_mul(self.obs_dim).ok_or_else(|| {
            OniroError::Replay("sample batch × observation dimension overflows".to_string())
        })?;
        let act_len = batch.checked_mul(self.act_dim).ok_or_else(|| {
            OniroError::Replay("sample batch × action dimension overflows".to_string())
        })?;
        validate_vec_capacity::<f32>(obs_len, "sample observation allocation")?;
        validate_vec_capacity::<f32>(act_len, "sample action allocation")?;
        validate_vec_capacity::<f32>(batch, "sample scalar allocation")?;
        let (obs_dim, action_dim) = (self.obs_dim, self.act_dim);
        let mut out = TransitionBatch {
            obs: Vec::with_capacity(obs_len),
            act: Vec::with_capacity(act_len),
            rew: Vec::with_capacity(batch),
            next_obs: Vec::with_capacity(obs_len),
            done: Vec::with_capacity(batch),
        };
        for _ in 0..batch {
            let j = rng.random_range(0..self.filled);
            out.obs
                .extend_from_slice(&self.obs[j * obs_dim..(j + 1) * obs_dim]);
            out.act
                .extend_from_slice(&self.act[j * action_dim..(j + 1) * action_dim]);
            out.next_obs
                .extend_from_slice(&self.next_obs[j * obs_dim..(j + 1) * obs_dim]);
            out.rew.push(self.rew[j]);
            out.done.push(self.done[j]);
        }
        Ok(out)
    }

    /// Push one transition (overwriting the oldest once full).
    ///
    /// # Panics
    ///
    /// Panics if [`Self::try_push`] refuses the transition.
    #[cfg(test)]
    pub fn push(&mut self, obs: &[f32], act: &[f32], rew: f32, next_obs: &[f32], done: bool) {
        self.try_push(obs, act, rew, next_obs, done)
            .expect("TransitionReplay transition must be valid");
    }

    /// Sample `batch` transitions uniformly with replacement (host arrays for the agent).
    ///
    /// Requires a NON-EMPTY buffer. The draw is over `0..filled`, i.e. exactly the written slots;
    /// widening it to `0..filled.max(1)` would make slot 0 legal on an empty ring and hand the
    /// caller `batch` copies of the zero-initialised row `new` left there — a FABRICATED
    /// `(s=0, a=0, r=0, s'=0, done=0)` transition that a critic update would regress on as if it
    /// were real. Callers wait for `total_steps >= warmup_steps.max(batch_size)`; validation also
    /// requires `batch_size >= 1`. Thus `filled >= 1` at every real update, as asserted here,
    /// contract rather than papering over its violation, mirroring the device-side ring's `None`.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::try_sample`] refuses the request, including on an empty buffer.
    #[cfg(test)]
    pub fn sample(&self, batch: usize, rng: &mut StdRng) -> TransitionBatch {
        self.try_sample(batch, rng)
            .expect("TransitionReplay sample must be valid")
    }
}

/// Version of [`TransitionReplaySnapshot`], SAC's `replay.json` layout.
pub(crate) const TRANSITION_REPLAY_SCHEMA_VERSION: u32 = 1;

/// The persisted form of a [`TransitionReplay`] plus the collector step count that controls SAC's
/// warmup and learning: SAC's checkpoint `replay.json`. Only the written slots are stored, in ring
/// order, with the ring's capacity and write position, so a resume at the same capacity restores
/// the ring exactly (uniform sampling indexes ring slots).
#[derive(Serialize)]
pub(crate) struct TransitionReplaySnapshot<'a> {
    pub(crate) schema_version: u32,
    pub(crate) collected_steps: u64,
    obs_dim: usize,
    act_dim: usize,
    cap: usize,
    pos: usize,
    filled: usize,
    obs: &'a [f32],
    act: &'a [f32],
    rew: &'a [f32],
    next_obs: &'a [f32],
    done: &'a [f32],
}

/// The owned, not yet validated counterpart of [`TransitionReplaySnapshot`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TransitionReplayRecord {
    pub(crate) schema_version: u32,
    pub(crate) collected_steps: u64,
    obs_dim: usize,
    act_dim: usize,
    cap: usize,
    pos: usize,
    filled: usize,
    obs: Vec<f32>,
    act: Vec<f32>,
    rew: Vec<f32>,
    next_obs: Vec<f32>,
    done: Vec<f32>,
}

impl TransitionReplay {
    /// Transitions held (at most the capacity).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.filled
    }

    /// Whether no transition has been pushed yet.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.filled == 0
    }

    /// Borrow the written slots as a [`TransitionReplaySnapshot`] stamped with `collected_steps`.
    #[must_use]
    pub(crate) fn snapshot(&self, collected_steps: u64) -> TransitionReplaySnapshot<'_> {
        let (obs_dim, action_dim, n) = (self.obs_dim, self.act_dim, self.filled);
        TransitionReplaySnapshot {
            schema_version: TRANSITION_REPLAY_SCHEMA_VERSION,
            collected_steps,
            obs_dim,
            act_dim: action_dim,
            cap: self.cap,
            pos: self.pos,
            filled: n,
            obs: &self.obs[..n * obs_dim],
            act: &self.act[..n * action_dim],
            rew: &self.rew[..n],
            next_obs: &self.next_obs[..n * obs_dim],
            done: &self.done[..n],
        }
    }

    /// Refill this EMPTY ring from a saved record. At the saved capacity the slots and write
    /// position are restored exactly; at another capacity (a resumed run may change
    /// `replay_cap`) the transitions are pushed oldest first, so the newest `cap` survive. Every
    /// transition passes [`Self::try_push`]'s checks.
    pub(crate) fn restore(&mut self, record: &TransitionReplayRecord) -> crate::Result<()> {
        let refuse =
            |reason: String| OniroError::ArtifactCompatibility(format!("SAC replay.json {reason}"));
        if record.schema_version != TRANSITION_REPLAY_SCHEMA_VERSION {
            return Err(refuse(format!(
                "has schema version {}, this build reads {TRANSITION_REPLAY_SCHEMA_VERSION}",
                record.schema_version
            )));
        }
        if self.filled != 0 {
            return Err(OniroError::Replay(
                "a replay snapshot restores only into an empty ring".to_string(),
            ));
        }
        if (record.obs_dim, record.act_dim) != (self.obs_dim, self.act_dim) {
            return Err(refuse(format!(
                "stores {}-wide observations and {}-wide actions, this run needs {} and {}",
                record.obs_dim, record.act_dim, self.obs_dim, self.act_dim
            )));
        }
        let n = record.filled;
        let consistent = n <= record.cap
            && record.pos < record.cap
            && (n == record.cap || record.pos == n)
            && Some(record.obs.len()) == n.checked_mul(record.obs_dim)
            && Some(record.next_obs.len()) == n.checked_mul(record.obs_dim)
            && Some(record.act.len()) == n.checked_mul(record.act_dim)
            && record.rew.len() == n
            && record.done.len() == n
            && record.done.iter().all(|done| *done == 0.0 || *done == 1.0);
        if !consistent {
            return Err(refuse(
                "is inconsistent: its columns, fill and write position disagree".to_string(),
            ));
        }
        // Oldest first: a full ring's oldest slot is its write position.
        let start = if n == record.cap { record.pos } else { 0 };
        let (obs_dim, action_dim) = (self.obs_dim, self.act_dim);
        for k in 0..n {
            let j = (start + k) % n;
            self.try_push(
                &record.obs[j * obs_dim..(j + 1) * obs_dim],
                &record.act[j * action_dim..(j + 1) * action_dim],
                record.rew[j],
                &record.next_obs[j * obs_dim..(j + 1) * obs_dim],
                record.done[j] == 1.0,
            )?;
        }
        if record.cap == self.cap && n == record.cap {
            // Pushing a full ring oldest first from slot 0 rotated it by `pos`; lay it back out. A
            // partly filled ring was written from slot 0 and is already in place.
            self.obs.rotate_right(record.pos * obs_dim);
            self.act.rotate_right(record.pos * action_dim);
            self.next_obs.rotate_right(record.pos * obs_dim);
            self.rew.rotate_right(record.pos);
            self.done.rotate_right(record.pos);
            self.pos = record.pos;
        }
        Ok(())
    }
}

fn validate_episode_structure(episode: &EpisodeData) -> crate::Result<()> {
    if episode.len == 0 {
        return Err(OniroError::Replay(
            "replay episode length must be greater than zero".to_string(),
        ));
    }
    if episode.rewards.len() != episode.len {
        return Err(OniroError::Replay(format!(
            "replay episode has len {} but {} rewards",
            episode.len,
            episode.rewards.len()
        )));
    }
    if episode.observations.is_empty() || episode.actions.is_empty() {
        return Err(OniroError::Replay(
            "replay episode has no observation or action payload".to_string(),
        ));
    }
    if episode
        .observations
        .iter()
        .chain(&episode.actions)
        .chain(&episode.rewards)
        .any(|value| !value.is_finite())
    {
        return Err(OniroError::Replay(
            "replay episode contains a non-finite scalar".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_replay_structure(episodes: &[EpisodeData]) -> crate::Result<()> {
    if episodes.is_empty() {
        return Err(OniroError::Replay(
            "checkpoint replay must contain at least one episode".to_string(),
        ));
    }
    for episode in episodes {
        validate_episode_structure(episode)?;
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static FULL_REPLAY_VALIDATIONS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
#[must_use]
fn full_replay_validation_count() -> usize {
    FULL_REPLAY_VALIDATIONS.with(Cell::get)
}

#[cfg(test)]
fn reset_full_replay_validation_count() {
    FULL_REPLAY_VALIDATIONS.with(|count| count.set(0));
}

pub(crate) fn validate_replay(
    episodes: &[EpisodeData],
    obs_dim: usize,
    action_width: usize,
) -> crate::Result<()> {
    #[cfg(test)]
    FULL_REPLAY_VALIDATIONS.with(|count| count.set(count.get() + 1));

    if obs_dim == 0 || action_width == 0 {
        return Err(OniroError::Replay(
            "replay observation/action dimensions must be greater than zero".to_string(),
        ));
    }
    for episode in episodes {
        validate_episode_structure(episode)?;
        let observations = episode.len.checked_mul(obs_dim).ok_or_else(|| {
            OniroError::Replay("replay episode observation shape overflows".to_string())
        })?;
        let actions = episode.len.checked_mul(action_width).ok_or_else(|| {
            OniroError::Replay("replay episode action shape overflows".to_string())
        })?;
        if episode.observations.len() != observations || episode.actions.len() != actions {
            return Err(OniroError::Replay(format!(
                "replay episode shape mismatch for len {}: observations {} (expected {}), actions {} (expected {})",
                episode.len,
                episode.observations.len(),
                observations,
                episode.actions.len(),
                actions
            )));
        }
    }
    Ok(())
}

/// Immutable replay whose complete structure, dimensions, and scalar finiteness were checked once.
/// Holding this borrow prevents mutation while repeated window samples rely on that invariant.
#[derive(Clone, Copy)]
pub(crate) struct ValidatedReplay<'a> {
    episodes: &'a [EpisodeData],
    obs_dim: usize,
    action_width: usize,
}

impl<'a> ValidatedReplay<'a> {
    pub(crate) fn try_new(
        episodes: &'a [EpisodeData],
        obs_dim: usize,
        action_width: usize,
    ) -> crate::Result<Self> {
        if episodes.is_empty() {
            return Err(OniroError::Replay(
                "cannot sample a window batch from an empty replay".to_string(),
            ));
        }
        validate_replay(episodes, obs_dim, action_width)?;
        Ok(Self {
            episodes,
            obs_dim,
            action_width,
        })
    }
}

/// Roll one full episode under a frozen policy (samples the policy).
pub fn roll_episode<P: Policy, E: DiscreteEnv>(
    policy: &P,
    env: &mut E,
    rng: &mut StdRng,
    max_steps: usize,
) -> crate::Result<EpisodeData> {
    roll_episode_measured(policy, env, rng, max_steps, None)
}

/// Measured episode body used by Dreamer's cold-start curriculum. On error the owner must discard
/// the borrowed measurement interval rather than publish partial counts from this episode.
fn roll_episode_measured<P: Policy, E: DiscreteEnv>(
    policy: &P,
    env: &mut E,
    rng: &mut StdRng,
    max_steps: usize,
    mut measurements: Option<&mut ActionMeasurements>,
) -> crate::Result<EpisodeData> {
    let n_actions = env.n_actions();
    let obs_dim = env.obs_dim();
    if max_steps == 0 || n_actions == 0 || obs_dim == 0 {
        return Err(OniroError::Replay(
            "episode collection needs non-zero max_steps, observation dimension, and action count"
                .to_string(),
        ));
    }
    if let Some(measurements) = measurements.as_deref_mut() {
        measurements.flush_lane(0)?;
    }
    let mut observation = env.reset()?;
    validation::validate_observation_width(&observation, obs_dim, format_args!("episode reset"))?;
    let mut observations = Vec::new();
    let mut actions = Vec::new();
    let mut rewards = Vec::new();
    let mut len = 0usize;
    let mut terminated = false;
    for index in 0..max_steps {
        let action = policy.act(&observation, rng)?;
        if action >= n_actions {
            return Err(OniroError::Replay(format!(
                "policy emitted action {action}, but action count is {n_actions}"
            )));
        }
        let step = env.step(action)?;
        validation::validate_observation_width(
            &step.observation,
            obs_dim,
            format_args!("episode step {index}"),
        )?;
        if let Some(measurements) = measurements.as_deref_mut() {
            measurements.record(
                0,
                &[action as f32],
                step.terminated || step.truncated || index + 1 == max_steps,
            )?;
        }
        observations.extend_from_slice(&observation);
        actions.extend((0..n_actions).map(|i| if i == action { 1.0f32 } else { 0.0 }));
        rewards.push(step.reward);
        len += 1;
        observation = step.observation;
        if step.terminated || step.truncated {
            terminated = step.terminated;
            break;
        }
    }
    let episode = EpisodeData {
        observations,
        actions,
        rewards,
        len,
        terminated,
    };
    validate_replay(slice::from_ref(&episode), obs_dim, n_actions)?;
    Ok(episode)
}

/// Pool `episodes_per_snapshot` episodes from each policy snapshot — the
/// behavioural curriculum (fast failures → long balanced runs).
pub fn collect_curriculum<P: Policy, E: DiscreteEnv>(
    snapshots: &[P],
    env: &mut E,
    rng: &mut StdRng,
    episodes_per_snapshot: usize,
    max_steps: usize,
) -> crate::Result<Vec<EpisodeData>> {
    collect_curriculum_capped(
        snapshots,
        env,
        rng,
        episodes_per_snapshot,
        max_steps,
        None,
        None,
    )
}

/// Capped form of [`collect_curriculum`]. The cap is enforced while episodes are produced, so a
/// bounded Dreamer bootstrap never first materializes the full curriculum. The newest episodes are
/// retained in the same FIFO order as [`apply_replay_cap`]. When a borrowed measurement interval is
/// present, any collection or measurement error is returned unchanged and the caller must discard
/// that interval instead of reporting partial success.
pub(crate) fn collect_curriculum_capped<P: Policy, E: DiscreteEnv>(
    snapshots: &[P],
    env: &mut E,
    rng: &mut StdRng,
    episodes_per_snapshot: usize,
    max_steps: usize,
    cap: Option<usize>,
    mut measurements: Option<&mut ActionMeasurements>,
) -> crate::Result<Vec<EpisodeData>> {
    if episodes_per_snapshot == 0 || max_steps == 0 {
        return Err(OniroError::Replay(
            "curriculum episodes_per_snapshot and max_steps must be greater than zero".to_string(),
        ));
    }
    if cap == Some(0) {
        return Err(OniroError::Replay(
            "curriculum replay capacity must be greater than zero when set".to_string(),
        ));
    }
    let capacity = snapshots
        .len()
        .checked_mul(episodes_per_snapshot)
        .ok_or_else(|| OniroError::Replay("curriculum episode capacity overflows".to_string()))?;
    let retained_capacity = cap.map_or(capacity, |cap| capacity.min(cap));
    let mut episodes = Vec::with_capacity(retained_capacity);
    for snapshot in snapshots {
        for _ in 0..episodes_per_snapshot {
            let episode =
                roll_episode_measured(snapshot, env, rng, max_steps, measurements.as_deref_mut())?;
            // Collection, not evaluation: every stepped transition counts toward run progress,
            // including an episode the cap evicts next.
            transitions::count(episode.len);
            push_replay_capped(&mut episodes, episode, cap);
        }
    }
    if let Some(measurements) = measurements {
        measurements.flush_lane(0)?;
    }
    Ok(episodes)
}

/// Collect `count` held-out episodes that END IN A TERMINATION and are long enough
/// to hold a `length`-step window leading up to it — the real long-horizon
/// challenge (the approach to a fall, where the state really moves). Drawn from
/// the MID-competence snapshots: early ones fall too fast to fill the window,
/// and the best balances to the step cap without ever falling.
pub fn collect_fall_eval_episodes<P: Policy, E: DiscreteEnv>(
    snapshots: &[P],
    env: &mut E,
    rng: &mut StdRng,
    count: usize,
    length: usize,
    max_steps: usize,
) -> crate::Result<Vec<EpisodeData>> {
    let n = snapshots.len();
    if n == 0 || count == 0 || length == 0 || max_steps == 0 {
        return Err(OniroError::Replay(
            "fall-eval collection needs snapshots, count, length, and max_steps greater than zero"
                .to_string(),
        ));
    }
    let lo = n / 4;
    let hi = (3 * n / 4).min(n - 1).max(lo); // mid band (inclusive)
    let mut episodes = Vec::with_capacity(count);
    let mut attempts = 0usize;
    let budget = count
        .checked_mul(800)
        .ok_or_else(|| OniroError::Replay("fall-eval attempt budget overflows".to_string()))?;
    while episodes.len() < count {
        attempts += 1;
        if attempts > budget {
            return Err(OniroError::Component(format!(
                "could not collect {count} terminating eval episodes of >= {length} steps \
                 (no snapshot both survives the window and falls?)"
            )));
        }
        let snapshot = &snapshots[lo + attempts % (hi - lo + 1)];
        let episode = roll_episode(snapshot, env, rng, max_steps)?;
        if episode.terminated && episode.len >= length {
            episodes.push(episode);
        }
    }
    Ok(episodes)
}

impl ValidatedReplay<'_> {
    /// Sample without rescanning retained history. Only the O(1) request shape remains fallible;
    /// replay structure is guaranteed by construction and held immutable for this view's lifetime.
    pub(crate) fn try_sample_window_batch(
        &self,
        batch: usize,
        window: usize,
        min_valid: usize,
        rng: &mut StdRng,
        device: &Device,
    ) -> crate::Result<WindowBatch> {
        if batch == 0 || window == 0 || min_valid == 0 {
            return Err(OniroError::Replay(
                "window sampling batch, window, and min_valid must be greater than zero"
                    .to_string(),
            ));
        }
        sample_validated_window_batch(
            self.episodes,
            WindowSampleShape {
                batch,
                window,
                min_valid,
                obs_dim: self.obs_dim,
                n_actions: self.action_width,
            },
            rng,
            device,
        )
    }
}

#[derive(Clone, Copy)]
struct WindowSampleShape {
    batch: usize,
    window: usize,
    min_valid: usize,
    obs_dim: usize,
    n_actions: usize,
}

fn sample_validated_window_batch(
    episodes: &[EpisodeData],
    shape: WindowSampleShape,
    rng: &mut StdRng,
    device: &Device,
) -> crate::Result<WindowBatch> {
    let WindowSampleShape {
        batch,
        window,
        min_valid,
        obs_dim,
        n_actions,
    } = shape;
    let batch_window = batch
        .checked_mul(window)
        .ok_or_else(|| OniroError::Replay("window batch × window overflows".to_string()))?;
    let obs_len = batch_window
        .checked_mul(obs_dim)
        .ok_or_else(|| OniroError::Replay("window observation shape overflows".to_string()))?;
    let act_len = batch_window
        .checked_mul(n_actions)
        .ok_or_else(|| OniroError::Replay("window action shape overflows".to_string()))?;
    validate_vec_capacity::<f32>(obs_len, "window observation allocation")?;
    validate_vec_capacity::<f32>(act_len, "window action allocation")?;
    validate_vec_capacity::<f32>(batch_window, "window scalar allocation")?;
    let mut obs = vec![0.0f32; obs_len];
    let mut act = vec![0.0f32; act_len];
    let mut rew = vec![0.0f32; batch_window];
    let mut cont = vec![0.0f32; batch_window];
    let mut mask = vec![0.0f32; batch_window];

    for i in 0..batch {
        let episode = &episodes[rng.random_range(0..episodes.len())];
        let len = episode.len;
        // Keep at least `min_valid` real steps where the episode allows it.
        let max_offset = len.saturating_sub(min_valid);
        let offset = rng.random_range(0..=max_offset);
        let valid = (len - offset).min(window);
        for j in 0..valid {
            let src = offset + j;
            let dst = i * window + j;
            obs[dst * obs_dim..dst * obs_dim + obs_dim]
                .copy_from_slice(&episode.observations[src * obs_dim..src * obs_dim + obs_dim]);
            act[dst * n_actions..dst * n_actions + n_actions]
                .copy_from_slice(&episode.actions[src * n_actions..src * n_actions + n_actions]);
            rew[dst] = episode.rewards[src];
            // continue = 0 only at a real terminal step (a fall), else 1.
            cont[dst] = if src == len - 1 && episode.terminated {
                0.0
            } else {
                1.0
            };
            mask[dst] = 1.0;
        }
    }

    Ok(WindowBatch {
        obs: Tensor::from_data(TensorData::new(obs, [batch, window, obs_dim]), device),
        act: Tensor::from_data(TensorData::new(act, [batch, window, n_actions]), device),
        rew: Tensor::from_data(TensorData::new(rew, [batch, window, 1]), device),
        cont: Tensor::from_data(TensorData::new(cont, [batch, window, 1]), device),
        mask: Tensor::from_data(TensorData::new(mask, [batch, window]), device),
    })
}

/// Stacked held-out episode tails.
pub(crate) struct EvaluationBatch {
    /// Observations shaped `[episode, step, obs_dim]`.
    pub(crate) observations: Tensor<3>,
    /// Actions shaped `[episode, step, n_actions]`.
    pub(crate) actions: Tensor<3>,
}

/// Stack the LAST `length` steps of each eval episode into dense tensors — the
/// window ending at the fall (each episode is guaranteed `len >= length`).
///
/// # Panics
///
/// Panics if an episode is shorter than `length`, or if its `observations` or `actions` hold
/// fewer than `len * obs_dim` or `len * n_actions` values.
#[must_use]
pub(crate) fn stack_eval(
    episodes: &[EpisodeData],
    length: usize,
    obs_dim: usize,
    n_actions: usize,
    device: &Device,
) -> EvaluationBatch {
    let n = episodes.len();
    let mut obs = vec![0.0f32; n * length * obs_dim];
    let mut act = vec![0.0f32; n * length * n_actions];
    for (i, episode) in episodes.iter().enumerate() {
        let start = episode.len - length; // tail window leading into the fall
        for j in 0..length {
            let src = start + j;
            let dst = i * length + j;
            obs[dst * obs_dim..dst * obs_dim + obs_dim]
                .copy_from_slice(&episode.observations[src * obs_dim..src * obs_dim + obs_dim]);
            act[dst * n_actions..dst * n_actions + n_actions]
                .copy_from_slice(&episode.actions[src * n_actions..src * n_actions + n_actions]);
        }
    }
    EvaluationBatch {
        observations: Tensor::from_data(TensorData::new(obs, [n, length, obs_dim]), device),
        actions: Tensor::from_data(TensorData::new(act, [n, length, n_actions]), device),
    }
}

#[cfg(test)]
#[path = "replay/tests.rs"]
mod tests;
