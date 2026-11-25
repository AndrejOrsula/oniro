use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

/// Replay slots per collection lane when no capacity is given: an omitted `[dqn] replay_cap` and
/// `wedge::DqnConfig::default()` both hold `num_envs × DQN_REPLAY_PER_LANE` transitions.
pub(crate) const DQN_REPLAY_PER_LANE: usize = 128;

/// DQN settings for `[dqn]` and `train.algo = "dqn"`. Use `[run] tier = "gpu"` with
/// `--features wedge` for state-vector and pixel environments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
#[serde(default, deny_unknown_fields)]
pub struct DqnSection {
    /// GPU-resident steps collected per iteration. Each iteration adds
    /// `collect_steps × run.num_envs` transitions to device replay.
    #[param(range(1..=2048))]
    pub collect_steps: usize,
    /// GPU-resident Double-DQN minibatch size, independent of `run.num_envs`. Must not exceed the
    /// replay capacity.
    #[param(range(1..=2048))]
    pub batch_size: usize,
    /// GPU-resident gradient updates per iteration.
    #[param(range(1..=64))]
    pub updates_per_iter: usize,
    /// GPU-resident replay capacity in transitions. Must be a multiple of `run.num_envs`; other
    /// values are rejected. When omitted, capacity is `run.num_envs × 128`.
    #[param(range(1..=1_000_000), step = 128)]
    pub replay_cap: Option<usize>,
    /// GPU-resident iterations between hard target-network updates.
    #[param(range(1..=1_000_000))]
    pub target_update_every: usize,
    /// Initial ε-greedy exploration probability for a GPU-resident run; decays linearly to its
    /// floor during training.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub epsilon: f32,
    /// GPU-resident greedy evaluation cadence in iterations: evaluates after iteration 0, every
    /// later iteration whose zero-based index is a multiple of this value, and the last iteration.
    /// Training metrics record one point per evaluation.
    #[param(range(1..=1_000_000))]
    pub eval_every: usize,
    /// GPU-resident greedy evaluation horizon in device steps. A solved, non-terminating lane uses
    /// this as its episode length. Applies to training evaluations and managed checkpoint
    /// evaluation; `oniro eval` takes its episode count separately.
    #[param(range(1..=100_000), step = 64)]
    pub eval_steps: usize,
    /// GPU-resident lanes for training-time greedy evaluation, independent of collection width
    /// `run.num_envs`.
    #[param(range(1..=1024))]
    pub eval_num_envs: usize,
}

impl Default for DqnSection {
    // Match the resident mapper defaults. `replay_cap = None` selects
    // `run.num_envs × DQN_REPLAY_PER_LANE`, the per-lane capacity `DqnConfig::default()` uses.
    fn default() -> Self {
        Self {
            collect_steps: 32,
            batch_size: 128,
            updates_per_iter: 32,
            replay_cap: None,
            target_update_every: 10,
            epsilon: 1.0,
            eval_every: 10,
            eval_steps: 512,
            eval_num_envs: 256,
        }
    }
}
