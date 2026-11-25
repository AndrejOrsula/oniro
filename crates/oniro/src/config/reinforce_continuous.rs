use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

/// Continuous REINFORCE settings for `[reinforce_continuous]`, used when `train.algo = "reinforce"`
/// runs on a continuous environment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ReinforceContinuousSection {
    /// Policy MLP hidden width.
    #[param(range(8..=1024), step = 8)]
    pub hidden: usize,
    /// Adam learning rate for the policy optimizer.
    #[param(range(0.00001..=1.0), step = 0.0001)]
    pub learning_rate: f64,
    /// Entropy bonus coefficient for the Gaussian policy's differential entropy.
    #[param(range(0.0..=0.1), step = 0.001)]
    pub entropy_coef: f32,
    /// Episodes collected per policy-gradient update. A CPU run needs at least `[run] num_envs`,
    /// one per lane.
    #[param(range(1..=256))]
    pub episodes_per_update: usize,
    /// Policy-mean actor evaluation cadence in updates: evaluates after every update whose
    /// one-based index is a multiple of this value, and after the last one.
    #[param(range(1..=100))]
    pub eval_every: usize,
    /// Greedy environment episodes averaged per evaluation.
    #[param(range(1..=100))]
    pub eval_episodes: usize,
}

impl Default for ReinforceContinuousSection {
    // Keep defaults aligned with `ReinforceContinuousConfig::default()`, excluding fields
    // supplied by `[run]` and `[train]`.
    fn default() -> Self {
        Self {
            hidden: 128,
            learning_rate: 1e-3,
            entropy_coef: 0.0,
            episodes_per_update: 10,
            eval_every: 10,
            eval_episodes: 5,
        }
    }
}
