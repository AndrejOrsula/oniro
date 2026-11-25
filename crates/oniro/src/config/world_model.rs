use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

/// World-model training and CPU curriculum settings, with RSSM options under
/// `[world_model.rssm]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
// Reject unknown keys, matching this section's `ConfigSchema` (`"additionalProperties": false`).
#[serde(default, deny_unknown_fields)]
pub struct WorldModelSection {
    /// Sequence-batch size for world-model windows. On GPU-resident tier, this also sets the
    /// imagination batch: the actor-critic starts from the sampled minibatch, so `[dreamer]
    /// imag_batch` is unused there (`wedge_algo::dreamer_resident_config`).
    #[param(range(1..=512))]
    pub batch_size: usize,
    /// Training-window length (steps) for the sequence batches.
    #[param(range(2..=200))]
    pub window: usize,
    /// Posterior warmup steps for world-model sequences; zero is valid. Training rejects
    /// `warmup >= window`, which leaves no open-loop step for overshoot. Evaluation does not check
    /// this condition.
    #[param(range(0..=100))]
    pub warmup: usize,
    /// World-model Adam learning rate.
    #[param(range(0.000001..=0.01), step = 0.00001)]
    pub learning_rate: f64,
    /// REINFORCE policy snapshots in the behavioral curriculum. CPU only; resident trainers use a
    /// random-action on-device ring prefill instead. Continuous CPU Dreamer sizes its prefill
    /// budget from this value.
    #[param(range(1..=50))]
    pub snapshot_count: usize,
    /// Episodes collected per curriculum snapshot. CPU only; resident trainers use a random-action
    /// ring prefill instead of the curriculum.
    #[param(range(1..=100))]
    pub episodes_per_snapshot: usize,
    /// Weight on the free-running multi-step overshoot loss.
    #[param(range(0.0..=10.0), step = 0.1)]
    pub overshoot_scale: f64,
    /// Weight on the continuation (termination) BCE loss.
    #[param(range(0.0..=10.0), step = 0.1)]
    pub continue_scale: f64,
    /// RSSM architecture + KL (`[world_model.rssm]`).
    #[param(nested)]
    pub rssm: RssmSection,
}

impl Default for WorldModelSection {
    // Match `WorldModelConfig::default()` for every field this section carries.
    fn default() -> Self {
        Self {
            batch_size: 32,
            window: 20,
            warmup: 5,
            learning_rate: 3e-4,
            snapshot_count: 5,
            episodes_per_snapshot: 8,
            overshoot_scale: 1.0,
            continue_scale: 1.0,
            rssm: RssmSection::default(),
        }
    }
}

/// RSSM architecture, KL, and DreamerV3 settings in `[world_model.rssm]`.
///
/// Observation and action dimensions come from the environment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
// Reject unknown keys, matching this section's `ConfigSchema` (`"additionalProperties": false`).
#[serde(default, deny_unknown_fields)]
pub struct RssmSection {
    /// Deterministic GRU state width.
    #[param(range(8..=1024), step = 8)]
    pub hidden: usize,
    /// Grouped-categorical latent: number of groups.
    #[param(range(1..=64))]
    pub groups: usize,
    /// Classes per group.
    #[param(range(1..=64))]
    pub classes: usize,
    /// Feature width feeding the heads.
    #[param(range(8..=1024), step = 8)]
    pub feature: usize,
    /// Free-bits floor on the KL summed over groups.
    #[param(range(0.0..=3.0), step = 0.05)]
    pub free_bits: f64,
    /// KL-balancing weight between the posterior and prior terms.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub kl_balance: f64,
    /// Overall weight on the KL(posterior || prior) term.
    #[param(range(0.0..=5.0), step = 0.05)]
    pub kl_scale: f64,
    // --- DreamerV3 recipe: defaults match `RssmConfig::default()`, so omitting this section or
    // these keys trains byte-identically to a config without them.
    /// Mix this fraction of a uniform categorical into the grouped latent:
    /// `(1-u)·softmax + u/classes`. This prevents zero-probability classes; `0.0` uses plain
    /// softmax. Both tiers apply it to every latent read: world-model training and balanced KL,
    /// acting, greedy evaluation, imagination roots, and imagined prior steps.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub unimix: f32,
    /// Reward head width. Both `0` (default) and `1` use scalar MSE. Two or more bins select the
    /// DreamerV3 symlog two-hot head (continuous CPU Dreamer only). Discrete Dreamer and both
    /// resident tiers require a scalar and reject wider heads. Resume needs a checkpoint with
    /// the same output width.
    #[param(range(0..=255))]
    pub reward_bins: usize,
    /// Symlog half-range for the two-hot reward head (continuous CPU Dreamer only).
    /// Scalar heads ignore this field.
    #[param(range(1.0..=20.0), step = 0.5)]
    pub reward_symlog_range: f32,
}

impl Default for RssmSection {
    // Match `RssmConfig::default()` except for runtime `obs_dim` and `n_actions`.
    fn default() -> Self {
        Self {
            hidden: 128,
            groups: 8,
            classes: 8,
            feature: 128,
            free_bits: 0.1,
            kl_balance: 0.8,
            kl_scale: 0.2,
            unimix: 0.0,
            reward_bins: 0,
            reward_symlog_range: 6.0,
        }
    }
}
