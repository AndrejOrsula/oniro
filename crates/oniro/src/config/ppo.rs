use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

use super::schedule::{ScheduleFamily, ScheduleShape};

/// PPO settings for `[ppo]`, used with `train.algo = "ppo"` on discrete or continuous
/// environments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
#[serde(default, deny_unknown_fields)]
pub struct PpoSection {
    /// Hidden width of the actor and critic MLPs.
    #[param(range(8..=512), step = 8)]
    pub hidden: usize,
    /// Adam learning rate for the joint actor and critic optimizer.
    #[param(range(0.00001..=0.01), step = 0.00001)]
    pub learning_rate: f64,
    /// GAE λ, controlling the advantage bias and variance trade-off.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub gae_lambda: f32,
    /// PPO clipped-surrogate ε.
    #[param(range(0.05..=0.5), step = 0.01)]
    pub clip: f32,
    /// Value-loss weight in the joint objective.
    #[param(range(0.0..=1.0), step = 0.05)]
    pub value_coef: f32,
    /// Entropy bonus weight for exploration.
    #[param(range(0.0..=0.1), step = 0.001)]
    pub entropy_coef: f32,
    /// Optimization epochs per rollout.
    #[param(range(1..=20))]
    pub epochs: usize,
    /// Minibatches per epoch.
    #[param(range(1..=64))]
    pub minibatches: usize,
    /// Steps collected per environment per iteration.
    #[param(range(1..=2048))]
    pub rollout_steps: usize,
    /// Collection episode step cap; truncates and resets non-terminating environments such as
    /// Pendulum. CPU only. The GPU-resident tier uses its autoreset cap (200 steps for
    /// Pendulum), so it does not read this value.
    #[param(range(1..=5000))]
    pub max_episode_steps: usize,
    /// Greedy environment evaluation cadence in iterations. CPU only: training evaluates after
    /// every iteration whose one-based index is a multiple of this value, and after the last one.
    /// GPU-resident PPO has no periodic evaluation; its curve reports mean completed-episode
    /// return from each iteration's collection.
    #[param(range(1..=1000))]
    pub eval_every: usize,
    /// Greedy episodes averaged per evaluation. CPU only. `oniro eval` gets its episode count
    /// from the command line.
    #[param(range(1..=100))]
    pub eval_episodes: usize,
    /// Greedy evaluation step cap. Used by CPU evaluation and managed resident checkpoint
    /// evaluation; a resident environment may terminate or truncate sooner.
    #[param(range(1..=5000))]
    pub eval_max_steps: usize,
    /// Optional KL-targeted learning rate. After an update, mean approximate KL above `2 × target`
    /// divides the rate by `1.5`; below `target / 2` multiplies it by `1.5`. The rate is clamped to
    /// `[1e-6, 1e-2]`. Omit to use fixed `learning_rate`. CPU only; the GPU-resident tier
    /// refuses this setting. Cannot combine it with linear/cosine `lr_shape` or nonzero
    /// `lr_warmup`; entropy schedules are independent.
    #[param(range(0.0001..=1.0), step = 0.0001)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_target: Option<f32>,
    /// Learning-rate schedule: `"constant"` (default) holds the configured rate; `"linear"` and
    /// `"cosine"` decay it to `lr_final_ratio` of that rate over the full run horizon, using
    /// `[run] schedule_steps` when set or otherwise `run.steps`. CPU only; the GPU-resident
    /// tier refuses non-default schedules.
    #[param(enumerated)]
    #[serde(skip_serializing_if = "super::schedule::is_constant_shape")]
    pub lr_shape: ScheduleShape,
    /// Final scheduled learning rate as a fraction of the configured rate; used by `"linear"` and
    /// `"cosine"`. CPU only.
    #[param(range(0.0..=1.0), step = 0.01)]
    #[serde(skip_serializing_if = "super::schedule::is_one")]
    pub lr_final_ratio: f64,
    /// Fraction of the run horizon spent warming the learning rate linearly from zero before
    /// decay. `0` (default) starts at the configured rate. CPU only.
    #[param(range(0.0..=0.5), step = 0.01)]
    #[serde(skip_serializing_if = "super::schedule::is_zero")]
    pub lr_warmup: f64,
    /// Entropy schedule: `"constant"` (default) holds the configured coefficient; `"linear"` and
    /// `"cosine"` decay it to `entropy_final_ratio` of that coefficient over the full run horizon,
    /// using `[run] schedule_steps` when set or otherwise `run.steps`. CPU only; the
    /// GPU-resident tier refuses non-default schedules.
    #[param(enumerated)]
    #[serde(skip_serializing_if = "super::schedule::is_constant_shape")]
    pub entropy_shape: ScheduleShape,
    /// Final scheduled entropy coefficient as a fraction of the configured value; used by
    /// `"linear"` and `"cosine"`. CPU only.
    #[param(range(0.0..=1.0), step = 0.01)]
    #[serde(skip_serializing_if = "super::schedule::is_one")]
    pub entropy_final_ratio: f64,
    /// Fraction of the run horizon spent warming the entropy coefficient linearly from zero before
    /// decay. `0` (default) starts at the configured value. CPU only.
    #[param(range(0.0..=0.5), step = 0.01)]
    #[serde(skip_serializing_if = "super::schedule::is_zero")]
    pub entropy_warmup: f64,
}

impl Default for PpoSection {
    // Keep defaults aligned with `ppo::PpoConfig::default()`, excluding seed, gamma, and
    // iterations supplied by `[run]` and `[train]`.
    fn default() -> Self {
        Self {
            hidden: 64,
            learning_rate: 3e-4,
            gae_lambda: 0.95,
            clip: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.01,
            epochs: 4,
            minibatches: 4,
            rollout_steps: 128,
            max_episode_steps: 500,
            eval_every: 10,
            eval_episodes: 10,
            eval_max_steps: 500,
            kl_target: None,
            lr_shape: ScheduleShape::Constant,
            lr_final_ratio: 1.0,
            lr_warmup: 0.0,
            entropy_shape: ScheduleShape::Constant,
            entropy_final_ratio: 1.0,
            entropy_warmup: 0.0,
        }
    }
}

impl PpoSection {
    /// The `lr_*` schedule family.
    #[must_use]
    pub(crate) const fn lr_schedule(&self) -> ScheduleFamily {
        ScheduleFamily {
            shape: self.lr_shape,
            final_ratio: self.lr_final_ratio,
            warmup: self.lr_warmup,
        }
    }

    /// The `entropy_*` schedule family.
    #[must_use]
    pub(crate) const fn entropy_schedule(&self) -> ScheduleFamily {
        ScheduleFamily {
            shape: self.entropy_shape,
            final_ratio: self.entropy_final_ratio,
            warmup: self.entropy_warmup,
        }
    }

    /// First configured CPU-only learner rule: `kl_target` or a schedule.
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(dead_code, reason = "only the `gymnasium` feature uses this item")
    )]
    #[must_use]
    pub(crate) fn cpu_only_rule(&self) -> Option<&'static str> {
        if self.kl_target.is_some() {
            Some("ppo.kl_target")
        } else if !self.lr_schedule().is_constant() {
            Some("the ppo.lr_* schedule")
        } else if !self.entropy_schedule().is_constant() {
            Some("the ppo.entropy_* schedule")
        } else {
            None
        }
    }
}
