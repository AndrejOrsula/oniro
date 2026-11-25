use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

use super::schedule::{ScheduleFamily, ScheduleShape};

/// SAC settings for `[sac]`, used with `train.algo = "sac"` on discrete or continuous
/// environments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SacSection {
    /// Hidden width of the actor and Q-critic MLPs.
    #[param(range(8..=1024), step = 8)]
    pub hidden: usize,
    /// Actor and critic learning rate.
    #[param(range(0.00001..=0.01), step = 0.00001)]
    pub learning_rate: f64,
    /// Temperature (`log_alpha`) learning rate.
    #[param(range(0.0..=0.01), step = 0.00001)]
    pub alpha_lr: f32,
    /// Reward multiplier before replay and critic updates. Pendulum often uses `~0.1`; `1.0`
    /// leaves rewards unchanged.
    #[param(range(0.001..=10.0), step = 0.001)]
    pub reward_scale: f32,
    /// Polyak averaging rate for the target Q-network.
    #[param(range(0.0001..=1.0), step = 0.0001)]
    pub tau: f32,
    /// Replay buffer capacity in transitions.
    #[param(range(1..=1_000_000), step = 1000)]
    pub replay_cap: usize,
    /// Replay minibatch size per gradient update.
    #[param(range(1..=2048))]
    pub batch_size: usize,
    /// Random-action steps before learning starts.
    #[param(range(0..=100_000), step = 100)]
    pub warmup_steps: usize,
    /// Gradient updates per iteration; each iteration collects `num_envs` transitions.
    #[param(range(0..=64))]
    pub updates_per_iter: usize,
    /// Initial temperature, `α = exp(log_alpha)`.
    #[param(range(0.001..=2.0), step = 0.001)]
    pub init_alpha: f32,
    /// Target entropy. When omitted, SAC uses `-act_dim` for continuous actions or
    /// `0.98·log|A|` for discrete actions.
    #[param(range(-20.0..=5.0), step = 0.1)]
    pub target_entropy: Option<f32>,
    /// Greedy evaluation cadence in iterations. CPU training evaluates after every iteration whose
    /// one-based index is a multiple of this value; GPU-resident training evaluates after
    /// iteration 0 and every later iteration whose zero-based index is a multiple of this value.
    /// Both tiers also evaluate after the last iteration.
    #[param(range(1..=100_000), step = 100)]
    pub eval_every: usize,
    /// Greedy episodes averaged per evaluation. CPU only. A GPU-resident evaluation is one
    /// fixed-horizon vectorized rollout, so it does not read this field. `oniro eval`
    /// gets its episode count from the command line.
    #[param(range(1..=100))]
    pub eval_episodes: usize,
    /// Collection episode step cap; resets non-terminating environments such as Pendulum. CPU only.
    /// The GPU-resident tier uses its autoreset cap (200 steps for Pendulum), so it does not read
    /// this value.
    #[param(range(1..=5000), step = 10)]
    pub max_episode_steps: usize,
    /// Greedy evaluation step cap. Used by CPU evaluation and managed resident checkpoint
    /// evaluation; resident training-time evaluation uses its own vectorized window, and an
    /// environment may truncate sooner.
    #[param(range(1..=5000), step = 10)]
    pub eval_max_steps: usize,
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
}

impl Default for SacSection {
    // Keep defaults aligned with `sac_continuous::SacConfig::default()`, excluding seed, gamma,
    // and iterations supplied by `[run]` and `[train]`.
    fn default() -> Self {
        Self {
            hidden: 128,
            learning_rate: 3e-4,
            alpha_lr: 3e-4,
            reward_scale: 1.0,
            tau: 0.005,
            replay_cap: 100_000,
            batch_size: 256,
            warmup_steps: 1000,
            updates_per_iter: 1,
            init_alpha: 0.2,
            target_entropy: None,
            eval_every: 1000,
            eval_episodes: 5,
            max_episode_steps: 200,
            eval_max_steps: 200,
            lr_shape: ScheduleShape::Constant,
            lr_final_ratio: 1.0,
            lr_warmup: 0.0,
        }
    }
}

impl SacSection {
    /// The `lr_*` schedule family.
    #[must_use]
    pub(crate) const fn lr_schedule(&self) -> ScheduleFamily {
        ScheduleFamily {
            shape: self.lr_shape,
            final_ratio: self.lr_final_ratio,
            warmup: self.lr_warmup,
        }
    }
}
