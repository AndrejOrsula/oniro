use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

/// Continuous TD-MPC2 settings for `[tdmpc2_continuous]`, used when `train.algo = "tdmpc2"` runs
/// on a continuous environment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
// Strict serde: this section's `ConfigSchema` publishes `"additionalProperties": false`, so a
// typo'd key must ERROR here rather than silently train at the default.
#[serde(default, deny_unknown_fields)]
pub struct TdMpc2ContinuousSection {
    /// Latent dimensionality.
    #[param(range(8..=512))]
    pub latent: usize,
    /// MLP hidden width for world-model, Q, and policy networks.
    #[param(range(16..=1024))]
    pub hidden: usize,
    /// Q-ensemble size affects pessimism and TD-loss weight. The TD target and terminal planner
    /// bootstrap take the minimum over the full ensemble; canonical TD-MPC2 samples a random pair.
    /// Per-head TD MSEs are summed, so effective TD weight is `value_coef * num_q`. `num_q` defaults
    /// to `2`; if it changes from `2`, re-tune `value_coef`. See `TdMpc2ContinuousConfig::num_q`.
    #[param(range(1..=8))]
    pub num_q: usize,
    /// MPPI planning horizon: length of each Gaussian action sequence.
    #[param(range(1..=20))]
    pub horizon: usize,
    /// Adam learning rate for the model and value optimizer.
    #[param(range(0.00001..=0.01), step = 0.00001)]
    pub learning_rate: f64,
    /// Learning rate for the policy-prior optimizer.
    #[param(range(0.00001..=0.01), step = 0.00001)]
    pub policy_lr: f64,
    /// Replay minibatch size per gradient update.
    #[param(range(1..=1024))]
    pub batch_size: usize,
    /// Per-parameter gradient L2-norm clip before the model/value optimizer step (default `1.0`).
    /// `0` disables clipping; other values must lie in `0.1..=10.0`. Stabilizes seed-dependent
    /// solve-then-forget behavior; see `tdmpc2_continuous`.
    #[param(range(0.0..=10.0), step = 0.1)]
    pub grad_clip: f32,
    /// EMA rate for the target Q ensemble.
    #[param(range(0.9..=0.9999), step = 0.001)]
    pub q_ema_tau: f32,
    /// Loss weight for latent consistency.
    #[param(range(0.0..=10.0), step = 0.1)]
    pub consistency_coef: f32,
    /// Loss weight for reward-head MSE.
    #[param(range(0.0..=10.0), step = 0.1)]
    pub reward_coef: f32,
    /// Loss weight for continuation (not-terminal) BCE.
    #[param(range(0.0..=10.0), step = 0.1)]
    pub continue_coef: f32,
    /// Loss weight for Q-ensemble TD loss.
    #[param(range(0.0..=10.0), step = 0.1)]
    pub value_coef: f32,
    /// Entropy-proxy coefficient on the policy mean `log_std`.
    #[param(range(0.0..=0.1), step = 0.0001)]
    pub entropy_coef: f32,
    /// Scale environment rewards before adding them to replay. Pendulum needs about `1/16`; see
    /// `tdmpc2_continuous`. Evaluation reports raw returns.
    #[param(range(0.01..=1.0), step = 0.01)]
    pub reward_scale: f32,
    /// Positive-class weight for the rare terminal class in continuation BCE.
    #[param(range(1.0..=50.0), step = 0.5)]
    pub continue_pos_weight: f64,
    /// MPPI action sequences sampled per iteration.
    #[param(range(1..=2048))]
    pub plan_samples: usize,
    /// Additional MPPI policy-prior rollouts per iteration.
    #[param(range(0..=256))]
    pub plan_pi_samples: usize,
    /// MPPI elites used to refit the Gaussian.
    #[param(range(1..=256))]
    pub plan_elites: usize,
    /// MPPI refinement iterations.
    #[param(range(1..=16))]
    pub plan_iters: usize,
    /// MPPI inverse temperature; scales the elite-score gap before softmax refitting.
    #[param(range(0.01..=5.0), step = 0.01)]
    pub plan_temperature: f32,
    /// MPPI initial per-step standard deviation as a fraction of the action half-range.
    #[param(range(0.01..=1.0), step = 0.01)]
    pub plan_init_std: f32,
    /// MPPI standard-deviation floor as a fraction of the action half-range.
    #[param(range(0.001..=0.5), step = 0.001)]
    pub plan_min_std: f32,
    /// Collection-time exploration standard-deviation floor as a fraction of the action half-range.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub explore_std: f32,
    /// Random-action episodes used to prefill replay. CPU only. Resident collection uses a fixed
    /// random-action `prefill_steps` schedule.
    #[param(range(0..=500))]
    pub prefill_episodes: usize,
    /// Actor episodes collected per online round. CPU only. Resident collection advances all `[run]
    /// num_envs` lanes for fixed `rollout_steps` each round.
    #[param(range(0..=64))]
    pub episodes_per_round: usize,
    /// Gradient updates per online round.
    #[param(range(1..=500))]
    pub updates_per_round: usize,
    /// Evaluate greedy real-environment return after round 0, every later round whose zero-based
    /// index is a multiple of this value, and the last round; the resident tier counts iterations
    /// as rounds.
    #[param(range(1..=100))]
    pub eval_every: usize,
    /// Episodes averaged per evaluation. CPU only. Resident evaluation runs one fixed-horizon planned
    /// rollout across all `[run] num_envs` lanes.
    #[param(range(1..=100))]
    pub eval_episodes: usize,
    /// FIFO replay cap in episodes. Each new episode evicts the oldest when full. Omit to retain all
    /// episodes; preflight rejects an uncapped replay estimate over budget. On resume, a cap trims
    /// larger persisted replay to the newest episodes. CPU only. Resident training uses a
    /// fixed-capacity device ring and ignores this field.
    #[param(range(1..=100_000))]
    pub replay_capacity_episodes: Option<usize>,
}

impl Default for TdMpc2ContinuousSection {
    // MUST mirror `TdMpc2ContinuousConfig::default()` (minus run/[train]-derived
    // fields) so an omitted `[tdmpc2_continuous]` section behaves identically.
    fn default() -> Self {
        Self {
            latent: 50,
            hidden: 128,
            num_q: 2,
            horizon: 5,
            learning_rate: 3e-4,
            policy_lr: 3e-4,
            batch_size: 128,
            grad_clip: 1.0,
            q_ema_tau: 0.99,
            consistency_coef: 1.0,
            reward_coef: 1.0,
            continue_coef: 1.0,
            value_coef: 1.0,
            entropy_coef: 1e-3,
            reward_scale: 1.0,
            continue_pos_weight: 5.0,
            plan_samples: 256,
            plan_pi_samples: 24,
            plan_elites: 32,
            plan_iters: 4,
            plan_temperature: 0.5,
            plan_init_std: 0.5,
            plan_min_std: 0.05,
            explore_std: 0.3,
            prefill_episodes: 20,
            episodes_per_round: 2,
            updates_per_round: 60,
            eval_every: 3,
            eval_episodes: 5,
            replay_capacity_episodes: None,
        }
    }
}

impl TdMpc2ContinuousSection {
    /// The gradient-norm clip the trainers apply: `None` when `grad_clip` is zero.
    #[must_use]
    pub(crate) fn grad_clip_norm(&self) -> Option<f32> {
        (self.grad_clip != 0.0).then_some(self.grad_clip)
    }
}
