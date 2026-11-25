use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

/// Discrete TD-MPC2 settings for `[tdmpc2]`, used when `train.algo = "tdmpc2"` runs on a discrete
/// action space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
// Strict serde: this section's `ConfigSchema` publishes `"additionalProperties": false`, so a
// typo'd key must ERROR here rather than silently train at the default.
#[serde(default, deny_unknown_fields)]
pub struct TdMpc2Section {
    /// Latent dimensionality.
    #[param(range(8..=512))]
    pub latent: usize,
    /// MLP hidden width for world-model and Q networks.
    #[param(range(16..=1024))]
    pub hidden: usize,
    /// Q-ensemble size affects pessimism and TD-loss weight. The TD target and terminal planner
    /// bootstrap take the minimum over the full ensemble; canonical TD-MPC2 samples a random pair.
    /// Per-head TD MSEs are summed, so effective TD weight is `value_coef * num_q`. `num_q` defaults
    /// to `2`; if it changes from `2`, re-tune `value_coef`. See `TdMpc2Config::num_q`.
    #[param(range(1..=8))]
    pub num_q: usize,
    /// MPC planning horizon. The planner enumerates `n_actions ^ horizon` sequences. Memory and
    /// candidate budgets limit usable values to 17 for binary actions or 11 for three actions.
    /// CartPole uses binary actions; Acrobot and MountainCar use three. Values over budget
    /// are rejected with `InvalidConfig`, including the estimate and budget.
    #[param(range(1..=20))]
    pub horizon: usize,
    /// Latent rollout length for training (`1` = one transition).
    #[param(range(1..=10))]
    pub train_horizon: usize,
    /// Adam learning rate for the model and value optimizer.
    #[param(range(0.00001..=0.01), step = 0.00001)]
    pub learning_rate: f64,
    /// Replay minibatch size per gradient update.
    #[param(range(1..=1024))]
    pub batch_size: usize,
    /// EMA rate for the target Q ensemble.
    #[param(range(0.9..=0.9999), step = 0.001)]
    pub q_ema_tau: f32,
    /// L2-norm clip applied to each parameter's gradient separately before the optimizer step;
    /// `None` disables clipping. Stabilizes TD-MPC2 against collapse of a solved policy.
    #[param(range(0.1..=10.0), step = 0.1)]
    pub grad_clip: Option<f32>,
    /// Decay the learning rate to `0.1×` by the last round with a cosine schedule. CPU only. Resident
    /// training keeps a fixed rate and ignores this toggle.
    pub lr_decay: bool,
    /// Sample windows uniformly over transitions (episode probability proportional to length), limiting
    /// forgetting as solved episodes shorten. CPU only. Resident ring always samples uniformly and
    /// ignores this toggle.
    pub length_weighted_replay: bool,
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
    /// Positive-class weight for the rare terminal class in continuation BCE.
    #[param(range(1.0..=50.0), step = 0.5)]
    pub continue_pos_weight: f64,
    /// Random-action episodes used to prefill replay. CPU only. Resident collection uses a fixed
    /// random-action `prefill_steps` schedule.
    #[param(range(0..=500))]
    pub prefill_episodes: usize,
    /// Actor episodes collected per round. CPU only. Resident collection advances all `[run] num_envs`
    /// lanes for fixed `rollout_steps` each round.
    #[param(range(0..=64))]
    pub episodes_per_round: usize,
    /// Gradient updates per round.
    #[param(range(1..=500))]
    pub updates_per_round: usize,
    /// Initial ε-greedy collection exploration; decays linearly to `explore_end`.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub explore_start: f64,
    /// Final ε-greedy collection exploration value for the linear decay.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub explore_end: f64,
    /// Evaluate greedy real-environment return after round 0, every later round whose zero-based
    /// index is a multiple of this value, and the last round; the resident tier counts iterations
    /// as rounds.
    #[param(range(1..=100))]
    pub eval_every: usize,
    /// Episodes averaged per evaluation. CPU only. Resident evaluation runs one fixed-horizon greedy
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

impl Default for TdMpc2Section {
    // MUST mirror `TdMpc2Config::default()` (minus run-derived rounds/seed and
    // `[train]`-derived gamma/max_episode_steps) so an omitted `[tdmpc2]` section
    // behaves identically to the defaults.
    fn default() -> Self {
        Self {
            latent: 50,
            hidden: 128,
            num_q: 2,
            horizon: 5,
            train_horizon: 1,
            learning_rate: 3e-4,
            batch_size: 128,
            q_ema_tau: 0.99,
            grad_clip: None,
            lr_decay: false,
            length_weighted_replay: false,
            consistency_coef: 1.0,
            reward_coef: 1.0,
            continue_coef: 1.0,
            value_coef: 1.0,
            continue_pos_weight: 5.0,
            prefill_episodes: 50,
            episodes_per_round: 2,
            updates_per_round: 20,
            explore_start: 0.5,
            explore_end: 0.05,
            eval_every: 4,
            eval_episodes: 8,
            replay_capacity_episodes: None,
        }
    }
}
