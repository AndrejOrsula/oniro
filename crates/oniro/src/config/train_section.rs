use serde::{Deserialize, Serialize};

/// Environment and training settings in `[train]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, oniro_derive::ConfigSchema)]
#[serde(default, deny_unknown_fields)]
pub struct TrainSection {
    /// Algorithm family: `"reinforce"` (default), `"ppo"`, `"sac"`, `"dreamer"`, `"tdmpc2"`,
    /// `"dqn"`, or `"q_learning"`. The environment determines action-space type and `[run] tier`
    /// selects CPU or GPU-resident training. `dqn` requires `tier = "gpu"` and `--features wedge`;
    /// `q_learning` is a CPU-only Taxi table learner. For example, `sac` supports discrete
    /// `"cartpole"` and continuous `"pendulum"` on CPU or GPU.
    pub algo: String,
    /// Environment ID. Discrete: `"cartpole"` (default), `"flappy"`, `"mountaincar"`,
    /// `"acrobot"`, `"taxi"`, or `"lander"`. Continuous: `"pendulum"`,
    /// `"mountaincarcontinuous"`, `"pointmass"`, or `"pusher"`. `list_envs` shows support.
    pub env: String,
    /// MLP hidden width for discrete `reinforce` and `dqn`. The other algorithms, and continuous
    /// `reinforce`, size their networks in their own sections and refuse a non-default value here.
    #[param(range(8..=512), step = 8)]
    pub hidden: usize,
    /// Gradient-update step size for discrete `reinforce` and `dqn`, and the table update rate
    /// (alpha) for `q_learning`, which allows up to `0.1`; the others retain a 0.01 runtime limit.
    /// The other algorithms, and continuous `reinforce`, set their rates in their own sections and
    /// refuse a non-default value here.
    #[param(range(0.00001..=0.1), step = 0.00001)]
    pub learning_rate: f64,
    /// Discount factor used by all seven families and shared λ-return/GAE calculations. Validated
    /// in `[0, 0.999]`; `1` can make discounted returns unbounded.
    #[param(range(0.0..=0.999), step = 0.001)]
    pub gamma: f32,
    /// Episodes per discrete REINFORCE policy-gradient update. CPU only: GPU-resident REINFORCE
    /// instead collects `rollout_steps × [run] num_envs` on-device per iteration. A CPU run needs
    /// at least `[run] num_envs`, one per lane. The other algorithms, and continuous `reinforce`,
    /// refuse a non-default value.
    #[param(range(1..=1000))]
    pub episodes_per_update: usize,
    /// Collection step cap and episode truncation boundary for `reinforce`, `dreamer`, and both
    /// TD-MPC2 families. PPO and SAC use their own fields instead
    /// ([`crate::PpoSection::max_episode_steps`] and [`crate::SacSection::max_episode_steps`]).
    /// Resident training uses each kernel's autoreset boundaries. Managed resident checkpoint
    /// evaluation uses this cap for REINFORCE, Dreamer, and TD-MPC2; DQN, PPO, and SAC use their
    /// family-specific evaluation fields and refuse a non-default value here, as does `q_learning`.
    #[param(range(1..=100_000))]
    pub max_episode_steps: usize,
    /// Pixel-frame side length: `Some(n)` renders a `2 × n × n` stacked image
    /// (`obs_dim = 2*n*n`) for a Conv2d encoder; `None` uses vector observations. Support depends
    /// on family, action kind, and resolved tier (`registry::Caps::pixel_supports`): `tdmpc2` and
    /// `dreamer` support CPU pixels; `reinforce` and `dqn` require GPU-resident tier with
    /// `--features wedge`; `ppo` and `sac` have no pixel encoder. The environment must render
    /// (`cartpole`, or resident-only `flappy`). For CPU-tier pixel runs, `--features gpu` makes the
    /// Conv2d update about 11–19x faster.
    #[param(range(1..=256))]
    pub pixel: Option<usize>,
    /// Normalize observations during CPU collection with batch-shared running statistics
    /// (`gymnasium::VectorNormalizeObservation`) across `[run] num_envs` lanes. Evaluation uses
    /// frozen statistics and does not update them. Requires `[run] tier = "cpu"`, vector
    /// (non-pixel) observations, and a family using the CPU lane substrate; the registry rejects
    /// other cases.
    pub normalize_obs: bool,
    /// Scale training rewards by the running standard deviation of discounted returns
    /// (`gymnasium::VectorNormalizeReward`), using `[train] gamma`. Evaluation curves and
    /// `oniro eval` report raw environment returns. Uses the same tier, pixel, and family
    /// requirements as `normalize_obs`.
    ///
    /// Collection `return` in `metrics.jsonl` also sums raw rewards (`Lanes::reported_rewards`),
    /// while training uses scaled rewards. Collection, evaluation, and `meta.json`'s `final_metric`
    /// (the last collection mean for discrete REINFORCE) stay in environment units.
    pub normalize_reward: bool,
    /// Epsilon in both normalizers' denominators, `(x - mean) / sqrt(var + eps)`, to handle zero
    /// variance at startup.
    #[param(range(1e-12..=1e-2))]
    pub normalize_epsilon: f64,
}

impl TrainSection {
    /// Default `episodes_per_update`. CPU REINFORCE needs at least one episode per lane in each
    /// update, so the REINFORCE browser cell caps its lanes at this count.
    pub(crate) const DEFAULT_EPISODES_PER_UPDATE: usize = 10;
}

impl Default for TrainSection {
    fn default() -> Self {
        Self {
            algo: "reinforce".to_string(),
            env: "cartpole".to_string(),
            hidden: 64,
            learning_rate: 1e-2,
            gamma: 0.99,
            episodes_per_update: Self::DEFAULT_EPISODES_PER_UPDATE,
            max_episode_steps: 500,
            pixel: None,
            normalize_obs: false,
            normalize_reward: false,
            normalize_epsilon: 1e-8,
        }
    }
}
