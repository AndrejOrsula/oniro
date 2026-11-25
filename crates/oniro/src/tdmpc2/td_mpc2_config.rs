use super::{PixelShape, model};
use crate::space::ActionSpec;
use crate::toolkit::replay;
use crate::toolkit::replay::ReplayBudget;
use crate::validation;
use crate::validation::PrefixedChecks;

/// TD-MPC2 hyper-parameters. Defaults are a starting point tuned by the sweep.
#[derive(Clone, Debug)]
pub struct TdMpc2Config {
    /// Seed for model initialization, replay sampling, exploration, and other training RNGs.
    /// Unit: integer seed; any `u64` is accepted. Set this to reproduce a run.
    pub seed: u64,
    /// Width of the learned latent state in features. Valid range: 8–512. Set before training;
    /// larger values increase model capacity and memory use.
    pub latent: usize,
    /// Width of the hidden layers in features. Valid range: 16–1024. Set before training;
    /// larger values increase model capacity and memory use.
    pub hidden: usize,
    /// Set before training for image observations. Dimensions are positive channel, height, and
    /// width counts whose product must equal `obs_dim`. `Some((channels, height, width))` selects
    /// a convolutional encoder over a stacked image observation; `None` uses an MLP encoder over
    /// a flat vector observation.
    pub pixel: Option<(usize, usize, usize)>,
    /// Q-ensemble size (number of Q heads). Valid range: 1–8. Set before training. TWO DOCUMENTED
    /// DEVIATIONS ride on this knob, both invisible at the tuned
    /// default `2`. (1) The TD target and the planner's terminal bootstrap min over ALL `num_q`
    /// members (`ensemble_min` / `ensemble_min_max_host`), where canonical TD-MPC2 mins over a
    /// RANDOM 2-member subset — so raising this deepens the target's PESSIMISM rather than just
    /// averaging noise away (at the tuned default `2` the two are identical, which is why no
    /// shipped config is affected). (2) `value_coef` is a PER-HEAD coefficient: the per-head TD
    /// MSEs are summed, not averaged, so the effective TD-loss weight is `value_coef * num_q` (see
    /// the note at the TD term). Sampling a subset per update would draw extra RNG and require retuning
    /// values and expected traces, so the whole-ensemble min stays; treat `num_q` as a
    /// pessimism-and-TD-weight knob, not a free ensemble-size dial, and re-tune `value_coef`
    /// alongside it.
    pub num_q: usize,
    /// MPC planning horizon in environment steps. Valid range: 1–20, further limited by planner
    /// work and allocation budgets for the environment's action count. The planner enumerates
    /// `n_actions ^ horizon` sequences, bounded by TWO
    /// crate-private budgets in `TdMpc2Config::validate_planner`: a candidate WORK budget
    /// (`super::model::MAX_PLAN_SEQUENCES`, `2^20` rollouts per plan) and a plan-table ALLOCATION budget
    /// (`super::model::MAX_PLAN_TABLE_BYTES`, 64 MiB). The allocation budget is the tighter one, and it
    /// makes the reachable horizon depend on the env's action count: 17 on a binary-action env
    /// (CartPole), 11 on a 3-action one (Acrobot, MountainCar).
    pub horizon: usize,
    /// Training latent-rollout length in environment steps. Valid range: 1–10. Set before
    /// training; values above one train on multi-step latent predictions. The loss rolls the
    /// latent dynamics this many steps, accumulating reward/continuation/TD/consistency over the
    /// rollout (the
    /// canonical TD-MPC2 ingredient). `1` = single-transition training. DOCUMENTED DEVIATION above
    /// `1`: the rolled steps are weighted EQUALLY, where canonical TD-MPC2 discounts rollout step
    /// `t` by `rho^t` (rho = 0.5) — see the module docs. Inert at the default `1` (`rho^0 = 1`).
    pub train_horizon: usize,
    /// Discount factor applied to future rewards and value targets. Unit: dimensionless; valid
    /// range: 0.0–0.999. Set before training to control how strongly future outcomes matter.
    pub gamma: f32,
    /// Initial optimizer learning rate. Unit: optimizer step size; valid range: 1e-5–0.01. Set
    /// before training; `lr_decay` optionally schedules it down during the run.
    pub learning_rate: f64,
    /// Number of replay transitions in each training batch. Valid range: 1–1024. Set before
    /// training; larger batches use more memory per update.
    pub batch_size: usize,
    /// Exponential moving-average rate for the target Q-ensemble. Unit: dimensionless update rate;
    /// valid range: 0.9–0.9999. Set before training; higher values update the target more slowly.
    pub q_ema_tau: f32,
    /// Per-parameter gradient L2-norm clip threshold on combined-loss gradients before the
    /// optimizer step. Unit: gradient L2 norm; valid range when set: 0.1–10.0; `None` disables
    /// clipping. Set before training. A standard TD-MPC2 stabiliser: it curbs the gradient
    /// spikes (value over-estimation / model exploitation) that can collapse an already
    /// solved policy.
    pub grad_clip: Option<f32>,
    /// Cosine-decay the learning rate over the run (down to 0.1× by the last round).
    /// Locks in a converged policy late in training — targets the "collapse after
    /// solve" instability directly (a constant lr keeps perturbing a solved policy).
    pub lr_decay: bool,
    /// Sample replay windows uniformly over TRANSITIONS (episode picked ∝ its length)
    /// rather than uniformly over episodes. Once the policy solves, episodes shorten, so
    /// per-episode sampling over-weights near-goal states and dilutes the long swing-up
    /// trajectories — this guards against that forgetting/dilution.
    pub length_weighted_replay: bool,
    /// Optional FIFO cap on the episodic replay, in EPISODES. `None` — the default — is the
    /// byte-exactness contract: nothing is evicted, matching the retention used to tune expected
    /// traces. `Some(cap)` evicts the OLDEST episodes as new ones land
    /// (`crate::toolkit::replay::apply_replay_cap`), bounding the buffer while a fixed seed stays
    /// bit-reproducible; training then samples a sliding window rather than the full history, which
    /// changes behavior; do not use it when comparing against the checked learning curves.
    pub replay_capacity_episodes: Option<usize>,
    /// Weight of the latent consistency loss. Unit: loss multiplier; valid range: 0.0–10.0.
    /// Set before training; zero disables this loss term.
    pub consistency_coef: f32,
    /// Weight of the reward prediction loss. Unit: loss multiplier; valid range: 0.0–10.0.
    /// Set before training; zero disables this loss term.
    pub reward_coef: f32,
    /// Weight of the continuation prediction loss. Unit: loss multiplier; valid range: 0.0–10.0.
    /// Set before training; zero disables this loss term.
    pub continue_coef: f32,
    /// Weight per Q-head of the TD value loss. Unit: loss multiplier; valid range: 0.0–10.0.
    /// Set before training; zero disables this loss term. Since head losses are summed, changing
    /// `num_q` also changes the total effective TD weight.
    pub value_coef: f32,
    /// Positive-class weight for terminal examples in the continuation binary cross-entropy.
    /// Unit: loss multiplier; valid range: 1.0–50.0. Set before training when terminal examples
    /// are rare.
    pub continue_pos_weight: f64,
    /// Random-action episodes used to prefill the replay buffer before the online loop. Unit:
    /// episodes; valid range: 0–500. Set before training; zero requires online or restored replay
    /// data before the first update.
    pub prefill_episodes: usize,
    /// Online rounds: collect `episodes_per_round`, then `updates_per_round` updates.
    /// Valid range: 1–1,000,000 rounds. Set the total training duration before starting.
    pub rounds: usize,
    /// Number of episodes collected per online round. Unit: episodes; valid range: 0–64.
    /// Set to zero only when replay is populated by prefill or restored data.
    pub episodes_per_round: usize,
    /// Gradient updates performed after collection in each round. Unit: optimizer updates;
    /// valid range: 1–500 per round. Set before training to control update-to-data ratio.
    pub updates_per_round: usize,
    /// Initial ε-greedy random-action probability for collection. Unit: probability; valid range:
    /// 0.0–1.0. Set with `explore_end` before training; it decays linearly to that final value.
    pub explore_start: f64,
    /// Final ε-greedy random-action probability. Unit: probability; valid range: 0.0–1.0 and no
    /// greater than `explore_start`. Set with `explore_start` before training.
    pub explore_end: f64,
    /// Maximum environment steps in one episode. Unit: steps; valid range: 1–100,000. Set to
    /// match the task limit or bound collection time.
    pub max_episode_steps: usize,
    /// Evaluate the policy after round 0, every later round whose zero-based index is a multiple
    /// of this value, and the last round. Unit: rounds; valid range: 1–100. Set before training
    /// to control evaluation frequency.
    pub eval_every: usize,
    /// Episodes used for each evaluation. Unit: episodes; valid range: 1–100. Set before
    /// training; more episodes make the score estimate less noisy at higher evaluation cost.
    pub eval_episodes: usize,
    /// Optional shared schedule span in rounds for exploration and `lr_decay` across resumed
    /// runs, when `[run] schedule_steps`/`schedule_offset` are used. Set to coordinate schedule
    /// progress across a resume chain; `None` spans this run's `rounds`, positioned by the
    /// restored cumulative round.
    pub schedule: Option<crate::ScheduleSpan>,
}

impl Default for TdMpc2Config {
    fn default() -> Self {
        Self {
            seed: 0,
            latent: 50,
            hidden: 128,
            pixel: None,
            num_q: 2,
            horizon: 5,
            // Default 1 (single-transition). Multi-step rollouts (`train_horizon > 1`)
            // are the canonical TD-MPC2 ingredient and learn FASTER, but a sweep found
            // they degrade the CONVERGED CartPole solve (see the module docs), so they
            // are an opt-in toggle, not the default.
            train_horizon: 1,
            gamma: 0.99,
            learning_rate: 3e-4,
            batch_size: 128,
            q_ema_tau: 0.99,
            grad_clip: None,
            lr_decay: false,
            length_weighted_replay: false,
            replay_capacity_episodes: None,
            consistency_coef: 1.0,
            reward_coef: 1.0,
            continue_coef: 1.0,
            value_coef: 1.0,
            continue_pos_weight: 5.0,
            prefill_episodes: 50,
            rounds: 60,
            episodes_per_round: 2,
            updates_per_round: 20,
            explore_start: 0.5,
            explore_end: 0.05,
            max_episode_steps: 500,
            eval_every: 4,
            eval_episodes: 8,
            schedule: None,
        }
    }
}

impl TdMpc2Config {
    /// The knobs the MODEL layer reads, as one immutable `Copy` record — the family's single
    /// mapping point from the wide public config onto [`model::TdMpc2ModelSpec`], mirroring
    /// `DreamerConfig::hyper` / `PpoConfig::hyper` / `SacConfig::hyper`. Everything the trainer
    /// itself reads (the round / collection / evaluation schedules and the loss coefficients) stays
    /// on the config, so the model can never see a `rounds` and the collector can never see a
    /// `q_ema_tau`.
    #[must_use]
    pub(crate) const fn model_spec(&self) -> model::TdMpc2ModelSpec {
        model::TdMpc2ModelSpec {
            latent: self.latent,
            hidden: self.hidden,
            num_q: self.num_q,
            horizon: self.horizon,
            pixel: match self.pixel {
                Some((channels, height, width)) => Some(PixelShape::new(channels, height, width)),
                None => None,
            },
            gamma: self.gamma,
            grad_clip: self.grad_clip,
            q_ema_tau: self.q_ema_tau,
        }
    }

    /// Reject degenerate hyper-parameters that would otherwise panic deep inside training — an
    /// empty planner enumeration table, an empty Q-ensemble, an empty replay at the first update,
    /// zero-length episodes, or a fabricated eval score — with a clear
    /// [`crate::OniroError::InvalidConfig`] up front. Mirrors
    /// [`crate::tdmpc2_continuous::TdMpc2ContinuousConfig`]'s validator (same checks minus the
    /// MPPI-only knobs, plus `train_horizon`). These are the only validation checks: the
    /// `#[param(range(..))]` bounds on `crate::TdMpc2Section` are SCHEMA metadata (pydantic / egui
    /// / CLI help) that the plain-serde TOML load path never enforces, and `RunConfig::validate`
    /// inspects only `[run]`/`[train]` plus the algo/env/pixel triple.
    pub(super) fn validate(&self) -> crate::Result<()> {
        let checks = PrefixedChecks("tdmpc2");
        checks.usize("latent", self.latent, 8, 512)?;
        checks.usize("hidden", self.hidden, 16, 1024)?;
        checks.ensure(self.horizon >= 1, "horizon must be >= 1")?;
        checks.ensure(self.train_horizon >= 1, "train_horizon must be >= 1")?;
        checks.ensure(self.num_q >= 1, "num_q must be >= 1")?;
        checks.usize("horizon", self.horizon, 1, 20)?;
        checks.usize("train_horizon", self.train_horizon, 1, 10)?;
        checks.usize("num_q", self.num_q, 1, 8)?;
        checks.f32("gamma", self.gamma, 0.0, 0.999)?;
        checks.f64("learning_rate", self.learning_rate, 1.0e-5, 0.01)?;
        checks.ensure(self.batch_size >= 1, "batch_size must be >= 1")?;
        checks.usize("batch_size", self.batch_size, 1, 1024)?;
        checks.f32("q_ema_tau", self.q_ema_tau, 0.9, 0.9999)?;
        if let Some(grad_clip) = self.grad_clip {
            checks.f32("grad_clip", grad_clip, 0.1, 10.0)?;
        }
        checks.f32("consistency_coef", self.consistency_coef, 0.0, 10.0)?;
        checks.f32("reward_coef", self.reward_coef, 0.0, 10.0)?;
        checks.f32("continue_coef", self.continue_coef, 0.0, 10.0)?;
        checks.f32("value_coef", self.value_coef, 0.0, 10.0)?;
        checks.f64("continue_pos_weight", self.continue_pos_weight, 1.0, 50.0)?;
        checks.usize("prefill_episodes", self.prefill_episodes, 0, 500)?;
        checks.usize("rounds", self.rounds, 1, 1_000_000)?;
        checks.usize("episodes_per_round", self.episodes_per_round, 0, 64)?;
        checks.usize("updates_per_round", self.updates_per_round, 1, 500)?;
        checks.f64("explore_start", self.explore_start, 0.0, 1.0)?;
        checks.f64("explore_end", self.explore_end, 0.0, 1.0)?;
        checks.usize("eval_every", self.eval_every, 1, 100)?;
        checks.usize("eval_episodes", self.eval_episodes, 1, 100)?;
        checks.ensure(
            self.max_episode_steps >= 1,
            "max_episode_steps must be >= 1",
        )?;
        checks.usize("max_episode_steps", self.max_episode_steps, 1, 100_000)?;
        checks.ensure(
            self.prefill_episodes >= 1 || self.episodes_per_round >= 1,
            "prefill_episodes or episodes_per_round must be >= 1 (else replay is empty at the first update)",
        )?;
        checks.ensure(
            self.explore_end <= self.explore_start,
            "explore_end must not exceed explore_start",
        )?;
        if let Some(cap) = self.replay_capacity_episodes {
            checks.ensure(
                cap >= 1,
                "replay_capacity_episodes must be >= 1 when set (0 would evict every episode \
                 before the first update; omit the field for unbounded)",
            )?;
        }
        if let Some((channels, height, width)) = self.pixel {
            checks.usize("pixel channels", channels, 1, usize::MAX)?;
            checks.usize("pixel height", height, 1, usize::MAX)?;
            checks.usize("pixel width", width, 1, usize::MAX)?;
            channels
                .checked_mul(height)
                .and_then(|pixels| pixels.checked_mul(width))
                .ok_or_else(|| {
                    crate::OniroError::InvalidConfig(
                        "tdmpc2: pixel dimensions overflow".to_string(),
                    )
                })?;
        }
        Ok(())
    }

    pub(super) fn validate_env_shapes(
        &self,
        obs_dim: usize,
        n_actions: usize,
    ) -> crate::Result<()> {
        self.validate_env_shape_contract(obs_dim, n_actions)?;
        self.validate_replay_budget(obs_dim, n_actions, 1)
            .map(|_| ())
    }

    pub(super) fn validate_env_shape_contract(
        &self,
        obs_dim: usize,
        n_actions: usize,
    ) -> crate::Result<()> {
        ActionSpec::discrete(obs_dim, self.hidden, n_actions)?;
        if let Some((channels, height, width)) = self.pixel {
            let pixels = channels
                .checked_mul(height)
                .and_then(|pixels| pixels.checked_mul(width))
                .ok_or_else(|| {
                    crate::OniroError::InvalidConfig(
                        "tdmpc2: pixel dimensions overflow".to_string(),
                    )
                })?;
            if pixels != obs_dim {
                return Err(crate::OniroError::InvalidConfig(format!(
                    "tdmpc2: pixel shape {channels}x{height}x{width} must match env observation dimension {obs_dim}"
                )));
            }
        }
        Ok(())
    }

    /// Refuse a configuration whose episodic replay would grow past the byte budget, BEFORE
    /// the trainer allocates. The caller supplies the validated lane count because a vector
    /// collector retains the complete final sweep.
    ///
    /// `action_width` here is `n_actions`, NOT 1 — `EpisodeData` stores discrete actions ONE-HOT
    /// (`toolkit::replay::EpisodeData`), so the per-step cost grows with the action count. Passing
    /// 1 would understate a large discrete action space by exactly that factor.
    /// The run estimate adds `episodes_per_round + num_envs - 1` per positive quota, applies the
    /// replay cap, and excludes per-lane in-progress buffers. Returns the admitted estimate.
    pub(super) fn validate_replay_budget(
        &self,
        obs_dim: usize,
        n_actions: usize,
        num_envs: usize,
    ) -> crate::Result<ReplayBudget> {
        self.validate_replay_budget_from(obs_dim, n_actions, num_envs, self.prefill_episodes)
    }

    /// [`Self::validate_replay_budget`] for a run that starts with `initial_episodes` resident: the
    /// prefill of a cold run, or the loaded (capped) replay of a resumed one, which replaces it.
    pub(super) fn validate_replay_budget_from(
        &self,
        obs_dim: usize,
        n_actions: usize,
        num_envs: usize,
        initial_episodes: usize,
    ) -> crate::Result<ReplayBudget> {
        validation::validate_num_envs(num_envs)?;
        let online_episodes_per_round = if self.episodes_per_round == 0 {
            0
        } else {
            self.episodes_per_round
                .checked_add(num_envs - 1)
                .ok_or_else(|| {
                    crate::OniroError::InvalidConfig(
                        "tdmpc2: total episode count overflows".to_string(),
                    )
                })?
        };
        let episodes = self
            .rounds
            .checked_mul(online_episodes_per_round)
            .and_then(|collected| collected.checked_add(initial_episodes))
            .ok_or_else(|| {
                crate::OniroError::InvalidConfig(
                    "tdmpc2: total episode count overflows".to_string(),
                )
            })?;
        // With a cap, only `cap` episodes are ever resident at once, so that is what the byte
        // budget must price; without one the whole run accumulates.
        let episodes = match self.replay_capacity_episodes {
            Some(cap) => episodes.min(cap),
            None => episodes,
        };
        replay::replay_budget(episodes, self.max_episode_steps, obs_dim, n_actions)
            .map_err(|detail| crate::OniroError::InvalidConfig(format!("tdmpc2: {detail}")))
    }

    /// The env-DEPENDENT half of [`Self::validate`] (the `SacConfig::validate_resident` shape: a
    /// second validator taking the one runtime number the config cannot know). The enumerated
    /// planner materialises `n_actions ^ horizon` sequences as a `Vec<Vec<usize>>` plus `horizon`
    /// one-hot tensors, and only the concrete env pins `n_actions` down.
    ///
    /// Both planner budgets are applied here, before `TdMpc2Model::new` enumerates anything:
    /// `MAX_PLAN_SEQUENCES` bounds the per-step WORK (candidate rollouts) and
    /// `MAX_PLAN_TABLE_BYTES` bounds the ALLOCATION the tables ask for, which the count cap cannot
    /// see because table bytes scale with `horizon` and `n_actions` too — a 3-action env at
    /// `horizon = 12` passes the count cap with 531,441 sequences and then asks for 135.83 MiB. The
    /// overflow cases fail here as well: `usize::pow` PANICS on overflow in debug and WRAPS in
    /// release (2^64 wraps to exactly 0 — an EMPTY table the planner would then index). The
    /// decision itself lives in [`super::plan_budget`] so the GPU-resident twin in
    /// `crate::wedge::tdmpc2` reaches the identical verdict, numbers and telemetry.
    pub(super) fn validate_planner(&self, n_actions: usize, num_envs: usize) -> crate::Result<()> {
        super::plan_budget(
            n_actions,
            self.horizon,
            num_envs,
            self.latent,
            self.hidden,
            self.num_q,
        )
        .map(|_| ())
        .map_err(|detail| crate::OniroError::InvalidConfig(format!("tdmpc2: {detail}")))
    }
}
