use crate::tdmpc2::model;

use crate::space::ActionSpec;
use crate::toolkit::replay;
use crate::toolkit::replay::ReplayBudget;
use crate::validation::PrefixedChecks;
use crate::{RunConfig, validation};

/// Continuous TD-MPC2 hyper-parameters.
///
/// Model/replay defaults mirror the tuned discrete agent; the planner block is MPPI-specific,
/// scaled to the CPU backend (256 samples × horizon 5 rolls as one batched tensor).
#[derive(Clone, Debug)]
pub struct TdMpc2ContinuousConfig {
    /// Seed for model initialization, replay sampling, planning, and collection randomness.
    pub seed: u64,
    /// Width of the learned latent state.
    pub latent: usize,
    /// Width of the hidden layers in the model, policy, and value networks.
    pub hidden: usize,
    /// Q-ensemble size. TWO DOCUMENTED DEVIATIONS ride on this knob, both invisible at the tuned
    /// default `2`. (1) The TD target and the planner's terminal bootstrap min over ALL members
    /// (`crate::tdmpc2::ensemble_min`), where canonical TD-MPC2 mins over a RANDOM 2-member
    /// subset — so raising this deepens the target's PESSIMISM rather than just averaging noise
    /// away, and returns can DROP as it rises. (2) `value_coef` is a PER-HEAD coefficient: the
    /// per-head TD MSEs are summed, not averaged, so the effective TD-loss weight is
    /// `value_coef * num_q` (see the note at the TD term). Sampling a subset per update would draw
    /// extra RNG and require retuning, so the whole-ensemble min stays; treat `num_q`
    /// as a pessimism-and-TD-weight knob, not a free ensemble-size dial, and re-tune `value_coef`
    /// alongside it.
    pub num_q: usize,
    /// MPC planning horizon (Gaussian action-sequence length).
    pub horizon: usize,
    /// Discount applied to future rewards.
    pub gamma: f32,
    /// Learning rate for the model and value optimizer.
    pub learning_rate: f64,
    /// Policy-prior learning rate (its own optimiser).
    pub policy_lr: f64,
    /// Number of replay windows sampled per gradient update.
    pub batch_size: usize,
    /// Per-parameter gradient L2-norm clip on the model+value optimiser's gradients before
    /// the step (`Some(1.0)` by default; `None` disables it). It curbs the reward/
    /// TD MSE gradient spikes that can drive the learned Q/reward heads to NaN —
    /// exactly the divergence the planner's finite-score guard degrades against.
    /// MEASURED THE DECISIVE STABILISER on Pendulum (3 seeds × 60 rounds): with it
    /// OFF, seed 1 solves then CATASTROPHICALLY FORGETS (tail -527, eval oscillates
    /// -204→-1071→-306); with it at 1.0, seed 1 holds a clean -151 and seeds 0/2 are
    /// UNCHANGED (-169/-173) — all three now stable-solve, zero regression. (Unlike
    /// the discrete agent's per-parameter `grad_clip`, which only partially helped:
    /// the continuous MPPI planner is far more sensitive to Q/model divergence.)
    pub grad_clip: Option<f32>,
    /// EMA rate for the target Q-ensemble.
    pub q_ema_tau: f32,
    /// Weight of the latent-state consistency loss.
    pub consistency_coef: f32,
    /// Weight of the reward prediction loss.
    pub reward_coef: f32,
    /// Weight of the continuation prediction loss.
    pub continue_coef: f32,
    /// Weight of the value loss; applied per Q head, so total weight scales with `num_q`.
    pub value_coef: f32,
    /// Entropy-proxy coefficient on the policy's mean `log_std` (encourages
    /// exploration without the exact tanh-Gaussian entropy).
    pub entropy_coef: f32,
    /// Multiplier applied to env rewards BEFORE they enter replay (and hence
    /// every learned quantity: reward head, Q, planner scores). The loss
    /// coefficients were tuned on ±1-per-step rewards; envs with larger scales
    /// (Pendulum: ~-8 per step, ~-1300 per episode) need shrinking to keep the
    /// reward/TD MSE terms from dominating — the paper solves this with
    /// symlog two-hot heads, future work here. Evaluation always reports RAW
    /// env returns.
    pub reward_scale: f32,
    /// Up-weight the rare terminal class in the continuation BCE.
    pub continue_pos_weight: f64,
    /// MPPI: sampled action sequences per iteration.
    pub plan_samples: usize,
    /// MPPI: additional sequences rolled from the policy prior each iteration.
    pub plan_pi_samples: usize,
    /// MPPI: elites refitting the Gaussian.
    pub plan_elites: usize,
    /// MPPI: refinement iterations.
    pub plan_iters: usize,
    /// MPPI inverse temperature: multiplies the elite score gap before softmax refitting, matching
    /// the reference TD-MPC2 convention.
    pub plan_temperature: f32,
    /// MPPI: initial per-step sampling std, as a FRACTION of the action
    /// half-range (Pendulum: 0.5 -> std 1.0 on [-2, 2]).
    pub plan_init_std: f32,
    /// MPPI: std floor, as a fraction of the action half-range (keeps late
    /// iterations and collection exploration alive).
    pub plan_min_std: f32,
    /// Collection-time exploration floor, as a fraction of the action
    /// half-range: the executed action is sampled with at least this std even
    /// when the refitted plan variance has collapsed. The MPPI elite refit
    /// shrinks std toward `plan_min_std` once iterations converge, which makes
    /// collection near-greedy on a still-wrong model — the continuous
    /// counterpart of the discrete agent's ε-greedy (measured: without it the
    /// swing-up never gets discovered).
    pub explore_std: f32,
    /// Random-action episodes prefilling the replay buffer.
    pub prefill_episodes: usize,
    /// Online rounds: collect `episodes_per_round`, then `updates_per_round`
    /// gradient updates.
    pub rounds: usize,
    /// Episodes collected into replay in each online round.
    pub episodes_per_round: usize,
    /// Gradient updates per round. The DECISIVE Pendulum lever (measured, 30
    /// rounds, scale 1/16, explore 0.3): 20/round never leaves ~-1200; 60/round
    /// solves (tail ~-250). Continuous value learning needs a far higher
    /// update-to-transition ratio than the discrete agent's tuned 20.
    pub updates_per_round: usize,
    /// Per-episode step cap applied by the trainer (Pendulum never terminates).
    pub max_episode_steps: usize,
    /// Greedy evaluation cadence: round 0, every `eval_every` rounds, and the last round.
    pub eval_every: usize,
    /// Number of episodes collected for each evaluation.
    pub eval_episodes: usize,
    /// Optional FIFO cap on the episodic replay, in EPISODES. `None` — the default — is the
    /// byte-exactness contract: nothing is evicted, matching the retention used to tune expected
    /// traces. `Some(cap)` evicts the OLDEST episodes as new ones land
    /// (`crate::toolkit::replay::apply_replay_cap`), bounding the buffer while a fixed seed stays
    /// bit-reproducible; training then samples a sliding window rather than the full history, which
    /// changes behavior; do not use it when comparing against the checked traces.
    pub replay_capacity_episodes: Option<usize>,
}

impl Default for TdMpc2ContinuousConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            latent: 50,
            hidden: 128,
            num_q: 2,
            horizon: 5,
            gamma: 0.99,
            learning_rate: 3e-4,
            policy_lr: 3e-4,
            batch_size: 128,
            grad_clip: Some(1.0),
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
            rounds: 30,
            episodes_per_round: 2,
            updates_per_round: 60,
            max_episode_steps: 200,
            eval_every: 3,
            eval_episodes: 5,
            replay_capacity_episodes: None,
        }
    }
}

impl TdMpc2ContinuousConfig {
    /// The knobs the MODEL layer reads, as one immutable `Copy` record — this face's single mapping
    /// point onto [`model::TdMpc2ContinuousModelSpec`]. The whole MPPI planner block travels here
    /// because the search IS this face's forward surface; the loss coefficients, the reward scale,
    /// the exploration floor and the round/collection/eval schedules stay on the config, where the
    /// trainer reads them.
    #[must_use]
    pub(crate) const fn model_spec(&self) -> model::TdMpc2ContinuousModelSpec {
        model::TdMpc2ContinuousModelSpec {
            latent: self.latent,
            hidden: self.hidden,
            num_q: self.num_q,
            horizon: self.horizon,
            gamma: self.gamma,
            grad_clip: self.grad_clip,
            q_ema_tau: self.q_ema_tau,
            plan_samples: self.plan_samples,
            plan_pi_samples: self.plan_pi_samples,
            plan_elites: self.plan_elites,
            plan_iters: self.plan_iters,
            plan_temperature: self.plan_temperature,
            plan_init_std: self.plan_init_std,
            plan_min_std: self.plan_min_std,
        }
    }

    /// Reject degenerate hyper-parameters that would otherwise panic deep inside
    /// training — an empty planner candidate pool, an empty elite set, an empty
    /// replay at the first update, zero-length episodes, or a fabricated eval
    /// score — with a clear [`crate::OniroError::InvalidConfig`] up front. `pub(crate)` because the
    /// registry block that dispatches the GPU tier lives in [`crate::tdmpc2`] and must run the same
    /// validation before handing `[tdmpc2_continuous]` to the resident trainer (whose call chain returns
    /// `Vec<f32>`, so it can only abort).
    pub(crate) fn validate(&self) -> crate::Result<()> {
        let checks = PrefixedChecks("tdmpc2_continuous");
        checks.usize("latent", self.latent, 8, 512)?;
        checks.usize("hidden", self.hidden, 16, 1024)?;
        checks.usize("num_q", self.num_q, 1, 8)?;
        checks.usize("horizon", self.horizon, 1, 20)?;
        checks.f32("gamma", self.gamma, 0.0, 0.999)?;
        checks.f64("learning_rate", self.learning_rate, 1.0e-5, 0.01)?;
        checks.f64("policy_lr", self.policy_lr, 1.0e-5, 0.01)?;
        checks.usize("batch_size", self.batch_size, 1, 1024)?;
        if let Some(grad_clip) = self.grad_clip {
            checks.f32("grad_clip", grad_clip, 0.1, 10.0)?;
        }
        checks.f32("q_ema_tau", self.q_ema_tau, 0.9, 0.9999)?;
        checks.f32("consistency_coef", self.consistency_coef, 0.0, 10.0)?;
        checks.f32("reward_coef", self.reward_coef, 0.0, 10.0)?;
        checks.f32("continue_coef", self.continue_coef, 0.0, 10.0)?;
        checks.f32("value_coef", self.value_coef, 0.0, 10.0)?;
        checks.f32("entropy_coef", self.entropy_coef, 0.0, 0.1)?;
        checks.f32("reward_scale", self.reward_scale, 0.01, 1.0)?;
        checks.f64("continue_pos_weight", self.continue_pos_weight, 1.0, 50.0)?;
        checks.usize("plan_samples", self.plan_samples, 1, 2048)?;
        checks.usize("plan_pi_samples", self.plan_pi_samples, 0, 256)?;
        checks.usize("plan_elites", self.plan_elites, 1, 256)?;
        checks.usize("plan_iters", self.plan_iters, 1, 16)?;
        checks.f32("plan_temperature", self.plan_temperature, 0.01, 5.0)?;
        checks.f32("plan_init_std", self.plan_init_std, 0.01, 1.0)?;
        checks.f32("plan_min_std", self.plan_min_std, 0.001, 0.5)?;
        checks.f32("explore_std", self.explore_std, 0.0, 1.0)?;
        checks.usize("prefill_episodes", self.prefill_episodes, 0, 500)?;
        checks.usize("rounds", self.rounds, 1, 1_000_000)?;
        checks.usize("episodes_per_round", self.episodes_per_round, 0, 64)?;
        checks.usize("updates_per_round", self.updates_per_round, 1, 500)?;
        checks.usize("max_episode_steps", self.max_episode_steps, 1, 100_000)?;
        checks.usize("eval_every", self.eval_every, 1, 100)?;
        checks.usize("eval_episodes", self.eval_episodes, 1, 100)?;
        checks.ensure(
            self.prefill_episodes >= 1 || self.episodes_per_round >= 1,
            "prefill_episodes or episodes_per_round must be >= 1 (else replay is empty at the first update)",
        )?;
        if let Some(cap) = self.replay_capacity_episodes {
            checks.ensure(
                cap >= 1,
                "replay_capacity_episodes must be >= 1 when set (0 would evict every episode \
                 before the first update; omit the field for unbounded)",
            )?;
        }
        let plan_samples = self
            .plan_samples
            .checked_add(self.plan_pi_samples)
            .ok_or_else(|| {
                crate::OniroError::InvalidConfig(
                    "tdmpc2_continuous: planner sample count overflows".to_string(),
                )
            })?;
        checks.ensure(
            self.plan_elites <= plan_samples,
            "plan_elites must not exceed plan_samples + plan_pi_samples",
        )?;
        checks.ensure(
            self.plan_min_std <= self.plan_init_std,
            "plan_min_std must not exceed plan_init_std",
        )?;
        Ok(())
    }

    pub(super) fn validate_env_shapes(
        &self,
        obs_dim: usize,
        act_dim: usize,
        action_low: &[f32],
        action_high: &[f32],
    ) -> crate::Result<()> {
        self.validate_env_shape_contract(obs_dim, act_dim, action_low, action_high)?;
        self.validate_replay_budget(obs_dim, act_dim, 1).map(|_| ())
    }

    pub(crate) fn validate_env_shape_contract(
        &self,
        obs_dim: usize,
        act_dim: usize,
        action_low: &[f32],
        action_high: &[f32],
    ) -> crate::Result<()> {
        ActionSpec::continuous(obs_dim, self.hidden, act_dim, action_low, action_high)
            .map(|_| ())?;
        Ok(())
    }

    /// Refuse a configuration whose episodic replay would grow past the byte budget, BEFORE
    /// the trainer allocates. The caller supplies the validated lane count because a vector
    /// collector retains the complete final sweep.
    ///
    /// The episode count is the whole run's — `prefill_episodes` collected once up front, plus
    /// `rounds * (episodes_per_round + num_envs - 1)` thereafter when the requested count is
    /// positive. A zero request adds no online episodes. The total is clipped to
    /// `replay_capacity_episodes` when set. Per-lane in-progress collection buffers are outside
    /// this replay-residency estimate. Returns the admitted estimate.
    pub(crate) fn validate_replay_budget(
        &self,
        obs_dim: usize,
        act_dim: usize,
        num_envs: usize,
    ) -> crate::Result<ReplayBudget> {
        self.validate_replay_budget_from(obs_dim, act_dim, num_envs, self.prefill_episodes)
    }

    /// [`Self::validate_replay_budget`] for a run that starts with `initial_episodes` resident: the
    /// prefill of a cold run, or the loaded (capped) replay of a resumed one, which replaces it.
    pub(super) fn validate_replay_budget_from(
        &self,
        obs_dim: usize,
        act_dim: usize,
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
                        "tdmpc2_continuous: total episode count overflows".to_string(),
                    )
                })?
        };
        let episodes = self
            .rounds
            .checked_mul(online_episodes_per_round)
            .and_then(|collected| collected.checked_add(initial_episodes))
            .ok_or_else(|| {
                crate::OniroError::InvalidConfig(
                    "tdmpc2_continuous: total episode count overflows".to_string(),
                )
            })?;
        let episodes = match self.replay_capacity_episodes {
            Some(cap) => episodes.min(cap),
            None => episodes,
        };
        replay::replay_budget(episodes, self.max_episode_steps, obs_dim, act_dim).map_err(
            |detail| crate::OniroError::InvalidConfig(format!("tdmpc2_continuous: {detail}")),
        )
    }
}

// ---- Config mapper (co-located with the trainer). The `tdmpc2` FAMILY's `impl Algo` (in
// `crate::tdmpc2`) dispatches the Continuous+Cpu arm onto `run_tdmpc2_continuous` /
// `eval_tdmpc2_continuous` via this mapper.

/// Map the `[run]`/`[train]`/`[tdmpc2_continuous]` sections onto continuous
/// TD-MPC2's typed config (`run.steps` online rounds; `gamma`/`max_episode_steps` from
/// `[train]`; the rest from `[tdmpc2_continuous]`). Shared by training and
/// evaluation so the reconstructed net shapes match the checkpoint.
#[must_use]
pub(crate) fn tdmpc2_continuous_config(config: &RunConfig) -> TdMpc2ContinuousConfig {
    let t = &config.tdmpc2_continuous;
    TdMpc2ContinuousConfig {
        seed: config.run.seed,
        rounds: config.run.steps as usize,
        gamma: config.train.gamma,
        max_episode_steps: config.train.max_episode_steps,
        replay_capacity_episodes: t.replay_capacity_episodes,
        latent: t.latent,
        hidden: t.hidden,
        num_q: t.num_q,
        horizon: t.horizon,
        learning_rate: t.learning_rate,
        policy_lr: t.policy_lr,
        batch_size: t.batch_size,
        grad_clip: t.grad_clip_norm(),
        q_ema_tau: t.q_ema_tau,
        consistency_coef: t.consistency_coef,
        reward_coef: t.reward_coef,
        continue_coef: t.continue_coef,
        value_coef: t.value_coef,
        entropy_coef: t.entropy_coef,
        reward_scale: t.reward_scale,
        continue_pos_weight: t.continue_pos_weight,
        plan_samples: t.plan_samples,
        plan_pi_samples: t.plan_pi_samples,
        plan_elites: t.plan_elites,
        plan_iters: t.plan_iters,
        plan_temperature: t.plan_temperature,
        plan_init_std: t.plan_init_std,
        plan_min_std: t.plan_min_std,
        explore_std: t.explore_std,
        prefill_episodes: t.prefill_episodes,
        episodes_per_round: t.episodes_per_round,
        updates_per_round: t.updates_per_round,
        eval_every: t.eval_every,
        eval_episodes: t.eval_episodes,
    }
}
