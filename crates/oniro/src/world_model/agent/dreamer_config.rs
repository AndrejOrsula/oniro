//! Discrete and shared Dreamer configuration, validation, and learner mapping.

use super::super::WorldModelConfig;
use super::super::learner::DreamerHyper;
use crate::toolkit::replay;
use crate::toolkit::replay::ReplayBudget;
use crate::validation;
use crate::validation::PrefixedChecks;

/// Settings for Dreamer world-model pretraining and online actor-critic learning.
#[derive(Clone, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public config record: each bool is an independent toggle of the stable config surface"
)]
pub struct DreamerConfig {
    /// Seed used to initialize the agent's random number generator.
    pub seed: u64,
    /// Supplies the prefill curriculum, the RSSM/world-model hyper-parameters, and
    /// the env/episode caps. Its diagnostic-only `iterations`, `horizon` and `eval_episodes` are
    /// unused here: the world model is pretrained for `pretrain_wm_steps`, then updated online.
    pub world_model: WorldModelConfig,
    /// World-model gradient steps on the prefill buffer before the online loop.
    pub pretrain_wm_steps: usize,
    /// Online rounds: collect-with-actor → update WM → update actor-critic.
    pub rounds: usize,
    /// Actor episodes collected (and appended to replay) each round.
    pub episodes_per_round: usize,
    /// World-model gradient steps per round (on the growing replay buffer).
    pub wm_steps_per_round: usize,
    /// Actor-critic updates per round (imagined rollouts).
    pub ac_steps_per_round: usize,
    /// Imagined trajectories per actor-critic update.
    pub imag_batch: usize,
    /// Imagination horizon (short — the critic bootstraps beyond it).
    pub imag_horizon: usize,
    /// Maximum replay-PREFIX depth re-run to recover an imagination root. A root is
    /// drawn as a replay index `t`, then the posterior recursion is replayed from `h = 0` at index
    /// `t - min(t, imag_root_prefix)` up to `t`, so the rollout starts from the recurrent state the
    /// policy would actually be in at that point rather than from zero recurrent depth. `0`
    /// reproduces the zero-depth root exactly (no extra device work at all).
    pub imag_root_prefix: usize,
    /// Learning rate for the imagination actor optimizer.
    pub actor_lr: f64,
    /// Learning rate for the imagination critic optimizer.
    pub critic_lr: f64,
    /// Discount factor used in imagined λ-returns.
    pub gamma: f32,
    /// Weight of the bootstrapped critic value in imagined λ-returns.
    pub lambda: f32,
    /// Coefficient for the actor's entropy bonus.
    pub entropy_coef: f32,
    /// Evaluate the actor in the real env on round 0, every `eval_every` rounds, and the last
    /// round.
    pub eval_every: usize,
    /// Number of real-environment episodes averaged at each evaluation point.
    pub eval_episodes_real: usize,

    // --- stabilization toggles: the EMA target critic is on by default, the rest are off ---
    /// Value head: `0` (default) or `1` selects a scalar regression critic; `>= 2` selects the
    /// DreamerV3 two-hot categorical critic with this many symlog bins.
    pub value_bins: usize,
    /// Symlog-space half-range for the two-hot bins (ignored for the scalar head).
    pub value_symlog_range: f32,
    /// Soft target-critic update rate for the λ-return bootstrap: `0.0` uses the live critic;
    /// `0 < τ < 1` keeps a slow EMA target copy (default `0.98`).
    pub critic_ema_tau: f32,
    /// Final entropy coefficient; the actor entropy bonus decays linearly from
    /// `entropy_coef` to this across the rounds. `None` keeps it constant.
    pub entropy_coef_end: Option<f32>,
    /// Scale actor advantages by an EMA of the return spread (DreamerV3) instead of
    /// per-batch z-normalisation.
    pub adv_return_ema: bool,
    /// EMA decay for the return-spread estimate (ignored unless `adv_return_ema`).
    pub return_ema_decay: f32,

    // --- continuous imagination actor: both default to `false` --
    /// Continuous imagination actor gradient: `false` (default) = score-function
    /// (REINFORCE-in-imagination, `behaviour_losses_continuous`); `true` = dynamics-backprop
    /// (reparameterized / pathwise, `behaviour_losses_continuous_pathwise`). Ignored by the
    /// discrete Dreamer, which always uses the score-function imagination actor.
    pub pathwise: bool,
    /// Continuous imagination latents: `false` (default) = soft (expected) prior latents;
    /// `true` = straight-through hard samples, matching the world-model TRAINING
    /// distribution (the reward/continue heads are trained on hard posterior samples).
    /// Aligning the two removes a train/imagination distribution gap. Ignored by the discrete
    /// Dreamer, which imagines with soft latents.
    pub imagine_hard_latent: bool,
    /// L2-norm clip applied to each continuous PATHWISE actor parameter's gradient separately.
    /// `None` (default) = unclipped. The pathwise actor backprops through the full imagined GRU
    /// unroll, so a `Some(norm)` bound can tame gradient explosions.
    pub actor_grad_clip: Option<f32>,
    /// Emit per-round progress logs (`actor/critic loss`, eval means) to stderr. `false` (default)
    /// is silent. Logging-only — no effect on training or reproducibility of the trained model.
    pub verbose: bool,
    /// Optional FIFO cap on the episodic replay, in EPISODES, shared by both Dreamer faces. `None`
    /// — the default — is the byte-exactness contract: nothing is ever evicted, the retention used for the saved expected values. `Some(cap)` evicts the OLDEST episodes as new
    /// ones land (`crate::toolkit::replay::apply_replay_cap`), including on resume (a restored
    /// `replay.json` larger than the cap is trimmed to its newest `cap` episodes before training
    /// continues). Bounded, deterministic for a fixed seed — but a BEHAVIOUR change: training
    /// samples a sliding window rather than the full history, so never set this in a parity-locked
    /// run.
    pub replay_capacity_episodes: Option<usize>,
    /// The `entropy_coef_end` schedule's span across a chain of resumed runs (`[run]
    /// schedule_steps`/`schedule_offset`). `None` spans this run's `rounds`, positioned by the
    /// restored cumulative round.
    pub schedule: Option<crate::ScheduleSpan>,
    /// Weight each imagined state's actor, entropy and critic loss by the predicted probability
    /// that its trajectory has not terminated before it (DreamerV3; `true`, the default). The
    /// GPU-resident trainers force `false`: their A/B fixtures pin the unweighted losses.
    pub continuation_weighted: bool,
}

impl Default for DreamerConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            world_model: WorldModelConfig::default(),
            pretrain_wm_steps: 150,
            rounds: 40,
            episodes_per_round: 6,
            wm_steps_per_round: 10,
            ac_steps_per_round: 12,
            imag_batch: 64,
            imag_horizon: 5,
            // OFF by default: the replay-prefix root mechanism is implemented, tested, and
            // reachable, but the actor/critic rates and entropy coefficient of both shipped solve
            // recipes were tuned when the imagination root was `h = 0`, and enabling deep roots
            // against those rates destabilizes training. Measured at prefix 19 (the deepest
            // depth a default `[world_model] window = 20` reaches):
            //   * continuous Pendulum (`dreamer_continuous_pendulum_solves`): tail mean -287.5 vs
            //     -204.4 at prefix 0, and 5 of the last 11 evals collapse below -300 (worst
            //     -435.7) where prefix 0 has 0 of 11 (worst -273.7);
            //   * discrete CartPole (`dreamer_learns_to_control_cartpole`): trailing mean 168.0
            //     vs 177.4.
            // See `sample_start_states` for the mechanism.
            imag_root_prefix: 0,
            actor_lr: 4e-4,
            critic_lr: 4e-4,
            gamma: 0.99,
            lambda: 0.95,
            entropy_coef: 1e-2,
            eval_every: 4,
            eval_episodes_real: 8,
            // Stabilization defaults chosen by a 66-run multi-seed sweep (see the
            // module docs): the EMA target critic ALONE is the decisive stabilizer —
            // it lifts the trailing-mean real return from ~37 (all-off, 2/6 seeds
            // solving) to ~89 (6/6 solving) at the lowest cross-seed variance. The
            // other swept techniques are OFF by default because they did not improve
            // on EMA-alone: the two-hot value head HURT CartPole's bounded +1 reward,
            // and return-EMA advantage / entropy decay only added wobble. All remain
            // opt-in toggles (`value_bins`, `adv_return_ema`, `entropy_coef_end`).
            value_bins: 0,
            value_symlog_range: 6.0,
            critic_ema_tau: 0.98,
            entropy_coef_end: None,
            adv_return_ema: false,
            return_ema_decay: 0.99,
            pathwise: false,
            imagine_hard_latent: false,
            actor_grad_clip: None,
            verbose: false,
            replay_capacity_episodes: None,
            schedule: None,
            continuation_weighted: true,
        }
    }
}

impl DreamerConfig {
    /// Refuse an `entropy_coef_end` ramp on a trainer that keeps the entropy bonus constant.
    ///
    /// Both GPU-resident Dreamer trainers hand the imagination losses the fixed `entropy_coef`
    /// every iteration; only the CPU faces anneal it (`DreamerLearner::ac_round`). The resident
    /// mapper still carries `[dreamer] entropy_coef_end` across, so without this check a ramp the
    /// CPU tier honours would be accepted and then silently ignored. A ramp whose end equals its
    /// start is constant and passes.
    #[cfg(any(test, feature = "wedge"))]
    pub(crate) fn require_constant_entropy(&self, context: &str) -> crate::Result<()> {
        match self.entropy_coef_end {
            Some(end) if end != self.entropy_coef => {
                Err(crate::OniroError::InvalidConfig(format!(
                    "{context}: dreamer.entropy_coef_end = {end} anneals the entropy bonus from \
                 dreamer.entropy_coef = {}, which only the CPU Dreamer trainers implement; this \
                 trainer keeps entropy_coef constant. Omit dreamer.entropy_coef_end, set it equal \
                 to entropy_coef, or run on the CPU tier.",
                    self.entropy_coef
                )))
            }
            _ => Ok(()),
        }
    }

    /// Refuse a configuration whose episodic replay would grow past the byte budget.
    ///
    /// Kept OFF [`Self::validate`] on purpose: the estimate needs the env's dimensions, which only
    /// the concrete env supplies, so the callers invoke it from their entry points right after the
    /// env is probed and before the trainer allocates.
    ///
    /// The second dimension argument is the ACTION WIDTH, and each face supplies its own: the
    /// discrete entry passes `n_actions`, because [`crate::toolkit::replay::EpisodeData`] stores
    /// discrete actions ONE-HOT, and the continuous entry passes `act_dim`. Passing 1 for a
    /// discrete env would understate the footprint in proportion to the action count.
    ///
    /// The episode count is the run's peak — the cold bootstrap's prefill (the curriculum's
    /// `snapshot_count * episodes_per_snapshot`, floored at one round's worth — plus
    /// `rounds * (episodes_per_round + num_envs - 1)` when the requested online count is positive.
    /// Each vector round retains its complete final sweep. A zero request adds no online episodes.
    /// The total is clipped to `replay_capacity_episodes` when set. Per-lane in-progress collection
    /// buffers are outside this replay-residency estimate.
    ///
    /// Returns the admitted estimate; training discards it and [`crate::estimate_resources`]
    /// publishes it.
    pub(crate) fn validate_replay_budget(
        &self,
        obs_dim: usize,
        action_width: usize,
        num_envs: usize,
    ) -> crate::Result<ReplayBudget> {
        let prefill = self
            .world_model
            .snapshot_count
            .max(1)
            .checked_mul(self.world_model.episodes_per_snapshot.max(1))
            .ok_or_else(Self::episode_count_overflow)?
            .max(self.episodes_per_round);
        self.validate_replay_budget_from(obs_dim, action_width, num_envs, prefill)
    }

    #[must_use]
    fn episode_count_overflow() -> crate::OniroError {
        crate::OniroError::InvalidConfig("dreamer: total episode count overflows".to_string())
    }

    /// [`Self::validate_replay_budget`] for a run that starts with `initial_episodes` resident: the
    /// prefill of a cold run, or the loaded (capped) replay of a resumed one, which replaces it.
    pub(crate) fn validate_replay_budget_from(
        &self,
        obs_dim: usize,
        action_width: usize,
        num_envs: usize,
        initial_episodes: usize,
    ) -> crate::Result<ReplayBudget> {
        validation::validate_num_envs(num_envs)?;
        let overflow = Self::episode_count_overflow;
        let online_episodes_per_round = if self.episodes_per_round == 0 {
            0
        } else {
            self.episodes_per_round
                .checked_add(num_envs - 1)
                .ok_or_else(overflow)?
        };
        let episodes = self
            .rounds
            .checked_mul(online_episodes_per_round)
            .and_then(|collected| collected.checked_add(initial_episodes))
            .ok_or_else(overflow)?;
        let episodes = match self.replay_capacity_episodes {
            Some(cap) => episodes.min(cap),
            None => episodes,
        };
        replay::replay_budget(
            episodes,
            self.world_model.reinforce.max_episode_steps,
            obs_dim,
            action_width,
        )
        .map_err(|detail| crate::OniroError::InvalidConfig(format!("dreamer: {detail}")))
    }

    /// Reject degenerate hyper-parameters that would otherwise panic (or silently fabricate a
    /// number) deep inside training — an empty world-model batch, a zero-length training window, an
    /// empty or zero-length imagination rollout, a world model that is never trained, an
    /// actor-critic that is never trained, or a `0/0` eval score — with a clear
    /// [`crate::OniroError::InvalidConfig`] up front. Same shape and same motivation as
    /// [`crate::tdmpc2::TdMpc2Config`]'s validator: the `#[param(range(..))]` bounds on
    /// `crate::DreamerSection` / `crate::WorldModelSection` are SCHEMA metadata (pydantic / egui /
    /// CLI help) that the plain-serde TOML load path never enforces, and `RunConfig::validate`
    /// inspects only `[run]`/`[train]` plus the algo/env/pixel triple.
    ///
    /// Covers only the action-space-AGNOSTIC fields, because this one config drives both Dreamers
    /// (`dreamer_continuous_config` builds the same type). The discrete-only curriculum bootstrap
    /// is checked separately in [`Self::validate_curriculum`].
    ///
    /// `value_bins = 0` and `1` both select the scalar critic; both remain valid within the emitted
    /// range. Direct callers receive the same bounds as schema/TOML callers.
    pub(crate) fn validate(&self) -> crate::Result<()> {
        self.world_model.validate()?;
        let checks = PrefixedChecks("dreamer");
        checks.ensure(
            self.world_model.batch_size >= 1,
            "world_model.batch_size must be >= 1",
        )?;
        checks.ensure(
            self.world_model.window >= 1,
            "world_model.window must be >= 1",
        )?;
        validation::check_usize("dreamer.rounds", self.rounds, 1, 1_000_000)?;
        validation::check_usize("dreamer.imag_batch", self.imag_batch, 1, 1_024)?;
        validation::check_usize("dreamer.imag_horizon", self.imag_horizon, 1, 30)?;
        validation::check_usize("dreamer.imag_root_prefix", self.imag_root_prefix, 0, 200)?;
        validation::check_f64("dreamer.actor_lr", self.actor_lr, 1.0e-6, 0.01)?;
        validation::check_f64("dreamer.critic_lr", self.critic_lr, 1.0e-6, 0.01)?;
        validation::check_f32("dreamer.gamma", self.gamma, 0.0, 0.999)?;
        validation::check_f32("dreamer.lambda", self.lambda, 0.0, 1.0)?;
        validation::check_f32("dreamer.entropy_coef", self.entropy_coef, 0.0, 0.1)?;
        validation::check_usize(
            "dreamer.episodes_per_round",
            self.episodes_per_round,
            1,
            100,
        )?;
        if let Some(cap) = self.replay_capacity_episodes {
            checks.ensure(
                cap >= 1,
                "replay_capacity_episodes must be >= 1 when set (0 would evict every episode \
                 before the first update; omit the field for unbounded)",
            )?;
        }
        validation::check_usize(
            "dreamer.wm_steps_per_round",
            self.wm_steps_per_round,
            0,
            500,
        )?;
        validation::check_usize(
            "dreamer.ac_steps_per_round",
            self.ac_steps_per_round,
            0,
            500,
        )?;
        validation::check_usize(
            "dreamer.pretrain_wm_steps",
            self.pretrain_wm_steps,
            0,
            2_000,
        )?;
        validation::check_usize("dreamer.eval_every", self.eval_every, 1, 100)?;
        validation::check_usize(
            "dreamer.eval_episodes_real",
            self.eval_episodes_real,
            1,
            100,
        )?;
        validation::check_f32("dreamer.critic_ema_tau", self.critic_ema_tau, 0.0, 0.999)?;
        validation::check_usize("dreamer.value_bins", self.value_bins, 0, 255)?;
        validation::check_f32(
            "dreamer.value_symlog_range",
            self.value_symlog_range,
            1.0,
            20.0,
        )?;
        if let Some(value) = self.entropy_coef_end {
            validation::check_f32("dreamer.entropy_coef_end", value, 0.0, 0.1)?;
        }
        validation::check_f32(
            "dreamer.return_ema_decay",
            self.return_ema_decay,
            0.0,
            0.9999,
        )?;
        if let Some(value) = self.actor_grad_clip {
            validation::check_f32("dreamer.actor_grad_clip", value, 0.1, 100.0)?;
        }
        checks.ensure(
            self.ac_steps_per_round >= 1,
            "ac_steps_per_round must be >= 1 (else the actor and critic are never trained)",
        )?;
        checks.ensure(
            self.wm_steps_per_round >= 1 || self.pretrain_wm_steps >= 1,
            "wm_steps_per_round or pretrain_wm_steps must be >= 1 (else the world model is never \
             trained and the actor imagines in a randomly initialised model)",
        )?;
        Ok(())
    }

    /// The DISCRETE-only half of [`Self::validate`] (the `TdMpc2Config::validate_planner` shape: a
    /// second validator for the fields only one call path reads). `dreamer_run` bootstraps its
    /// replay from the REINFORCE behavioural curriculum — `snapshot_count` policies ×
    /// `episodes_per_snapshot` episodes each — and both factors must be non-zero or the buffer is
    /// empty: `collect_curriculum` ASSERTS the second (a process abort), and a zero
    /// `snapshot_count` slips past that assert only to panic one frame later in
    /// `try_sample_window_batch`'s empty-replay validation on the first pretrain step.
    /// The continuous Dreamer needs neither check — it has no curriculum and clamps the same two
    /// fields with `.max(1)` when sizing its random-action prefill.
    pub(crate) fn validate_curriculum(&self) -> crate::Result<()> {
        let wm = &self.world_model;
        if wm.snapshot_count >= 1 && wm.episodes_per_snapshot >= 1 {
            return Ok(());
        }
        Err(crate::OniroError::InvalidConfig(
            "dreamer: world_model.snapshot_count and world_model.episodes_per_snapshot must both \
             be >= 1 (else the curriculum bootstrap leaves the replay empty at the first \
             world-model update)"
                .into(),
        ))
    }

    /// The mapping point of this rich public config onto the learner's immutable
    /// [`DreamerHyper`] record.
    ///
    /// It lives here, beside the config it maps, so the learner module never names the public type
    /// at all. Every consumer of the learner's update rule reaches this one mapper — both CPU faces
    /// and both GPU-resident Dreamer trainers, which call the very same imagination losses.
    ///
    /// `actor_grad_clip` is deliberately not carried across: it is a continuous-PATHWISE-only
    /// construction knob the discrete Dreamer documents itself as ignoring, so it travels as an
    /// explicit constructor argument instead (see [`super::super::learner::DreamerLearner::new`]).
    #[must_use]
    pub(crate) const fn hyper(&self) -> DreamerHyper {
        DreamerHyper {
            rounds: self.rounds,
            ac_steps_per_round: self.ac_steps_per_round,
            imag_batch: self.imag_batch,
            imag_horizon: self.imag_horizon,
            imag_root_prefix: self.imag_root_prefix,
            actor_lr: self.actor_lr,
            critic_lr: self.critic_lr,
            gamma: self.gamma,
            lambda: self.lambda,
            entropy_coef: self.entropy_coef,
            entropy_coef_end: self.entropy_coef_end,
            value_bins: self.value_bins,
            value_symlog_range: self.value_symlog_range,
            critic_ema_tau: self.critic_ema_tau,
            adv_return_ema: self.adv_return_ema,
            return_ema_decay: self.return_ema_decay,
            pathwise: self.pathwise,
            imagine_hard_latent: self.imagine_hard_latent,
            schedule: self.schedule,
            continuation_weighted: self.continuation_weighted,
            // The unit reward scale, until the discrete face's `Dreamer::new` replaces it with its
            // environment's declared bound. The continuous imagination never reads it, and the
            // GPU-resident discrete Dreamer keeps it: its one environment, CartPole, declares unit
            // rewards.
            reward_bound: 1.0,
        }
    }
}
