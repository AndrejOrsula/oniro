use crate::sac_continuous::SacHyper;
use crate::validation::PrefixedChecks;
use crate::{RunConfig, SchedulePoint, validation};

/// SAC (continuous) hyper-parameters. Defaults are a standard Pendulum-scale SAC recipe.
#[derive(Clone, Debug)]
pub struct SacConfig {
    /// Seed for model initialization, action sampling, and environment collection.
    pub seed: u64,
    /// Width of each hidden layer in the actor and critic networks.
    pub hidden: usize,
    /// Actor + critic learning rate.
    pub learning_rate: f64,
    /// Temperature (`log_alpha`) step size.
    pub alpha_lr: f32,
    /// Discount factor applied to future rewards.
    pub gamma: f32,
    /// Multiplier on env rewards before they enter the replay (the critic's MSE targets), so a
    /// large-magnitude reward (Pendulum ~ -6.5/step → Q ~ -650) doesn't destabilise the critic /
    /// over-drive the actor into a constant-action collapse. Evaluation always reports RAW returns.
    /// `1.0` = no scaling (well-scaled envs). Mirrors `tdmpc2_continuous`'s `reward_scale`.
    pub reward_scale: f32,
    /// Polyak (EMA) rate for the target Q.
    pub tau: f32,
    /// Maximum number of transitions retained in the replay buffer.
    pub replay_cap: usize,
    /// Number of replay transitions sampled for each gradient update.
    pub batch_size: usize,
    /// Random-action environment steps before learning starts (fills the replay).
    pub warmup_steps: usize,
    /// Gradient updates per iteration (an iteration collects `num_envs` transitions).
    pub updates_per_iter: usize,
    /// Iterations (env steps per env = iterations; the learning-curve length).
    pub iterations: usize,
    /// Initial temperature (α = `exp(log_alpha)`).
    pub init_alpha: f32,
    /// For continuous SAC, target entropy in normalized tanh-action coordinates
    /// `u ∈ [-1, 1]^act_dim`; `None` uses the SAC heuristic `-act_dim`. It is intentionally
    /// independent of the environment action bounds: no affine action-rescale Jacobian is
    /// included and the target is not migrated. Discrete SAC supplies its categorical target when
    /// it consumes this shared config.
    pub target_entropy: Option<f32>,
    /// Greedy evaluation cadence in collection iterations. CPU training evaluates after every
    /// iteration whose one-based index is a multiple of this value; GPU-resident training evaluates
    /// after iteration 0 and every later iteration whose zero-based index is a multiple of this
    /// value, and accepts zero, which disables evaluation. Both evaluate after the last iteration
    /// unless disabled.
    pub eval_every: usize,
    /// Number of episodes averaged in each greedy evaluation run.
    pub eval_episodes: usize,
    /// Per-episode step cap during collection (a non-terminating env like Pendulum is reset here).
    pub max_episode_steps: usize,
    /// Per-episode step cap for greedy eval.
    pub eval_max_steps: usize,
    /// Learning-rate schedule (`[sac] lr_shape`, `lr_final_ratio`, `lr_warmup`) of the actor and
    /// critic step size; the default holds `learning_rate`. CPU tier ONLY.
    pub lr_schedule: crate::ScheduleFamily,
    /// The schedule's span across a chain of resumed runs (`[run] schedule_steps`/
    /// `schedule_offset`). `None` spans this run's `iterations` from its first.
    pub schedule: Option<crate::ScheduleSpan>,
}

impl Default for SacConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            hidden: 128,
            learning_rate: 3e-4,
            alpha_lr: 3e-4,
            gamma: 0.99,
            reward_scale: 1.0,
            tau: 0.005,
            replay_cap: 100_000,
            batch_size: 256,
            warmup_steps: 1000,
            updates_per_iter: 1,
            iterations: 15_000,
            init_alpha: 0.2,
            target_entropy: None,
            eval_every: 1000,
            eval_episodes: 5,
            max_episode_steps: 200,
            eval_max_steps: 200,
            lr_schedule: crate::ScheduleFamily::default(),
            schedule: None,
        }
    }
}

impl SacConfig {
    pub(crate) fn validate(&self) -> crate::Result<()> {
        let checks = PrefixedChecks("sac_continuous");
        validation::check_usize("sac.hidden", self.hidden, 8, 1024)?;
        validation::check_f64("sac.learning_rate", self.learning_rate, 1.0e-5, 1.0e-2)?;
        validation::check_f32("sac.alpha_lr", self.alpha_lr, 0.0, 0.01)?;
        checks.ensure(
            self.gamma.is_finite() && (0.0..1.0).contains(&self.gamma),
            "gamma must be finite and in [0, 1)",
        )?;
        validation::check_f32("sac.reward_scale", self.reward_scale, 0.001, 10.0)?;
        validation::check_f32("sac.tau", self.tau, 0.0001, 1.0)?;
        validation::check_usize("sac.replay_cap", self.replay_cap, 1, 1_000_000)?;
        validation::check_usize("sac.batch_size", self.batch_size, 1, 2048)?;
        validation::check_usize("sac.warmup_steps", self.warmup_steps, 0, 100_000)?;
        validation::check_usize("sac.updates_per_iter", self.updates_per_iter, 0, 64)?;
        validation::check_usize("sac.iterations", self.iterations, 1, 1_000_000)?;
        validation::check_f32("sac.init_alpha", self.init_alpha, 0.001, 2.0)?;
        if let Some(target_entropy) = self.target_entropy {
            validation::check_f32("sac.target_entropy", target_entropy, -20.0, 5.0)?;
        }
        validation::check_usize("sac.eval_every", self.eval_every, 1, 100_000)?;
        validation::check_usize("sac.eval_episodes", self.eval_episodes, 1, 100)?;
        validation::check_usize("sac.max_episode_steps", self.max_episode_steps, 1, 5000)?;
        validation::check_usize("sac.eval_max_steps", self.eval_max_steps, 1, 5000)?;
        checks.ensure(
            self.replay_cap >= self.batch_size,
            "replay_cap must be >= batch_size",
        )?;
        checks.ensure(self.eval_episodes >= 1, "eval_episodes must be >= 1")?;
        self.lr_schedule.validate("sac.lr")?;
        Ok(())
    }

    /// The schedule position and horizon of local iteration `iteration`.
    #[must_use]
    pub(crate) fn schedule_point(&self, iteration: usize) -> SchedulePoint {
        self.schedule.map_or_else(
            || SchedulePoint::new(iteration, self.iterations),
            |span| span.at(iteration),
        )
    }

    /// The family's ONE mapping onto the learner's immutable knob record. All three SAC faces share
    /// this config type, so every SAC entry point — the two public CPU trainers, the CLI
    /// `run`/`eval` paths, the browser stepper, and the real-time online learner — reaches the
    /// learner through here instead of handing it the whole public config and letting it read
    /// whichever fields it likes. The ten knobs this does NOT forward (`seed`, `reward_scale`,
    /// `replay_cap`, `warmup_steps`, `updates_per_iter`, `iterations`, `eval_every`,
    /// `eval_episodes`, `max_episode_steps`, `eval_max_steps`) are collection, evaluation and
    /// orchestration knobs the update rule has no business seeing.
    #[must_use]
    pub(crate) const fn hyper(&self) -> SacHyper {
        SacHyper {
            hidden: self.hidden,
            learning_rate: self.learning_rate,
            alpha_lr: self.alpha_lr,
            gamma: self.gamma,
            tau: self.tau,
            batch_size: self.batch_size,
            init_alpha: self.init_alpha,
            target_entropy: self.target_entropy,
            lr_schedule: self.lr_schedule,
        }
    }

    /// Resident-path validation: the base [`Self::validate`] checks PLUS the floored replay-cap
    /// guard. The resident trainers floor `replay_cap` to a multiple of `num_envs`
    /// (`(cap/n).max(1)*n`) to preserve the per-lane push invariant; that FLOORED capacity — not the
    /// raw `replay_cap` — must still hold a full `batch_size`, or the ring never fills enough to
    /// sample and every gradient update is silently skipped (a zero-update run that looks like it
    /// "trained"). Catches the corner the base check misses (e.g. cap 100, batch 90, n 70 → floored 70).
    #[cfg_attr(
        not(any(feature = "wedge", test)),
        expect(
            dead_code,
            reason = "only the resident (wedge) trainers and tests call this"
        )
    )]
    pub(crate) fn validate_resident(&self, num_envs: usize) -> crate::Result<()> {
        self.validate()?;
        validation::validate_num_envs(num_envs)?;
        let n = num_envs;
        let floored_cap = (self.replay_cap / n).max(1).checked_mul(n).ok_or_else(|| {
            crate::OniroError::InvalidConfig(
                "sac resident: floored replay capacity overflows usize".into(),
            )
        })?;
        if floored_cap < self.batch_size {
            return Err(crate::OniroError::InvalidConfig(format!(
                "sac resident: replay_cap {} floored to a multiple of num_envs {} is {} < batch_size {} — the replay ring can never fill a batch, so every update would be silently skipped; raise replay_cap or lower batch_size / num_envs",
                self.replay_cap, n, floored_cap, self.batch_size
            )));
        }
        Ok(())
    }
}

/// Map `[run]`/`[train]`/`[sac]` onto SAC's typed config (shared by discrete + continuous SAC +
/// the resident SAC wedge): `seed` from `[run]`, `iterations` from `run.steps`, `gamma` from
/// `[train]`, the rest from `[sac]`.
#[must_use]
pub(crate) fn sac_config(config: &RunConfig) -> SacConfig {
    let s = &config.sac;
    SacConfig {
        seed: config.run.seed,
        hidden: s.hidden,
        learning_rate: s.learning_rate,
        alpha_lr: s.alpha_lr,
        gamma: config.train.gamma,
        reward_scale: s.reward_scale,
        tau: s.tau,
        replay_cap: s.replay_cap,
        batch_size: s.batch_size,
        warmup_steps: s.warmup_steps,
        updates_per_iter: s.updates_per_iter,
        iterations: config.run.steps as usize,
        init_alpha: s.init_alpha,
        target_entropy: s.target_entropy,
        eval_every: s.eval_every,
        eval_episodes: s.eval_episodes,
        max_episode_steps: s.max_episode_steps,
        eval_max_steps: s.eval_max_steps,
        lr_schedule: s.lr_schedule(),
        schedule: config.run.schedule_span(),
    }
}
