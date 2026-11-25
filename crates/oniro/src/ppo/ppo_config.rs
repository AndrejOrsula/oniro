//! Typed PPO configuration and run outcome.

use super::learner::PpoHyper;
use crate::validation::PrefixedChecks;
use crate::{SchedulePoint, validation};

/// PPO hyper-parameters. Defaults are the standard CartPole-scale PPO recipe.
#[derive(Clone, Debug)]
pub struct PpoConfig {
    /// Base random seed used to initialize the trainer and derive environment seeds.
    pub seed: u64,
    /// Width of the policy and value networks' hidden layers.
    pub hidden: usize,
    /// Adam learning rate for PPO updates.
    pub learning_rate: f64,
    /// Discount factor applied to future rewards.
    pub gamma: f32,
    /// GAE-λ (advantage bias/variance trade-off).
    pub gae_lambda: f32,
    /// Clipped-surrogate ε.
    pub clip: f32,
    /// Value-loss weight in the combined objective.
    pub value_coef: f32,
    /// Entropy-bonus weight (exploration).
    pub entropy_coef: f32,
    /// Optimisation epochs over each rollout.
    pub epochs: usize,
    /// Minibatches the rollout is split into per epoch — hence optimizer steps per epoch. An UPPER
    /// bound where the split is uneven: the size is `ceil(batch / minibatches)` (the crate-internal
    /// `minibatch_size` helper carries the rationale; left UNLINKED because it is not public, and a
    /// doc link from a public field to a private item is a rustdoc warning), which trades an exact
    /// piece count for never taking one MORE full Adam step than configured on a tiny remainder.
    /// Even splits — including every shipped default, where `rollout_steps = 128` divides by
    /// `minibatches = 4` for any `num_envs` — give exactly this many.
    pub minibatches: usize,
    /// Steps collected per env per iteration (rollout horizon `T`).
    pub rollout_steps: usize,
    /// PPO updates (learning-curve length).
    pub iterations: usize,
    /// Per-episode step cap during COLLECTION: an env that neither terminates nor truncates on its
    /// own (e.g. Pendulum) is truncated + reset here, giving GAE its episode boundaries and the
    /// metric bounded episode returns. Recorded as a TRUNCATION, not a termination, so the value
    /// target at the cap keeps its `γ·V(s_final)` bootstrap (the state the cap fires on is an
    /// ordinary one). Envs that terminate sooner (CartPole) hit this rarely.
    ///
    /// CPU tier ONLY — mirroring `crate::config::PpoConfig::max_episode_steps`, the TOML field this
    /// is copied from: with `[run] tier = "gpu"` the same struct is handed to the resident trainers
    /// (`crate::wedge_algo`), whose episode boundaries come from the resident kernel's own autoreset
    /// with the cap baked in (`WgpuResidentPendulum` truncates at 200), so this VALUE is never read
    /// there. The truncation-not-termination treatment itself does hold on both tiers — the resident
    /// continuous collector labels the kernel's cap a truncation for exactly that reason (`crate::wedge`
    /// reads the env's typed `truncated` channel and feeds `boundaries_from_terminated_continuous`).
    pub max_episode_steps: usize,
    /// Evaluate the greedy policy after every training iteration whose one-based index is a
    /// multiple of this value, and after the last one. CPU training only: GPU-resident PPO has no
    /// periodic evaluation.
    pub eval_every: usize,
    /// Number of episodes used for each greedy evaluation.
    pub eval_episodes: usize,
    /// Per-episode step cap for greedy eval (a solved policy never terminates).
    pub eval_max_steps: usize,
    /// Opt-in KL-targeted learning rate (`[ppo] kl_target`): `None` keeps `learning_rate` fixed.
    /// CPU tier ONLY; the resident trainers do not read it, and a managed run that resolves to
    /// them refuses it.
    pub kl_target: Option<f32>,
    /// Learning-rate schedule (`[ppo] lr_shape`, `lr_final_ratio`, `lr_warmup`); the default holds
    /// `learning_rate`. CPU tier ONLY, and exclusive with `kl_target`.
    pub lr_schedule: crate::ScheduleFamily,
    /// Entropy-coefficient schedule (`[ppo] entropy_*`); the default holds `entropy_coef`. CPU
    /// tier ONLY.
    pub entropy_schedule: crate::ScheduleFamily,
    /// The schedules' span across a chain of resumed runs (`[run] schedule_steps`/
    /// `schedule_offset`). `None` spans this run's `iterations` from its first.
    pub schedule: Option<crate::ScheduleSpan>,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            hidden: 64,
            learning_rate: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.01,
            epochs: 4,
            minibatches: 4,
            rollout_steps: 128,
            iterations: 100,
            max_episode_steps: 500,
            eval_every: 10,
            eval_episodes: 10,
            eval_max_steps: 500,
            kl_target: None,
            lr_schedule: crate::ScheduleFamily::default(),
            entropy_schedule: crate::ScheduleFamily::default(),
            schedule: None,
        }
    }
}

impl PpoConfig {
    pub(crate) fn validate(&self) -> crate::Result<()> {
        let checks = PrefixedChecks("ppo");
        validation::check_usize("ppo.hidden", self.hidden, 8, 512)?;
        validation::check_f64("ppo.learning_rate", self.learning_rate, 1.0e-5, 1.0e-2)?;
        checks.ensure(
            self.gamma.is_finite() && (0.0..1.0).contains(&self.gamma),
            "gamma must be finite and in [0, 1)",
        )?;
        validation::check_f32("ppo.gae_lambda", self.gae_lambda, 0.0, 1.0)?;
        validation::check_f32("ppo.clip", self.clip, 0.05, 0.5)?;
        validation::check_f32("ppo.value_coef", self.value_coef, 0.0, 1.0)?;
        validation::check_f32("ppo.entropy_coef", self.entropy_coef, 0.0, 0.1)?;
        validation::check_usize("ppo.epochs", self.epochs, 1, 20)?;
        validation::check_usize("ppo.minibatches", self.minibatches, 1, 64)?;
        validation::check_usize("ppo.rollout_steps", self.rollout_steps, 1, 2048)?;
        validation::check_usize("ppo.iterations", self.iterations, 1, 1_000_000)?;
        validation::check_usize("ppo.max_episode_steps", self.max_episode_steps, 1, 5000)?;
        validation::check_usize("ppo.eval_every", self.eval_every, 1, 1000)?;
        validation::check_usize("ppo.eval_episodes", self.eval_episodes, 1, 100)?;
        // Keep this check for library callers. It reads like a duplicate of the
        // `[ppo]` section's `#[param(range(1..=5000))]`, but that attribute only publishes
        // JSON-Schema `minimum`/`maximum`; the enforcing TOML-path check is
        // `crate::validation::validate_scalar_config`, which takes a `RunConfig`. `PpoConfig` is a
        // public struct with public fields, so a library caller constructs one directly and reaches
        // `train_ppo` / `eval_ppo` without ever meeting that check — and the value IS read (the
        // greedy-eval episode loop in `Ppo::evaluate` runs `0..eval_max_steps`), so `0` would return
        // a zero-step "success" per episode instead of an error. Pinned by
        // `tests::the_library_api_rejects_a_zero_eval_step_cap_that_toml_validation_never_sees`.
        validation::check_usize("ppo.eval_max_steps", self.eval_max_steps, 1, 5000)?;
        if let Some(target) = self.kl_target {
            validation::check_f32("ppo.kl_target", target, 1.0e-4, 1.0)?;
        }
        self.lr_schedule.validate("ppo.lr")?;
        self.entropy_schedule.validate("ppo.entropy")?;
        checks.ensure(
            self.kl_target.is_none() || self.lr_schedule.is_constant(),
            "kl_target and a learning-rate schedule (lr_shape/lr_warmup) both set the learning \
             rate; use one",
        )?;
        Ok(())
    }

    /// The schedule position and horizon of local iteration `iteration`.
    #[must_use]
    pub(super) fn schedule_point(&self, iteration: usize) -> SchedulePoint {
        self.schedule.map_or_else(
            || SchedulePoint::new(iteration, self.iterations),
            |span| span.at(iteration),
        )
    }

    /// The family's ONE mapping onto the learner's immutable knob record. Both PPO faces share this
    /// config type, so every PPO entry point — the two public trainers, the CLI `run`/`eval` paths,
    /// the continuous wrappers, and the browser stepper — reaches the learner through here instead
    /// of handing it the whole public config and letting it read whichever fields it likes. The
    /// seven knobs this does NOT forward (`seed`, `iterations`, `eval_every`, `eval_episodes` and
    /// the three step caps) are collection, evaluation and orchestration knobs the update rule has
    /// no business seeing.
    #[must_use]
    pub(super) const fn hyper(&self) -> PpoHyper {
        PpoHyper {
            hidden: self.hidden,
            learning_rate: self.learning_rate,
            gamma: self.gamma,
            gae_lambda: self.gae_lambda,
            clip: self.clip,
            value_coef: self.value_coef,
            entropy_coef: self.entropy_coef,
            epochs: self.epochs,
            minibatches: self.minibatches,
            kl_target: self.kl_target,
            lr_schedule: self.lr_schedule,
            entropy_schedule: self.entropy_schedule,
        }
    }
}

/// Per-iteration traces from a PPO run.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PpoOutcome {
    /// Greedy real-env return at each evaluation point.
    pub real_returns: Vec<f32>,
    /// Mean completed-episode return per rollout (the on-policy collection curve).
    pub mean_returns: Vec<f32>,
    /// Last minibatch loss per iteration.
    pub losses: Vec<f32>,
}
