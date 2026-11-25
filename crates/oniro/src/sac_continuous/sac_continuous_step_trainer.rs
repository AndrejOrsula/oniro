use crate::SchedulePoint;
use rand::rngs::StdRng;

use crate::RunConfig;
use crate::algo_env::ContinuousEnvSelected;
use crate::driver::{
    AuxScalar, StepTrainer, StepTrainerState, StepUpdate, delegate_step_trainer_state,
};
use crate::space::{Continuous, ContinuousHostMeta};
use crate::toolkit::backend;
use crate::toolkit::lanes::Lanes;
use crate::toolkit::replay::TransitionReplay;
use crate::toolkit::smoothness::ActionMeasurements;

use super::Sac;
use super::collection::CollectionState;
use super::sac_config::SacConfig;
use crate::{algo_env, driver, validation};

// --- step-at-a-time (browser/front-end) trainer ---------------------------

/// A concrete [`StepTrainer`] wrapping SAC-continuous's BESPOKE collection+learn loop: SAC is
/// off-policy with replay + warmup, so a browser event loop can advance training ONE iteration of
/// [`super::sac_run`]'s per-`iter` body per call (see [`crate::web::build_step_trainer`]).
///
/// Owns ALL loop-carried state of `sac_run`: the [`Sac`] trainer, the collection envs +
/// their current observations, the replay buffer, per-env episode-return / step accumulators, the
/// warmup step counter, the training `rng`, and the mean-return curve. [`Self::step`] runs exactly
/// one iteration of that loop body against the owned state (same action selection, reward scaling,
/// replay push, autoreset, warmup condition, and `updates_per_iter` update calls in the same RNG
/// order. `sac_continuous_stepper_matches_run` checks that stepping to completion reproduces the
/// native curve bit for bit. Env-generic over [`ContinuousEnvSelected`] (Pendulum /
/// MountainCarContinuous), matching the registry `make_env`.
pub(super) struct SacContinuousStepTrainer {
    trainer: Sac<Continuous>,
    /// The collection lane set (`lanes` in `sac_run`) — the same substrate, so the stepper's sweep
    /// is literally the run's.
    lanes: Lanes<Continuous>,
    /// Current per-env observation (`obs_state` in `sac_run`); index 0 is the primary env.
    obs: Vec<Vec<f32>>,
    replay: TransitionReplay,
    /// Running per-env episode return (`ep_ret`).
    ep_ret: Vec<f32>,
    /// Per-env within-episode step counter (`steps`).
    steps: Vec<usize>,
    /// Warmup counter (`total_steps`): random actions until it reaches `warmup_steps`.
    total_steps: usize,
    pub(super) rng: StdRng,
    /// Iterations against `SacConfig::iterations`; the curve is the mean completed-episode return
    /// per iteration (the collection curve — matches `SacOutcome::mean_returns`).
    progress: StepTrainerState,
    /// The learner schedule's span (`SacConfig::schedule`).
    schedule: Option<crate::ScheduleSpan>,
    /// Learning starts at `warmup_steps.max(batch_size)`: `total_steps` must reach it
    /// before the first update, since the replay has to hold a full minibatch to sample. Read off
    /// the config once here because `sac_run` reads the identical expression off its own
    /// `&SacConfig`.
    learn_after: usize,
    /// Gradient updates per iteration, the same schedule knob `sac_run` reads off its config.
    updates_per_iter: usize,
    /// The subset of the curve from iterations in which at least one episode ended.
    episode_returns: Vec<f32>,
    /// Decoupled real-time DISPLAY envs: lazily grown to `m` on the first `display_step`, run the
    /// CURRENT policy GREEDILY (deterministic-mean action, same as eval) and auto-reset at episode
    /// end. Separate from the collection envs, so a frontend can watch the improving policy at
    /// real-time cadence while `step` trains full-speed.
    display_envs: Vec<ContinuousEnvSelected>,
    /// Latest observation per display env (one row per env; returned to the frontend for rendering).
    display_obs: Vec<Vec<f32>>,
    /// Builder for display envs (the SAME `make_env` closure the collection envs were built
    /// from), seeded from a high offset so display envs never collide with collection seeds.
    make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>>,
    action_measurements: Option<ActionMeasurements>,
    eval_every: usize,
}

impl SacContinuousStepTrainer {
    /// [`Self::try_new_with_policy`] without seed policy weights.
    #[cfg(test)]
    pub(super) fn try_new(
        config: &SacConfig,
        make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>>,
        num_envs: usize,
        measure_smoothness: bool,
    ) -> crate::Result<Self> {
        Self::try_new_with_policy(config, make_env, num_envs, measure_smoothness, None)
    }

    /// Build the stepper, replicating `sac_run`'s setup EXACTLY (same seed → device seed
    /// → RNG seed → probe → agent construction → env construction → resets → replay allocation, in
    /// that order) so the owned RNG streams consume identically to the native loop. `resume` is not
    /// supported on the web path (the native run's checkpoint-load branch is skipped). Takes the env
    /// factory as a single-owner `Box` (mirrors PPO/REINFORCE): the collection envs are built from it and
    /// the same factory is kept to lazily build the decoupled DISPLAY envs.
    fn try_new_with_policy(
        config: &SacConfig,
        make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>>,
        num_envs: usize,
        measure_smoothness: bool,
        policy_weights: Option<&[u8]>,
    ) -> crate::Result<Self> {
        use crate::toolkit::env::ContinuousEnv;
        use rand::SeedableRng;

        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        let device = backend::device();
        device.seed(config.seed);
        let rng = StdRng::seed_from_u64(config.seed);
        let probe = make_env(config.seed)?;
        let (obs_dim, act_dim) = (probe.obs_dim(), probe.act_dim());
        let (low, high) = (probe.action_low(), probe.action_high());
        let measurement_bounds = measure_smoothness.then(|| {
            low.iter()
                .copied()
                .zip(high.iter().copied())
                .collect::<Vec<_>>()
        });
        let meta = ContinuousHostMeta::new(act_dim, low, high);
        let mut trainer = Sac::<Continuous>::try_new(config, obs_dim, meta, &device)?;
        if let Some(bytes) = policy_weights {
            trainer.learner.load_policy_bytes(bytes)?;
        }

        let envs: Vec<ContinuousEnvSelected> = (0..num_envs)
            .map(|i| {
                let offset = 1usize.checked_add(i).ok_or_else(|| {
                    crate::OniroError::InvalidConfig("sac seed offset overflows usize".into())
                })?;
                let seed = validation::wrapping_seed(config.seed, offset)?;
                make_env(seed)
            })
            .collect::<crate::Result<_>>()?;
        let mut lanes = Lanes::<Continuous>::native(envs, None)?;
        let obs: Vec<Vec<f32>> = lanes.reset_all()?;
        let replay = TransitionReplay::try_new(config.replay_cap, obs_dim, act_dim)?;

        Ok(Self {
            trainer,
            lanes,
            obs,
            replay,
            ep_ret: vec![0.0f32; num_envs],
            steps: vec![0usize; num_envs],
            total_steps: 0,
            rng,
            progress: StepTrainerState::new(config.iterations),
            schedule: config.schedule,
            learn_after: config.warmup_steps.max(config.batch_size),
            updates_per_iter: config.updates_per_iter,
            episode_returns: Vec::new(),
            display_envs: Vec::new(),
            display_obs: Vec::new(),
            make_env,
            action_measurements: if measure_smoothness {
                Some(ActionMeasurements::try_new(
                    num_envs,
                    measurement_bounds.as_deref(),
                )?)
            } else {
                None
            },
            eval_every: config.eval_every.max(1),
        })
    }

    /// The auto-tuned temperature `α = exp(log_alpha)`, read off the owned [`Sac`] — a cheap,
    /// informative diagnostic for the front-end (surfaced as the `"alpha"` aux on each update).
    #[must_use]
    fn alpha(&self) -> f32 {
        self.trainer.learner.alpha()
    }
}

impl StepTrainer for SacContinuousStepTrainer {
    /// Run EXACTLY ONE iteration of [`super::sac_run`]'s per-`iter` body against the owned state:
    /// collect one step per env into the replay (random actions during warmup, else stochastic),
    /// autoreset on a boundary, record the iteration's mean return, then (once warmed up) do
    /// `updates_per_iter` `SacLearner::try_update` calls. Returns the iteration's return with the
    /// last critic loss (0.0 before any update lands, exactly like `sac_run`'s `losses` push) and
    /// the current α, every iteration until [`finished`](Self::finished).
    fn step(&mut self) -> crate::Result<Option<StepUpdate>> {
        if self.progress.pending_smoothness_event.is_some() {
            return Err(crate::OniroError::InvalidConfig(
                "browser smoothness event must be drained before the next step".into(),
            ));
        }
        if self.finished() {
            return Ok(None);
        }
        // ---- Collect one iteration into the replay (SHARED with `sac_run` via `collect_iter` —
        // same warmup condition, autoreset, and RNG draw order, so the curves match by construction). ----
        let mean_ret = match self.trainer.collect_iter(CollectionState {
            lanes: &mut self.lanes,
            obs_state: &mut self.obs,
            steps: &mut self.steps,
            ep_ret: &mut self.ep_ret,
            total_steps: &mut self.total_steps,
            replay: &mut self.replay,
            rng: &mut self.rng,
            measurements: self.action_measurements.as_mut(),
        }) {
            Ok(mean_return) => mean_return,
            Err(error) => {
                self.action_measurements = None;
                return Err(error.at_phase(crate::TrainerPhase::Collect));
            }
        };
        self.progress.mean_returns.push(mean_ret);
        // `collect_iter` zeroes a lane's step counter exactly when its episode ends and otherwise
        // reports the running partial return, so only such an iteration holds a real episode return.
        if self.steps.contains(&0) {
            self.episode_returns.push(mean_ret);
        }

        // ---- Learn (after warmup; `total_steps ≥ batch_size` guarantees the replay can fill a
        // minibatch, since `batch_size ≤ replay_cap`). Same condition as `sac_run`. ----
        let last_loss = if self.total_steps >= self.learn_after {
            let SchedulePoint { position, horizon } = self.schedule.map_or_else(
                || SchedulePoint::new(self.progress.updates, self.progress.target),
                |span| span.at(self.progress.updates),
            );
            self.trainer.learner.schedule_at(position, horizon);
            for _ in 0..self.updates_per_iter {
                self.trainer
                    .learner
                    .try_update(&self.replay, &mut self.rng)?;
            }
            self.trainer.learner.take_health()?.0.unwrap_or(0.0)
        } else {
            0.0
        };
        let interval_end = (self.progress.updates + 1).is_multiple_of(self.eval_every)
            || self.progress.updates + 1 == self.progress.target;
        if interval_end && let Some(measurements) = self.action_measurements.as_mut() {
            match measurements.finish_interval(self.progress.updates as u64) {
                Ok(event) => self.progress.pending_smoothness_event = Some(event),
                Err(error) => {
                    self.action_measurements = None;
                    return Err(error);
                }
            }
        }

        let update = StepUpdate {
            update_index: self.progress.updates,
            mean_return: mean_ret,
            loss: last_loss,
            aux: vec![AuxScalar::new("alpha", self.alpha())],
        };
        self.progress.updates += 1;
        Ok(Some(update))
    }

    delegate_step_trainer_state!(progress);

    fn episode_returns(&self) -> &[f32] {
        &self.episode_returns
    }

    fn observation(&self) -> &[f32] {
        &self.obs[0]
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        let obs_dim = self.obs.first().map_or(0, Vec::len);
        let mut stateless = vec![(); self.display_envs.len()];
        driver::step_display_fleet::<Continuous, _, _>(
            &mut driver::DisplayFleetState {
                envs: &mut self.display_envs,
                obs: &mut self.display_obs,
                lanes: &mut stateless,
            },
            (m, steps),
            |observation| {
                obs_dim > 0
                    && observation.len() == obs_dim
                    && observation.iter().all(|value| value.is_finite())
            },
            &*self.make_env,
            || (),
            // GREEDY action = the DETERMINISTIC-MEAN action from the CURRENT actor (the exact rule
            // `Sac::evaluate` uses: `tanh(mean)` squashed + scaled into the action box + clipped;
            // draws no RNG).
            |observation, ()| self.trainer.learner.greedy_action(observation),
        )?;
        Ok(&self.display_obs)
    }
}

/// Build the continuous-SAC browser [`StepTrainer`]. The
/// `sac` family's `step_trainer` (in `crate::sac`) calls this for a continuous env.
pub(crate) fn sac_continuous_step_trainer(
    config: &RunConfig,
) -> crate::Result<Box<dyn StepTrainer>> {
    sac_continuous_step_trainer_with_policy(config, None)
}

pub(crate) fn sac_continuous_step_trainer_with_policy(
    config: &RunConfig,
    policy_weights: Option<&[u8]>,
) -> crate::Result<Box<dyn StepTrainer>> {
    validation::validate_num_envs(config.run.num_envs)?;
    let typed_config = super::sac_config(config);
    typed_config.validate()?;
    algo_env::refuse_browser_normalization(config, "sac")?;
    // Mirror `sac_run`'s setup: the same typed config, the same env-generic factory,
    // and `run.num_envs` collection envs. Build the env factory ONCE as a single-owner `Box`:
    // `SacContinuousStepTrainer::try_new_with_policy` builds its collection envs from it, and the
    // stepper keeps the same factory to lazily build its decoupled DISPLAY envs (mirrors
    // PPO/REINFORCE's `step_trainer`).
    let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> =
        Box::new(algo_env::continuous_make_env(config)?);
    let trainer = SacContinuousStepTrainer::try_new_with_policy(
        &typed_config,
        make_env,
        config.run.num_envs,
        config.smoothing.measure,
        policy_weights,
    )?;
    Ok(Box::new(trainer))
}
