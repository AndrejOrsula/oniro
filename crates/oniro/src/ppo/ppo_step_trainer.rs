//! Step-at-a-time PPO training for browser and interactive CPU sessions.

use crate::SchedulePoint;
use rand::rngs::StdRng;

use super::{Ppo, PpoConfig};
use crate::algo_env::EnvSelected;
use crate::driver::{StepTrainer, StepTrainerState, StepUpdate, delegate_step_trainer_state};
use crate::space::Discrete;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::lanes::Lanes;
use crate::toolkit::returns::Boundary;
use crate::toolkit::{backend, distributions};
use crate::{driver, validation};
use std::slice;

/// A concrete [`StepTrainer`] wrapping PPO's BESPOKE vectorised collection+update loop: PPO
/// collects a FIXED-length rollout over N envs and does K-epoch minibatch SGD, so a browser
/// event loop can advance training ONE iteration of [`super::ppo_run`]'s per-`iter` body per call (see
/// [`crate::web::build_step_trainer`]).
///
/// Owns ALL loop-carried state of `ppo_run`: the [`Ppo`] agent, the N collection envs + their
/// current observations, the per-env within-episode step counters and running episode returns, the
/// training `rng`, and the mean-return curve. [`Self::step`] runs exactly one iteration of that loop
/// body against the owned state (`agent.collect` then `agent.update`, in the same RNG order), so
/// stepping to completion reproduces the native `mean_returns`/`losses` bit for bit — locked by the
/// parity test `ppo_stepper_matches_run`. Native PERIODIC EVAL is OMITTED here: `Ppo::evaluate` uses
/// argmax + fresh envs and draws NO training RNG (it never touches the training rng, envs,
/// `obs_state`, steps, or `ep_ret`), so omitting it leaves the collection curve and losses identical
/// while the web path never needs the greedy real-env trace. Env-generic over `EnvSelected`
/// (CartPole / MountainCar / Acrobot), matching the registry `make_env`.
pub(super) struct PpoStepTrainer {
    agent: Ppo<Discrete>,
    /// The SAME lane substrate `ppo_run` collects from (native backend over `EnvSelected`), so
    /// `step`'s sweep is `ppo_run`'s sweep — what keeps `ppo_stepper_matches_run` bit-true.
    lanes: Lanes<Discrete>,
    /// Current per-env observation (`obs_state` in `ppo_run`); index 0 is the primary env.
    obs_state: Vec<Vec<f32>>,
    /// Per-env within-episode step counter (`steps`), persisting across rollouts.
    steps: Vec<usize>,
    /// Running per-env episode return (`ep_ret`), persisting across rollouts.
    ep_ret: Vec<f32>,
    pub(super) rng: StdRng,
    /// Iterations against `PpoConfig::iterations`; the curve is the mean completed-episode return
    /// per iteration (the collection curve — matches `PpoOutcome::mean_returns`).
    progress: StepTrainerState,
    /// The learner schedules' span (`PpoConfig::schedule`).
    schedule: Option<crate::ScheduleSpan>,
    /// The subset of the curve from iterations in which at least one episode ended.
    episode_returns: Vec<f32>,
    /// Decoupled real-time DISPLAY envs: lazily grown to `m` on the first `display_step`, run the
    /// CURRENT policy GREEDILY (argmax-logit) and auto-reset at episode end. Separate from the
    /// collection envs, so a frontend can watch the improving policy at real-time cadence while
    /// `step` trains full-speed.
    display_envs: Vec<EnvSelected>,
    /// Latest observation per display env (one row per env; returned to the frontend for rendering).
    display_obs: Vec<Vec<f32>>,
    /// Builder for display envs (the SAME `make_env` closure the collection envs were built
    /// from), seeded from a high offset so display envs never collide with collection seeds.
    make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>>,
    measure_smoothness: bool,
}

impl PpoStepTrainer {
    /// Build the stepper, replicating `ppo_run`'s setup EXACTLY (same seed → device seed → RNG seed
    /// → probe dims → agent construction → N env construction (`seed + 1 + i`) → resets → zeroed
    /// step/return accumulators, in that order) so the owned RNG streams consume identically to the
    /// native loop. `resume` is not supported on the web path (the native run's checkpoint-load
    /// branch is skipped).
    #[cfg(test)]
    pub(super) fn try_new(
        config: &PpoConfig,
        make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>>,
        num_envs: usize,
        measure_smoothness: bool,
    ) -> crate::Result<Self> {
        Self::try_new_with_policy(config, make_env, num_envs, measure_smoothness, None)
    }

    pub(super) fn try_new_with_policy(
        config: &PpoConfig,
        make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>>,
        num_envs: usize,
        measure_smoothness: bool,
        policy_weights: Option<&[u8]>,
    ) -> crate::Result<Self> {
        use rand::SeedableRng;
        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        let device = backend::device();
        device.seed(config.seed);
        let rng = StdRng::seed_from_u64(config.seed);
        let probe = make_env(config.seed)?;
        let (obs_dim, n_actions) = (probe.obs_dim(), probe.n_actions());
        let mut agent = Ppo::<Discrete>::try_new(config, obs_dim, n_actions, &device)?;
        if let Some(bytes) = policy_weights {
            agent.learner.load_policy_bytes(bytes)?;
        }

        let envs: Vec<EnvSelected> = (0..num_envs)
            .map(|i| {
                let offset = 1usize.checked_add(i).ok_or_else(|| {
                    crate::OniroError::InvalidConfig("ppo seed offset overflows usize".into())
                })?;
                let seed = validation::wrapping_seed(config.seed, offset)?;
                make_env(seed)
            })
            .collect::<crate::Result<_>>()?;
        let mut lanes = Lanes::<Discrete>::native(envs, None)?;
        let obs_state: Vec<Vec<f32>> = lanes.reset_all()?;

        Ok(Self {
            agent,
            lanes,
            obs_state,
            steps: vec![0usize; num_envs],
            ep_ret: vec![0.0f32; num_envs],
            rng,
            progress: StepTrainerState::new(config.iterations),
            schedule: config.schedule,
            episode_returns: Vec::new(),
            display_envs: Vec::new(),
            display_obs: Vec::new(),
            make_env,
            measure_smoothness,
        })
    }
}

impl StepTrainer for PpoStepTrainer {
    /// Run EXACTLY ONE iteration of [`super::ppo_run`]'s per-`iter` body against the owned state: collect a
    /// fixed-length rollout over the N envs, record the iteration's mean return, then do the K-epoch
    /// minibatch update. Returns the iteration's return with the update's last minibatch loss, every
    /// iteration until [`finished`](Self::finished). The native periodic eval is intentionally
    /// omitted (it draws no training RNG, so the curve + losses are unchanged).
    fn step(&mut self) -> crate::Result<Option<StepUpdate>> {
        if self.progress.pending_smoothness_event.is_some() {
            return Err(crate::OniroError::InvalidConfig(
                "browser smoothness event must be drained before the next step".into(),
            ));
        }
        if self.finished() {
            return Ok(None);
        }
        let (roll, mean_ret, action_metrics) = self
            .agent
            .collect(
                &mut self.lanes,
                &mut self.obs_state,
                &mut self.steps,
                &mut self.ep_ret,
                &mut self.rng,
                self.measure_smoothness
                    .then_some(self.progress.updates as u64),
            )
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        self.progress.mean_returns.push(mean_ret);
        // `collect` falls back to the running partial return when no episode ended in the
        // rollout, so only a rollout with a recorded boundary contributes a real episode return.
        if roll
            .boundary
            .iter()
            .flatten()
            .any(|boundary| !matches!(boundary, Boundary::Ongoing))
        {
            self.episode_returns.push(mean_ret);
        }
        let SchedulePoint { position, horizon } = self.schedule.map_or_else(
            || SchedulePoint::new(self.progress.updates, self.progress.target),
            |span| span.at(self.progress.updates),
        );
        self.agent.learner.schedule_at(position, horizon);
        let loss = self
            .agent
            .learner
            .update(&roll, &mut self.rng)
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
        self.progress.pending_smoothness_event = action_metrics;
        let update = StepUpdate {
            update_index: self.progress.updates,
            mean_return: mean_ret,
            loss,
            aux: vec![],
        };
        self.progress.updates += 1;
        Ok(Some(update))
    }

    delegate_step_trainer_state!(progress);

    fn episode_returns(&self) -> &[f32] {
        &self.episode_returns
    }

    fn observation(&self) -> &[f32] {
        &self.obs_state[0]
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        let obs_dim = self.obs_state.first().map_or(0, Vec::len);
        let mut stateless = vec![(); self.display_envs.len()];
        driver::step_display_fleet::<Discrete, _, _>(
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
            // GREEDY action = argmax over this obs's logits from the CURRENT policy (the same rule
            // `Ppo::evaluate` uses; deterministic, draws no RNG).
            |observation, ()| {
                let (params, width) = self
                    .agent
                    .learner
                    .forward_policy(slice::from_ref(observation))?;
                Ok(distributions::argmax(&params[0..width]))
            },
        )?;
        Ok(&self.display_obs)
    }
}

// ---- Registry block (co-located with the trainer; see `crate::registry::Algo`). ---------------
