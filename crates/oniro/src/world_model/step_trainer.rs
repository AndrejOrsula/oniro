//! The Dreamer browser stepper: one step-at-a-time [`StepTrainer`] for a browser event loop (see
//! [`crate::web::build_step_trainer`]), generic over the discrete and continuous faces' online
//! collection ([`DreamerStepFace`]).

use super::Dreamer;
use crate::world_model::RoundMetric;
use burn::tensor::Tensor;
use rand::rngs::StdRng;

use crate::algo_env::EnvSelected;
use crate::driver;
use crate::driver::{
    AuxScalar, StepTrainer, StepTrainerState, StepUpdate, delegate_step_trainer_state,
};
use crate::round_loop::RoundUpdate;
use crate::space::Discrete;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::smoothness::ActionMeasurements;
use std::mem;

// --- step-at-a-time (browser/front-end) trainer ---------------------------

/// What one Dreamer face supplies to [`DreamerStepper`]: the online single-env collection, the
/// round update and the greedy display fleet. The stepper calls these in exactly the order each
/// face's hand-written stepper did, so the per-step act RNG order is unchanged.
pub(crate) trait DreamerStepFace {
    /// One exploring env step of the online episode; `true` when the episode ended.
    fn collect_step(&mut self, rng: &mut StdRng) -> crate::Result<bool>;
    /// Accounts a finished episode (replay and round count) and returns its real return.
    fn finish_episode(&mut self) -> f32;
    /// Resets the env and the recurrent state for the next episode.
    fn restart_episode(&mut self) -> crate::Result<()>;
    /// Whether this round's `episodes_per_round` episodes are collected.
    fn round_collected(&self) -> bool;
    /// Collection bookkeeping that must precede the round update.
    fn before_update(&mut self) -> crate::Result<()>;
    /// The round update (world model, then actor/critic imagination); returns its loss.
    fn update_round(&mut self, rng: &mut StdRng) -> crate::Result<f32>;
    /// The agent's opt-in action-measurement owner.
    fn action_measurements(&mut self) -> &mut Option<ActionMeasurements>;
    /// The actor, critic and imagined-return scalars the round update just recorded.
    fn last_round_metric(&self) -> RoundMetric;
    /// The live training observation, RAW.
    fn observation(&self) -> &[f32];
    /// Advances the decoupled greedy display fleet (see [`StepTrainer::display_step`]).
    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]>;
}

/// A bespoke, step-at-a-time [`StepTrainer`] for a browser event loop that owns ALL loop-carried
/// state directly (no `driver::Driver`). Each [`Self::step`] advances training by ONE ENV STEP; a
/// full round's worth of updates (one world-model + `ac_steps_per_round` imagination updates) lands
/// once `episodes_per_round` episodes have been collected. The learning curve is the per-round MEAN
/// IMAGINED return — the SAME `imagined` scalar `dreamer_run` / `dreamer_continuous_run` record
/// each round — so a front-end can plot it live; parity-locked to them by `dreamer_stepper_matches_run`
/// and `dreamer_continuous_stepper_matches_run`. The single-env path only: `build_step_trainer`
/// refuses a wider `num_envs` (`BrowserCaps::cpu_max_num_envs`). Unlike the run paths it does NOT run the periodic greedy eval: dropping it changes
/// nothing the stepper reports — eval uses a separate env + rng and never touches the training
/// rollout.
///
/// The cold bootstrap runs ONCE at construction (`DreamerAlgo::step_trainer`,
/// `dreamer_continuous_step_trainer`), matching the run paths' cold start byte for byte; the
/// stepper then only advances the online loop.
pub(crate) struct DreamerStepper<F> {
    pub(crate) face: F,
    pub(crate) rng: StdRng,
    /// Rounds (full `update_round`s) against the run's total; the curve is the per-round
    /// mean-imagined-return curve, one entry per completed round.
    pub(crate) progress: StepTrainerState,
    /// Real returns of the episodes collected so far in the current round.
    pub(crate) round_returns: Vec<f32>,
    /// Per-round mean REAL episode return of the round's collected episodes.
    pub(crate) episode_returns: Vec<f32>,
}

impl<F: DreamerStepFace> DreamerStepper<F> {
    pub(crate) const fn new(face: F, rng: StdRng, rounds: usize) -> Self {
        Self {
            face,
            rng,
            progress: StepTrainerState::new(rounds),
            round_returns: Vec::new(),
            episode_returns: Vec::new(),
        }
    }

    /// A failed step abandons the run's action measurements before reporting `error`.
    fn abandon<T>(&mut self, error: crate::OniroError) -> crate::Result<T> {
        *self.face.action_measurements() = None;
        Err(error)
    }
}

impl<F: DreamerStepFace> StepTrainer for DreamerStepper<F> {
    /// One iteration of the run path's single-env online loop: explore-act → step env → observe →
    /// on a full round's episodes, fire ONE `update_round`. Reset-on-done here ≡ the run path's
    /// reset-at-start — every episode runs to done, so the reset sequence + per-step act RNG order
    /// are identical.
    fn step(&mut self) -> crate::Result<Option<StepUpdate>> {
        if self.progress.pending_smoothness_event.is_some() {
            return Err(crate::OniroError::InvalidConfig(
                "browser smoothness event must be drained before the next step".into(),
            ));
        }
        if self.finished() {
            return Ok(None);
        }
        let done = match self.face.collect_step(&mut self.rng) {
            Ok(done) => done,
            Err(error) => return self.abandon(error.at_phase(crate::TrainerPhase::Collect)),
        };
        if done {
            let episode_return = self.face.finish_episode();
            self.round_returns.push(episode_return);
            if let Err(error) = self.face.restart_episode() {
                return self.abandon(error.at_phase(crate::TrainerPhase::Collect));
            }
        }

        if !self.face.round_collected() {
            return Ok(None);
        }
        // A full round's episodes collected — fire ONE round update, which records the
        // `(actor, critic, imagined)` triple and advances the agent's round.
        if let Err(error) = self.face.before_update() {
            return self.abandon(error.at_phase(crate::TrainerPhase::Collect));
        }
        let loss = match self.face.update_round(&mut self.rng) {
            Ok(loss) => loss,
            Err(error) => return self.abandon(error),
        };
        self.progress.updates += 1;
        let measurement = self
            .face
            .action_measurements()
            .as_mut()
            .map(|measurements| measurements.finish_interval((self.progress.updates - 1) as u64))
            .transpose();
        match measurement {
            Ok(event) => self.progress.pending_smoothness_event = event,
            Err(error) => return self.abandon(error),
        }
        let RoundMetric {
            critic, imagined, ..
        } = self.face.last_round_metric();
        self.progress.mean_returns.push(imagined);
        // A round fires only after `episodes_per_round` (at least one) episodes ended.
        let round_returns = mem::take(&mut self.round_returns);
        self.episode_returns
            .push(round_returns.iter().sum::<f32>() / round_returns.len().max(1) as f32);
        Ok(Some(StepUpdate {
            update_index: self.progress.updates - 1,
            mean_return: imagined,
            loss,
            aux: vec![
                AuxScalar::new("critic", critic),
                AuxScalar::new("imagined", imagined),
            ],
        }))
    }

    delegate_step_trainer_state!(progress);

    fn episode_returns(&self) -> &[f32] {
        &self.episode_returns
    }

    fn observation(&self) -> &[f32] {
        self.face.observation()
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        self.face.display_step(m, steps)
    }
}

/// The discrete face: the `Dreamer` agent tracks the round's episodes and pushes each finished
/// episode into its replay itself (`advance_one`).
pub(crate) struct DiscreteStepFace {
    pub(crate) agent: Dreamer,
    pub(crate) env: EnvSelected,
    pub(crate) observation: Vec<f32>,
    /// The training rollout's per-episode recurrent GRU state (`[1, hidden]`), reset on episode done.
    pub(crate) episode: Tensor<2>,
    pub(crate) episode_steps: usize,
    pub(crate) max_episode_steps: usize,
    pub(crate) episodes_per_round: usize,
    /// Decoupled real-time DISPLAY envs: lazily grown to `m` on the first `display_step`, run the
    /// CURRENT actor GREEDILY and auto-reset at episode end. Separate from the training env, so a
    /// frontend can watch the improving policy at real-time cadence while `step` trains full-speed.
    pub(crate) display_envs: Vec<EnvSelected>,
    /// Latest observation per display env (one row per env; returned to the frontend for rendering).
    pub(crate) display_obs: Vec<Vec<f32>>,
    /// Per-display-env RECURRENT GRU state (`[1, hidden]`, the state `Dreamer::act` advances). Reset
    /// alongside its env at episode end so the latent tracks a single episode.
    pub(crate) display_states: Vec<Tensor<2>>,
    /// RNG for display resets (greedy acting is argmax and ignores it, but keep resets deterministic).
    pub(crate) display_rng: StdRng,
    /// Builder for display envs (the SAME `make_env` closure the training env was built
    /// from), seeded from a high offset so display envs never collide with training seeds.
    pub(crate) make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>>,
}

impl DreamerStepFace for DiscreteStepFace {
    fn collect_step(&mut self, rng: &mut StdRng) -> crate::Result<bool> {
        self.agent.advance_one(
            &mut self.env,
            &mut self.observation,
            &mut self.episode,
            &mut self.episode_steps,
            rng,
            self.max_episode_steps,
        )
    }

    fn finish_episode(&mut self) -> f32 {
        self.agent.last_episode_return
    }

    fn restart_episode(&mut self) -> crate::Result<()> {
        self.observation = self.env.reset()?;
        self.episode = self.agent.begin_episode();
        self.episode_steps = 0;
        Ok(())
    }

    fn round_collected(&self) -> bool {
        self.agent.episodes_this_round >= self.episodes_per_round
    }

    fn before_update(&mut self) -> crate::Result<()> {
        Ok(())
    }

    fn update_round(&mut self, rng: &mut StdRng) -> crate::Result<f32> {
        self.agent.update_round(rng)
    }

    fn action_measurements(&mut self) -> &mut Option<ActionMeasurements> {
        &mut self.agent.action_measurements
    }

    fn last_round_metric(&self) -> RoundMetric {
        *self
            .agent
            .round_metrics
            .last()
            .expect("update_round records a round metric")
    }

    fn observation(&self) -> &[f32] {
        &self.observation
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        let obs_dim = self.agent.rssm().obs_dim;
        driver::step_display_fleet::<Discrete, _, _>(
            &mut driver::DisplayFleetState {
                envs: &mut self.display_envs,
                obs: &mut self.display_obs,
                lanes: &mut self.display_states,
            },
            (m, steps),
            |observation| {
                observation.len() == obs_dim && observation.iter().all(|value| value.is_finite())
            },
            &*self.make_env,
            // Each display env carries a FRESH recurrent GRU state, restarted with its episode.
            || self.agent.begin_episode(),
            // GREEDY (explore=false → argmax; draws no RNG); `act` advances the state IN PLACE.
            |observation, state| {
                self.agent
                    .act(observation, state, false, &mut self.display_rng)
            },
        )?;
        Ok(&self.display_obs)
    }
}

#[cfg(test)]
mod action_measurement_tests {
    use super::*;
    use crate::reinforce::ReinforceConfig;
    use crate::toolkit::backend;
    use crate::toolkit::env::CartPole;
    use crate::toolkit::rssm::RssmConfig;
    use crate::toolkit::smoothness::ActionMeasurements;
    use crate::world_model::WorldModelConfig;
    use crate::world_model::agent::DreamerConfig;

    #[test]
    fn enabled_browser_stepper_records_completed_training_step() {
        use rand::SeedableRng;
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig {
            episodes_per_round: 1,
            rounds: 1,
            wm_steps_per_round: 0,
            pretrain_wm_steps: 0,
            ac_steps_per_round: 0,
            world_model: WorldModelConfig {
                reinforce: ReinforceConfig {
                    max_episode_steps: 2,
                    ..ReinforceConfig::default()
                },
                rssm: RssmConfig {
                    hidden: 8,
                    groups: 1,
                    classes: 2,
                    ..RssmConfig::default()
                },
                ..WorldModelConfig::default()
            },
            ..DreamerConfig::default()
        };
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 4, 2, 1.0, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let mut env = CartPole::try_new(83).expect("CartPole::try_new succeeds");
        let observation = env.reset().expect("reset succeeds");
        let episode = agent.begin_episode();
        let mut stepper = DreamerStepper::new(
            DiscreteStepFace {
                agent,
                env: EnvSelected::CartPole(env),
                observation,
                episode,
                episode_steps: 0,
                max_episode_steps: 2,
                episodes_per_round: 1,
                display_envs: Vec::new(),
                display_obs: Vec::new(),
                display_states: Vec::new(),
                display_rng: StdRng::seed_from_u64(84),
                make_env: Box::new(|seed| CartPole::try_new(seed).map(EnvSelected::CartPole)),
            },
            StdRng::seed_from_u64(83),
            1,
        );

        assert!(stepper.step().expect("step succeeds").is_none());
        assert_eq!(stepper.face.episode_steps, 1);
        assert_eq!(stepper.face.agent.episodes_this_round, 0);
        assert!(stepper.face.agent.action_measurements.is_some());
        assert!(stepper.step().expect("step succeeds").is_some());
        assert_eq!(stepper.face.agent.replay.len(), 1);
        assert!(
            !stepper.face.agent.replay[0].terminated,
            "collector cap is truncation"
        );
        let event = stepper
            .take_smoothness_event()
            .expect("take_smoothness_event succeeds");
        assert_eq!(event.values()["decisions"], 2.0);
        assert_eq!(event.values()["windows"], 1.0);
        assert_eq!(event.values()["first_differences"], 1.0);
        assert!(!event.values().contains_key("saturation_fraction"));
    }
}
