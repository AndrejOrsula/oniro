//! Browser-facing, iteration-at-a-time REINFORCE trainer.
//!
//! The managed run dispatch remains in the parent module; this leaf owns the stepper and its
//! parity and display tests.

use rand::rngs::StdRng;

use super::trainer::{ReinforceConfig, ReinforceGen};
use crate::algo_env::EnvSelected;
use crate::driver::{StepTrainer, StepTrainerState, StepUpdate, delegate_step_trainer_state};
use crate::space::Discrete;
use crate::toolkit::lanes::Lanes;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, distributions};
use crate::{driver, validation};

// --- step-at-a-time (browser/front-end) trainer ---------------------------

/// A concrete [`StepTrainer`] wrapping the unified [`ReinforceGen<Discrete>`] trainer, for a browser
/// event loop (see [`crate::web::build_step_trainer`]). It dispatches on `num_envs` exactly as the
/// managed run does ([`super::managed::run_reinforce_gen_from`]): each [`Self::step`] runs EXACTLY ONE iteration of
/// [`super::trainer::reinforce_run_gen`]'s single-env loop body at `num_envs == 1`, or of
/// [`super::trainer::reinforce_run_vectorized_gen`]'s reset-per-update body otherwise, so the accumulated curve is
/// byte-identical to the managed run of the same config.
pub(super) struct ReinforceStepTrainer {
    agent: ReinforceGen<Discrete>,
    /// The collection substrate the managed run of the same `num_envs` uses.
    collection: ReinforceCollection,
    /// Training RNG — the action-sampling stream (seeded from `config.seed`; consumed in the exact
    /// order `reinforce_run_gen` consumes it).
    rng: StdRng,
    obs_dim: usize,
    episodes_per_update: usize,
    /// Iterations against `ReinforceConfig::iterations`; the curve is the mean completed-episode
    /// return per iteration (the collection curve — matches `train_reinforce`).
    progress: StepTrainerState,
    /// Last observation of the most recently collected episode — the vestigial `observation()` render
    /// hook (the frontend renders via `display_step`). Empty until the first `step`.
    train_obs: Vec<f32>,
    /// Decoupled real-time DISPLAY envs: lazily grown to `m` on the first `display_step`, run the
    /// CURRENT policy GREEDILY and auto-reset at episode end. Separate from the training env, so a
    /// frontend can watch the improving policy at real-time cadence while `step` trains full-speed.
    display_envs: Vec<EnvSelected>,
    /// Latest observation per display env (one row per env; returned to the frontend for rendering).
    display_obs: Vec<Vec<f32>>,
    /// Builder for display envs (the SAME `make_env` closure the collection env was built
    /// from), seeded from a high offset so display envs never collide with training seeds.
    make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>>,
    action_measurements: Option<ActionMeasurements>,
}

/// Where a [`ReinforceStepTrainer`] collects: the managed run's two substrates.
enum ReinforceCollection {
    /// One persistent env (reset per episode inside `collect_episode`), as [`super::trainer::reinforce_run_gen`].
    Single(Box<EnvSelected>),
    /// `num_envs` lanes reset at every update, as [`super::trainer::reinforce_run_vectorized_gen`].
    Lanes(Lanes<Discrete>),
}

impl ReinforceStepTrainer {
    /// Build the stepper, replicating the managed run's setup for `num_envs` EXACTLY (env built at
    /// `seed + 1` → backend seed → agent construction → training RNG at `seed`, then at
    /// `num_envs > 1` the lanes at `seed + 1 + i`, in that order) so the owned RNG streams consume
    /// identically to the native loop. `resume` is not supported on the web path. `n_actions` is
    /// the discrete `HostMeta`.
    #[cfg(test)]
    fn try_new(
        config: &ReinforceConfig,
        make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>>,
        num_envs: usize,
        measure_smoothness: bool,
    ) -> crate::Result<Self> {
        Self::try_new_with_policy(config, make_env, num_envs, measure_smoothness, None)
    }

    pub(super) fn try_new_with_policy(
        config: &ReinforceConfig,
        make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>>,
        num_envs: usize,
        measure_smoothness: bool,
        policy_weights: Option<&[u8]>,
    ) -> crate::Result<Self> {
        use crate::toolkit::env::DiscreteEnv;
        use rand::SeedableRng;

        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        let device = backend::device();
        // The single-env run's collection env, or the vectorized run's probe: both at `seed + 1`.
        let env = make_env(validation::wrapping_seed(config.seed, 1)?)?;
        let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
        device.seed(config.seed); // seed weight init BEFORE constructing the agent
        let mut agent =
            ReinforceGen::<Discrete>::try_new(&config.hyper(), obs_dim, n_actions, &device)?;
        if let Some(bytes) = policy_weights {
            agent.learner.load_policy_bytes(bytes)?;
        }
        let collection = if num_envs > 1 {
            let envs = (0..num_envs)
                .map(|i| make_env(validation::wrapping_seed(config.seed, 1 + i)?))
                .collect::<crate::Result<Vec<_>>>()?;
            ReinforceCollection::Lanes(Lanes::<Discrete>::native(envs, None)?)
        } else {
            ReinforceCollection::Single(Box::new(env))
        };
        Ok(Self {
            agent,
            collection,
            rng: StdRng::seed_from_u64(config.seed),
            obs_dim,
            episodes_per_update: config.episodes_per_update,
            progress: StepTrainerState::new(config.iterations),
            train_obs: Vec::new(),
            display_envs: Vec::new(),
            display_obs: Vec::new(),
            make_env,
            action_measurements: if measure_smoothness {
                Some(ActionMeasurements::try_new(num_envs, None)?)
            } else {
                None
            },
        })
    }
}

impl StepTrainer for ReinforceStepTrainer {
    /// Run EXACTLY ONE iteration of the managed loop body against the owned state: collect
    /// `episodes_per_update` complete episodes (on the persistent env, or across the lanes reset for
    /// this update), record the iteration's mean return, then the policy-gradient update. Returns
    /// the iteration's return + loss every call until [`finished`](Self::finished).
    fn step(&mut self) -> crate::Result<Option<StepUpdate>> {
        if self.progress.pending_smoothness_event.is_some() {
            return Err(crate::OniroError::InvalidConfig(
                "browser smoothness event must be drained before the next step".into(),
            ));
        }
        if self.finished() {
            return Ok(None);
        }
        let collected = match &mut self.collection {
            ReinforceCollection::Single(env) => {
                let mut episodes = Vec::with_capacity(self.episodes_per_update);
                let mut batch_return = 0.0f32;
                let mut failure = None;
                for _ in 0..self.episodes_per_update {
                    match self.agent.collect_episode(
                        env.as_mut(),
                        &mut self.rng,
                        self.action_measurements.as_mut(),
                    ) {
                        Ok((ep, ret)) => {
                            batch_return += ret;
                            episodes.push(ep);
                        }
                        Err(error) => {
                            failure = Some(error);
                            break;
                        }
                    }
                }
                match failure {
                    Some(error) => Err(error),
                    None => Ok((episodes, batch_return / self.episodes_per_update as f32)),
                }
            }
            ReinforceCollection::Lanes(lanes) => self.agent.collect_episodes_vectorized(
                lanes,
                self.episodes_per_update,
                &mut self.rng,
                self.action_measurements.as_mut(),
            ),
        };
        let (episodes, mean_return) = match collected {
            Ok(collected) => collected,
            Err(error) => {
                self.action_measurements = None;
                return Err(error.at_phase(crate::TrainerPhase::Collect));
            }
        };
        // Capture the final episode's last observation for the vestigial `observation()` render hook
        // — read from data already collected (no extra env step/reset, so the RNG order is intact).
        if let Some(last) = episodes.last()
            && let Some(observation) = last.obs.get(last.obs.len().saturating_sub(self.obs_dim)..)
            && observation.len() == self.obs_dim
        {
            self.train_obs.clear();
            self.train_obs.extend_from_slice(observation);
        }
        self.progress.mean_returns.push(mean_return);
        let loss = self
            .agent
            .learner
            .update(&episodes)
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
        let measurement = self
            .action_measurements
            .as_mut()
            .map(|measurements| measurements.finish_interval(self.progress.updates as u64))
            .transpose();
        match measurement {
            Ok(event) => self.progress.pending_smoothness_event = event,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        }
        let update = StepUpdate {
            update_index: self.progress.updates,
            mean_return,
            loss,
            // REINFORCE has only the scalar `loss` (its mean_return is its own field).
            aux: Vec::new(),
        };
        self.progress.updates += 1;
        Ok(Some(update))
    }

    delegate_step_trainer_state!(progress);

    fn observation(&self) -> &[f32] {
        &self.train_obs
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        let obs_dim = self.obs_dim;
        let mut stateless = vec![(); self.display_envs.len()];
        driver::step_display_fleet::<Discrete, _, _>(
            &mut driver::DisplayFleetState {
                envs: &mut self.display_envs,
                obs: &mut self.display_obs,
                lanes: &mut stateless,
            },
            (m, steps),
            |observation| {
                observation.len() == obs_dim && observation.iter().all(|value| value.is_finite())
            },
            &*self.make_env,
            || (),
            // GREEDY = argmax over the current policy's params for this obs (the same rule the
            // native eval uses; draws no RNG).
            |observation, ()| {
                let (params, width) = self.agent.learner.params(observation)?;
                Ok(distributions::argmax(&params[0..width]))
            },
        )?;
        Ok(&self.display_obs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reinforce::{ReinforceRunOptions, ReinforceVectorizedOptions};
    use crate::toolkit::env::CartPole;
    use crate::{RunConfig, reinforce};

    /// The step-at-a-time [`ReinforceStepTrainer`] is byte-for-byte equivalent to driving
    /// [`crate::reinforce::train_reinforce`] to completion: same backend seed, same env-generic factory, same training
    /// RNG seed => identical per-iteration loop body (collect `episodes_per_update` episodes → update),
    /// same RNG order, same collection curve AND per-iteration loss. This is the behaviour-preservation
    /// LOCK for the REINFORCE web step API — if `step`'s body diverges from `reinforce_run_gen`'s loop
    /// body the `mean_returns` / `losses` curves diverge and this fails. Mirrors `ppo_stepper_matches_run`.
    #[test]
    fn reinforce_stepper_matches_run() {
        // Burn's Flex backend keeps a PROCESS-GLOBAL seed RNG that BOTH weight init and the
        // training/optimiser path consume, so a concurrent lib-test thread would desync the two paths —
        // hold the crate-wide guard for the whole comparison. Both paths re-seed the backend to
        // `config.seed` at the top of their setup (`reinforce_run_gen` and
        // `ReinforceStepTrainer::try_new` both call `TrainBackend::seed` first) and build the SAME
        // env-generic factory, so their global-RNG and env-RNG streams are identical by
        // construction.
        let _guard = crate::test_rng_guard();
        let config = ReinforceConfig {
            seed: 7,
            iterations: 15,
            episodes_per_update: 4,
            max_episode_steps: 100,
            hidden: 16,
            learning_rate: 1e-2,
            gamma: 0.99,
        };
        let make_env = |seed: u64| CartPole::try_new(seed).map(EnvSelected::CartPole);

        // Path 1: the native generic trainer (its own `TrainBackend::seed` + RNG seed at setup).
        let reference =
            reinforce::train_reinforce(&config, &make_env).expect("train_reinforce succeeds");

        // Path 2: the same run driven one iteration at a time by the stepper (same factory, wrapped in
        // the `Box` the stepper owns for its display fleet).
        let make_env_box: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> = Box::new(make_env);
        let mut stepper = ReinforceStepTrainer::try_new(&config, make_env_box, 1, false)
            .expect("ReinforceStepTrainer::try_new succeeds");
        let mut stepper_losses: Vec<f32> = Vec::new();
        while !stepper.finished() {
            let update = stepper
                .step()
                .expect("step succeeds")
                .expect("step yields an update until finished");
            stepper_losses.push(update.loss);
        }

        assert_eq!(
            reference.mean_returns.len(),
            stepper.mean_returns().len(),
            "stepper produced a different number of iterations than train_reinforce ({} vs {})",
            stepper.mean_returns().len(),
            reference.mean_returns.len(),
        );
        assert_eq!(
            reference.mean_returns.as_slice(),
            stepper.mean_returns(),
            "ReinforceStepTrainer::step mean-return curve diverged from train_reinforce's (its body \
             must match the native per-iteration loop exactly — same RNG order, same collection)"
        );
        assert_eq!(
            reference.losses, stepper_losses,
            "ReinforceStepTrainer::step per-iteration losses diverged from train_reinforce's"
        );
        assert_eq!(
            stepper.updates(),
            config.iterations,
            "stepper must run exactly `iterations` updates"
        );
    }

    /// At `num_envs > 1` the stepper is the managed run's reset-per-update vectorized loop, one
    /// iteration per `step`: three lanes and an episode count they do not divide reproduce
    /// [`reinforce_run_vectorized_gen`]'s curve and losses bit for bit.
    #[test]
    fn reinforce_vectorized_stepper_matches_run() {
        let _guard = crate::test_rng_guard();
        let config = ReinforceConfig {
            seed: 11,
            iterations: 8,
            episodes_per_update: 4,
            max_episode_steps: 100,
            hidden: 16,
            learning_rate: 1e-2,
            gamma: 0.99,
        };
        let num_envs = 3;
        let make_env = |seed: u64| CartPole::try_new(seed).map(EnvSelected::CartPole);
        let (_agent, mean_returns, losses, _real, _norm) =
            reinforce::reinforce_run_vectorized_gen::<Discrete, _, _>(
                &make_env,
                ReinforceVectorizedOptions {
                    run: ReinforceRunOptions {
                        hyper: &config.hyper(),
                        seed: config.seed,
                        episodes_per_update: config.episodes_per_update,
                        iterations: config.iterations,
                        eval_every: 0,
                        eval_episodes: 0,
                        eval_seed: config.seed,
                        resume: None,
                    },
                    num_envs,
                    lane_source: None,
                },
            )
            .expect("reinforce_run_vectorized_gen succeeds");

        let make_env_box: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> = Box::new(make_env);
        let mut stepper = ReinforceStepTrainer::try_new(&config, make_env_box, num_envs, false)
            .expect("ReinforceStepTrainer::try_new succeeds");
        let mut stepper_losses = Vec::new();
        while !stepper.finished() {
            stepper_losses.push(
                stepper
                    .step()
                    .expect("step succeeds")
                    .expect("one update per step")
                    .loss,
            );
        }
        assert_eq!(stepper.mean_returns(), mean_returns.as_slice());
        assert_eq!(stepper_losses, losses);
        assert_eq!(stepper.updates(), config.iterations);
    }

    /// The decoupled real-time DISPLAY view: after a few training steps (so the policy isn't pure
    /// init), `display_step(m, steps)` returns exactly `m` observation rows, each a finite CartPole
    /// obs vector — and it does NOT advance training (the update count is unchanged around the call).
    /// Built through the same `build_step_trainer` path the browser uses, so it exercises the real
    /// `Box<make_env>` wiring end-to-end (display envs lazily built from the owned factory).
    #[test]
    fn reinforce_display_step_yields_greedy_envs() {
        let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
        let mut cfg = RunConfig::default();
        cfg.train.algo = "reinforce".to_string();
        cfg.train.env = "cartpole".to_string();
        cfg.run.seed = 7;
        cfg.run.steps = 20; // plenty of head-room for the ~5 warm-up steps below
        cfg.train.episodes_per_update = 2;
        cfg.train.max_episode_steps = 50;
        cfg.train.hidden = 16;

        // `build_step_trainer` returns `Box<dyn StepTrainer>`, so `display_step` goes through the trait.
        let mut trainer = crate::build_step_trainer(&cfg).expect("build_step_trainer succeeds");

        // Step a handful of times so the policy has moved off its random init (not required for the
        // shape/finiteness assertions, but exercises the "improving policy" intent of the API).
        for _ in 0..5 {
            trainer.step().expect("step succeeds");
        }

        // display_step must NOT advance training — capture the update count around the call.
        let updates_before = trainer.updates();
        let obs = trainer.display_step(4, 1).expect("display step").to_vec();
        let updates_after = trainer.updates();

        assert_eq!(
            obs.len(),
            4,
            "display_step(4, _) must return one row per requested env"
        );
        for o in &obs {
            assert_eq!(o.len(), 4, "cartpole obs_dim is 4");
            assert!(
                o.iter().all(|x| x.is_finite()),
                "display observations must be finite"
            );
        }
        assert_eq!(
            updates_before, updates_after,
            "display_step must be decoupled from training — the update count must not change"
        );

        // A second call at the same `m` reuses the fleet (no growth) and still returns 4 finite rows.
        let obs2 = trainer.display_step(4, 2).expect("display step").to_vec();
        assert_eq!(obs2.len(), 4);
        for o in &obs2 {
            assert_eq!(o.len(), 4);
            assert!(o.iter().all(|x| x.is_finite()));
        }
    }
}
