//! Discrete Dreamer **collection**: the curriculum bootstrap, transition buffering, single-episode
//! advance, and the batched recurrent act.
//!
//! The agent module keeps construction, evaluation, the `RoundUpdate`/`RoundLoop` trait impls
//! (their vectorized collection body is a TRAIT method and stays with its impl block), and the
//! learner seam; this module keeps the bodies that turn env steps into stored episodes and the
//! acting support they share with the browser stepper.

use burn::module::Module;
use burn::tensor::{Tensor, TensorData};
use rand::rngs::StdRng;

use super::Dreamer;

use crate::reinforce::PolicySnapshot;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::{backend, distributions, replay, transitions};
use crate::validation;
use std::mem;

impl Dreamer {
    /// Prefill the replay with the behavioural curriculum and pretrain the world
    /// model on it. Uses the SAME `env` and `rng` the driver will later use, so
    /// the env's internal RNG and the explicit `StdRng` stay continuous across
    /// prefill and the online loop.
    pub(crate) fn bootstrap<E: DiscreteEnv>(
        &mut self,
        snapshots: &[PolicySnapshot],
        env: &mut E,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let wm = &self.world_model;
        self.replay = match replay::collect_curriculum_capped(
            snapshots,
            env,
            rng,
            wm.episodes_per_snapshot,
            wm.reinforce.max_episode_steps,
            self.replay_capacity_episodes,
            self.action_measurements.as_mut(),
        ) {
            Ok(replay) => replay,
            Err(error) => {
                self.action_measurements = None;
                return Err(error.at_phase(crate::TrainerPhase::Collect));
            }
        };
        if let Err(error) = self.flush_action_measurement_lanes(1) {
            self.action_measurements = None;
            return Err(error.at_phase(crate::TrainerPhase::Collect));
        }
        if let Err(error) = self.learner.update_world_model(
            &self.world_model,
            &self.replay,
            self.pretrain_wm_steps,
            rng,
            None,
        ) {
            self.action_measurements = None;
            return Err(error.at_phase(crate::TrainerPhase::UpdateWorldModel));
        }
        Ok(())
    }

    pub(super) fn record_executed_action(
        &mut self,
        lane: usize,
        action: usize,
        boundary: bool,
    ) -> crate::Result<()> {
        let Some(measurements) = &mut self.action_measurements else {
            return Ok(());
        };
        if let Err(error) = measurements.record(lane, &[action as f32], boundary) {
            self.action_measurements = None;
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn flush_action_measurement_lane(&mut self, lane: usize) -> crate::Result<()> {
        let Some(measurements) = &mut self.action_measurements else {
            return Ok(());
        };
        if let Err(error) = measurements.flush_lane(lane) {
            self.action_measurements = None;
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn flush_action_measurement_lanes(&mut self, lanes: usize) -> crate::Result<()> {
        if self.action_measurements.is_none() {
            return Ok(());
        }
        for lane in 0..lanes {
            self.flush_action_measurement_lane(lane)?;
        }
        Ok(())
    }

    /// Buffer one transition into the in-progress single-env episode; on `done`, flush it as one
    /// `EpisodeData` into replay and count it toward `episodes_this_round` (single-env —
    /// `current_*` is shared state).
    pub(crate) fn observe_transition(
        &mut self,
        observation: &[f32],
        action: usize,
        reward: f32,
        terminated: bool,
        done: bool,
    ) {
        self.current_obs.extend_from_slice(observation);
        let mut onehot = vec![0.0f32; self.rssm().n_actions];
        onehot[action] = 1.0;
        self.current_act.extend_from_slice(&onehot);
        self.current_rew.push(reward);
        self.current_len += 1;
        if done {
            self.last_episode_return = self.current_rew.iter().sum();
            let episode = EpisodeData {
                observations: mem::take(&mut self.current_obs),
                actions: mem::take(&mut self.current_act),
                rewards: mem::take(&mut self.current_rew),
                len: self.current_len,
                terminated,
            };
            self.current_len = 0;
            replay::push_replay_capped(&mut self.replay, episode, self.replay_capacity_episodes);
            self.episodes_this_round += 1;
        }
    }

    /// Advance ONE step of on-policy collection from `*observation` under the per-episode recurrent
    /// GRU state `*episode`: act → step env → buffer the transition ([`Self::observe_transition`]
    /// flushes + counts the episode on done) → advance `*observation`. Returns whether the episode
    /// ended this step. The per-step body shared by `Self::collect_round` (which ENDS the episode
    /// when this returns `true`) and the browser `DiscreteStepFace` (which RESETS the persistent
    /// env + re-inits `*episode` via `begin_episode` when it returns `true`) — the same act → step
    /// → observe sequence and RNG draw order either way. `*episode` is advanced in place by `act`;
    /// on a non-terminal step `*observation` becomes the next observation, on a terminal step both
    /// are left for the caller to reset.
    pub(crate) fn advance_one<E: DiscreteEnv>(
        &mut self,
        env: &mut E,
        observation: &mut Vec<f32>,
        episode: &mut Tensor<2>,
        episode_steps: &mut usize,
        rng: &mut StdRng,
        max_episode_steps: usize,
    ) -> crate::Result<bool> {
        let action = match self.act(observation.as_slice(), episode, true, rng) {
            Ok(action) => action,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        let step = match env.step(action) {
            Ok(step) => step,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        transitions::count(1);
        *episode_steps += 1;
        let capped = *episode_steps >= max_episode_steps;
        let truncated = step.truncated || capped;
        let done = step.terminated || truncated;
        self.record_executed_action(0, action, done)?;
        self.observe_transition(
            observation.as_slice(),
            action,
            step.reward,
            step.terminated,
            done,
        );
        if !done {
            *observation = step.observation;
        }
        Ok(done)
    }

    /// Batched `act` over N observations, advancing all N per-env recurrent GRU states in ONE pass.
    /// N host RNG draws (collection) in env order, or N argmaxes (greedy).
    pub(crate) fn act_batch(
        &self,
        observations: &[Vec<f32>],
        episodes: &mut [Tensor<2>],
        explore: bool,
        rng: &mut StdRng,
    ) -> crate::Result<Vec<usize>> {
        let n = observations.len();
        // Act without autodiff so no graph accumulates (see `Dreamer::act`).
        let model = self.model().valid();
        let actor = self.actor().valid();
        let device = backend::inference_device(self.device());
        // [N, obs_dim] observations.
        let mut flat = Vec::with_capacity(n * self.rssm().obs_dim);
        for observation in observations {
            flat.extend_from_slice(observation);
        }
        let obs_t =
            Tensor::<2>::from_data(TensorData::new(flat, [n, self.rssm().obs_dim]), &device);
        // Stack the N per-env recurrent GRU states `[1, hidden]` -> `[N, hidden]`.
        // Unwrap each state before the cat: even an untracked Autodiff op registers a graph step.
        let h: Tensor<2> = Tensor::cat(episodes.iter().map(|e| e.clone().inner()).collect(), 0);
        let feature = model.encoder.forward(obs_t);
        let post = model
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([n, self.rssm().groups, self.rssm().classes]);
        let z = distributions::soft_latent_unimix(post, self.rssm().unimix); // [N, groups·classes]
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let na = self.rssm().n_actions;
        let logits =
            backend::host_vec::<f32, _, _>(actor.logits(state), "actor logits export to host")?; // [N · na], row-major
        validation::validate_policy_values(&logits, "Dreamer")?;
        // Per-env action: sample (collection) or argmax (greedy). N draws in env order.
        let actions: Vec<usize> = (0..n)
            .map(|i| {
                let row = &logits[i * na..(i + 1) * na];
                if explore {
                    distributions::sample_categorical(&distributions::host_softmax(row), rng)
                } else {
                    distributions::argmax(row)
                }
            })
            .collect();
        // [N, na] one-hots for the GRU transition.
        let mut onehots = vec![0.0f32; n * na];
        for (i, &action) in actions.iter().enumerate() {
            onehots[i * na + action] = 1.0;
        }
        let onehot_t = Tensor::<2>::from_data(TensorData::new(onehots, [n, na]), &device);
        // Advance all N GRU states in one step, then split back per env.
        let h_next = model.gru.step(Tensor::cat(vec![z, onehot_t], 1), h);
        for (i, episode) in episodes.iter_mut().enumerate() {
            *episode = Tensor::from_inner(h_next.clone().slice([i..i + 1, 0..self.rssm().hidden]));
        }
        Ok(actions)
    }
}

#[cfg(test)]
mod action_measurement_tests {
    use super::*;
    use crate::reinforce;
    use crate::reinforce::ReinforceConfig;
    use crate::round_loop::{RoundLoop, RoundUpdate};
    use crate::space::Discrete;
    use crate::toolkit::backend;
    use crate::toolkit::env::EnvStep;
    use crate::toolkit::rssm::RssmConfig;
    use crate::toolkit::smoothness::ActionMeasurements;
    use crate::world_model::WorldModelConfig;
    use crate::world_model::agent::DreamerConfig;
    use rand::SeedableRng;
    use std::slice;

    #[must_use]
    fn acting_logits(
        agent: &Dreamer,
        observations: &[Vec<f32>],
        episodes: &[Tensor<2>],
    ) -> Vec<f32> {
        let n = observations.len();
        let mut flat = Vec::with_capacity(n * agent.rssm().obs_dim);
        for observation in observations {
            assert!(observation.iter().all(|value| value.is_finite()));
            flat.extend_from_slice(observation);
        }
        let obs = Tensor::<2>::from_data(
            TensorData::new(flat, [n, agent.rssm().obs_dim]),
            agent.device(),
        );
        let h = Tensor::cat(episodes.to_vec(), 0);
        let feature = agent.model().encoder.forward(obs);
        let post = agent
            .model()
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([n, agent.rssm().groups, agent.rssm().classes]);
        let z = distributions::soft_latent_unimix(post, agent.rssm().unimix);
        let state = Tensor::cat(vec![h, z], 1);
        agent
            .actor()
            .logits(state)
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds")
    }

    struct TwoStepEnv {
        actions: Vec<usize>,
    }

    impl DiscreteEnv for TwoStepEnv {
        fn obs_dim(&self) -> usize {
            1
        }
        fn n_actions(&self) -> usize {
            2
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            Ok(vec![0.0])
        }
        fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
            self.actions.push(action);
            Ok(EnvStep {
                observation: vec![0.0],
                reward: 1.0,
                terminated: self.actions.len() == 2,
                truncated: false,
            })
        }
    }

    #[test]
    fn advance_one_measures_executed_discrete_labels() {
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig::default();
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let mut env = TwoStepEnv {
            actions: Vec::new(),
        };
        let mut observation = vec![0.0];
        let mut episode = agent.begin_episode();
        let mut steps = 0;
        let mut rng = StdRng::seed_from_u64(41);
        for _ in 0..2 {
            agent
                .advance_one(
                    &mut env,
                    &mut observation,
                    &mut episode,
                    &mut steps,
                    &mut rng,
                    8,
                )
                .expect("advance_one succeeds");
        }
        let labels: Vec<f64> = env.actions.iter().map(|&action| action as f64).collect();
        assert!(
            agent.action_measurements.is_some(),
            "executed labels must enter the owned measurement interval"
        );
        let event = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(0)
            .expect("finish succeeds");
        let values = event.values();
        assert_eq!(values["decisions"], 2.0);
        assert_eq!(values["first_differences"], 1.0);
        assert_eq!(
            values["mean_abs_first_difference"],
            (labels[1] - labels[0]).abs()
        );
        assert!(!values.contains_key("saturation_fraction"));
    }

    #[test]
    fn advance_one_rejects_non_finite_policy_before_rng_or_step() {
        use std::cell::Cell;
        use std::rc::Rc;

        struct CountingEnv(Rc<Cell<usize>>);
        impl DiscreteEnv for CountingEnv {
            fn obs_dim(&self) -> usize {
                4
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                Ok(vec![f32::MAX; 4])
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                self.0.set(self.0.get() + 1);
                Ok(EnvStep {
                    observation: vec![f32::MAX; 4],
                    reward: 0.0,
                    terminated: false,
                    truncated: false,
                })
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig {
            world_model: WorldModelConfig {
                reinforce: ReinforceConfig {
                    max_episode_steps: 1,
                    ..ReinforceConfig::default()
                },
                ..WorldModelConfig::default()
            },
            ..DreamerConfig::default()
        };
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 4, 2, 1.0, &device);
        let steps_taken = Rc::new(Cell::new(0));
        let mut env = CountingEnv(steps_taken.clone());
        let mut observation = vec![f32::MAX; 4];
        assert!(observation.iter().all(|value| value.is_finite()));
        let mut episode = agent.begin_episode();
        let finite_control = acting_logits(&agent, &[vec![0.0; 4]], slice::from_ref(&episode));
        assert!(finite_control.iter().all(|value| value.is_finite()));
        let logits = acting_logits(
            &agent,
            slice::from_ref(&observation),
            slice::from_ref(&episode),
        );
        assert!(
            logits.iter().any(|value| !value.is_finite()),
            "seeded finite model parameters and finite extreme observation must overflow the real RSSM-to-actor forward; logits={logits:?}"
        );
        assert!(
            distributions::host_softmax(&logits)
                .iter()
                .any(|value| !value.is_finite()),
            "the invalid actor logits must reach the actual host sampling weights"
        );
        let initial_episode = episode
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds");
        let mut episode_steps = 0;
        let mut rng = StdRng::seed_from_u64(0x0d3e_a001);
        let expected_next_rng = rand::Rng::next_u64(&mut StdRng::seed_from_u64(0x0d3e_a001));

        let error = agent
            .advance_one(
                &mut env,
                &mut observation,
                &mut episode,
                &mut episode_steps,
                &mut rng,
                8,
            )
            .expect_err("finite extreme observations must not yield a sampled invalid policy");

        assert!(
            error.to_string().contains("Dreamer policy output"),
            "unexpected error: {error}"
        );
        assert_eq!(steps_taken.get(), 0, "invalid policy must not step the env");
        assert_eq!(episode_steps, 0);
        assert_eq!(
            episode
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .expect("try_to_vec succeeds"),
            initial_episode,
            "failed acting must not advance recurrent state"
        );
        assert_eq!(
            rand::Rng::next_u64(&mut rng),
            expected_next_rng,
            "failed acting must not consume action RNG"
        );
    }

    #[test]
    fn vector_collection_rejects_non_finite_policy_before_rng_or_step() {
        use crate::round_loop::LaneSet;
        use crate::toolkit::lanes::Lanes;
        use std::cell::Cell;
        use std::rc::Rc;

        struct CountingEnv {
            steps: Rc<Cell<usize>>,
            observation: Vec<f32>,
        }
        impl DiscreteEnv for CountingEnv {
            fn obs_dim(&self) -> usize {
                4
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                Ok(self.observation.clone())
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                self.steps.set(self.steps.get() + 1);
                Ok(EnvStep {
                    observation: self.observation.clone(),
                    reward: 0.0,
                    terminated: false,
                    truncated: false,
                })
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig {
            world_model: WorldModelConfig {
                reinforce: ReinforceConfig {
                    max_episode_steps: 1,
                    ..ReinforceConfig::default()
                },
                ..WorldModelConfig::default()
            },
            ..DreamerConfig::default()
        };
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 4, 2, 1.0, &device);
        let observations = vec![vec![0.0; 4], vec![f32::MAX; 4]];
        let episodes: Vec<_> = (0..2).map(|_| agent.begin_episode()).collect();
        let logits = acting_logits(&agent, &observations, &episodes);
        assert!(
            logits[..2].iter().all(|value| value.is_finite()),
            "the leading valid row must produce finite logits; logits={logits:?}"
        );
        let invalid_logits = &logits[2..4];
        assert!(
            invalid_logits.iter().any(|value| !value.is_finite()),
            "the finite extreme observation must overflow the real batched RSSM-to-actor forward; logits={logits:?}"
        );
        assert!(
            distributions::host_softmax(&logits[..2])
                .iter()
                .all(|value| value.is_finite())
        );
        assert!(
            distributions::host_softmax(invalid_logits)
                .iter()
                .any(|value| !value.is_finite())
        );
        let steps_taken = Rc::new(Cell::new(0));
        let envs = (0..2)
            .map(|lane| CountingEnv {
                steps: steps_taken.clone(),
                observation: observations[lane].clone(),
            })
            .collect();
        let mut lanes = Lanes::<Discrete>::native(envs, None).expect("native succeeds");
        let rebuild = |_seed: u64| -> crate::Result<Lanes<Discrete>> { unreachable!() };
        let mut lane_set = LaneSet {
            lanes: &mut lanes,
            rebuild: &rebuild,
        };
        let mut rng = StdRng::seed_from_u64(0x0d3e_a002);
        let expected_next_rng = rand::Rng::next_u64(&mut StdRng::seed_from_u64(0x0d3e_a002));

        let error = agent
            .collect_round_vectorized(&mut lane_set, 1, &mut rng)
            .expect_err("finite extreme observations must not yield sampled invalid policies");

        assert!(
            error.to_string().contains("Dreamer policy output"),
            "unexpected error: {error}"
        );
        assert_eq!(
            steps_taken.get(),
            0,
            "invalid policy must not step any lane"
        );
        assert_eq!(
            rand::Rng::next_u64(&mut rng),
            expected_next_rng,
            "failed vector acting must not consume action RNG"
        );
    }

    #[test]
    fn analytic_two_and_four_label_windows_use_their_valid_denominators() {
        let mut measurements =
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
        measurements
            .record(0, &[0.0], false)
            .expect("record succeeds");
        measurements
            .record(0, &[2.0], true)
            .expect("record succeeds");
        for _ in 0..3 {
            measurements
                .record(0, &[1.0], false)
                .expect("record succeeds");
        }
        measurements
            .record(0, &[1.0], true)
            .expect("record succeeds");
        let values = measurements
            .finish(0)
            .expect("finish succeeds")
            .values()
            .clone();
        assert_eq!(values["windows"], 2.0);
        assert_eq!(values["decisions"], 6.0);
        assert_eq!(values["first_differences"], 4.0);
        assert_eq!(values["third_differences"], 1.0);
        assert_eq!(values["mean_abs_first_difference"], 0.5);
        assert_eq!(values["mean_abs_third_difference"], 0.0);
        assert!((values["spectral_sm"] - 1.0 / 6.0).abs() < 1e-12);
        assert!(!values.contains_key("saturation_fraction"));
    }

    #[test]
    fn collection_error_discards_measurements_and_preserves_original_error() {
        struct FailingEnv {
            reset_fails: bool,
        }
        impl DiscreteEnv for FailingEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                if self.reset_fails {
                    Err(crate::OniroError::Busy)
                } else {
                    Ok(vec![0.0])
                }
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                Err(crate::OniroError::Busy)
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig::default();
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let mut observation = vec![0.0];
        let mut episode = agent.begin_episode();
        let mut steps = 0;
        let mut rng = StdRng::seed_from_u64(7);
        assert!(matches!(
            agent.advance_one(
                &mut FailingEnv { reset_fails: false },
                &mut observation,
                &mut episode,
                &mut steps,
                &mut rng,
                2,
            ),
            Err(crate::OniroError::Busy)
        ));
        assert!(agent.action_measurements.is_none());
        assert_eq!(steps, 0);

        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        assert!(matches!(
            agent.collect_round(&mut FailingEnv { reset_fails: true }, 1, &mut rng),
            Err(crate::OniroError::Busy)
        ));
        assert!(agent.action_measurements.is_none());
    }

    #[test]
    fn scalar_explicit_reset_splits_the_previous_partial_window() {
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig::default();
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
        let mut measurements =
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
        measurements
            .record(0, &[3.0], false)
            .expect("record succeeds");
        agent.action_measurements = Some(measurements);
        let mut env = TwoStepEnv {
            actions: Vec::new(),
        };
        agent
            .collect_round(&mut env, 1, &mut StdRng::seed_from_u64(13))
            .expect("collect_round succeeds");
        let values = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(0)
            .expect("finish succeeds")
            .values()
            .clone();
        assert_eq!(values["decisions"], 3.0);
        assert_eq!(values["windows"], 2.0);
        assert_eq!(values["first_differences"], 1.0);
        assert_eq!(agent.replay.len(), 1);
        assert!(agent.replay[0].terminated);
    }

    #[test]
    fn enabled_collection_preserves_actions_replay_recurrence_update_and_rng() {
        use rand::RngExt;

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig {
            wm_steps_per_round: 0,
            pretrain_wm_steps: 0,
            ac_steps_per_round: 1,
            imag_batch: 1,
            imag_horizon: 1,
            world_model: WorldModelConfig {
                batch_size: 1,
                window: 2,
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

        let run = |enabled: bool| {
            device.seed(config.seed);
            let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
            if enabled {
                agent.action_measurements = Some(
                    ActionMeasurements::try_new(1, None)
                        .expect("ActionMeasurements::try_new succeeds"),
                );
            }
            let mut env = TwoStepEnv {
                actions: Vec::new(),
            };
            let mut observation = env.reset().expect("reset succeeds");
            let mut episode = agent.begin_episode();
            let mut steps = 0;
            let mut rng = StdRng::seed_from_u64(79);
            let mut recurrent = Vec::new();
            for _ in 0..2 {
                agent
                    .advance_one(
                        &mut env,
                        &mut observation,
                        &mut episode,
                        &mut steps,
                        &mut rng,
                        8,
                    )
                    .expect("advance_one succeeds");
                recurrent.extend(
                    episode
                        .clone()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("recurrent export"),
                );
            }
            let round = agent.update_round(&mut rng).expect("update_round succeeds");
            let rng_next = rng.random::<u64>();
            let metrics = agent.action_measurements.take().map(|measurement| {
                measurement
                    .finish(0)
                    .expect("finish succeeds")
                    .values()
                    .clone()
            });
            (
                env.actions,
                agent.replay,
                recurrent,
                round,
                agent.round_metrics,
                rng_next,
                metrics,
            )
        };

        let measured = run(true);
        let plain = run(false);
        assert_eq!(measured.0, plain.0);
        assert_eq!(measured.2, plain.2);
        assert_eq!(measured.3, plain.3);
        assert_eq!(measured.4, plain.4);
        assert_eq!(measured.5, plain.5);
        assert!(plain.6.is_none());
        assert_eq!(measured.1.len(), plain.1.len());
        for (left, right) in measured.1.iter().zip(&plain.1) {
            assert_eq!(left.observations, right.observations);
            assert_eq!(left.actions, right.actions);
            assert_eq!(left.rewards, right.rewards);
            assert_eq!(left.len, right.len);
            assert_eq!(left.terminated, right.terminated);
        }
        assert_eq!(measured.6.expect("6 is present")["decisions"], 2.0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests vector sweep overshoot, replay eviction, and action metrics"
    )]
    fn vector_sweeps_measure_overshoot_and_replay_eviction_tails() {
        use crate::round_loop::LaneSet;
        use crate::toolkit::lanes::Lanes;
        use std::cell::RefCell;
        use std::rc::Rc;

        struct LaneEnv {
            id: usize,
            steps: usize,
            actions: Rc<RefCell<Vec<(usize, usize)>>>,
        }
        impl DiscreteEnv for LaneEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                4
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.steps = 0;
                Ok(vec![self.id as f32])
            }
            fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
                self.actions.borrow_mut().push((self.id, action));
                self.steps += 1;
                Ok(EnvStep {
                    observation: vec![(self.id * 7 + self.steps) as f32],
                    reward: 1.0,
                    terminated: self.id == 0 && self.steps == 2,
                    truncated: self.id == 1 && self.steps == 2,
                })
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig {
            world_model: WorldModelConfig {
                reinforce: ReinforceConfig {
                    max_episode_steps: 4,
                    ..ReinforceConfig::default()
                },
                ..WorldModelConfig::default()
            },
            replay_capacity_episodes: Some(3),
            ..DreamerConfig::default()
        };
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 4, 1.0, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(3, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let actions = Rc::new(RefCell::new(Vec::new()));
        let envs = (0..3)
            .map(|id| LaneEnv {
                id,
                steps: 0,
                actions: actions.clone(),
            })
            .collect();
        let mut lanes = Lanes::native(envs, None).expect("Lanes::native succeeds");
        let rebuild = |_seed: u64| -> crate::Result<Lanes<Discrete>> {
            unreachable!("persistent discrete Dreamer lanes must not rebuild")
        };
        let mut lane_set = LaneSet {
            lanes: &mut lanes,
            rebuild: &rebuild,
        };
        let mut rng = StdRng::seed_from_u64(103);
        agent
            .collect_round_vectorized(&mut lane_set, 3, &mut rng)
            .expect("collect_round_vectorized succeeds");

        let executed = actions.borrow().clone();
        assert_eq!(executed.len(), 12, "four full sweeps include every lane");
        assert_eq!(agent.episodes_this_round, 5, "completed sweep overshoots");
        assert_eq!(agent.replay.len(), 3, "FIFO replay cap evicts old episodes");
        assert_eq!(agent.replay.iter().map(|ep| ep.len).sum::<usize>(), 8);
        assert!(
            !agent
                .replay
                .last()
                .expect("a last item is present")
                .terminated,
            "cap stays nonterminal"
        );

        let mut by_lane = [Vec::new(), Vec::new(), Vec::new()];
        for (lane, action) in executed {
            by_lane[lane].push(action as f64);
        }
        assert!(by_lane[2][0..4].windows(2).any(|pair| pair[0] != pair[1]));
        let third =
            (by_lane[2][3] - 3.0 * by_lane[2][2] + 3.0 * by_lane[2][1] - by_lane[2][0]).abs();
        assert_ne!(
            third, 0.0,
            "seed must exercise a nonzero third difference: {by_lane:?}"
        );

        let event = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(0)
            .expect("finish succeeds");
        let values = event.values();
        let windows = [
            &by_lane[0][0..2],
            &by_lane[0][2..4],
            &by_lane[1][0..2],
            &by_lane[1][2..4],
            &by_lane[2][0..4],
        ];
        let first_sum: f64 = windows
            .iter()
            .map(|window| {
                window
                    .windows(2)
                    .map(|pair| (pair[1] - pair[0]).abs())
                    .sum::<f64>()
            })
            .sum();
        let two_spectrum = |window: &[f64]| (window[1] - window[0]).abs() / 4.0;
        let four_spectrum = |window: &[f64]| {
            let x1 = ((window[0] - window[2]).powi(2) + (window[3] - window[1]).powi(2)).sqrt();
            let x2 = (window[0] - window[1] + window[2] - window[3]).abs();
            (x1 + x2) / 12.0
        };
        let spectral = windows[..4]
            .iter()
            .map(|window| two_spectrum(window) * 2.0)
            .sum::<f64>()
            + four_spectrum(windows[4]) * 4.0;
        assert_eq!(values["decisions"], 12.0);
        assert_eq!(values["windows"], 5.0);
        assert_eq!(values["first_differences"], 7.0);
        assert_eq!(values["third_differences"], 1.0);
        assert_eq!(values["mean_abs_first_difference"], first_sum / 7.0);
        assert_eq!(values["mean_abs_third_difference"], third);
        assert!((values["spectral_sm"] - spectral / 12.0).abs() < 1e-12);
        assert_eq!(values["saturation_decisions"], 0.0);
        assert!(!values.contains_key("saturation_fraction"));
    }

    #[test]
    fn vector_masked_reset_error_discards_interval_and_keeps_original_error() {
        use crate::round_loop::LaneSet;
        use crate::toolkit::lanes::Lanes;
        use std::cell::Cell;
        use std::rc::Rc;

        struct CapResetError(Rc<Cell<usize>>);
        impl DiscreteEnv for CapResetError {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                let resets = self.0.get();
                self.0.set(resets + 1);
                if resets > 0 {
                    Err(crate::OniroError::Busy)
                } else {
                    Ok(vec![0.0])
                }
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                Ok(EnvStep {
                    observation: vec![0.0],
                    reward: 0.0,
                    terminated: false,
                    truncated: false,
                })
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig {
            world_model: WorldModelConfig {
                reinforce: ReinforceConfig {
                    max_episode_steps: 1,
                    ..ReinforceConfig::default()
                },
                ..WorldModelConfig::default()
            },
            ..DreamerConfig::default()
        };
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let resets = Rc::new(Cell::new(0));
        let mut lanes =
            Lanes::<Discrete>::native(vec![CapResetError(resets)], None).expect("native succeeds");
        let rebuild = |_seed: u64| -> crate::Result<Lanes<Discrete>> { unreachable!() };
        let mut lane_set = LaneSet {
            lanes: &mut lanes,
            rebuild: &rebuild,
        };
        assert!(matches!(
            agent.collect_round_vectorized(&mut lane_set, 1, &mut StdRng::seed_from_u64(11)),
            Err(crate::OniroError::Busy)
        ));
        assert!(agent.action_measurements.is_none());
    }

    #[test]
    fn vector_too_small_measurement_is_refused_before_reset_all() {
        use crate::round_loop::LaneSet;
        use crate::toolkit::lanes::Lanes;
        use std::cell::Cell;
        use std::rc::Rc;

        struct ResetCounter(Rc<Cell<usize>>);
        impl DiscreteEnv for ResetCounter {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.0.set(self.0.get() + 1);
                Ok(vec![0.0])
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                panic!("lane capacity validation must precede reset and step")
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig::default();
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let resets = Rc::new(Cell::new(0));
        let mut lanes = Lanes::<Discrete>::native(
            vec![ResetCounter(resets.clone()), ResetCounter(resets.clone())],
            None,
        )
        .expect("native succeeds");
        let rebuild = |_seed: u64| -> crate::Result<Lanes<Discrete>> { unreachable!() };
        let mut lane_set = LaneSet {
            lanes: &mut lanes,
            rebuild: &rebuild,
        };
        assert!(
            agent
                .collect_round_vectorized(&mut lane_set, 1, &mut StdRng::seed_from_u64(17),)
                .is_err()
        );
        assert_eq!(resets.get(), 0);
        assert!(agent.action_measurements.is_none());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "compares measured and plain cold-start replay and action metrics"
    )]
    fn cold_start_measures_snapshots_curriculum_evictions_and_first_online_round_once() {
        use rand::RngExt;
        use std::cell::RefCell;
        use std::rc::Rc;

        struct StageEnv {
            step: usize,
            actions: Rc<RefCell<Vec<usize>>>,
        }
        impl DiscreteEnv for StageEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.step = 0;
                Ok(vec![0.0])
            }
            fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
                self.actions.borrow_mut().push(action);
                self.step += 1;
                Ok(EnvStep {
                    observation: vec![self.step as f32],
                    reward: 1.0,
                    terminated: self.step == 2,
                    truncated: false,
                })
            }
        }

        let _guard = crate::test_rng_guard();
        let config = DreamerConfig {
            seed: 131,
            wm_steps_per_round: 0,
            pretrain_wm_steps: 1,
            ac_steps_per_round: 1,
            imag_batch: 1,
            imag_horizon: 1,
            replay_capacity_episodes: Some(1),
            world_model: WorldModelConfig {
                snapshot_count: 2,
                episodes_per_snapshot: 2,
                batch_size: 1,
                window: 2,
                reinforce: ReinforceConfig {
                    seed: 131,
                    iterations: 2,
                    episodes_per_update: 1,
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
        let device = backend::device();
        let run = |enabled: bool| {
            let actions = Rc::new(RefCell::new(Vec::new()));
            let make_env = |_seed| {
                Ok(StageEnv {
                    step: 0,
                    actions: actions.clone(),
                })
            };
            let mut measurements = enabled.then(|| {
                ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds")
            });
            let snapshots = reinforce::collect_policy_snapshots_admitted::<StageEnv, _>(
                &config.world_model.reinforce,
                config.world_model.snapshot_count,
                &make_env,
                measurements.as_mut(),
            )
            .expect("collect_policy_snapshots_admitted succeeds");
            // Match entry order: reset Burn's init stream after snapshot training, then construct
            // Dreamer, move the accumulator across that boundary, and bootstrap on the caller RNG.
            device.seed(config.seed);
            let mut dreamer = Dreamer::new(&config, 1, 2, 1.0, &device);
            dreamer.action_measurements = measurements.take();
            let mut bootstrap_env = make_env(config.seed).expect("make_env succeeds");
            let mut rng = StdRng::seed_from_u64(config.seed);
            dreamer
                .bootstrap(&snapshots, &mut bootstrap_env, &mut rng)
                .expect("bootstrap succeeds");
            let after_bootstrap = dreamer.replay.len();
            dreamer
                .collect_round(&mut bootstrap_env, 1, &mut rng)
                .expect("collect_round succeeds");
            let actor_loss = dreamer
                .update_round(&mut rng)
                .expect("update_round succeeds");
            let next_rng = rng.random::<u64>();
            (
                actions.borrow().clone(),
                dreamer.replay.clone(),
                after_bootstrap,
                actor_loss,
                dreamer.round_metrics.clone(),
                next_rng,
                dreamer.action_measurements.take().map(|measurements| {
                    measurements
                        .finish(0)
                        .expect("finish succeeds")
                        .values()
                        .clone()
                }),
            )
        };

        let measured = run(true);
        let plain = run(false);
        assert_eq!(measured.0, plain.0);
        assert_eq!(
            measured.2, 1,
            "curriculum replay cap evicts executed episodes"
        );
        assert_eq!(measured.3, plain.3);
        assert_eq!(measured.4, plain.4);
        assert_eq!(measured.5, plain.5);
        assert!(plain.6.is_none());
        assert_eq!(measured.1.len(), 1);
        assert_eq!(plain.1.len(), 1);
        for (left, right) in measured.1.iter().zip(&plain.1) {
            assert_eq!(left.observations, right.observations);
            assert_eq!(left.actions, right.actions);
            assert_eq!(left.rewards, right.rewards);
            assert_eq!(left.len, right.len);
            assert_eq!(left.terminated, right.terminated);
        }
        let values = measured.6.expect("6 is present");
        assert_eq!(values["decisions"], 14.0);
        assert_eq!(values["windows"], 7.0);
    }

    #[test]
    fn bootstrap_pretraining_error_discards_owned_interval_with_original_phase() {
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig {
            pretrain_wm_steps: 1,
            ac_steps_per_round: 0,
            world_model: WorldModelConfig {
                batch_size: 1,
                window: 1,
                ..WorldModelConfig::default()
            },
            ..DreamerConfig::default()
        };
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
        let mut measurements =
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
        measurements
            .record(0, &[1.0], false)
            .expect("record succeeds");
        agent.action_measurements = Some(measurements);
        let mut env = TwoStepEnv {
            actions: Vec::new(),
        };

        let error = agent
            .bootstrap(&[], &mut env, &mut StdRng::seed_from_u64(19))
            .expect_err("pretraining without curriculum replay must fail");
        assert_eq!(error.phase(), Some(crate::TrainerPhase::UpdateWorldModel));
        assert!(agent.action_measurements.is_none());
    }

    #[test]
    fn bootstrap_curriculum_error_discards_interval_and_preserves_collect_phase() {
        struct GoodEnv(usize);
        impl DiscreteEnv for GoodEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.0 = 0;
                Ok(vec![0.0])
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                self.0 += 1;
                Ok(EnvStep {
                    observation: vec![0.0],
                    reward: 1.0,
                    terminated: true,
                    truncated: false,
                })
            }
        }
        struct FailingEnv;
        impl DiscreteEnv for FailingEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                Ok(vec![0.0])
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                Err(crate::OniroError::Component(
                    "synthetic curriculum step failure".to_string(),
                ))
            }
        }

        let _guard = crate::test_rng_guard();
        let train = ReinforceConfig {
            seed: 29,
            iterations: 1,
            episodes_per_update: 1,
            max_episode_steps: 1,
            ..ReinforceConfig::default()
        };
        let make_good_env = |_seed| Ok(GoodEnv(0));
        let snapshots = reinforce::collect_policy_snapshots_admitted::<GoodEnv, _>(
            &train,
            1,
            &make_good_env,
            None,
        )
        .expect("collect_policy_snapshots_admitted succeeds");
        let device = backend::device();
        let config = DreamerConfig {
            pretrain_wm_steps: 1,
            world_model: WorldModelConfig {
                episodes_per_snapshot: 1,
                reinforce: train,
                ..WorldModelConfig::default()
            },
            ..DreamerConfig::default()
        };
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
        let mut measurements =
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
        measurements
            .record(0, &[1.0], false)
            .expect("record succeeds");
        agent.action_measurements = Some(measurements);

        let error = agent
            .bootstrap(&snapshots, &mut FailingEnv, &mut StdRng::seed_from_u64(31))
            .expect_err("failed curriculum collection must abort bootstrap");
        assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
        assert!(
            error
                .to_string()
                .contains("synthetic curriculum step failure")
        );
        assert!(agent.action_measurements.is_none());
        assert!(
            agent.replay.is_empty(),
            "failed curriculum does not commit replay"
        );
    }

    /// A policy that cannot act ends the round, so a reused agent must not keep the half-filled
    /// measurement window. A NaN observation is the input that reaches a failing `act`.
    #[test]
    fn a_failed_act_discards_the_measurement_on_both_collection_paths() {
        use crate::round_loop::LaneSet;
        use crate::toolkit::lanes::Lanes;

        struct NanEnv;
        impl DiscreteEnv for NanEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                Ok(vec![f32::NAN])
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                unreachable!("a policy that cannot act never steps the env")
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = DreamerConfig::default();
        device.seed(config.seed);
        let mut agent = Dreamer::new(&config, 1, 2, 1.0, &device);
        let mut rng = StdRng::seed_from_u64(13);

        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let mut observation = vec![f32::NAN];
        let mut episode = agent.begin_episode();
        let mut steps = 0;
        let error = agent
            .advance_one(
                &mut NanEnv,
                &mut observation,
                &mut episode,
                &mut steps,
                &mut rng,
                2,
            )
            .expect_err("advance_one is refused");
        assert!(error.to_string().contains("Dreamer"), "{error}");
        assert!(agent.action_measurements.is_none());

        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let mut lanes = Lanes::<Discrete>::native(vec![NanEnv], None).expect("native succeeds");
        let rebuild = |_seed: u64| -> crate::Result<Lanes<Discrete>> { unreachable!() };
        let mut lane_set = LaneSet {
            lanes: &mut lanes,
            rebuild: &rebuild,
        };
        let error = agent
            .collect_round_vectorized(&mut lane_set, 1, &mut rng)
            .expect_err("collect_round_vectorized is refused");
        assert!(error.to_string().contains("Dreamer"), "{error}");
        assert!(agent.action_measurements.is_none());
    }
}
