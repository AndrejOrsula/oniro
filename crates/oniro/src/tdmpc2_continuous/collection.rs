//! Continuous TD-MPC2 **collection**: rollout, exploratory/vectorized episode collection, and the
//! random-action prefill.
//!
//! The parent keeps construction, the update rule, evaluation, the `RoundUpdate`/`RoundLoop` trait
//! impls (which mix collection and evaluation entry points and cannot be split), the run driver,
//! the browser stepper and the registry mapping; this module keeps the bodies that turn env steps
//! into stored [`EpisodeData`] — the stored-episode contract's one home.

use rand::RngExt;
use rand::rngs::StdRng;

use crate::space::Continuous;
use crate::toolkit::env::ContinuousEnv;
use crate::toolkit::lanes::{Lanes, SweepRow};
use crate::toolkit::replay::EpisodeData;

use super::TdMpc2Continuous;
use crate::toolkit::{replay, transitions};
use std::mem;

impl TdMpc2Continuous {
    /// Roll one step-capped episode, choosing each action via `pick`, and return
    /// it as an [`EpisodeData`] with rewards already scaled by `reward_scale`.
    /// Shared by exploratory collection and random prefill so the stored-episode
    /// contract (obs/act layout, terminated-vs-truncated bookkeeping, reward
    /// scaling) lives in exactly one place.
    fn rollout<E, F>(
        &mut self,
        env: &mut E,
        rng: &mut StdRng,
        mut pick: F,
    ) -> crate::Result<EpisodeData>
    where
        E: ContinuousEnv,
        F: FnMut(&Self, &[f32], &mut StdRng) -> crate::Result<Vec<f32>>,
    {
        let result = (|| {
            if let Some(measurements) = &mut self.action_measurements {
                measurements.flush_lane(0)?;
            }
            let mut obs = env.reset()?;
            let mut observations = Vec::new();
            let mut actions = Vec::new();
            let mut rewards = Vec::new();
            let mut len = 0;
            let mut terminated = false;
            for _ in 0..self.config.max_episode_steps {
                let action = pick(self, &obs, rng)?;
                observations.extend_from_slice(&obs);
                actions.extend_from_slice(&action);
                let step = env.step(&action)?;
                transitions::count(1);
                let boundary =
                    step.terminated || step.truncated || len + 1 >= self.config.max_episode_steps;
                if let Some(measurements) = &mut self.action_measurements {
                    measurements.record(0, &action, boundary)?;
                }
                rewards.push(step.reward * self.config.reward_scale);
                len += 1;
                obs = step.observation;
                if step.terminated || step.truncated {
                    terminated = step.terminated;
                    break;
                }
            }
            Ok(EpisodeData {
                observations,
                actions,
                rewards,
                len,
                terminated,
            })
        })();
        if result.is_err() {
            self.action_measurements = None;
        }
        result
    }

    /// Roll one episode into replay. `explore` selects plan-sampled actions;
    /// otherwise plan means.
    pub(super) fn collect_episode<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        explore: bool,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let ep = self.rollout(env, rng, |s, obs, rng| s.act(obs, explore, rng))?;
        replay::push_replay_capped(&mut self.replay, ep, self.config.replay_capacity_episodes);
        Ok(())
    }

    /// Collect `count` episodes from N lanes stepped as one sweep — ONE batched MPPI
    /// plan per step for all N (via [`Self::act_batch`]) then ONE [`Lanes::step_all`] —
    /// pushing each finished (reward-scaled) episode into replay. Lane autoreset is the
    /// substrate's (`SameStep`); the collector's own `max_episode_steps` cap is executed as ONE
    /// masked reset after the sweep's bookkeeping.
    ///
    /// SWEEP COMPLETION: a batched sweep cannot skip lanes, so the count is checked after the
    /// sweep and the overshoot episodes are kept; any lane's still-in-progress episode is dropped.
    pub(super) fn collect_episodes_vectorized(
        &mut self,
        lanes: &mut Lanes<Continuous>,
        count: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let n = lanes.num_lanes();
        let result = (|| {
            if let Some(measurements) = &mut self.action_measurements {
                // Validates the configured lane capacity before reset_all can touch an environment.
                for lane in 0..n {
                    measurements.flush_lane(lane)?;
                }
            }
            let empty = || EpisodeData {
                observations: Vec::new(),
                actions: Vec::new(),
                rewards: Vec::new(),
                len: 0,
                terminated: false,
            };
            let mut obs: Vec<Vec<f32>> = lanes.reset_all()?;
            let mut cur: Vec<EpisodeData> = (0..n).map(|_| empty()).collect();
            let mut steps = vec![0usize; n];
            let mut collected = 0usize;
            while collected < count {
                let actions = self.act_batch(&obs, true, rng)?;
                let rows = lanes.step_all(&actions)?;
                // Only the lanes the COLLECTOR's cap cut are reset here; a lane the env itself
                // finished was already reset inside the sweep.
                let mut cap_reset = vec![false; n];
                for (i, row) in rows.into_iter().enumerate() {
                    let SweepRow {
                        next_observation,
                        reward,
                        terminated,
                        truncated,
                        ..
                    } = row;
                    cur[i].observations.extend_from_slice(&obs[i]);
                    cur[i].actions.extend_from_slice(&actions[i]);
                    // The stored reward is PRE-SCALED, as it always has been (the replay holds
                    // reward_scale-multiplied rewards for this family).
                    cur[i].rewards.push(reward * self.config.reward_scale);
                    cur[i].len += 1;
                    steps[i] += 1;
                    let capped = steps[i] >= self.config.max_episode_steps;
                    if let Some(measurements) = &mut self.action_measurements {
                        measurements.record(i, &actions[i], terminated || truncated || capped)?;
                    }
                    if terminated || truncated || capped {
                        cur[i].terminated = terminated;
                        replay::push_replay_capped(
                            &mut self.replay,
                            mem::replace(&mut cur[i], empty()),
                            self.config.replay_capacity_episodes,
                        );
                        collected += 1;
                        steps[i] = 0;
                        cap_reset[i] = !terminated && !truncated;
                    }
                    obs[i] = next_observation;
                }
                for (i, observation) in lanes.reset_masked(&cap_reset)?.into_iter().enumerate() {
                    if let Some(observation) = observation {
                        obs[i] = observation;
                    }
                }
            }
            if let Some(measurements) = &mut self.action_measurements {
                for lane in 0..n {
                    measurements.flush_lane(lane)?;
                }
            }
            Ok(())
        })();
        if result.is_err() {
            self.action_measurements = None;
        }
        result
    }

    /// Seed replay with uniform-random-action episodes.
    pub(super) fn prefill<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        rng: &mut StdRng,
        episodes: usize,
    ) -> crate::Result<()> {
        for _ in 0..episodes {
            let ep = self.rollout(env, rng, |s, _obs, rng| {
                Ok({
                    (0..s.act_dim)
                        .map(|k| {
                            let (lo, hi) = (s.model.action_low()[k], s.model.action_high()[k]);
                            // `ContinuousEnv` permits a zero-width (fixed) actuator
                            // dim; `random_range` panics on an empty range, so pin
                            // it to the bound.
                            if hi > lo {
                                rng.random_range(lo..hi)
                            } else {
                                lo
                            }
                        })
                        .collect()
                })
            })?;
            replay::push_replay_capped(&mut self.replay, ep, self.config.replay_capacity_episodes);
        }
        Ok(())
    }
}

pub(super) struct TransitionHost {
    pub(super) obs: Vec<f32>,      // [batch * obs_dim]
    pub(super) act: Vec<f32>,      // [batch * act_dim]
    pub(super) reward: Vec<f32>,   // [batch]
    pub(super) done: Vec<f32>,     // [batch]
    pub(super) next_obs: Vec<f32>, // [batch * obs_dim]
    pub(super) cmask: Vec<f32>,    // [batch] — 0 when no true next obs is stored
}

/// Sample a batch of random transitions from replay (uniform over episodes,
/// then uniform over steps — the discrete agent's default). At an episode's
/// final stored step the next-obs placeholder is the current obs, excluded from
/// the consistency term via `cmask` (a TERMINATED boundary also zeroes the TD
/// bootstrap through `done`; a TRUNCATED one keeps bootstrapping from it — the
/// same deliberate approximation the discrete sampler documents).
pub(super) fn sample_transitions(
    replay: &[EpisodeData],
    batch: usize,
    obs_dim: usize,
    act_dim: usize,
    rng: &mut StdRng,
) -> TransitionHost {
    let mut t = TransitionHost {
        obs: vec![0.0; batch * obs_dim],
        act: vec![0.0; batch * act_dim],
        reward: vec![0.0; batch],
        done: vec![0.0; batch],
        next_obs: vec![0.0; batch * obs_dim],
        cmask: vec![0.0; batch],
    };
    for b in 0..batch {
        let ep = &replay[rng.random_range(0..replay.len())];
        let g = rng.random_range(0..ep.len);
        t.obs[b * obs_dim..(b + 1) * obs_dim]
            .copy_from_slice(&ep.observations[g * obs_dim..(g + 1) * obs_dim]);
        t.act[b * act_dim..(b + 1) * act_dim]
            .copy_from_slice(&ep.actions[g * act_dim..(g + 1) * act_dim]);
        t.reward[b] = ep.rewards[g];
        let terminal = g + 1 == ep.len && ep.terminated;
        t.done[b] = if terminal { 1.0 } else { 0.0 };
        if g + 1 < ep.len {
            t.next_obs[b * obs_dim..(b + 1) * obs_dim]
                .copy_from_slice(&ep.observations[(g + 1) * obs_dim..(g + 2) * obs_dim]);
            t.cmask[b] = 1.0;
        } else {
            t.next_obs[b * obs_dim..(b + 1) * obs_dim]
                .copy_from_slice(&ep.observations[g * obs_dim..(g + 1) * obs_dim]);
        }
    }
    t
}

// --- the agent ---------------------------------------------------------------

#[cfg(test)]
mod action_measurement_tests {
    use super::*;
    use crate::tdmpc2_continuous::TdMpc2ContinuousConfig;
    use crate::toolkit::backend;
    use crate::toolkit::env::EnvStep;
    use crate::toolkit::smoothness::ActionMeasurements;
    use rand::SeedableRng;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    type VectorActionLog = Rc<RefCell<Vec<(usize, Vec<f32>)>>>;

    struct LoggedEnv {
        actions: Rc<RefCell<Vec<Vec<f32>>>>,
        resets: Option<Rc<Cell<usize>>>,
        step: usize,
        boundary: usize,
        terminate: bool,
        fail: bool,
    }

    impl ContinuousEnv for LoggedEnv {
        fn obs_dim(&self) -> usize {
            1
        }
        fn act_dim(&self) -> usize {
            2
        }
        fn action_low(&self) -> Vec<f32> {
            vec![-2.0, -1.0]
        }
        fn action_high(&self) -> Vec<f32> {
            vec![4.0, 3.0]
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            if let Some(resets) = &self.resets {
                resets.set(resets.get() + 1);
            }
            self.step = 0;
            Ok(vec![0.0])
        }
        fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
            self.actions.borrow_mut().push(action.to_vec());
            if self.fail {
                return Err(crate::OniroError::Component(
                    "synthetic step failure".into(),
                ));
            }
            self.step += 1;
            Ok(EnvStep {
                observation: vec![self.step as f32],
                reward: 2.0,
                terminated: self.terminate && self.step == self.boundary,
                truncated: !self.terminate && self.step == self.boundary,
            })
        }
    }

    #[must_use]
    fn tiny_agent() -> TdMpc2Continuous {
        let config = TdMpc2ContinuousConfig {
            latent: 8,
            hidden: 16,
            num_q: 1,
            horizon: 2,
            batch_size: 1,
            plan_samples: 2,
            plan_pi_samples: 0,
            plan_elites: 1,
            plan_iters: 1,
            max_episode_steps: 4,
            prefill_episodes: 0,
            ..Default::default()
        };
        let device = backend::device();
        device.seed(config.seed);
        TdMpc2Continuous::new(&config, 1, 2, vec![-2.0, -1.0], vec![4.0, 3.0], &device)
    }

    #[test]
    fn action_measurement_rollout_records_successfully_executed_multidimensional_actions() {
        let _guard = crate::test_rng_guard();
        let mut agent = tiny_agent();
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                .expect("ActionMeasurements::try_new succeeds"),
        );
        let logged = Rc::new(RefCell::new(Vec::new()));
        let mut env = LoggedEnv {
            actions: logged.clone(),
            resets: None,
            step: 0,
            boundary: 4,
            terminate: false,
            fail: false,
        };
        let mut rng = StdRng::seed_from_u64(14);
        let trace = [[-2.0, 3.0], [0.0, 1.0], [2.0, 3.0], [0.0, 1.0]];
        let mut index = 0;
        let episode = agent
            .rollout(&mut env, &mut rng, |_agent, _obs, _rng| {
                Ok({
                    let action = trace[index].to_vec();
                    index += 1;
                    action
                })
            })
            .expect("rollout succeeds");
        assert_eq!(episode.len, 4);
        assert_eq!(episode.observations, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(
            episode.actions,
            trace.into_iter().flatten().collect::<Vec<_>>()
        );
        assert_eq!(episode.rewards, vec![2.0; 4]);
        assert!(!episode.terminated);
        assert_eq!(*logged.borrow(), trace);

        let event = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(0)
            .expect("finish succeeds");
        let values = event.values();
        assert_eq!(values["windows"], 1.0);
        assert_eq!(values["decisions"], 4.0);
        assert_eq!(values["dimension.0.spectral_sm"], 1.0 / 3.0);
        assert_eq!(values["dimension.0.mean_abs_first_difference"], 2.0);
        assert_eq!(values["dimension.0.mean_abs_third_difference"], 4.0);
        assert_eq!(values["dimension.0.saturation_fraction"], 0.25);
        assert_eq!(values["dimension.1.spectral_sm"], 1.0 / 3.0);
        assert_eq!(values["dimension.1.mean_abs_first_difference"], 2.0);
        assert_eq!(values["dimension.1.mean_abs_third_difference"], 8.0);
        assert_eq!(values["dimension.1.saturation_fraction"], 0.5);
    }

    #[test]
    fn action_measurement_scalar_episode_cuts_do_not_bridge_and_keep_termination_flags() {
        let _guard = crate::test_rng_guard();
        let mut agent = tiny_agent();
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                .expect("ActionMeasurements::try_new succeeds"),
        );
        let logged = Rc::new(RefCell::new(Vec::new()));
        let mut rng = StdRng::seed_from_u64(15);
        for (boundary, terminate, expected_len, expected_terminated) in [
            (2, true, 2, true),
            (2, false, 2, false),
            (usize::MAX, false, 4, false),
        ] {
            let mut env = LoggedEnv {
                actions: logged.clone(),
                resets: None,
                step: 0,
                boundary,
                terminate,
                fail: false,
            };
            let mut index = 0;
            let episode = agent
                .rollout(&mut env, &mut rng, |_agent, _obs, _rng| {
                    Ok({
                        let action = [index as f32, 0.5].to_vec();
                        index += 1;
                        action
                    })
                })
                .expect("rollout succeeds");
            assert_eq!(episode.len, expected_len);
            assert_eq!(episode.terminated, expected_terminated);
        }
        let event = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(2)
            .expect("finish succeeds");
        assert_eq!(event.values()["windows"], 3.0);
        assert_eq!(event.values()["decisions"], 8.0);
        assert_eq!(logged.borrow().len(), 8);
    }

    #[test]
    fn action_measurement_random_prefill_matches_replay_actions_and_rng() {
        let _guard = crate::test_rng_guard();
        let mut measured = tiny_agent();
        let mut plain = tiny_agent();
        measured.action_measurements = Some(
            ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                .expect("ActionMeasurements::try_new succeeds"),
        );
        let measured_actions = Rc::new(RefCell::new(Vec::new()));
        let plain_actions = Rc::new(RefCell::new(Vec::new()));
        let mut measured_env = LoggedEnv {
            actions: measured_actions.clone(),
            resets: None,
            step: 0,
            boundary: 4,
            terminate: false,
            fail: false,
        };
        let mut plain_env = LoggedEnv {
            actions: plain_actions,
            resets: None,
            step: 0,
            boundary: 4,
            terminate: false,
            fail: false,
        };
        let mut measured_rng = StdRng::seed_from_u64(16);
        let mut plain_rng = StdRng::seed_from_u64(16);
        measured
            .prefill(&mut measured_env, &mut measured_rng, 2)
            .expect("prefill succeeds");
        plain
            .prefill(&mut plain_env, &mut plain_rng, 2)
            .expect("prefill succeeds");
        let expected_actions: Vec<f32> = measured_actions
            .borrow()
            .iter()
            .flatten()
            .copied()
            .collect();
        assert_eq!(expected_actions.len(), 16);
        assert_eq!(measured.replay.len(), 2);
        assert_eq!(plain.replay.len(), 2);
        for (actual, baseline) in measured.replay.iter().zip(&plain.replay) {
            assert_eq!(actual.observations, baseline.observations);
            assert_eq!(actual.actions, baseline.actions);
            assert_eq!(actual.rewards, baseline.rewards);
            assert_eq!(actual.len, baseline.len);
            assert_eq!(actual.terminated, baseline.terminated);
        }
        assert_eq!(
            measured
                .replay
                .iter()
                .flat_map(|ep| &ep.actions)
                .copied()
                .collect::<Vec<_>>(),
            expected_actions
        );
        let event = measured
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(0)
            .expect("finish succeeds");
        assert_eq!(event.values()["decisions"], 8.0);
        assert_eq!(event.values()["windows"], 2.0);
        assert_eq!(measured_rng.random::<u64>(), plain_rng.random::<u64>());
    }

    struct VectorLoggedEnv {
        lane: usize,
        log: VectorActionLog,
        resets: Rc<Cell<usize>>,
        step: usize,
        boundary: Option<usize>,
        fail: bool,
    }

    impl ContinuousEnv for VectorLoggedEnv {
        fn obs_dim(&self) -> usize {
            1
        }
        fn act_dim(&self) -> usize {
            2
        }
        fn action_low(&self) -> Vec<f32> {
            vec![-2.0, -1.0]
        }
        fn action_high(&self) -> Vec<f32> {
            vec![4.0, 3.0]
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            self.resets.set(self.resets.get() + 1);
            self.step = 0;
            Ok(vec![self.lane as f32])
        }
        fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
            self.log.borrow_mut().push((self.lane, action.to_vec()));
            if self.fail {
                return Err(crate::OniroError::Component(
                    "synthetic vector step failure".into(),
                ));
            }
            self.step += 1;
            Ok(EnvStep {
                observation: vec![self.lane as f32 + self.step as f32],
                reward: 1.5,
                terminated: self.boundary == Some(self.step),
                truncated: false,
            })
        }
    }

    #[must_use]
    fn vector_env(
        lane_count: usize,
        log: &VectorActionLog,
        resets: &Rc<Cell<usize>>,
        boundary: &[Option<usize>],
        fail_lane: Option<usize>,
    ) -> Lanes<Continuous> {
        let envs = (0..lane_count)
            .map(|lane| VectorLoggedEnv {
                lane,
                log: log.clone(),
                resets: resets.clone(),
                step: 0,
                boundary: boundary[lane],
                fail: fail_lane == Some(lane),
            })
            .collect();
        Lanes::<Continuous>::native(envs, None).expect("native succeeds")
    }

    #[test]
    fn action_measurement_vector_counts_overshoot_and_dropped_replay_tail() {
        let _guard = crate::test_rng_guard();
        let mut agent = tiny_agent();
        agent.config.max_episode_steps = 3;
        agent.action_measurements = Some(
            ActionMeasurements::try_new(3, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                .expect("ActionMeasurements::try_new succeeds"),
        );
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut lanes = vector_env(
            3,
            &log,
            &Rc::new(Cell::new(0)),
            &[Some(1), Some(1), None],
            None,
        );
        let mut rng = StdRng::seed_from_u64(81);
        agent
            .collect_episodes_vectorized(&mut lanes, 1, &mut rng)
            .expect("collect_episodes_vectorized succeeds");

        let actions = log.borrow();
        assert_eq!(
            actions.len(),
            3,
            "the complete successful sweep is observed"
        );
        assert_eq!(
            actions.iter().map(|(lane, _)| *lane).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            agent.replay.len(),
            2,
            "the finished overshoot episode enters replay while the lane-2 tail is dropped"
        );
        assert_eq!(agent.replay[0].len, 1);
        assert_eq!(agent.replay[0].actions, actions[0].1);
        assert_eq!(agent.replay[1].len, 1);
        assert_eq!(agent.replay[1].actions, actions[1].1);
        let event = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(1)
            .expect("finish succeeds");
        assert_eq!(event.values()["decisions"], 3.0);
        assert_eq!(event.values()["windows"], 3.0);
        assert_eq!(event.values()["spectral_decisions"], 0.0);
        assert_eq!(event.values()["first_differences"], 0.0);
        assert_eq!(event.values()["third_differences"], 0.0);
    }

    #[test]
    fn action_measurement_zero_episode_vector_collection_flushes_without_stepping() {
        let _guard = crate::test_rng_guard();
        let mut agent = tiny_agent();
        agent.action_measurements = Some(
            ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                .expect("ActionMeasurements::try_new succeeds"),
        );
        let log = Rc::new(RefCell::new(Vec::new()));
        let resets = Rc::new(Cell::new(0));
        let mut lanes = vector_env(2, &log, &resets, &[None, None], None);
        let mut rng = StdRng::seed_from_u64(84);
        agent
            .collect_episodes_vectorized(&mut lanes, 0, &mut rng)
            .expect("collect_episodes_vectorized succeeds");
        assert_eq!(
            resets.get(),
            2,
            "the existing reset_all behavior is preserved"
        );
        assert!(log.borrow().is_empty());
        assert!(agent.replay.is_empty());
        let event = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(0)
            .expect("finish succeeds");
        assert_eq!(event.values()["decisions"], 0.0);
        assert_eq!(event.values()["windows"], 0.0);
        assert_eq!(event.values()["spectral_decisions"], 0.0);
    }

    #[test]
    fn action_measurement_vector_refuses_small_pool_before_reset_and_discards_failed_interval() {
        let _guard = crate::test_rng_guard();
        let mut agent = tiny_agent();
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                .expect("ActionMeasurements::try_new succeeds"),
        );
        let resets = Rc::new(Cell::new(0));
        let mut lanes = vector_env(
            2,
            &Rc::new(RefCell::new(Vec::new())),
            &resets,
            &[None, None],
            None,
        );
        let mut rng = StdRng::seed_from_u64(82);
        assert!(
            agent
                .collect_episodes_vectorized(&mut lanes, 1, &mut rng)
                .is_err()
        );
        assert_eq!(resets.get(), 0, "capacity refusal precedes reset_all");
        assert!(agent.action_measurements.is_none());

        agent.action_measurements = Some(
            ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                .expect("ActionMeasurements::try_new succeeds"),
        );
        let mut failing = vector_env(
            2,
            &Rc::new(RefCell::new(Vec::new())),
            &Rc::new(Cell::new(0)),
            &[None, None],
            Some(1),
        );
        let error = agent
            .collect_episodes_vectorized(&mut failing, 1, &mut rng)
            .expect_err("collect_episodes_vectorized is refused");
        assert!(error.to_string().contains("synthetic vector step failure"));
        assert!(
            agent.action_measurements.is_none(),
            "failed sweep invalidates the interval"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks vector measurement counts against logged lane windows"
    )]
    fn action_measurement_vector_keeps_replay_and_learner_outputs_identical() {
        let _guard = crate::test_rng_guard();
        let bounds = [(-2.0, 4.0), (-1.0, 3.0)];
        // Run each pipeline to completion before reseeding. Burn parameters can materialize
        // lazily on their first forward, so two live agents would share one global init stream.
        let run = |measure: bool| {
            let mut agent = tiny_agent();
            agent.config.max_episode_steps = 4;
            if measure {
                agent.action_measurements = Some(
                    ActionMeasurements::try_new(2, Some(&bounds))
                        .expect("ActionMeasurements::try_new succeeds"),
                );
            }
            let log = Rc::new(RefCell::new(Vec::new()));
            let mut lanes = vector_env(2, &log, &Rc::new(Cell::new(0)), &[Some(2), None], None);
            let mut rng = StdRng::seed_from_u64(17);
            agent
                .collect_episodes_vectorized(&mut lanes, 1, &mut rng)
                .expect("collect_episodes_vectorized succeeds");
            agent
                .collect_episodes_vectorized(&mut lanes, 3, &mut rng)
                .expect("collect_episodes_vectorized succeeds");
            let loss = agent.update(&mut rng).expect("test tensor read succeeds");
            let next_rng = rng.random::<u64>();
            let event = agent
                .action_measurements
                .take()
                .map(|measurements| measurements.finish(1).expect("finish succeeds"));
            let logged_actions = log.borrow().clone();
            (logged_actions, agent.replay.clone(), loss, next_rng, event)
        };
        let (measured_log, measured_replay, measured_loss, measured_rng, event) = run(true);
        let (plain_log, plain_replay, plain_loss, plain_rng, no_event) = run(false);
        assert_eq!(measured_log, plain_log);
        assert_eq!(measured_replay.len(), plain_replay.len());
        for (actual, baseline) in measured_replay.iter().zip(&plain_replay) {
            assert_eq!(actual.observations, baseline.observations);
            assert_eq!(actual.actions, baseline.actions);
            assert_eq!(actual.rewards, baseline.rewards);
            assert_eq!(actual.len, baseline.len);
            assert_eq!(actual.terminated, baseline.terminated);
        }
        assert_eq!(measured_loss, plain_loss);
        assert_eq!(measured_rng, plain_rng);
        assert!(no_event.is_none());
        let event = event.expect("event is present");
        assert_eq!(measured_log.len(), 12);
        assert_eq!(measured_replay.len(), 4);
        assert_eq!(event.values()["decisions"], 12.0);
        assert_eq!(event.values()["windows"], 5.0);
        assert_eq!(event.values()["spectral_decisions"], 12.0);
        assert_eq!(event.values()["first_differences"], 7.0);
        assert_eq!(event.values()["third_differences"], 1.0);
        assert_eq!(event.values()["saturation_decisions"], 12.0);

        // Logged env inputs define the five independent windows: lane 0 terminates every two
        // decisions; lane 1 contributes a two-decision dropped tail in call one and a four-step
        // capped episode in call two. These formulas are closed-form N=2/N=4 spectra, not a DFT.
        let lane0: Vec<Vec<f32>> = measured_log
            .iter()
            .filter(|(lane, _)| *lane == 0)
            .map(|(_, action)| action.clone())
            .collect();
        let lane1: Vec<Vec<f32>> = measured_log
            .iter()
            .filter(|(lane, _)| *lane == 1)
            .map(|(_, action)| action.clone())
            .collect();
        assert_eq!(lane0.len(), 6);
        assert_eq!(lane1.len(), 6);
        let windows = [
            lane0[0..2].to_vec(),
            lane0[2..4].to_vec(),
            lane0[4..6].to_vec(),
            lane1[0..2].to_vec(),
            lane1[2..6].to_vec(),
        ];
        for dimension in 0..2 {
            let spectral_weighted = windows
                .iter()
                .map(|window| {
                    analytic_sm_n2_n4(&window.iter().map(|a| a[dimension]).collect::<Vec<_>>())
                        * window.len() as f64
                })
                .sum::<f64>()
                / 12.0;
            let first_total = windows
                .iter()
                .map(|window| {
                    window
                        .windows(2)
                        .map(|pair| {
                            (f64::from(pair[1][dimension]) - f64::from(pair[0][dimension])).abs()
                        })
                        .sum::<f64>()
                })
                .sum::<f64>();
            let third_total = windows
                .iter()
                .filter(|window| window.len() == 4)
                .map(|window| {
                    (f64::from(window[3][dimension]) - 3.0 * f64::from(window[2][dimension])
                        + 3.0 * f64::from(window[1][dimension])
                        - f64::from(window[0][dimension]))
                    .abs()
                })
                .sum::<f64>();
            let saturated = windows
                .iter()
                .flatten()
                .filter(|action| {
                    action[dimension] == bounds[dimension].0
                        || action[dimension] == bounds[dimension].1
                })
                .count() as f64;
            assert!(
                (event.values()[&format!("dimension.{dimension}.spectral_sm")] - spectral_weighted)
                    .abs()
                    < 1e-6
            );
            assert!(
                (event.values()[&format!("dimension.{dimension}.mean_abs_first_difference")]
                    - first_total / 7.0)
                    .abs()
                    < 1e-6
            );
            assert!(
                (event.values()[&format!("dimension.{dimension}.mean_abs_third_difference")]
                    - third_total)
                    .abs()
                    < 1e-6
            );
            assert!(
                (event.values()[&format!("dimension.{dimension}.saturation_fraction")]
                    - saturated / 12.0)
                    .abs()
                    < 1e-12
            );
        }
    }

    #[must_use]
    fn analytic_sm_n2_n4(actions: &[f32]) -> f64 {
        match actions {
            [a, b] => (f64::from(*b) - f64::from(*a)).abs() / 4.0,
            [a, b, c, d] => {
                let k1 = (f64::from(*a) - f64::from(*c)).hypot(f64::from(*d) - f64::from(*b));
                let k2 = (f64::from(*a) - f64::from(*b) + f64::from(*c) - f64::from(*d)).abs();
                (k1 + k2) / 12.0
            }
            _ => panic!("fixture expects N=2 or N=4 windows"),
        }
    }

    #[test]
    fn action_measurement_failed_scalar_step_discards_interval() {
        let _guard = crate::test_rng_guard();
        let mut agent = tiny_agent();
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                .expect("ActionMeasurements::try_new succeeds"),
        );
        let mut env = LoggedEnv {
            actions: Rc::new(RefCell::new(Vec::new())),
            resets: None,
            step: 0,
            boundary: 1,
            terminate: true,
            fail: true,
        };
        let error = agent
            .rollout(
                &mut env,
                &mut StdRng::seed_from_u64(83),
                |_agent, _obs, _rng| Ok(vec![0.0, 0.0]),
            )
            .expect_err("rollout is refused");
        assert!(error.to_string().contains("synthetic step failure"));
        assert!(agent.action_measurements.is_none());
    }
}
