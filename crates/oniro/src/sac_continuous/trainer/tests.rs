use super::super::collection::CollectionState;
use super::super::sac_config::{self, SacConfig};
use super::Sac;
use crate::RunConfig;
use crate::space::{Continuous, ContinuousHostMeta, SacSpace};
use crate::toolkit::backend::{self, Device};
use crate::toolkit::lanes::{LaneSource, Lanes};
use crate::toolkit::replay::TransitionReplay;
use burn::module::{Module, ModuleMapper, Param};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
// Raw tensor construction is a TEST concern here now: the production side of this module builds
// tensors only inside the loss/sample adapters, which take them already built.
use super::super::checkpoint_adapter::{
    SAC_STATE_SCHEMA_VERSION, SacScalars, load_scalars, save_scalars,
};
use crate::algo_env;
use crate::space::Discrete;
use crate::toolkit::env::{ContinuousEnv, DiscreteEnv, EnvStep};
use crate::toolkit::nets::{GaussianParameters, PolicyNet, TanhGaussianPolicy};
use crate::toolkit::smoothness::ActionMeasurements;
use burn::tensor::{Tensor, TensorData};
use std::cell::{Cell, RefCell};
use std::fs;
use std::rc::Rc;

#[derive(Clone, Copy)]
enum MeasurementEnd {
    TerminateAt(usize),
    TruncateAt(usize),
    Never,
}

struct MeasurementEnv {
    lane_index: usize,
    lane: f32,
    step: usize,
    end: MeasurementEnd,
    received: Rc<RefCell<Vec<Vec<Vec<f32>>>>>,
}

impl ContinuousEnv for MeasurementEnv {
    fn obs_dim(&self) -> usize {
        1
    }
    fn act_dim(&self) -> usize {
        3
    }
    fn action_low(&self) -> Vec<f32> {
        vec![-2.0, -1.0, 0.5]
    }
    fn action_high(&self) -> Vec<f32> {
        vec![4.0, 3.0, 5.5]
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        self.step = 0;
        Ok(vec![self.lane])
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        self.received.borrow_mut()[self.lane_index].push(action.to_vec());
        self.step += 1;
        let terminated = matches!(self.end, MeasurementEnd::TerminateAt(at) if at == self.step);
        let truncated = matches!(self.end, MeasurementEnd::TruncateAt(at) if at == self.step);
        Ok(EnvStep {
            observation: vec![self.lane + self.step as f32],
            reward: self.lane + self.step as f32,
            terminated,
            truncated,
        })
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "The fixed-size lane end states are consumed to build this test fixture."
)]
#[must_use]
fn measurement_lanes(
    end_by_lane: [MeasurementEnd; 3],
    received: Rc<RefCell<Vec<Vec<Vec<f32>>>>>,
) -> Lanes<Continuous> {
    let envs = end_by_lane
        .into_iter()
        .enumerate()
        .map(|(lane_index, end)| MeasurementEnv {
            lane_index,
            lane: lane_index as f32 * 10.0,
            step: 0,
            end,
            received: received.clone(),
        })
        .collect();
    Lanes::<Continuous>::native(envs, None).expect("native succeeds")
}

struct DiscreteMeasurementEnv {
    step: usize,
    received: Rc<RefCell<Vec<usize>>>,
}

impl DiscreteEnv for DiscreteMeasurementEnv {
    fn obs_dim(&self) -> usize {
        1
    }
    fn n_actions(&self) -> usize {
        3
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        self.step = 0;
        Ok(vec![0.0])
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        self.received.borrow_mut().push(action);
        self.step += 1;
        Ok(EnvStep {
            observation: vec![self.step as f32],
            reward: self.step as f32,
            terminated: false,
            truncated: false,
        })
    }
}

#[must_use]
fn discrete_measurement_lanes(received: Rc<RefCell<Vec<usize>>>) -> Lanes<Discrete> {
    Lanes::<Discrete>::native(vec![DiscreteMeasurementEnv { step: 0, received }], None)
        .expect("test fixture operation succeeds")
}

struct ExtremeSacPolicyParams;

impl ModuleMapper for ExtremeSacPolicyParams {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (id, tensor, mapper) = param.consume();
        let dims = tensor.dims();
        let value = match dims.as_slice() {
            [1, 16] => 2.0,
            [16, 2] => 1.0,
            [16 | 2] => 0.0,
            other => panic!("unexpected SAC policy parameter shape {other:?}"),
        };
        let device = tensor.device();
        Param::from_mapped_value(id, Tensor::full(dims, value, &device), mapper)
    }
}

struct ExtremeSacObservationEnv(Rc<Cell<usize>>);

impl DiscreteEnv for ExtremeSacObservationEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![f32::MAX])
    }

    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        self.0.set(self.0.get() + 1);
        Ok(EnvStep {
            observation: vec![f32::MAX],
            reward: 0.0,
            terminated: false,
            truncated: false,
        })
    }
}

struct SacAdmissionObservationEnv {
    observation: f32,
    steps: Rc<Cell<usize>>,
}

impl DiscreteEnv for SacAdmissionObservationEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![self.observation])
    }

    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        self.steps.set(self.steps.get() + 1);
        Ok(EnvStep {
            observation: vec![self.observation],
            reward: 0.0,
            terminated: false,
            truncated: false,
        })
    }
}

struct ExtremeContinuousSacObservationEnv(Rc<Cell<usize>>);

impl ContinuousEnv for ExtremeContinuousSacObservationEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn act_dim(&self) -> usize {
        1
    }

    fn action_low(&self) -> Vec<f32> {
        vec![-1.0]
    }

    fn action_high(&self) -> Vec<f32> {
        vec![1.0]
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![f32::MAX])
    }

    fn step(&mut self, _action: &[f32]) -> crate::Result<EnvStep> {
        self.0.set(self.0.get() + 1);
        Ok(EnvStep {
            observation: vec![f32::MAX],
            reward: 0.0,
            terminated: false,
            truncated: false,
        })
    }
}

#[test]
fn sac_collector_rejects_non_finite_logits_before_sampling_or_stepping() {
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config();
    config.hidden = 16;
    config.warmup_steps = 0;
    config.max_episode_steps = 1;
    let dev = backend::device();
    let mut agent = Sac::<Discrete>::new(&config, 1, 2, &dev);
    let actor = PolicyNet::new(1, 16, 2, &dev).map(&mut ExtremeSacPolicyParams);
    let logits = actor
        .forward(Tensor::from_data(
            TensorData::new(vec![f32::MAX], [1, 1]),
            &dev,
        ))
        .into_data()
        .try_to_vec::<f32>()
        .expect("policy logits export");
    assert_eq!(logits, [f32::INFINITY, f32::INFINITY]);
    agent.learner.replace_actor(actor);

    let steps_called = Rc::new(Cell::new(0));
    let mut lanes =
        Lanes::<Discrete>::native(vec![ExtremeSacObservationEnv(steps_called.clone())], None)
            .expect("one valid native SAC lane");
    let mut obs = lanes.reset_all().expect("finite extreme observation");
    let (mut steps, mut returns, mut total_steps) = (vec![0], vec![0.0], 0usize);
    let mut replay = TransitionReplay::new(8, 1, 1);
    let mut rng = StdRng::seed_from_u64(0x5ac);
    let mut untouched_rng = StdRng::seed_from_u64(0x5ac);

    let result = agent.collect_iter(CollectionState {
        lanes: &mut lanes,
        obs_state: &mut obs,
        steps: &mut steps,
        ep_ret: &mut returns,
        total_steps: &mut total_steps,
        replay: &mut replay,
        rng: &mut rng,
        measurements: None,
    });

    assert_eq!(
        steps_called.get(),
        0,
        "invalid logits must not reach env.step"
    );
    let error = result.expect_err("non-finite SAC logits must abort collection");
    assert!(error.to_string().contains("non-finite"), "{error}");
    assert_eq!(steps, [0], "failed action must not advance the lane");
    assert_eq!(
        returns,
        [0.0],
        "failed action must not change episode return"
    );
    assert_eq!(
        total_steps, 0,
        "failed action must not advance the collector"
    );
    let mut replay_probe_rng = StdRng::seed_from_u64(0x5ac);
    assert!(
        replay.try_sample(1, &mut replay_probe_rng).is_err(),
        "failed action must not store a replay transition"
    );
    assert_eq!(
        rng.random::<u64>(),
        untouched_rng.random::<u64>(),
        "invalid logits must not consume action RNG"
    );
}

/// Greedy evaluation validates the policy like collection does: an argmax over NaN
/// probabilities picks action 0, so a diverged actor reported a finite evaluation return.
#[test]
fn sac_greedy_action_rejects_non_finite_policy_output() {
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config();
    config.hidden = 16;
    let dev = backend::device();
    let mut agent = Sac::<Discrete>::new(&config, 1, 2, &dev);
    agent
        .learner
        .greedy_action(&[0.5])
        .expect("greedy_action succeeds");
    let actor = PolicyNet::new(1, 16, 2, &dev).map(&mut ExtremeSacPolicyParams);
    agent.learner.replace_actor(actor);
    let error = agent
        .learner
        .greedy_action(&[f32::MAX])
        .expect_err("non-finite SAC probabilities must not yield a greedy action");
    assert!(error.to_string().contains("non-finite"), "{error}");
}

#[test]
fn sac_collector_later_invalid_lane_leaves_rng_and_state_untouched() {
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config();
    config.hidden = 16;
    config.warmup_steps = 0;
    let dev = backend::device();
    let mut agent = Sac::<Discrete>::new(&config, 1, 2, &dev);
    let actor = PolicyNet::new(1, 16, 2, &dev).map(&mut ExtremeSacPolicyParams);
    agent.learner.replace_actor(actor);

    let steps_called = Rc::new(Cell::new(0));
    let mut lanes = Lanes::<Discrete>::native(
        vec![
            SacAdmissionObservationEnv {
                observation: 0.0,
                steps: steps_called.clone(),
            },
            SacAdmissionObservationEnv {
                observation: f32::MAX,
                steps: steps_called.clone(),
            },
        ],
        None,
    )
    .expect("two valid native SAC lanes");
    let mut obs = lanes.reset_all().expect("finite observations");
    let (mut steps, mut returns, mut total_steps) = (vec![0, 0], vec![0.0, 0.0], 0usize);
    let mut replay = TransitionReplay::new(8, 1, 2);
    let mut rng = StdRng::seed_from_u64(0x5ac);
    let mut untouched_rng = StdRng::seed_from_u64(0x5ac);

    let result = agent.collect_iter(CollectionState {
        lanes: &mut lanes,
        obs_state: &mut obs,
        steps: &mut steps,
        ep_ret: &mut returns,
        total_steps: &mut total_steps,
        replay: &mut replay,
        rng: &mut rng,
        measurements: None,
    });

    let error = result.expect_err("later non-finite policy row must abort collection");
    assert!(error.to_string().contains("non-finite"), "{error}");
    assert_eq!(steps_called.get(), 0, "failed sweep must not step any lane");
    assert_eq!(steps, [0, 0], "failed sweep must not advance lane counters");
    assert_eq!(returns, [0.0, 0.0], "failed sweep must not change returns");
    assert_eq!(total_steps, 0, "failed sweep must not advance total steps");
    let mut replay_probe_rng = StdRng::seed_from_u64(0x5ac);
    assert!(
        replay.try_sample(1, &mut replay_probe_rng).is_err(),
        "failed sweep must not store replay transitions"
    );
    assert_eq!(
        rng.random::<u64>(),
        untouched_rng.random::<u64>(),
        "invalid later lane must not consume caller action RNG"
    );
}

#[test]
fn sac_continuous_collector_rejects_non_finite_mean_before_sampling_or_stepping() {
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config();
    config.hidden = 16;
    config.warmup_steps = 0;
    config.max_episode_steps = 1;
    let dev = backend::device();
    let meta = ContinuousHostMeta::new(1, vec![-1.0], vec![1.0]);
    let mut agent = Sac::<Continuous>::new(&config, 1, meta, &dev);
    let actor = TanhGaussianPolicy::new(1, 1, 16, &dev).map(&mut ExtremeSacPolicyParams);
    let GaussianParameters { mean, .. } = actor.forward(Tensor::from_data(
        TensorData::new(vec![f32::MAX], [1, 1]),
        &dev,
    ));
    assert!(
        mean.into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds")[0]
            .is_infinite()
    );
    agent.learner.replace_actor(actor);

    let steps_called = Rc::new(Cell::new(0));
    let mut lanes = Lanes::<Continuous>::native(
        vec![ExtremeContinuousSacObservationEnv(steps_called.clone())],
        None,
    )
    .expect("one valid native SAC lane");
    let mut obs = lanes.reset_all().expect("finite extreme observation");
    let (mut steps, mut returns, mut total_steps) = (vec![0], vec![0.0], 0usize);
    let mut replay = TransitionReplay::new(8, 1, 1);
    let mut rng = StdRng::seed_from_u64(0x5ac);
    let mut untouched_rng = StdRng::seed_from_u64(0x5ac);

    let result = agent.collect_iter(CollectionState {
        lanes: &mut lanes,
        obs_state: &mut obs,
        steps: &mut steps,
        ep_ret: &mut returns,
        total_steps: &mut total_steps,
        replay: &mut replay,
        rng: &mut rng,
        measurements: None,
    });

    assert_eq!(
        steps_called.get(),
        0,
        "invalid mean must not reach env.step"
    );
    let error = result.expect_err("non-finite SAC mean must abort collection");
    assert!(error.to_string().contains("non-finite"), "{error}");
    assert_eq!(steps, [0], "failed action must not advance the lane");
    assert_eq!(
        returns,
        [0.0],
        "failed action must not change episode return"
    );
    assert_eq!(
        total_steps, 0,
        "failed action must not advance the collector"
    );
    let mut replay_probe_rng = StdRng::seed_from_u64(0x5ac);
    assert!(
        replay.try_sample(1, &mut replay_probe_rng).is_err(),
        "failed action must not store a replay transition"
    );
    assert_eq!(
        rng.random::<u64>(),
        untouched_rng.random::<u64>(),
        "invalid mean must not consume action RNG"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks sac action traces across vector lane boundaries"
)]
fn sac_measurement_tap_records_executed_actions_across_lane_boundaries() {
    let _guard = crate::test_rng_guard();
    let config = SacConfig {
        seed: 91,
        warmup_steps: 1,
        max_episode_steps: 4,
        reward_scale: 2.5,
        ..tiny_config()
    };
    let lows = vec![-2.0, -1.0, 0.5];
    let highs = vec![4.0, 3.0, 5.5];
    let meta = ContinuousHostMeta::new(lows.len(), lows.clone(), highs.clone());
    let agent = Sac::<Continuous>::new(&config, 1, meta, &backend::device());
    let end_by_lane = [
        MeasurementEnd::TerminateAt(2),
        MeasurementEnd::TruncateAt(2),
        MeasurementEnd::Never,
    ];
    let measured_actions = Rc::new(RefCell::new(vec![Vec::new(); 3]));
    let mut measured_lanes = measurement_lanes(end_by_lane, measured_actions.clone());
    let mut measured_obs = measured_lanes.reset_all().expect("reset_all succeeds");
    let (mut measured_steps, mut measured_returns, mut measured_total) =
        (vec![0; 3], vec![0.0; 3], 0usize);
    let mut measured_replay = TransitionReplay::new(32, 1, 3);
    let mut measured_rng = StdRng::seed_from_u64(config.seed);
    let mut measurements = ActionMeasurements::try_new(
        3,
        Some(&[
            (lows[0], highs[0]),
            (lows[1], highs[1]),
            (lows[2], highs[2]),
        ]),
    )
    .expect("ActionMeasurements::try_new succeeds");

    let plain_actions = Rc::new(RefCell::new(vec![Vec::new(); 3]));
    let mut plain_lanes = measurement_lanes(end_by_lane, plain_actions.clone());
    let mut plain_obs = plain_lanes.reset_all().expect("reset_all succeeds");
    let (mut plain_steps, mut plain_returns, mut plain_total) = (vec![0; 3], vec![0.0; 3], 0usize);
    let mut plain_replay = TransitionReplay::new(32, 1, 3);
    let mut plain_rng = StdRng::seed_from_u64(config.seed);

    for _ in 0..5 {
        let measured_mean = agent
            .collect_iter(CollectionState {
                lanes: &mut measured_lanes,
                obs_state: &mut measured_obs,
                steps: &mut measured_steps,
                ep_ret: &mut measured_returns,
                total_steps: &mut measured_total,
                replay: &mut measured_replay,
                rng: &mut measured_rng,
                measurements: Some(&mut measurements),
            })
            .expect("collect_iter succeeds");
        let plain_mean = agent
            .collect_iter(CollectionState {
                lanes: &mut plain_lanes,
                obs_state: &mut plain_obs,
                steps: &mut plain_steps,
                ep_ret: &mut plain_returns,
                total_steps: &mut plain_total,
                replay: &mut plain_replay,
                rng: &mut plain_rng,
                measurements: None,
            })
            .expect("collect_iter succeeds");
        assert_eq!(measured_mean, plain_mean);
    }
    let event = measurements
        .finish(measured_total as u64)
        .expect("finish succeeds");
    let values = event.values();
    assert_eq!(values["decisions"], 15.0);
    assert_eq!(values["windows"], 8.0);
    assert_eq!(values["spectral_decisions"], 12.0);
    assert_eq!(values["first_differences"], 7.0);
    assert_eq!(values["third_differences"], 1.0);
    assert_eq!(values["saturation_decisions"], 15.0);
    let logged = measured_actions.borrow();
    assert_eq!(*logged, *plain_actions.borrow());
    let mut expected_rng = StdRng::seed_from_u64(config.seed);
    let expected_lane_zero = Continuous::warmup_action(agent.learner.cfg(), &mut expected_rng);
    assert_eq!(logged[0][0], expected_lane_zero);
    for (lane, obs) in [(1, 10.0f32), (2, 20.0f32)] {
        assert_eq!(
            logged[lane][0],
            agent.learner.sample_policy_row(
                &agent
                    .learner
                    .policy_row(&[obs])
                    .expect("policy_row succeeds"),
                &mut expected_rng
            ),
            "warmup threshold must switch lane by lane within the first sweep"
        );
    }

    let segments = [
        vec![(0, 2), (2, 4), (4, 5)],
        vec![(0, 2), (2, 4), (4, 5)],
        vec![(0, 4), (4, 5)],
    ];
    let expected_dimension = |dimension: usize| {
        let (mut spectral_sum, mut spectral_n) = (0.0f64, 0u64);
        let (mut first_sum, mut first_n) = (0.0f64, 0u64);
        let (mut third_sum, mut third_n) = (0.0f64, 0u64);
        let mut saturated = 0u64;
        for (lane, windows) in segments.iter().enumerate() {
            for &(start, end) in windows {
                let values: Vec<f64> = logged[lane][start..end]
                    .iter()
                    .map(|action| f64::from(action[dimension]))
                    .collect();
                for action in &values {
                    let action = *action as f32;
                    saturated += u64::from(action == lows[dimension] || action == highs[dimension]);
                }
                let n = values.len();
                if n >= 2 {
                    let window_sm = match n {
                        2 => (values[0] - values[1]).abs() / 4.0,
                        4 => {
                            let alternating = (values[0] - values[2]).hypot(values[1] - values[3]);
                            let nyquist = (values[0] - values[1] + values[2] - values[3]).abs();
                            (alternating + nyquist) / 12.0
                        }
                        _ => panic!("fixture windows have length 1, 2, or 4"),
                    };
                    spectral_sum += window_sm * n as f64;
                    spectral_n += n as u64;
                }
                for pair in values.windows(2) {
                    first_sum += (pair[1] - pair[0]).abs();
                    first_n += 1;
                }
                for window in values.windows(4) {
                    third_sum += (window[3] - 3.0 * window[2] + 3.0 * window[1] - window[0]).abs();
                    third_n += 1;
                }
            }
        }
        (
            spectral_sum / spectral_n as f64,
            first_sum / first_n as f64,
            if third_n == 0 {
                0.0
            } else {
                third_sum / third_n as f64
            },
            saturated as f64 / 15.0,
        )
    };
    for dimension in 0..3 {
        let (spectral, first, third, saturation) = expected_dimension(dimension);
        assert!((values[&format!("dimension.{dimension}.spectral_sm")] - spectral).abs() < 1e-10);
        assert!(
            (values[&format!("dimension.{dimension}.mean_abs_first_difference")] - first).abs()
                < 1e-6
        );
        assert!(
            (values[&format!("dimension.{dimension}.mean_abs_third_difference")] - third).abs()
                < 1e-6
        );
        assert!(
            (values[&format!("dimension.{dimension}.saturation_fraction")] - saturation).abs()
                < 1e-10
        );
    }
    assert_eq!(measured_obs, plain_obs);
    assert_eq!(measured_steps, plain_steps);
    assert_eq!(measured_returns, plain_returns);
    assert_eq!(measured_total, plain_total);
    assert_eq!(measured_rng.random::<u64>(), plain_rng.random::<u64>());

    let mut sample_rng_a = StdRng::seed_from_u64(4001);
    let mut sample_rng_b = StdRng::seed_from_u64(4001);
    let sampled_a = measured_replay.sample(4096, &mut sample_rng_a);
    let sampled_b = plain_replay.sample(4096, &mut sample_rng_b);
    assert_eq!(sampled_a.obs, sampled_b.obs);
    assert_eq!(sampled_a.act, sampled_b.act);
    assert_eq!(sampled_a.rew, sampled_b.rew);
    assert_eq!(sampled_a.next_obs, sampled_b.next_obs);
    assert_eq!(sampled_a.done, sampled_b.done);
    let mut expected_transitions = Vec::new();
    for lane in 0..3 {
        for (index, action) in logged[lane].iter().enumerate() {
            let episode_step = (index % (if lane == 2 { 4 } else { 2 })) + 1;
            let lane_offset = lane as f32 * 10.0;
            let next_observation = lane_offset + episode_step as f32;
            expected_transitions.push((
                lane_offset + (episode_step - 1) as f32,
                action.clone(),
                next_observation * 2.5,
                next_observation,
                lane == 0 && episode_step == 2,
            ));
        }
    }
    for row in 0..sampled_a.rew.len() {
        assert!(
            expected_transitions
                .iter()
                .any(|(obs, action, reward, next_obs, done)| {
                    sampled_a.obs[row] == *obs
                        && sampled_a.act[row * 3..row * 3 + 3] == action[..]
                        && sampled_a.rew[row] == *reward
                        && sampled_a.next_obs[row] == *next_obs
                        && sampled_a.done[row] == if *done { 1.0 } else { 0.0 }
                })
        );
    }
    for (obs, action, reward, next_obs, done) in expected_transitions {
        assert!(
            (0..sampled_a.rew.len()).any(|row| {
                sampled_a.obs[row] == obs
                    && sampled_a.act[row * 3..row * 3 + 3] == action[..]
                    && sampled_a.rew[row] == reward
                    && sampled_a.next_obs[row] == next_obs
                    && sampled_a.done[row] == if done { 1.0 } else { 0.0 }
            }),
            "sampled replay must expose every executed transition, including boundary semantics"
        );
    }
}

#[test]
fn sac_measurement_tap_records_discrete_action_labels_without_saturation() {
    let _guard = crate::test_rng_guard();
    let config = SacConfig {
        seed: 119,
        warmup_steps: 1,
        max_episode_steps: 2,
        ..tiny_config()
    };
    let agent = Sac::<Discrete>::new(&config, 1, 3, &backend::device());
    let measured_actions = Rc::new(RefCell::new(Vec::new()));
    let mut measured_lanes = discrete_measurement_lanes(measured_actions.clone());
    let mut measured_obs = measured_lanes.reset_all().expect("reset_all succeeds");
    let (mut measured_steps, mut measured_returns, mut measured_total) =
        (vec![0], vec![0.0], 0usize);
    let mut measured_replay = TransitionReplay::new(8, 1, 1);
    let mut measured_rng = StdRng::seed_from_u64(config.seed);
    let mut measurements =
        ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");

    let plain_actions = Rc::new(RefCell::new(Vec::new()));
    let mut plain_lanes = discrete_measurement_lanes(plain_actions.clone());
    let mut plain_obs = plain_lanes.reset_all().expect("reset_all succeeds");
    let (mut plain_steps, mut plain_returns, mut plain_total) = (vec![0], vec![0.0], 0usize);
    let mut plain_replay = TransitionReplay::new(8, 1, 1);
    let mut plain_rng = StdRng::seed_from_u64(config.seed);
    for _ in 0..3 {
        let measured_mean = agent
            .collect_iter(CollectionState {
                lanes: &mut measured_lanes,
                obs_state: &mut measured_obs,
                steps: &mut measured_steps,
                ep_ret: &mut measured_returns,
                total_steps: &mut measured_total,
                replay: &mut measured_replay,
                rng: &mut measured_rng,
                measurements: Some(&mut measurements),
            })
            .expect("collect_iter succeeds");
        let plain_mean = agent
            .collect_iter(CollectionState {
                lanes: &mut plain_lanes,
                obs_state: &mut plain_obs,
                steps: &mut plain_steps,
                ep_ret: &mut plain_returns,
                total_steps: &mut plain_total,
                replay: &mut plain_replay,
                rng: &mut plain_rng,
                measurements: None,
            })
            .expect("collect_iter succeeds");
        assert_eq!(measured_mean, plain_mean);
    }
    let event = measurements
        .finish(measured_total as u64)
        .expect("finish succeeds");
    let values = event.values();
    let actions = measured_actions.borrow();
    assert!(actions.iter().all(|action| *action < 3));
    assert_eq!(*actions, *plain_actions.borrow());
    assert_eq!(values["decisions"], 3.0);
    assert_eq!(values["windows"], 2.0);
    assert_eq!(values["first_differences"], 1.0);
    assert_eq!(
        values["dimension.0.mean_abs_first_difference"],
        (actions[1] as f64 - actions[0] as f64).abs()
    );
    assert!(!values.contains_key("saturation_fraction"));
    assert!(!values.contains_key("mean_abs_third_difference"));
    assert_eq!(measured_obs, plain_obs);
    assert_eq!(measured_steps, plain_steps);
    assert_eq!(measured_returns, plain_returns);
    assert_eq!(measured_total, plain_total);
    assert_eq!(measured_rng.random::<u64>(), plain_rng.random::<u64>());
    let mut sample_rng_a = StdRng::seed_from_u64(4002);
    let mut sample_rng_b = StdRng::seed_from_u64(4002);
    let sampled_a = measured_replay.sample(64, &mut sample_rng_a);
    let sampled_b = plain_replay.sample(64, &mut sample_rng_b);
    assert_eq!(sampled_a.obs, sampled_b.obs);
    assert_eq!(sampled_a.act, sampled_b.act);
    assert_eq!(sampled_a.rew, sampled_b.rew);
    assert_eq!(sampled_a.next_obs, sampled_b.next_obs);
    assert_eq!(sampled_a.done, sampled_b.done);
}

/// A `sac_state.json` without the version field reads as schema version 1, a fresh save writes the
/// version explicitly, and an unknown version is refused with the version named.
#[test]
fn sac_scalars_versioning_backfills_absence_and_refuses_the_future() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let path = dir.path().join("sac_state.json");

    // A file without the version field.
    fs::write(&path, br#"{"log_alpha":-1.5}"#).expect("write succeeds");
    let unversioned = load_scalars(&path).expect("a file without a version must load");
    assert_eq!(unversioned.schema_version, SAC_STATE_SCHEMA_VERSION);
    assert!((unversioned.log_alpha - (-1.5)).abs() < f32::EPSILON);

    save_scalars(
        SacScalars {
            schema_version: SAC_STATE_SCHEMA_VERSION,
            log_alpha: 0.25,
        },
        &path,
    )
    .expect("save_scalars succeeds");
    let text = fs::read_to_string(&path).expect("read_to_string succeeds");
    assert!(
        text.contains("\"schema_version\":1"),
        "a fresh sac_state.json must carry its version explicitly, got: {text}"
    );

    fs::write(&path, br#"{"schema_version":99,"log_alpha":0.0}"#).expect("write succeeds");
    let error = load_scalars(&path).expect_err("an unknown version must be refused");
    assert!(
        error.to_string().contains("99"),
        "the refusal must name the offending version, got: {error}"
    );
}

/// Drift guard: an omitted `[sac]` section must reproduce `SacConfig::default()` (minus the
/// run/[train]-derived seed / gamma / iterations). Mirrors the guard the other families carry.
#[test]
fn default_sac_section_matches_defaults() {
    let c = sac_config::sac_config(&RunConfig::default());
    let def = SacConfig::default();
    assert_eq!(c.hidden, def.hidden);
    assert_eq!(c.learning_rate, def.learning_rate);
    assert_eq!(c.alpha_lr, def.alpha_lr);
    assert_eq!(c.reward_scale, def.reward_scale);
    assert_eq!(c.tau, def.tau);
    assert_eq!(c.replay_cap, def.replay_cap);
    assert_eq!(c.batch_size, def.batch_size);
    assert_eq!(c.warmup_steps, def.warmup_steps);
    assert_eq!(c.updates_per_iter, def.updates_per_iter);
    assert_eq!(c.init_alpha, def.init_alpha);
    assert_eq!(c.target_entropy, def.target_entropy);
    assert_eq!(c.eval_every, def.eval_every);
    assert_eq!(c.eval_episodes, def.eval_episodes);
    assert_eq!(c.max_episode_steps, def.max_episode_steps);
    assert_eq!(c.eval_max_steps, def.eval_max_steps);
}

/// Continuous side: with `[train] normalize_*` off, the CLI path's gym-backed lane set must
/// train identically to the generic entry points' native one. (See
/// `crate::ppo::tests::gym_and_native_lane_sources_train_identically` compares the gym-backed
/// and native collection paths; existing saved traces cover only the native path.)
#[test]
fn gym_and_native_lane_sources_train_identically() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex init RNG
    let mut run_config = RunConfig::default();
    run_config.train.algo = "sac".to_string();
    run_config.train.env = "pendulum".to_string();
    let config = tiny_config();
    let make_env =
        algo_env::continuous_make_env(&run_config).expect("continuous_make_env succeeds");

    let bits =
        |values: &[f32]| -> Vec<u32> { values.iter().map(|value| value.to_bits()).collect() };
    let (native, _, native_norm) =
        super::sac_run::<Continuous, _, _>(&config, &make_env, None, None, 2)
            .expect("sac_run succeeds");
    assert!(
        native_norm.is_none(),
        "a native lane set carries no normalization state"
    );

    let builder = algo_env::continuous_lane_builder(&run_config);
    let source = LaneSource {
        builder: &builder,
        epsilon: run_config.train.normalize_epsilon,
    };
    let (gym, _, gym_norm) =
        super::sac_run::<Continuous, _, _>(&config, &make_env, Some(&source), None, 2)
            .expect("sac_run succeeds");
    assert!(
        gym_norm.is_none(),
        "normalization off means no state to checkpoint, not an empty one"
    );

    assert_eq!(
        (
            bits(&gym.mean_returns),
            bits(&gym.losses),
            bits(&gym.real_returns)
        ),
        (
            bits(&native.mean_returns),
            bits(&native.losses),
            bits(&native.real_returns)
        ),
        "the gym-backed CLI collection path must be byte-identical to the native one"
    );
}

/// A small SAC-continuous config for the collection-path comparison: few iterations, small nets
/// and replay, short warmup, autoreset, and several learning updates.
#[must_use]
fn tiny_config() -> SacConfig {
    SacConfig {
        seed: 7,
        hidden: 32,
        learning_rate: 3e-4,
        alpha_lr: 3e-4,
        gamma: 0.99,
        reward_scale: 1.0,
        tau: 0.005,
        replay_cap: 256,
        batch_size: 8,
        warmup_steps: 8,
        updates_per_iter: 1,
        iterations: 20,
        init_alpha: 0.2,
        target_entropy: None,
        eval_every: 1000, // no periodic eval within 20 iters (the last-iter eval still runs once)
        eval_episodes: 1,
        max_episode_steps: 20,
        eval_max_steps: 20,
        lr_schedule: crate::ScheduleFamily::default(),
        schedule: None,
    }
}

/// Build the affine that maps normalized `u ∈ [-1, 1]^act_dim` into an environment action box.
/// Keeping the bounds visible at the call sites makes the coordinate-invariance tests assert
/// the environment-facing contract rather than comparing arbitrary mid/half tensors.
#[must_use]
fn affine_tensors(low: &[f32], high: &[f32], device: &Device) -> (Tensor<2>, Tensor<2>) {
    assert_eq!(low.len(), high.len());
    let mid: Vec<f32> = low
        .iter()
        .zip(high)
        .map(|(lo, hi)| 0.5 * (lo + hi))
        .collect();
    let half: Vec<f32> = low
        .iter()
        .zip(high)
        .map(|(lo, hi)| 0.5 * (hi - lo))
        .collect();
    (
        Tensor::from_data(TensorData::new(mid, [1, low.len()]), device),
        Tensor::from_data(TensorData::new(half, [1, low.len()]), device),
    )
}

/// A stub continuous env for the boundary-semantics guard: it never truncates on its own and
/// TERMINATES on the `terminate_at`-th step of an episode (`None` = never, the Pendulum shape),
/// so a collection run can be driven deliberately into either kind of episode end.
struct BoundaryStubEnv {
    steps: usize,
    terminate_at: Option<usize>,
}

impl BoundaryStubEnv {
    fn new(terminate_at: Option<usize>) -> Self {
        Self {
            steps: 0,
            terminate_at,
        }
    }
}

impl ContinuousEnv for BoundaryStubEnv {
    fn obs_dim(&self) -> usize {
        1
    }
    fn act_dim(&self) -> usize {
        1
    }
    fn action_low(&self) -> Vec<f32> {
        vec![-1.0]
    }
    fn action_high(&self) -> Vec<f32> {
        vec![1.0]
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        self.steps = 0;
        Ok(vec![0.0])
    }
    fn step(&mut self, _action: &[f32]) -> crate::Result<EnvStep> {
        self.steps += 1;
        Ok(EnvStep {
            observation: vec![self.steps as f32],
            reward: 1.0,
            terminated: self.terminate_at == Some(self.steps),
            truncated: false,
        })
    }
}

/// SAC stores the REAL terminal in its replay, never the collection boundary. `max_episode_steps`
/// (and an env's own `truncated`) cut the episode for BOOKKEEPING, so the critic target must keep
/// its `γ·min Q(s', a')` bootstrap there — `terminal` and `boundary` differ by exactly that on two
/// adjacent lines of [`Sac::collect_iter`], and until now nothing pinned the difference: unifying
/// them would store every Pendulum step cap as a real termination, collapse Q toward the
/// per-episode return, and fail no test. Drives one lane into the cap, then into a real
/// termination, reading the stored `done` back out of the ring each time. PPO's collector draws
/// the same line (`ppo::Ppo::collect`'s `Boundary::Truncated` vs `Boundary::Terminated`).
#[path = "tests/replay.rs"]
mod replay;
