#![expect(
    clippy::field_reassign_with_default,
    reason = "Test-only configs stay compact."
)]
use super::super::dreamer_continuous::{self, DreamerContinuous};
use crate::algo_env::ContinuousEnvSelected;
use crate::lanes_support::{Continuous, Lanes};
use crate::round_loop::RoundUpdate;
use crate::toolkit::env::{ContinuousEnv, EnvStep, Pendulum};
use crate::toolkit::nets::GaussianParameters;
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, distributions, replay};
use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Tensor, TensorData};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

struct LoggedEnv {
    actions: Rc<RefCell<Vec<Vec<f32>>>>,
    step: usize,
    fail_step: Option<usize>,
    fail_reset: bool,
}

impl ContinuousEnv for LoggedEnv {
    fn obs_dim(&self) -> usize {
        3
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
        if self.fail_reset {
            return Err(crate::OniroError::Component(
                "synthetic reset failure".into(),
            ));
        }
        self.step = 0;
        Ok(vec![1.0, -2.0, 3.0])
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        self.step += 1;
        if self.fail_step == Some(self.step) {
            return Err(crate::OniroError::Component(
                "synthetic step failure".into(),
            ));
        }
        self.actions.borrow_mut().push(action.to_vec());
        Ok(EnvStep {
            observation: vec![self.step as f32, 2.0, -3.0],
            reward: 0.25,
            terminated: self.step == 2,
            truncated: false,
        })
    }
}

struct CountingZeroEnv(Rc<Cell<usize>>);

impl ContinuousEnv for CountingZeroEnv {
    fn obs_dim(&self) -> usize {
        3
    }
    fn act_dim(&self) -> usize {
        2
    }
    fn action_low(&self) -> Vec<f32> {
        vec![-1.0; 2]
    }
    fn action_high(&self) -> Vec<f32> {
        vec![1.0; 2]
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![0.0; 3])
    }
    fn step(&mut self, _: &[f32]) -> crate::Result<EnvStep> {
        self.0.set(self.0.get() + 1);
        Ok(EnvStep {
            observation: vec![0.0; 3],
            reward: 0.0,
            terminated: false,
            truncated: false,
        })
    }
}

type VectorActionLog = Rc<RefCell<Vec<(usize, Vec<f32>)>>>;

struct FiniteOverflowActorParams {
    mapped: usize,
}

impl ModuleMapper for FiniteOverflowActorParams {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (id, tensor, mapper) = param.consume();
        let dims = tensor.dims();
        let device = tensor.device();
        let replacement = match dims.as_slice() {
            [40, 8] => Tensor::full(dims, 1.0e38, &device),
            [8, 4] => {
                let values = (0..dims[0] * dims[1])
                    .map(|index| {
                        if (index / dims[1]).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        }
                    })
                    .collect();
                Tensor::from_data(TensorData::new(values, dims), &device)
            }
            [8 | 4] => Tensor::zeros(dims, &device),
            other => panic!("unexpected Dreamer actor parameter shape {other:?}"),
        };
        assert!(
            replacement
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .expect("mapped actor parameters export")
                .iter()
                .all(|value| value.is_finite())
        );
        self.mapped += 1;
        Param::from_mapped_value(id, replacement, mapper)
    }
}

struct FiniteActorAudit {
    seen: usize,
}

impl ModuleMapper for FiniteActorAudit {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (id, tensor, mapper) = param.consume();
        assert!(
            tensor
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .expect("installed actor parameters export")
                .iter()
                .all(|value| value.is_finite())
        );
        self.seen += 1;
        Param::from_mapped_value(id, tensor, mapper)
    }
}

struct ZeroActorParams;

impl ModuleMapper for ZeroActorParams {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (id, tensor, mapper) = param.consume();
        let zeros = Tensor::zeros(tensor.dims(), &tensor.device());
        Param::from_mapped_value(id, zeros, mapper)
    }
}

struct VectorEnv {
    lane: usize,
    actions: VectorActionLog,
    step: usize,
    terminate_at: Option<usize>,
    truncate_at: Option<usize>,
    fail_step_at: Option<usize>,
    fail_reset_at: Option<usize>,
    resets: usize,
    reset_log: Option<Rc<RefCell<Vec<usize>>>>,
}

impl ContinuousEnv for VectorEnv {
    fn obs_dim(&self) -> usize {
        3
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
        self.resets += 1;
        if let Some(reset_log) = &self.reset_log {
            reset_log.borrow_mut().push(self.lane);
        }
        if self.fail_reset_at == Some(self.resets) {
            return Err(crate::OniroError::Component(
                "synthetic vector reset failure".into(),
            ));
        }
        self.step = 0;
        Ok(vec![self.lane as f32, 1.0, -1.0])
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        self.step += 1;
        if self.fail_step_at == Some(self.step) {
            return Err(crate::OniroError::Component(
                "synthetic vector step failure".into(),
            ));
        }
        self.actions.borrow_mut().push((self.lane, action.to_vec()));
        Ok(EnvStep {
            observation: vec![self.lane as f32, self.step as f32, 2.0],
            reward: self.lane as f32 + 0.5,
            terminated: self.terminate_at == Some(self.step),
            truncated: self.truncate_at == Some(self.step),
        })
    }
}

#[must_use]
fn tiny_agent_with_bounds(low: Vec<f32>, high: Vec<f32>) -> DreamerContinuous {
    let mut config = super::super::DreamerConfig::default();
    config.world_model.rssm.hidden = 8;
    config.world_model.rssm.classes = 4;
    config.world_model.reinforce.max_episode_steps = 4;
    config.world_model.batch_size = 2;
    config.world_model.window = 2;
    config.world_model.warmup = 1;
    config.pretrain_wm_steps = 0;
    config.wm_steps_per_round = 1;
    config.ac_steps_per_round = 1;
    config.imag_batch = 2;
    config.imag_horizon = 2;
    let device = backend::device();
    device.seed(config.seed);
    DreamerContinuous::new(&config, 3, 2, low, high, &device)
}

#[must_use]
fn tiny_agent() -> DreamerContinuous {
    tiny_agent_with_bounds(vec![-2.0, -1.0], vec![4.0, 3.0])
}

fn replace_actor_with_finite_overflow_params(agent: &mut DreamerContinuous) {
    let mut params = FiniteOverflowActorParams { mapped: 0 };
    let actor = agent.actor().clone().map(&mut params);
    assert_eq!(
        params.mapped, 4,
        "all Gaussian actor tensors must be mapped"
    );
    agent.learner.replace_actor(actor);
    let mut audit = FiniteActorAudit { seen: 0 };
    let _ = agent.actor().clone().map(&mut audit);
    assert_eq!(
        audit.seen, 4,
        "all installed Gaussian actor tensors are finite"
    );
}

struct ExportedPolicyValues {
    mean: Vec<f32>,
    std: Vec<f32>,
}

#[must_use]
fn exported_policy_values(
    agent: &DreamerContinuous,
    observation: &[f32],
    h: &Tensor<2>,
) -> ExportedPolicyValues {
    let model = agent.model();
    let obs = Tensor::<2>::from_data(
        TensorData::new(observation.to_vec(), [1, agent.rssm().obs_dim]),
        agent.device(),
    );
    let feature = model.encoder.forward(obs);
    let post = model
        .posterior
        .forward(Tensor::cat(vec![h.clone(), feature], 1))
        .reshape([1, agent.rssm().groups, agent.rssm().classes]);
    let z = distributions::soft_latent_unimix(post, agent.rssm().unimix);
    let state = Tensor::cat(vec![h.clone(), z], 1);
    let GaussianParameters {
        mean: mean_raw,
        log_std,
    } = agent.actor().forward(state);
    let mean = agent.action_mid.clone() + agent.action_half.clone() * mean_raw.tanh();
    ExportedPolicyValues {
        mean: mean
            .into_data()
            .try_to_vec::<f32>()
            .expect("policy mean export"),
        std: log_std
            .exp()
            .into_data()
            .try_to_vec::<f32>()
            .expect("policy std export"),
    }
}

#[test]
fn scalar_collection_records_the_successfully_executed_actions() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    assert!(agent.action_measurements.is_none());
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut env = LoggedEnv {
        actions: log.clone(),
        step: 0,
        fail_step: None,
        fail_reset: false,
    };
    agent
        .collect_episode(&mut env, &mut StdRng::seed_from_u64(91))
        .expect("collect_episode succeeds");

    let event = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(1)
        .expect("finish succeeds");
    assert_eq!(event.values()["decisions"], log.borrow().len() as f64);
    assert_eq!(event.values()["decisions"], 2.0);
    let actions = log.borrow();
    for dimension in 0..2 {
        let delta = f64::from(actions[1][dimension] - actions[0][dimension]).abs();
        assert!(
            (event.values()[&format!("dimension.{dimension}.spectral_sm")] - delta / 4.0).abs()
                < 1e-6
        );
        assert!(
            (event.values()[&format!("dimension.{dimension}.mean_abs_first_difference")] - delta)
                .abs()
                < 1e-6
        );
    }
}

#[test]
fn scalar_collection_rejects_non_finite_mean_before_rng_or_step() {
    let _guard = crate::test_rng_guard();
    let healthy = tiny_agent_with_bounds(vec![-1.0; 2], vec![1.0; 2]);
    let healthy_h = healthy.begin_state(1);
    let healthy_values = exported_policy_values(&healthy, &[0.0; 3], &healthy_h);
    assert!(
        healthy_values
            .mean
            .iter()
            .chain(&healthy_values.std)
            .all(|value| value.is_finite())
    );

    let mut agent = tiny_agent_with_bounds(vec![-1.0; 2], vec![1.0; 2]);
    replace_actor_with_finite_overflow_params(&mut agent);
    agent.action_measurements =
        Some(ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"));
    let mut observation = vec![0.0; 3];
    let mut h = agent.begin_state(1);
    let invalid_values = exported_policy_values(&agent, &observation, &h);
    assert!(invalid_values.mean.iter().any(|value| !value.is_finite()));
    assert!(invalid_values.std.iter().any(|value| !value.is_finite()));

    let steps_taken = Rc::new(Cell::new(0));
    let mut env = CountingZeroEnv(steps_taken.clone());
    let initial_h = h
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    let initial_observation = observation.clone();
    let mut episode = dreamer_continuous::empty_episode();
    let mut episode_steps = 0;
    let mut rng = StdRng::seed_from_u64(0x0d3e_a101);
    let expected_next_rng = rand::Rng::next_u64(&mut StdRng::seed_from_u64(0x0d3e_a101));

    let error = agent
        .advance_one(
            &mut env,
            &mut observation,
            &mut h,
            &mut episode,
            &mut episode_steps,
            &mut rng,
            4,
        )
        .expect_err("non-finite Dreamer mean/std must abort collection");

    assert!(
        error.to_string().contains("Dreamer policy output"),
        "{error}"
    );
    assert_eq!(steps_taken.get(), 0);
    assert_eq!(episode_steps, 0);
    assert_eq!(
        h.into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        initial_h
    );
    assert_eq!(observation, initial_observation);
    assert_eq!(episode.len, 0);
    assert!(episode.observations.is_empty());
    assert!(episode.actions.is_empty());
    assert!(episode.rewards.is_empty());
    assert!(agent.action_measurements.is_none());
    assert_eq!(rand::Rng::next_u64(&mut rng), expected_next_rng);
}

#[test]
fn vector_collection_keeps_lane_major_gaussian_draw_order() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    let actor = agent.actor().clone().map(&mut ZeroActorParams);
    agent.learner.replace_actor(actor);
    let output = exported_policy_values(&agent, &[0.0; 3], &agent.begin_state(1));
    assert_eq!(output.mean, vec![1.0, 1.0]);
    assert_eq!(output.std, vec![1.0, 1.0]);

    let mut expected_rng = StdRng::seed_from_u64(0x0d3e_a103);
    let expected_actions = (0..2)
        .map(|_| {
            (0..2)
                .map(|dimension| {
                    let mean = 1.0;
                    let std = 1.0;
                    let (low, high) = [(-2.0, 4.0), (-1.0, 3.0)][dimension];
                    (mean + std * expected_rng.sample::<f32, _>(StandardNormal)).clamp(low, high)
                })
                .collect::<Vec<f32>>()
        })
        .collect::<Vec<Vec<f32>>>();
    let expected_next_rng = rand::Rng::next_u64(&mut expected_rng);

    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: Some(1),
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: None,
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    let mut rng = StdRng::seed_from_u64(0x0d3e_a103);

    agent
        .collect_vectorized(&mut lanes, 1, &mut rng)
        .expect("collect_vectorized succeeds");

    assert_eq!(
        *actions.borrow(),
        vec![
            (0, expected_actions[0].clone()),
            (1, expected_actions[1].clone())
        ]
    );
    assert_eq!(agent.replay.len(), 2);
    assert_eq!(agent.replay[0].actions, expected_actions[0]);
    assert_eq!(agent.replay[1].actions, expected_actions[1]);
    assert_eq!(rand::Rng::next_u64(&mut rng), expected_next_rng);
}

#[test]
fn vector_collection_rejects_non_finite_mean_before_any_lane_rng_or_step() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent_with_bounds(vec![-1.0; 2], vec![1.0; 2]);
    replace_actor_with_finite_overflow_params(&mut agent);
    agent.action_measurements =
        Some(ActionMeasurements::try_new(2, None).expect("ActionMeasurements::try_new succeeds"));
    let obs = vec![vec![0.0; 3], vec![0.0; 3]];
    for row in &obs {
        let output = exported_policy_values(&agent, row, &agent.begin_state(1));
        assert!(output.mean.iter().any(|value| !value.is_finite()));
        assert!(output.std.iter().any(|value| !value.is_finite()));
    }

    let steps_taken = Rc::new(Cell::new(0));
    let envs = (0..2)
        .map(|_| CountingZeroEnv(steps_taken.clone()))
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    let mut rng = StdRng::seed_from_u64(0x0d3e_a102);
    let expected_next_rng = rand::Rng::next_u64(&mut StdRng::seed_from_u64(0x0d3e_a102));

    let error = agent
        .collect_vectorized(&mut lanes, 1, &mut rng)
        .expect_err("non-finite batch mean/std must abort before sampling rows");

    assert!(
        error.to_string().contains("Dreamer policy output"),
        "{error}"
    );
    assert_eq!(steps_taken.get(), 0);
    assert_eq!(agent.replay.len(), 0);
    assert!(agent.action_measurements.is_none());
    assert_eq!(rand::Rng::next_u64(&mut rng), expected_next_rng);
}

#[test]
fn random_prefill_measures_successful_actions_and_flushes_empty_stage() {
    let _guard = crate::test_rng_guard();
    let bounds = [(-2.0, 4.0), (-1.0, 3.0)];
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&bounds))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let log = Rc::new(RefCell::new(Vec::new()));
    let make_env = |_: u64| -> crate::Result<LoggedEnv> {
        Ok(LoggedEnv {
            actions: log.clone(),
            step: 0,
            fail_step: None,
            fail_reset: false,
        })
    };
    agent
        .prefill(&make_env, 5, 2, &mut StdRng::seed_from_u64(92))
        .expect("prefill succeeds");
    let event = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(2)
        .expect("finish succeeds");
    assert_eq!(log.borrow().len(), 4);
    assert_eq!(event.values()["decisions"], 4.0);
    assert_eq!(event.values()["windows"], 2.0);

    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&bounds))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    agent
        .prefill(&make_env, 5, 0, &mut StdRng::seed_from_u64(93))
        .expect("prefill succeeds");
    let empty = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(3)
        .expect("finish succeeds");
    assert_eq!(empty.values()["decisions"], 0.0);
    assert_eq!(empty.values()["windows"], 0.0);
}

#[test]
fn failed_scalar_step_discards_measurements_without_recording_a_failed_action() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut env = LoggedEnv {
        actions: log.clone(),
        step: 0,
        fail_step: Some(1),
        fail_reset: false,
    };
    let error = agent
        .collect_episode(&mut env, &mut StdRng::seed_from_u64(94))
        .expect_err("collect_episode is refused");
    assert!(
        matches!(error, crate::OniroError::Component(ref msg) if msg == "synthetic step failure")
    );
    assert!(log.borrow().is_empty());
    assert!(agent.action_measurements.is_none());
}

#[test]
fn failed_scalar_reset_discards_measurements() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut env = LoggedEnv {
        actions: log,
        step: 0,
        fail_step: None,
        fail_reset: true,
    };
    let error = agent
        .collect_episode(&mut env, &mut StdRng::seed_from_u64(941))
        .expect_err("collect_episode is refused");
    assert!(
        matches!(error, crate::OniroError::Component(ref msg) if msg == "synthetic reset failure")
    );
    assert!(agent.action_measurements.is_none());
}

#[test]
fn scalar_explicit_reset_closes_the_prior_tail_before_the_next_episode() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let actions = Rc::new(RefCell::new(Vec::new()));
    let mut env = LoggedEnv {
        actions: actions.clone(),
        step: 0,
        fail_step: None,
        fail_reset: false,
    };
    let mut observation = env.reset().expect("reset succeeds");
    let mut h = agent.begin_state(1);
    let mut episode = dreamer_continuous::empty_episode();
    let mut episode_steps = 0;
    assert!(
        !agent
            .advance_one(
                &mut env,
                &mut observation,
                &mut h,
                &mut episode,
                &mut episode_steps,
                &mut StdRng::seed_from_u64(942),
                4,
            )
            .expect("advance_one succeeds")
    );
    agent
        .collect_episode(&mut env, &mut StdRng::seed_from_u64(943))
        .expect("collect_episode succeeds");
    let event = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(5)
        .expect("finish succeeds");
    assert_eq!(actions.borrow().len(), 3);
    assert_eq!(event.values()["windows"], 2.0);
    assert_eq!(event.values()["decisions"], 3.0);
    assert_eq!(event.values()["first_differences"], 1.0);
}

#[test]
fn vector_collection_measures_the_full_sweep_and_flushes_discarded_lane_tail() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    agent.world_model.reinforce.max_episode_steps = 4;
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: (lane == 0).then_some(2),
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: None,
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    agent
        .collect_vectorized(&mut lanes, 1, &mut StdRng::seed_from_u64(95))
        .expect("collect_vectorized succeeds");
    let event = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(4)
        .expect("finish succeeds");
    let logged = actions.borrow();
    assert_eq!(logged.len(), 4);
    assert_eq!(event.values()["decisions"], 4.0);
    assert_eq!(event.values()["windows"], 2.0);
    assert_eq!(event.values()["first_differences"], 2.0);
    assert_eq!(agent.replay.len(), 1);
    let episode = &agent.replay[0];
    assert_eq!(episode.len, 2);
    assert!(episode.terminated);
    assert_eq!(episode.rewards, vec![0.5, 0.5]);
    let lane_zero: Vec<_> = logged
        .iter()
        .filter(|(lane, _)| *lane == 0)
        .map(|(_, action)| action.clone())
        .collect();
    assert_eq!(episode.actions, lane_zero.concat());
    let lane_one: Vec<_> = logged
        .iter()
        .filter(|(lane, _)| *lane == 1)
        .map(|(_, action)| action.clone())
        .collect();
    for dimension in 0..2 {
        let delta_zero = f64::from(lane_zero[1][dimension] - lane_zero[0][dimension]).abs();
        let delta_one = f64::from(lane_one[1][dimension] - lane_one[0][dimension]).abs();
        assert!(
            (event.values()[&format!("dimension.{dimension}.mean_abs_first_difference")]
                - f64::midpoint(delta_zero, delta_one))
            .abs()
                < 1e-6
        );
    }
}

#[test]
fn vector_truncation_closes_measurement_window_without_marking_replay_terminal() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    agent.world_model.reinforce.max_episode_steps = 4;
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = vec![VectorEnv {
        lane: 0,
        actions: actions.clone(),
        step: 0,
        terminate_at: None,
        truncate_at: Some(1),
        fail_step_at: None,
        fail_reset_at: None,
        resets: 0,
        reset_log: None,
    }];
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    agent
        .collect_vectorized(&mut lanes, 1, &mut StdRng::seed_from_u64(9511))
        .expect("collect_vectorized succeeds");
    let event = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(6)
        .expect("finish succeeds");
    assert_eq!(actions.borrow().len(), 1);
    assert_eq!(event.values()["decisions"], 1.0);
    assert_eq!(event.values()["windows"], 1.0);
    assert_eq!(event.values()["first_differences"], 0.0);
    assert_eq!(agent.replay.len(), 1);
    assert!(!agent.replay[0].terminated);
    assert_eq!(agent.replay[0].len, 1);
}

#[test]
fn vector_zero_episode_interval_flushes_tail_then_keeps_legacy_reset() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    let mut measurements = ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
        .expect("ActionMeasurements::try_new succeeds");
    measurements
        .record(0, &[0.5, -0.5], false)
        .expect("record succeeds");
    agent.action_measurements = Some(measurements);
    let episode = dreamer_continuous::empty_episode();
    agent.replay.push(episode.clone());
    let resets = Rc::new(RefCell::new(Vec::new()));
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = vec![VectorEnv {
        lane: 0,
        actions: actions.clone(),
        step: 0,
        terminate_at: None,
        truncate_at: None,
        fail_step_at: None,
        fail_reset_at: None,
        resets: 0,
        reset_log: Some(resets.clone()),
    }];
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    let mut rng = StdRng::seed_from_u64(9512);
    let mut expected_rng = StdRng::seed_from_u64(9512);
    agent
        .collect_vectorized(&mut lanes, 0, &mut rng)
        .expect("collect_vectorized succeeds");

    assert_eq!(*resets.borrow(), vec![0]);
    assert!(actions.borrow().is_empty());
    assert_eq!(agent.replay.len(), 1);
    assert_eq!(agent.replay[0].len, episode.len);
    assert_eq!(agent.replay[0].observations, episode.observations);
    assert_eq!(agent.replay[0].actions, episode.actions);
    assert_eq!(agent.replay[0].rewards, episode.rewards);
    assert_eq!(agent.replay[0].terminated, episode.terminated);
    assert_eq!(rng.random::<u64>(), expected_rng.random::<u64>());
    let event = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(0)
        .expect("finish succeeds");
    assert_eq!(event.values()["decisions"], 1.0);
    assert_eq!(event.values()["windows"], 1.0);
    assert_eq!(event.values()["first_differences"], 0.0);
}

#[test]
fn vector_four_sample_metrics_match_multidimensional_environment_actions() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    agent.world_model.reinforce.max_episode_steps = 4;
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: None,
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: None,
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    agent
        .collect_vectorized(&mut lanes, 2, &mut StdRng::seed_from_u64(951))
        .expect("collect_vectorized succeeds");
    let event = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(6)
        .expect("finish succeeds");
    let logged = actions.borrow();
    assert_eq!(logged.len(), 8);
    assert_eq!(event.values()["decisions"], 8.0);
    assert_eq!(event.values()["windows"], 2.0);
    assert_eq!(event.values()["first_differences"], 6.0);
    assert_eq!(event.values()["third_differences"], 2.0);
    assert_eq!(event.values()["saturation_decisions"], 8.0);
    for dimension in 0..2 {
        let traces: Vec<Vec<f32>> = (0..2)
            .map(|lane| {
                logged
                    .iter()
                    .filter(|(logged_lane, _)| *logged_lane == lane)
                    .map(|(_, action)| action[dimension])
                    .collect()
            })
            .collect();
        let first_sum: f64 = traces
            .iter()
            .map(|trace| {
                trace
                    .windows(2)
                    .map(|pair| f64::from((pair[1] - pair[0]).abs()))
                    .sum::<f64>()
            })
            .sum();
        let third_sum: f64 = traces
            .iter()
            .map(|trace| f64::from((trace[3] - 3.0 * trace[2] + 3.0 * trace[1] - trace[0]).abs()))
            .sum();
        let spectral_sum: f64 = traces.iter().map(|trace| analytic_n4_spectral(trace)).sum();
        let (low, high) = [(-2.0, 4.0), (-1.0, 3.0)][dimension];
        let saturation_count = traces
            .iter()
            .flatten()
            .filter(|&&value| value == low || value == high)
            .count() as f64;
        assert!(
            (event.values()[&format!("dimension.{dimension}.spectral_sm")] - spectral_sum / 2.0)
                .abs()
                < 1e-6
        );
        assert!(
            (event.values()[&format!("dimension.{dimension}.mean_abs_first_difference")]
                - first_sum / 6.0)
                .abs()
                < 1e-6
        );
        assert!(
            (event.values()[&format!("dimension.{dimension}.mean_abs_third_difference")]
                - third_sum / 2.0)
                .abs()
                < 1e-6
        );
        assert!(
            (event.values()[&format!("dimension.{dimension}.saturation_fraction")]
                - saturation_count / 8.0)
                .abs()
                < 1e-12
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks vector episode overshoot, action metrics, and fifo replay"
)]
fn vector_completed_episode_overshoot_keeps_all_actions_and_fifo_replay() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    agent.world_model.reinforce.max_episode_steps = 4;
    agent.replay_capacity_episodes = Some(2);
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: (lane == 0).then_some(2),
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: None,
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    agent
        .collect_vectorized(&mut lanes, 2, &mut StdRng::seed_from_u64(952))
        .expect("collect_vectorized succeeds");
    let event = agent
        .action_measurements
        .take()
        .expect("the value is present")
        .finish(7)
        .expect("finish succeeds");
    let logged = actions.borrow();
    assert_eq!(logged.len(), 8); // four complete sweeps, including the target overshoot lane
    assert_eq!(event.values()["decisions"], 8.0);
    assert_eq!(event.values()["windows"], 3.0);
    assert_eq!(event.values()["first_differences"], 5.0);
    assert_eq!(event.values()["third_differences"], 1.0);
    assert_eq!(event.values()["saturation_decisions"], 8.0);
    assert_eq!(agent.replay.len(), 2);
    assert!(agent.replay[0].terminated); // second lane-0 episode survives FIFO eviction
    assert_eq!(agent.replay[0].len, 2);
    assert!(!agent.replay[1].terminated); // lane-1 collector-cap episode is bootstrap-able
    assert_eq!(agent.replay[1].len, 4);
    assert_eq!(agent.replay[0].rewards, vec![0.5; 2]);
    assert_eq!(agent.replay[1].rewards, vec![1.5; 4]);
    let lane_zero: Vec<_> = logged
        .iter()
        .filter(|(lane, _)| *lane == 0)
        .map(|(_, action)| action.clone())
        .collect();
    let lane_one: Vec<_> = logged
        .iter()
        .filter(|(lane, _)| *lane == 1)
        .map(|(_, action)| action.clone())
        .collect();
    assert_eq!(agent.replay[0].actions, lane_zero[2..4].concat());
    assert_eq!(agent.replay[1].actions, lane_one.concat());
    for dimension in 0..2 {
        let windows = [&lane_zero[0..2], &lane_zero[2..4], &lane_one[0..4]];
        let first_sum: f64 = windows
            .iter()
            .flat_map(|window| {
                window
                    .windows(2)
                    .map(move |pair| f64::from((pair[1][dimension] - pair[0][dimension]).abs()))
            })
            .sum();
        let third_sum: f64 = windows
            .iter()
            .filter(|window| window.len() == 4)
            .map(|window| {
                f64::from(
                    (window[3][dimension] - 3.0 * window[2][dimension]
                        + 3.0 * window[1][dimension]
                        - window[0][dimension])
                        .abs(),
                )
            })
            .sum();
        let spectral_weighted: f64 = windows
            .iter()
            .map(|window| {
                let trace: Vec<_> = window.iter().map(|action| action[dimension]).collect();
                analytic_window_spectral(&trace) * trace.len() as f64
            })
            .sum::<f64>()
            / 8.0;
        let (low, high) = [(-2.0, 4.0), (-1.0, 3.0)][dimension];
        let saturation_count = windows
            .iter()
            .flat_map(|window| window.iter())
            .filter(|action| action[dimension] == low || action[dimension] == high)
            .count() as f64;
        assert!(
            (event.values()[&format!("dimension.{dimension}.spectral_sm")] - spectral_weighted)
                .abs()
                < 1e-6
        );
        assert!(
            (event.values()[&format!("dimension.{dimension}.mean_abs_first_difference")]
                - first_sum / 5.0)
                .abs()
                < 1e-6
        );
        assert!(
            (event.values()[&format!("dimension.{dimension}.mean_abs_third_difference")]
                - third_sum)
                .abs()
                < 1e-6
        );
        assert!(
            (event.values()[&format!("dimension.{dimension}.saturation_fraction")]
                - saturation_count / 8.0)
                .abs()
                < 1e-12
        );
    }
}

#[must_use]
fn analytic_n4_spectral(action: &[f32]) -> f64 {
    assert_eq!(action.len(), 4);
    let [a, b, c, d] = action else { unreachable!() };
    let k1 = (f64::from(*a) - f64::from(*c)).hypot(f64::from(*d) - f64::from(*b));
    let k2 = (f64::from(*a) - f64::from(*b) + f64::from(*c) - f64::from(*d)).abs();
    (k1 + k2) / 12.0
}

#[must_use]
fn analytic_window_spectral(action: &[f32]) -> f64 {
    match action {
        [a, b] => (f64::from(*b) - f64::from(*a)).abs() / 4.0,
        [_, _, _, _] => analytic_n4_spectral(action),
        _ => panic!("fixture expects N=2 or N=4"),
    }
}

#[test]
fn failed_vector_sweep_discards_measurements_without_partial_rows() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: None,
            truncate_at: None,
            fail_step_at: (lane == 1).then_some(1),
            fail_reset_at: None,
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    let error = agent
        .collect_vectorized(&mut lanes, 1, &mut StdRng::seed_from_u64(96))
        .expect_err("collect_vectorized is refused");
    assert!(
        matches!(error, crate::OniroError::Component(ref msg) if msg == "synthetic vector step failure")
    );
    assert_eq!(actions.borrow().len(), 1); // lane 0 stepped, but step_all returned no rows
    assert!(agent.action_measurements.is_none());
}

#[test]
fn failed_vector_masked_reset_discards_measured_sweep() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    agent.world_model.reinforce.max_episode_steps = 1;
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: None,
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: Some(2),
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    let error = agent
        .collect_vectorized(&mut lanes, 1, &mut StdRng::seed_from_u64(961))
        .expect_err("collect_vectorized is refused");
    assert!(
        matches!(error, crate::OniroError::Component(ref msg) if msg == "synthetic vector reset failure")
    );
    assert_eq!(actions.borrow().len(), 2);
    assert!(agent.action_measurements.is_none());
}

#[test]
fn undersized_vector_measurements_fail_before_reset_all() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: None,
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: Some(1),
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    let error = agent
        .collect_vectorized(&mut lanes, 1, &mut StdRng::seed_from_u64(964))
        .expect_err("collect_vectorized is refused");
    assert!(matches!(error, crate::OniroError::Component(ref msg) if msg.contains("smoothness")));
    assert!(actions.borrow().is_empty());
    assert!(agent.action_measurements.is_none());
}

#[test]
fn vector_capacity_is_checked_before_round_lane_rebuild() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    agent.vec_round = 7;
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..1025)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: None,
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: None,
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    let rebuilds = Cell::new(0);
    let rebuild = |_: u64| -> crate::Result<Lanes<Continuous>> {
        rebuilds.set(rebuilds.get() + 1);
        Err(crate::OniroError::Component(
            "rebuild should not run".into(),
        ))
    };
    let mut lane_set = crate::round_loop::LaneSet {
        lanes: &mut lanes,
        rebuild: &rebuild,
    };
    let error = agent
        .collect_round_vectorized(&mut lane_set, 1, &mut StdRng::seed_from_u64(962))
        .expect_err("collect_round_vectorized is refused");
    assert!(
        matches!(error, crate::OniroError::Component(ref message) if message.contains("smoothness"))
    );
    assert_eq!(rebuilds.get(), 0);
    assert_eq!(agent.vec_round, 8);
    assert!(agent.action_measurements.is_none());
}

#[test]
fn vector_rebuild_error_discards_interval_and_keeps_round_seed_order() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    agent.vec_round = 3;
    let actions = Rc::new(RefCell::new(Vec::new()));
    let envs = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: None,
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: None,
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(envs, None).expect("native succeeds");
    let seen_seed = Cell::new(None);
    let rebuild = |seed| -> crate::Result<Lanes<Continuous>> {
        seen_seed.set(Some(seed));
        Err(crate::OniroError::Component(
            "synthetic rebuild failure".into(),
        ))
    };
    let mut lane_set = crate::round_loop::LaneSet {
        lanes: &mut lanes,
        rebuild: &rebuild,
    };
    let expected_seed = agent.seed.wrapping_add(3 * 2);
    let error = agent
        .collect_round_vectorized(&mut lane_set, 1, &mut StdRng::seed_from_u64(963))
        .expect_err("collect_round_vectorized is refused");
    assert!(
        matches!(error, crate::OniroError::Component(ref message) if message == "synthetic rebuild failure")
    );
    assert_eq!(seen_seed.get(), Some(expected_seed));
    assert_eq!(agent.vec_round, 4);
    assert!(agent.action_measurements.is_none());
}

#[test]
fn rebuilt_wider_lane_pool_fails_capacity_check_before_reset() {
    let _guard = crate::test_rng_guard();
    let mut agent = tiny_agent();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(2, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let actions = Rc::new(RefCell::new(Vec::new()));
    let persistent = (0..2)
        .map(|lane| VectorEnv {
            lane,
            actions: actions.clone(),
            step: 0,
            terminate_at: None,
            truncate_at: None,
            fail_step_at: None,
            fail_reset_at: None,
            resets: 0,
            reset_log: None,
        })
        .collect();
    let mut lanes = Lanes::<Continuous>::native(persistent, None).expect("native succeeds");
    let rebuild = |_: u64| -> crate::Result<Lanes<Continuous>> {
        let wider = (0..3)
            .map(|lane| VectorEnv {
                lane,
                actions: actions.clone(),
                step: 0,
                terminate_at: None,
                truncate_at: None,
                fail_step_at: None,
                fail_reset_at: Some(1),
                resets: 0,
                reset_log: None,
            })
            .collect();
        Lanes::<Continuous>::native(wider, None)
    };
    let mut lane_set = crate::round_loop::LaneSet {
        lanes: &mut lanes,
        rebuild: &rebuild,
    };
    let error = agent
        .collect_round_vectorized(&mut lane_set, 1, &mut StdRng::seed_from_u64(965))
        .expect_err("collect_round_vectorized is refused");
    assert!(matches!(error, crate::OniroError::Component(ref msg) if msg.contains("smoothness")));
    assert!(actions.borrow().is_empty());
    assert!(agent.action_measurements.is_none());
}

#[test]
fn enabled_scalar_measurement_preserves_recurrent_replay_update_and_host_rng() {
    struct Pipeline {
        actions: Vec<Vec<f32>>,
        episode: EpisodeData,
        recurrent: Vec<f32>,
        loss: f32,
        next_rng: u64,
        event: Option<crate::MetricEvent>,
    }

    #[must_use]
    fn pipeline(measure: bool) -> Pipeline {
        let mut agent = tiny_agent();
        if measure {
            agent.action_measurements = Some(
                ActionMeasurements::try_new(1, Some(&[(-2.0, 4.0), (-1.0, 3.0)]))
                    .expect("ActionMeasurements::try_new succeeds"),
            );
        }
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut env = LoggedEnv {
            actions: log.clone(),
            step: 0,
            fail_step: None,
            fail_reset: false,
        };
        let mut rng = StdRng::seed_from_u64(97);
        let mut observation = env.reset().expect("reset succeeds");
        let mut h = agent.begin_state(1);
        let mut episode = dreamer_continuous::empty_episode();
        let mut episode_steps = 0;
        while !agent
            .advance_one(
                &mut env,
                &mut observation,
                &mut h,
                &mut episode,
                &mut episode_steps,
                &mut rng,
                4,
            )
            .expect("advance_one succeeds")
        {}
        replay::push_replay_capped(&mut agent.replay, episode, agent.replay_capacity_episodes);
        let recurrent = h
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds");
        let loss = agent.update_round(&mut rng).expect("update_round succeeds");
        let next_rng = rng.random::<u64>();
        let event = agent
            .action_measurements
            .take()
            .map(|measurement| measurement.finish(1).expect("finish succeeds"));
        let logged_actions = log.borrow().clone();
        Pipeline {
            actions: logged_actions,
            episode: agent.replay.remove(0),
            recurrent,
            loss,
            next_rng,
            event,
        }
    }

    let _guard = crate::test_rng_guard();
    let measured = pipeline(true);
    let plain = pipeline(false);
    assert_eq!(measured.actions, plain.actions);
    assert_eq!(measured.episode.observations, plain.episode.observations);
    assert_eq!(measured.episode.actions, plain.episode.actions);
    assert_eq!(measured.episode.rewards, plain.episode.rewards);
    assert_eq!(measured.episode.len, plain.episode.len);
    assert_eq!(measured.episode.terminated, plain.episode.terminated);
    assert_eq!(measured.recurrent, plain.recurrent);
    assert_eq!(measured.loss, plain.loss);
    assert_eq!(measured.next_rng, plain.next_rng);
    assert!(plain.event.is_none());
    let event = measured.event.as_ref().expect("the value is present");
    assert_eq!(event.values()["decisions"], 2.0);
    assert_eq!(event.values()["windows"], 1.0);
    for dimension in 0..2 {
        let delta =
            f64::from(measured.actions[1][dimension] - measured.actions[0][dimension]).abs();
        assert!(
            (event.values()[&format!("dimension.{dimension}.spectral_sm")] - delta / 4.0).abs()
                < 1e-6
        );
        assert!(
            (event.values()[&format!("dimension.{dimension}.mean_abs_first_difference")] - delta)
                .abs()
                < 1e-6
        );
    }
}

#[test]
fn prefill_measurement_owner_survives_browser_steps_without_per_step_flushes() {
    use crate::driver::StepTrainer;
    let _guard = crate::test_rng_guard();
    let mut config = super::super::DreamerConfig::default();
    config.seed = 11;
    config.rounds = 1;
    config.episodes_per_round = 1;
    config.pretrain_wm_steps = 0;
    config.wm_steps_per_round = 1;
    config.ac_steps_per_round = 1;
    config.imag_batch = 2;
    config.imag_horizon = 2;
    config.world_model.rssm.hidden = 8;
    config.world_model.rssm.classes = 4;
    config.world_model.batch_size = 2;
    config.world_model.window = 2;
    config.world_model.warmup = 1;
    config.world_model.reinforce.max_episode_steps = 2;
    let device = backend::device();
    device.seed(config.seed);
    let mut agent = DreamerContinuous::new(&config, 3, 1, vec![-2.0], vec![2.0], &device);
    let make_env = |seed| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum);
    let mut rng = StdRng::seed_from_u64(config.seed);
    agent
        .prefill(&make_env, config.seed, 1, &mut rng)
        .expect("prefill succeeds");
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&[(-2.0, 2.0)]))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let mut env = make_env(config.seed).expect("make_env succeeds");
    let observation = env.reset().expect("reset succeeds");
    let h = agent.begin_state(1);
    let mut trainer = super::super::DreamerStepper::new(
        super::super::ContinuousStepFace {
            agent,
            env,
            observation,
            h,
            episode_steps: 0,
            cur: dreamer_continuous::empty_episode(),
            episodes_this_round: 0,
            max_episode_steps: 2,
            episodes_per_round: 1,
            display_envs: Vec::new(),
            display_obs: Vec::new(),
            display_states: Vec::new(),
            display_rng: StdRng::seed_from_u64(config.seed),
            make_env: Box::new(make_env),
        },
        rng,
        1,
    );
    assert!(trainer.step().expect("step succeeds").is_none());
    assert!(trainer.face.agent.action_measurements.is_some());
    assert!(trainer.step().expect("step succeeds").is_some());
    let event = trainer
        .take_smoothness_event()
        .expect("take_smoothness_event succeeds");
    assert_eq!(event.values()["decisions"], 2.0);
    assert_eq!(event.values()["windows"], 1.0);
    assert_eq!(event.values()["first_differences"], 1.0);
}
