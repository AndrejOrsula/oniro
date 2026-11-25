#![expect(
    clippy::field_reassign_with_default,
    reason = "Test config builders assign fields sequentially."
)]
use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Tensor, TensorData};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::{
    LEARNER_THREAD_NAME, MAX_LEARNER_UPDATES_PER_CYCLE, NextSample, RealtimeConfig, Sample,
    map_learner_spawn,
};
use crate::OniroError;
use crate::sac::SacD;
use crate::sac_continuous::SacConfig;
use crate::toolkit::backend;
use crate::toolkit::env::{CartPole, DiscreteEnv, EnvStep};
use crate::toolkit::nets::PolicyNet;
use crate::toolkit::replay::TransitionReplay;
use rand::rngs::StdRng;
use std::io::ErrorKind;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};
use std::{io, thread};

#[derive(Clone)]
struct ActionLogEnv(Arc<Mutex<Vec<usize>>>);

impl DiscreteEnv for ActionLogEnv {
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
        self.0
            .lock()
            .expect("test fixture operation succeeds")
            .push(action);
        Ok(EnvStep {
            observation: vec![0.0],
            reward: 1.0,
            terminated: false,
            truncated: false,
        })
    }
}

struct BoundaryLogEnv {
    actions: Arc<Mutex<Vec<usize>>>,
    boundaries: Vec<(bool, bool)>,
    resets: Arc<AtomicUsize>,
    index: usize,
}

impl DiscreteEnv for BoundaryLogEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        self.resets.fetch_add(1, Ordering::SeqCst);
        Ok(vec![0.0])
    }

    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        self.actions
            .lock()
            .expect("test fixture operation succeeds")
            .push(action);
        let (terminated, truncated) = self.boundaries.get(self.index).copied().unwrap_or_default();
        self.index += 1;
        Ok(EnvStep {
            observation: vec![0.0],
            reward: 1.0,
            terminated,
            truncated,
        })
    }
}

struct ExtremeActorPolicyParams;

impl ModuleMapper for ExtremeActorPolicyParams {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (id, tensor, mapper) = param.consume();
        let dims = tensor.dims();
        let value = match dims.as_slice() {
            [1, 16] => 2.0,
            [16, 2] => 1.0,
            [16 | 2] => 0.0,
            other => panic!("unexpected realtime policy parameter shape {other:?}"),
        };
        let device = tensor.device();
        Param::from_mapped_value(id, Tensor::full(dims, value, &device), mapper)
    }
}

struct NonFinitePolicyParams;

impl ModuleMapper for NonFinitePolicyParams {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (id, tensor, mapper) = param.consume();
        let values = Tensor::full(tensor.dims(), f32::NAN, &tensor.device());
        Param::from_mapped_value(id, values, mapper)
    }
}

struct ExtremeActorObservationEnv(Arc<AtomicUsize>);

impl DiscreteEnv for ExtremeActorObservationEnv {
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
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(EnvStep {
            observation: vec![f32::MAX],
            reward: 0.0,
            terminated: false,
            truncated: false,
        })
    }
}

#[must_use]
fn actor_test_config(actor_steps: usize, max_episode_steps: usize) -> RealtimeConfig {
    let mut sac = SacConfig::default();
    sac.max_episode_steps = max_episode_steps;
    RealtimeConfig {
        sac,
        actor_steps,
        tick_hz: None,
        update_to_data_ratio: 1.0,
        weight_sync_every: 1,
        queue_cap: actor_steps.max(1),
        eval_episodes: 1,
        seed: 17,
    }
}

#[test]
fn realtime_actor_rejects_non_finite_logits_before_sampling_or_stepping() {
    let _guard = crate::test_rng_guard();
    let mut config = actor_test_config(1, 1);
    config.sac.hidden = 16;
    config.sac.warmup_steps = 0;
    let dev = backend::device();
    let policy = PolicyNet::new(1, 16, 2, &dev).map(&mut ExtremeActorPolicyParams);
    let logits = policy
        .forward(Tensor::from_data(
            TensorData::new(vec![f32::MAX], [1, 1]),
            &dev,
        ))
        .into_data()
        .try_to_vec::<f32>()
        .expect("policy logits export");
    assert_eq!(logits, [f32::INFINITY, f32::INFINITY]);

    let steps_called = Arc::new(AtomicUsize::new(0));
    let mut env = ExtremeActorObservationEnv(Arc::clone(&steps_called));
    let (tx, rx) = mpsc::sync_channel(config.queue_cap);
    let (weight_tx, weight_rx) = super::latest_snapshot_channel::<PolicyNet>();
    assert!(weight_tx.publish(policy));

    let result = super::actor_loop(&config, 1, 2, &mut env, tx, &weight_rx);

    assert_eq!(
        steps_called.load(Ordering::SeqCst),
        0,
        "invalid logits must not reach env.step"
    );
    assert_eq!(
        rx.try_iter().count(),
        0,
        "invalid logits must not publish a sample"
    );
    let Err(error) = result else {
        panic!("non-finite realtime policy logits must abort acting");
    };
    assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
    assert!(error.to_string().contains("non-finite"), "{error}");
}

#[test]
fn actor_counts_full_queue_drops_and_sends_the_first_transition() {
    let mut config = actor_test_config(4, 4);
    config.queue_cap = 1;
    let action_log = Arc::new(Mutex::new(Vec::new()));
    let mut env = ActionLogEnv(Arc::clone(&action_log));
    let (tx, rx) = mpsc::sync_channel(config.queue_cap);
    let (_weight_tx, weight_rx) = super::latest_snapshot_channel::<PolicyNet>();

    let run =
        super::actor_loop(&config, 1, 2, &mut env, tx, &weight_rx).expect("actor_loop succeeds");
    let actions = action_log.lock().expect("the lock is not poisoned").clone();
    assert_eq!(actions.len(), 4);
    assert_eq!(run.stats.steps, 4);
    assert_eq!(run.stats.dropped, 3);
    let sample = rx.try_recv().expect("try_recv succeeds");
    assert_eq!(sample.obs, vec![0.0]);
    assert_eq!(sample.action, actions[0]);
    assert_eq!(sample.reward, 1.0);
    assert_eq!(sample.next_obs, vec![0.0]);
    assert!(!sample.done);
}

#[test]
fn actor_resets_on_termination_truncation_and_the_episode_cap() {
    let config = actor_test_config(4, 2);
    let actions = Arc::new(Mutex::new(Vec::new()));
    let resets = Arc::new(AtomicUsize::new(0));
    let mut env = BoundaryLogEnv {
        actions: Arc::clone(&actions),
        boundaries: vec![(true, false), (false, true), (false, false), (false, false)],
        resets: Arc::clone(&resets),
        index: 0,
    };
    let (tx, _rx) = mpsc::sync_channel(config.queue_cap);
    let (_weight_tx, weight_rx) = super::latest_snapshot_channel::<PolicyNet>();

    let run =
        super::actor_loop(&config, 1, 2, &mut env, tx, &weight_rx).expect("actor_loop succeeds");

    assert_eq!(resets.load(Ordering::SeqCst), 4);
    assert_eq!(actions.lock().expect("the lock is not poisoned").len(), 4);
    assert_eq!(run.stats.returns, vec![1.0, 1.0, 2.0]);
}

#[test]
fn actor_stops_without_counting_a_transition_the_learner_cannot_receive() {
    let config = actor_test_config(4, 10);
    let actions = Arc::new(Mutex::new(Vec::new()));
    let mut env = ActionLogEnv(Arc::clone(&actions));
    let (tx, rx) = mpsc::sync_channel(config.queue_cap);
    drop(rx);
    let (_weight_tx, weight_rx) = super::latest_snapshot_channel::<PolicyNet>();

    let run =
        super::actor_loop(&config, 1, 2, &mut env, tx, &weight_rx).expect("actor_loop succeeds");
    assert_eq!(actions.lock().expect("the lock is not poisoned").len(), 1);
    assert_eq!(run.stats.steps, 0);
    assert_eq!(run.stats.dropped, 0);
}

struct DisconnectAfterEnv {
    actions: Arc<Mutex<Vec<usize>>>,
    receiver: Arc<Mutex<Option<Receiver<Sample>>>>,
    step: usize,
}

impl DiscreteEnv for DisconnectAfterEnv {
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
        self.actions
            .lock()
            .expect("test fixture operation succeeds")
            .push(action);
        self.step += 1;
        if self.step == 3 {
            self.receiver
                .lock()
                .expect("test fixture operation succeeds")
                .take();
        }
        Ok(EnvStep {
            observation: vec![0.0],
            reward: 1.0,
            terminated: false,
            truncated: false,
        })
    }
}

#[test]
fn actor_stops_after_an_accepted_prefix_when_the_learner_disconnects() {
    let config = actor_test_config(5, 20);
    let actions = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::sync_channel(config.queue_cap);
    let receiver = Arc::new(Mutex::new(Some(rx)));
    let mut env = DisconnectAfterEnv {
        actions: Arc::clone(&actions),
        receiver: Arc::clone(&receiver),
        step: 0,
    };
    let (_weight_tx, weight_rx) = super::latest_snapshot_channel::<PolicyNet>();

    let run =
        super::actor_loop(&config, 1, 2, &mut env, tx, &weight_rx).expect("actor_loop succeeds");

    assert_eq!(actions.lock().expect("the lock is not poisoned").len(), 3);
    assert_eq!(run.stats.steps, 2);
    assert!(receiver.lock().expect("the lock is not poisoned").is_none());
}

struct StepErrorEnv;

impl DiscreteEnv for StepErrorEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![0.0])
    }

    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        Err(OniroError::Component(
            "realtime test step failure".to_string(),
        ))
    }
}

struct PanicEnv;

impl DiscreteEnv for PanicEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![0.0])
    }

    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        panic!("realtime test step panic")
    }
}

#[test]
fn actor_step_error_is_collect_phase_and_disconnects_the_learner() {
    let config = actor_test_config(1, 10);
    let mut env = StepErrorEnv;
    let (tx, rx) = mpsc::sync_channel(1);
    let (_weight_tx, weight_rx) = super::latest_snapshot_channel::<PolicyNet>();
    let Err(error) = super::actor_loop(&config, 1, 2, &mut env, tx, &weight_rx) else {
        panic!("step failure must be returned");
    };
    assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
    assert!(error.to_string().contains("step failure"));
    assert!(matches!(rx.try_recv(), Err(TryRecvError::Disconnected)));
}

/// An actor panic is not turned into an error: it reaches the caller, and only after the scoped
/// learner, disconnected by the actor's dropped sender, has finished (else this would hang).
#[test]
fn an_actor_panic_reaches_the_caller_after_the_learner_finishes() {
    let _guard = crate::test_rng_guard();
    let config = actor_test_config(5, 10);
    let (finished, outcome) = mpsc::channel();
    let run = thread::spawn(move || {
        let joined =
            thread::spawn(move || super::train_realtime_sac(&config, &|_seed| Ok(PanicEnv))).join();
        finished
            .send(joined.is_err())
            .expect("the receiver is alive");
    });
    let unwound = outcome
        .recv_timeout(Duration::from_mins(1))
        .expect("an actor panic must not leave the run waiting on the learner");
    assert!(
        unwound,
        "the actor's panic must reach the caller, not become an error"
    );
    run.join().expect("the thread does not panic");
}

#[test]
fn learner_thread_creation_is_named_and_fallible() {
    // Scan only the production code above this module, which would otherwise match itself.
    let production = include_str!("realtime.rs");
    assert!(production.contains("thread::Builder::new()"));
    assert!(production.contains("oniro-realtime-sac-learner"));
    let infallible_spawn = ["thread", "::spawn("].concat();
    assert!(!production.contains(&infallible_spawn));

    let error = map_learner_spawn::<()>(Err(io::Error::new(
        ErrorKind::WouldBlock,
        "injected thread limit",
    )))
    .expect_err("thread creation failure must remain a Result error");
    assert!(
        matches!(&error, OniroError::Component(message) if message.contains("injected thread limit")),
        "{error}"
    );

    let observed_name = thread::scope(|scope| {
        super::spawn_learner_thread(scope, || thread::current().name().map(str::to_owned))
            .expect("spawn_learner_thread succeeds")
            .join()
            .expect("the thread does not panic")
    });
    assert_eq!(observed_name.as_deref(), Some(LEARNER_THREAD_NAME));
}

#[test]
fn sac_update_cancellation_restores_state_between_backend_phases() {
    use rand::SeedableRng;
    let _guard = crate::test_rng_guard();
    let mut config = SacConfig::default();
    config.hidden = 8;
    config.batch_size = 1;
    let dev = backend::device();
    let mut learner = SacD::new(&config.hyper(), 1, 2, &dev);
    let mut replay =
        TransitionReplay::try_new(2, 1, 1).expect("TransitionReplay::try_new succeeds");
    replay
        .try_push(&[0.0], &[0.0], 0.25, &[0.1], false)
        .expect("try_push succeeds");
    let mut rng = StdRng::seed_from_u64(7);
    let mut checks = 0usize;

    let completed = learner
        .try_update_interruptible(&replay, &mut rng, || {
            checks += 1;
            checks == 7
        })
        .expect("try_update_interruptible succeeds");
    assert!(!completed);
    assert_eq!(checks, 7, "cancellation fired after actor backward");

    learner
        .try_update(&replay, &mut rng)
        .expect("all moved modules were restored before cancellation returned");
    let (resumed_loss, _) = learner.take_health().expect("take_health succeeds");
    assert!(resumed_loss.is_some_and(f32::is_finite));
    let _snapshot = learner.actor_snapshot();
}

struct ResetErrorEnv;

#[derive(Clone, Copy)]
enum ReviewEvalFailure {
    Reset,
    Step,
    ClassifiedReset,
}

struct ReviewEvalFailureEnv(ReviewEvalFailure);

impl DiscreteEnv for ReviewEvalFailureEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        match self.0 {
            ReviewEvalFailure::Reset => Err(OniroError::Component(
                "review eval reset failure".to_string(),
            )),
            ReviewEvalFailure::Step => Ok(vec![0.0]),
            ReviewEvalFailure::ClassifiedReset => Err(OniroError::Phase {
                phase: crate::TrainerPhase::Collect,
                error: Box::new(OniroError::Component(
                    "review eval preclassified reset failure".to_string(),
                )),
            }),
        }
    }

    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        match self.0 {
            ReviewEvalFailure::Step => Err(OniroError::Component(
                "review eval step failure".to_string(),
            )),
            ReviewEvalFailure::Reset | ReviewEvalFailure::ClassifiedReset => {
                unreachable!("reset failure prevents evaluation stepping")
            }
        }
    }
}

#[must_use]
fn review_cpu_eval_policy() -> PolicyNet {
    let dev = backend::device();
    dev.seed(47);
    PolicyNet::new(1, 4, 2, &dev)
}

#[test]
fn review_cpu_realtime_greedy_eval_env_creation_error_is_evaluate_phase() {
    let _guard = crate::test_rng_guard();
    let policy = review_cpu_eval_policy();
    let error = super::greedy_eval::<ReviewEvalFailureEnv, _>(
        &policy,
        &|_| {
            Err(OniroError::Component(
                "review eval env creation failure".to_string(),
            ))
        },
        1,
        23,
        1,
        1,
    )
    .expect_err("final evaluation env creation failure must propagate");

    assert_eq!(error.phase(), Some(crate::TrainerPhase::Evaluate));
    assert!(
        error
            .to_string()
            .contains("review eval env creation failure")
    );
}

#[test]
fn review_cpu_realtime_greedy_eval_reset_error_is_evaluate_phase() {
    let _guard = crate::test_rng_guard();
    let policy = review_cpu_eval_policy();
    let error = super::greedy_eval(
        &policy,
        &|_| Ok(ReviewEvalFailureEnv(ReviewEvalFailure::Reset)),
        1,
        23,
        1,
        1,
    )
    .expect_err("final evaluation reset failure must propagate");

    assert_eq!(error.phase(), Some(crate::TrainerPhase::Evaluate));
    assert!(error.to_string().contains("review eval reset failure"));
}

#[test]
fn review_cpu_realtime_greedy_eval_step_error_is_evaluate_phase() {
    let _guard = crate::test_rng_guard();
    let policy = review_cpu_eval_policy();
    let error = super::greedy_eval(
        &policy,
        &|_| Ok(ReviewEvalFailureEnv(ReviewEvalFailure::Step)),
        1,
        23,
        1,
        1,
    )
    .expect_err("final evaluation step failure must propagate");

    assert_eq!(error.phase(), Some(crate::TrainerPhase::Evaluate));
    assert!(error.to_string().contains("review eval step failure"));
}

#[test]
fn review_cpu_realtime_final_eval_rejects_non_finite_policy_head() {
    let _guard = crate::test_rng_guard();
    let dev = backend::device();
    let policy = PolicyNet::new(1, 16, 2, &dev).map(&mut NonFinitePolicyParams);
    let actions = Arc::new(Mutex::new(Vec::new()));
    let error = super::greedy_eval::<ActionLogEnv, _>(
        &policy,
        &|_| Ok(ActionLogEnv(Arc::clone(&actions))),
        1,
        23,
        1,
        1,
    )
    .expect_err("non-finite final evaluation policy must fail");

    assert_eq!(error.phase(), Some(crate::TrainerPhase::Evaluate));
    assert!(matches!(
        error,
        OniroError::Phase { error: inner, .. }
            if inner.to_string().contains("realtime SAC")
                && inner.to_string().contains("non-finite")
    ));
    assert!(
        actions.lock().expect("the lock is not poisoned").is_empty(),
        "invalid policy acted"
    );
}

#[test]
fn review_cpu_realtime_greedy_eval_preserves_existing_error_phase() {
    let _guard = crate::test_rng_guard();
    let policy = review_cpu_eval_policy();
    let error = super::greedy_eval(
        &policy,
        &|_| Ok(ReviewEvalFailureEnv(ReviewEvalFailure::ClassifiedReset)),
        1,
        23,
        1,
        1,
    )
    .expect_err("preclassified final evaluation failure must propagate");

    assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
    assert!(
        error
            .to_string()
            .contains("review eval preclassified reset failure")
    );
}

impl DiscreteEnv for ResetErrorEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Err(OniroError::Component(
            "realtime test reset failure".to_string(),
        ))
    }

    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        unreachable!("reset failure prevents stepping")
    }
}

#[test]
fn invalid_realtime_controls_fail_before_env_creation() {
    let cases = vec![
        (f32::NAN, None, "ratio NaN"),
        (f32::INFINITY, None, "ratio infinity"),
        (f32::NEG_INFINITY, None, "ratio negative infinity"),
        (f32::MAX, None, "ratio unrepresentable for actor horizon"),
        (-1.0, None, "ratio negative"),
        (0.0, None, "ratio zero"),
        (1.0, Some(f32::NAN), "tick NaN"),
        (1.0, Some(f32::INFINITY), "tick infinity"),
        (1.0, Some(-1.0), "tick negative"),
        (1.0, Some(f32::MAX), "subnormal tick period"),
        (1.0, Some(f32::MIN_POSITIVE), "overflowing tick period"),
    ];

    for (ratio, tick_hz, label) in cases {
        let mut config = RealtimeConfig::default();
        config.update_to_data_ratio = ratio;
        config.tick_hz = tick_hz;
        let env_calls = Arc::new(AtomicUsize::new(0));
        let calls = Arc::clone(&env_calls);
        let make_env = move |seed| {
            calls.fetch_add(1, Ordering::SeqCst);
            CartPole::try_new(seed)
        };

        let result = super::train_realtime_sac::<CartPole, _>(&config, &make_env);
        assert!(
            matches!(result, Err(OniroError::InvalidConfig(_))),
            "{label} did not return InvalidConfig"
        );
        assert_eq!(
            env_calls.load(Ordering::SeqCst),
            0,
            "{label} acquired an environment before validation"
        );
    }
}

#[test]
fn extreme_realtime_capacities_fail_before_env_creation() {
    let mut actor_steps = RealtimeConfig::default();
    actor_steps.actor_steps = usize::MAX;
    let mut queue_cap = RealtimeConfig::default();
    queue_cap.queue_cap = usize::MAX;
    let mut weight_sync = RealtimeConfig::default();
    weight_sync.weight_sync_every = usize::MAX;
    let mut eval_episodes = RealtimeConfig::default();
    eval_episodes.eval_episodes = usize::MAX;

    for (config, field) in [
        (actor_steps, "actor_steps"),
        (queue_cap, "queue_cap"),
        (weight_sync, "weight_sync_every"),
        (eval_episodes, "episodes"),
    ] {
        let env_calls = Arc::new(AtomicUsize::new(0));
        let calls = Arc::clone(&env_calls);
        let make_env = move |seed| {
            calls.fetch_add(1, Ordering::SeqCst);
            CartPole::try_new(seed)
        };
        let error = super::train_realtime_sac::<CartPole, _>(&config, &make_env)
            .expect_err("extreme resource controls must fail closed");
        assert!(
            matches!(&error, OniroError::InvalidConfig(message) if message.contains(field)),
            "the rejection must name {field}: {error}"
        );
        assert_eq!(
            env_calls.load(Ordering::SeqCst),
            0,
            "{field} acquired an environment before validation"
        );
    }
}

#[test]
fn sac_fields_realtime_does_not_read_are_refused_before_env_creation() {
    fn assert_refused(field: &str, change: impl FnOnce(&mut SacConfig)) {
        let mut config = RealtimeConfig::default();
        change(&mut config.sac);
        let env_calls = Arc::new(AtomicUsize::new(0));
        let calls = Arc::clone(&env_calls);
        let make_env = move |seed| {
            calls.fetch_add(1, Ordering::SeqCst);
            CartPole::try_new(seed)
        };
        let error = super::train_realtime_sac::<CartPole, _>(&config, &make_env)
            .expect_err("a SAC field realtime does not read must be refused");
        assert!(
            matches!(&error, OniroError::InvalidConfig(message) if message.contains(field)),
            "the rejection must name sac.{field}: {error}"
        );
        assert_eq!(env_calls.load(Ordering::SeqCst), 0, "{field}");
    }

    assert_refused("seed", |sac| sac.seed = 1);
    assert_refused("updates_per_iter", |sac| sac.updates_per_iter = 2);
    assert_refused("iterations", |sac| sac.iterations = 10);
    assert_refused("eval_every", |sac| sac.eval_every = 10);
    assert_refused("eval_episodes", |sac| sac.eval_episodes = 1);
    assert_refused("lr_schedule", |sac| sac.lr_schedule.warmup = 0.1);
    assert_refused("schedule", |sac| {
        sac.schedule = Some(crate::ScheduleSpan {
            offset: 0,
            horizon: 10,
        });
    });
}

#[test]
fn extreme_finite_ratio_is_rejected_and_internal_work_stays_capped() {
    let mut config = RealtimeConfig::default();
    config.update_to_data_ratio = f32::MAX;
    assert!(config.validate().is_err());

    assert_eq!(super::update_budget(f32::MAX, usize::MAX, 0), usize::MAX);
    assert_eq!(
        super::updates_for_cycle(usize::MAX, 0),
        MAX_LEARNER_UPDATES_PER_CYCLE
    );
    assert_eq!(
        super::updates_for_cycle(usize::MAX, MAX_LEARNER_UPDATES_PER_CYCLE),
        MAX_LEARNER_UPDATES_PER_CYCLE
    );
    assert_eq!(super::updates_for_cycle(3, 0), 3);
    assert_eq!(super::updates_for_cycle(3, 3), 0);
}

#[test]
fn learner_cycle_cap_handles_extreme_finite_ratio() {
    let _guard = crate::test_rng_guard();
    let mut sac = SacConfig::default();
    sac.hidden = 16;
    sac.batch_size = 1;
    sac.warmup_steps = 0;
    sac.replay_cap = 8;
    let config = RealtimeConfig {
        sac,
        actor_steps: 1,
        tick_hz: None,
        update_to_data_ratio: f32::MAX,
        weight_sync_every: usize::MAX,
        queue_cap: 1,
        eval_episodes: 0,
        seed: 0,
    };
    let (sample_tx, sample_rx) = mpsc::sync_channel(2);
    for _ in 0..2 {
        sample_tx
            .send(Sample {
                obs: vec![0.0],
                action: 0,
                reward: 0.0,
                next_obs: vec![0.0],
                done: false,
            })
            .expect("sample receiver is alive");
    }
    drop(sample_tx);
    let (weight_tx, _weight_rx) = super::latest_snapshot_channel::<PolicyNet>();
    let shutdown = AtomicBool::new(false);

    let stats = super::learner_loop(&config, 1, 2, &sample_rx, &weight_tx, &shutdown)
        .expect("learner exits");
    assert_eq!(stats.received, 2);
    assert_eq!(
        stats.updates, MAX_LEARNER_UPDATES_PER_CYCLE,
        "one disconnected burst exceeded the per-cycle update cap"
    );
}

#[test]
fn a_learner_owing_updates_polls_instead_of_parking() {
    let park = Duration::from_secs(10);
    let (sample_tx, sample_rx) = mpsc::sync_channel::<Sample>(1);

    let started = Instant::now();
    assert!(matches!(
        super::next_sample(&sample_rx, true, park),
        NextSample::Empty
    ));
    assert!(
        started.elapsed() < park / 2,
        "a learner with update debt parked for the next transition"
    );

    sample_tx
        .send(Sample {
            obs: vec![0.0],
            action: 0,
            reward: 0.0,
            next_obs: vec![0.0],
            done: false,
        })
        .expect("sample receiver is alive");
    assert!(matches!(
        super::next_sample(&sample_rx, true, park),
        NextSample::Sample(_)
    ));
    drop(sample_tx);
    assert!(matches!(
        super::next_sample(&sample_rx, true, park),
        NextSample::Disconnected
    ));
    assert!(matches!(
        super::next_sample(&sample_rx, false, park),
        NextSample::Disconnected
    ));
}

#[test]
fn latest_snapshot_replaces_stalled_consumer_backlog() {
    let (tx, rx) = super::latest_snapshot_channel::<usize>();
    for value in 0..10_000 {
        assert!(tx.publish(value));
    }
    assert_eq!(rx.take_latest(), Some(9_999));
    assert_eq!(rx.take_latest(), None);

    assert!(tx.publish(10_000));
    assert_eq!(rx.take_latest(), Some(10_000));
}

#[test]
fn actor_shutdown_joins_learner_with_large_ratio() {
    let _guard = crate::test_rng_guard();
    let mut sac = SacConfig::default();
    sac.hidden = 16;
    sac.batch_size = 1;
    sac.warmup_steps = 0;
    sac.replay_cap = 8;
    sac.eval_max_steps = 1;
    let config = RealtimeConfig {
        sac,
        actor_steps: 1,
        tick_hz: None,
        update_to_data_ratio: 1_000_000.0,
        weight_sync_every: 1,
        queue_cap: 1,
        eval_episodes: 1,
        seed: 0,
    };

    let started = Instant::now();
    let result = super::train_realtime_sac::<CartPole, _>(&config, &|seed| CartPole::try_new(seed));
    let Ok(outcome) = result else {
        panic!("short-run shutdown failed");
    };
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "short-run shutdown exceeded its bounded deadline"
    );
    assert_eq!(outcome.actor.steps, 1);
    assert!(outcome.learner.received <= 1);
    assert_eq!(outcome.learner.updates, 0);
    assert_eq!(outcome.post_actor_publishes, 1);
}

#[test]
fn actor_error_still_joins_learner() {
    let _guard = crate::test_rng_guard();
    let mut sac = SacConfig::default();
    sac.hidden = 16;
    sac.batch_size = 1;
    sac.warmup_steps = 0;
    sac.replay_cap = 8;
    let config = RealtimeConfig {
        sac,
        actor_steps: 1,
        tick_hz: None,
        update_to_data_ratio: 1.0,
        weight_sync_every: 1,
        queue_cap: 1,
        eval_episodes: 1,
        seed: 0,
    };

    let started = Instant::now();
    let error = super::train_realtime_sac::<ResetErrorEnv, _>(&config, &|_| Ok(ResetErrorEnv))
        .expect_err("the injected actor reset must fail");
    assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
    assert!(error.to_string().contains("reset failure"), "{error}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "actor error did not terminate the learner within its bounded deadline"
    );
}

/// The decouple MECHANICS + real-time budget on a short free-run: the learner really trains
/// (updates fire under the data-ratio cap), the actor produces episodes and drops little, and
/// its per-tick COMPUTE stays bounded (no unbounded stall from the learner's gradient bursts).
/// The example measures the full learning curve; this test checks decoupling and bounded ticks.
#[test]
fn actor_learner_decouple_runs_and_stays_bounded() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let mut sac = SacConfig::default();
    sac.hidden = 64;
    sac.batch_size = 64;
    sac.warmup_steps = 200;
    sac.replay_cap = 20_000;
    sac.eval_max_steps = 200;
    let config = RealtimeConfig {
        sac,
        actor_steps: 2_500,
        tick_hz: None,
        update_to_data_ratio: 1.0,
        weight_sync_every: 25,
        queue_cap: 512,
        eval_episodes: 2,
        seed: 0,
    };

    let outcome =
        super::train_realtime_sac(&config, &|seed| CartPole::try_new(seed)).expect("realtime run");

    // The learner trained: updates fire once past warmup, capped by the data ratio. The cap is
    // over the POST-WARMUP transitions — counting the warmup ones would let the learner run up
    // to `ready_at` extra updates (here 200) on random-action data alone, which is exactly the
    // burst `update_budget` exists to prevent.
    let ready_at = config.sac.warmup_steps.max(config.sac.batch_size);
    assert!(outcome.learner.updates > 0, "learner did no updates");
    assert!(
        outcome.learner.updates <= outcome.learner.received.saturating_sub(ready_at),
        "updates {} exceeded the ratio=1.0 post-warmup budget over {} received (warmup {})",
        outcome.learner.updates,
        outcome.learner.received,
        ready_at
    );
    assert!(outcome.learner.publishes >= 2, "learner never published");

    // The actor produced episodes and stepped the full horizon.
    assert_eq!(outcome.actor.steps, config.actor_steps);
    assert!(!outcome.actor.returns.is_empty(), "no episodes completed");

    // Real-time budget: per-tick compute is bounded (loose ceiling — just proves no unbounded
    // stall while the learner hammers gradients on the other thread). The 99th percentile, not
    // the maximum: a stall tied to the learner recurs at every weight sync (every 25 ticks, 4 %
    // of them) and lands in it, while one preempted tick on a loaded host does not.
    assert!(
        outcome.actor.tick_compute.p99_us < 100_000.0,
        "actor tick compute p99 {}us is not bounded (max {}us)",
        outcome.actor.tick_compute.p99_us,
        outcome.actor.tick_compute.max_us
    );
}

/// The update budget is over POST-WARMUP transitions: exactly zero while the replay is still
/// filling (so learning cannot start with a burst of `ready_at` updates against nothing but
/// uniform-random-action data), then one update per transition at `ratio = 1.0` — the schedule
/// `sac_run` runs. Hand-computed, no reliance on the run above.
#[test]
fn update_budget_counts_only_post_warmup_transitions() {
    // Below and AT the readiness threshold: nothing to learn from yet.
    assert_eq!(super::update_budget(1.0, 0, 1_000), 0);
    assert_eq!(super::update_budget(1.0, 999, 1_000), 0);
    assert_eq!(super::update_budget(1.0, 1_000, 1_000), 0);
    // Past it: one update per post-warmup transition, NOT per transition.
    assert_eq!(super::update_budget(1.0, 1_001, 1_000), 1);
    assert_eq!(super::update_budget(1.0, 5_000, 1_000), 4_000);
    // The ratio scales that post-warmup count (and truncates, as a budget must).
    assert_eq!(super::update_budget(0.5, 5_000, 1_000), 2_000);
    assert_eq!(super::update_budget(2.0, 5_000, 1_000), 8_000);
    assert_eq!(super::update_budget(0.5, 1_003, 1_000), 1);
}

/// The caller's final eval must run the LATEST weights, including everything the learner
/// published after the actor's last tick. A one-tick run keeps the lifecycle short while proving
/// the caller performs the post-join latest-value take before final evaluation.
#[test]
fn final_eval_uses_weights_published_after_the_actor_stopped() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let mut sac = SacConfig::default();
    sac.hidden = 16;
    sac.batch_size = 8;
    sac.warmup_steps = 8;
    sac.replay_cap = 64;
    sac.eval_max_steps = 20;
    let config = RealtimeConfig {
        sac,
        actor_steps: 1,
        tick_hz: None,
        update_to_data_ratio: 1.0,
        weight_sync_every: 25,
        queue_cap: 8,
        eval_episodes: 2,
        seed: 0,
    };

    let outcome =
        super::train_realtime_sac(&config, &|seed| CartPole::try_new(seed)).expect("realtime run");

    assert_eq!(outcome.actor.steps, 1);
    assert!(
        outcome.post_actor_publishes >= 1,
        "the caller drained no snapshot, so final_eval cannot have used the learner's latest"
    );
    assert_eq!(
        outcome.final_eval.len(),
        config.eval_episodes,
        "final_eval must run the learner's post-actor snapshot, not a net the actor never got"
    );
}

/// The `actor_steps = 0` case above pins the drain only through `final_net == None`: a
/// regression that drained ONLY when the actor never picked a net up (`if
/// actor_run.final_net.is_none() { … }`) would still pass it, while restoring exactly the
/// stale-weights defect for every real run. This is the case that separates the two — the actor
/// ticks long enough, with `weight_sync_every` small enough, that it demonstrably swaps a
/// published snapshot in (`weight_swaps > 0`), so a drain conditioned on `is_none()` would be
/// skipped and the eval would score the actor's last swapped-in net. `post_actor_publishes` is
/// what tells the two apart: `>= 1` is guaranteed on the fixed code (the learner's sign-off send
/// happens only once its transition receiver disconnects, which only happens once `actor_loop`
/// has returned), and `0` under either regression — no drain at all, or a conditional one.
///
/// The run is PACED (`tick_hz`) purely to make `weight_swaps > 0` a property of the code rather
/// than of the scheduler. Free-running, the actor never yields: on a single-core or loaded
/// runner it burns through every tick inside one scheduling quantum, the learner is first
/// scheduled after `actor_loop` already returned, and the assertion fails on correct code (`0`
/// swaps against hundreds of publishes — reproducible under `taskset -c 0`). A paced tick ends
/// in a `thread::sleep` to its deadline, which is a GUARANTEED yield, so the learner gets its
/// ~2 ms of wall clock per tick and its snapshots reach a later top-of-tick pickup. 200 ticks at
/// 500 Hz keeps the whole run under half a second.
#[test]
fn the_post_actor_drain_runs_even_when_the_actor_already_swapped_weights_in() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let mut sac = SacConfig::default();
    sac.hidden = 16;
    sac.batch_size = 16;
    sac.warmup_steps = 32;
    sac.replay_cap = 4_096;
    sac.eval_max_steps = 20;
    let config = RealtimeConfig {
        sac,
        actor_steps: 200, // ticks 33.. run after the learner's first budgeted publishes
        tick_hz: Some(500.0), // pace it: the per-tick sleep is what lets the learner run
        update_to_data_ratio: 1.0,
        weight_sync_every: 2, // publish often, so a tick boundary lands on a fresh snapshot
        queue_cap: 512,       // roomy: dropped transitions would starve the update budget
        eval_episodes: 2,
        seed: 0,
    };

    let outcome =
        super::train_realtime_sac(&config, &|seed| CartPole::try_new(seed)).expect("realtime run");

    assert_eq!(outcome.actor.steps, config.actor_steps);
    assert!(
        outcome.actor.weight_swaps > 0,
        "the actor never swapped weights in ({} learner publishes), so the test cannot \
             tell an unconditional drain from draining only when `final_net.is_none()`",
        outcome.learner.publishes
    );
    assert!(
        outcome.post_actor_publishes >= 1,
        "the caller skipped its post-join drain, so final_eval scored the actor's last \
             swapped-in net instead of the {} snapshots the learner published in total",
        outcome.learner.publishes
    );
    assert_eq!(
        outcome.final_eval.len(),
        config.eval_episodes,
        "final_eval must still run every configured episode"
    );
}

#[test]
fn poisoned_snapshot_slot_stops_publish_and_take() {
    let (sender, receiver) = super::latest_snapshot_channel::<u32>();
    let slot = Arc::clone(&sender.slot);
    let panicked = thread::spawn(move || {
        let _guard = slot.lock().expect("snapshot slot before poison");
        panic!("poison snapshot slot");
    })
    .join();
    assert!(
        panicked.is_err(),
        "holder thread must panic while holding slot"
    );

    assert!(!sender.publish(7), "poisoned slot must reject publishing");
    assert_eq!(
        receiver.take_latest(),
        None,
        "poisoned slot must provide no snapshot"
    );
}
