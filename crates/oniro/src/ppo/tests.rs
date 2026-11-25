use super::ppo_config::PpoConfig;
use super::ppo_step_trainer::PpoStepTrainer;
use super::trainer::{self, Ppo};
use crate::algo_env::EnvSelected;
use crate::driver::StepTrainer;
use crate::runtime::RuntimeContext;
use crate::space::Discrete;
use crate::toolkit::backend;
use crate::toolkit::env::{CartPole, DiscreteEnv, EnvStep, MountainCar, Pendulum};
use crate::toolkit::lanes::{LaneSource, Lanes};
use crate::toolkit::returns::Boundary;
use crate::{MetricEvent, RunConfig, algo_env, ppo_continuous, validation};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::cell::Cell;
use std::path::Path;
use std::time::Duration;
use std::{fs, thread};

#[test]
fn action_measurement_reads_executed_clipped_actions_without_changing_collection() {
    use crate::space::{Continuous, ContinuousHostMeta};
    use crate::toolkit::env::ContinuousEnv;
    use rand::RngExt;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct SaturatingEnv(Rc<RefCell<Vec<f32>>>);
    impl ContinuousEnv for SaturatingEnv {
        fn obs_dim(&self) -> usize {
            1
        }
        fn act_dim(&self) -> usize {
            1
        }
        fn action_low(&self) -> Vec<f32> {
            vec![-0.000001]
        }
        fn action_high(&self) -> Vec<f32> {
            vec![0.000001]
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            Ok(vec![0.0])
        }
        fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
            self.0.borrow_mut().extend_from_slice(action);
            Ok(EnvStep {
                observation: vec![0.0],
                reward: 1.0,
                terminated: false,
                truncated: false,
            })
        }
    }

    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        hidden: 8,
        rollout_steps: 8,
        max_episode_steps: 4,
        ..tiny_config()
    };
    let meta = ContinuousHostMeta::new(1, vec![-0.000001], vec![0.000001]);
    let agent = Ppo::<Continuous>::new(&config, 1, meta, &backend::device());
    let collect = |enabled: bool| {
        let received = Rc::new(RefCell::new(Vec::new()));
        let mut lanes = Lanes::<Continuous>::native(vec![SaturatingEnv(received.clone())], None)
            .expect("native succeeds");
        let mut obs = lanes.reset_all().expect("reset_all succeeds");
        let mut rng = StdRng::seed_from_u64(123);
        let (roll, mean_return, metrics) = agent
            .collect(
                &mut lanes,
                &mut obs,
                &mut [0],
                &mut [0.0],
                &mut rng,
                enabled.then_some(7),
            )
            .expect("collect succeeds");
        let executed = received.borrow().clone();
        (roll, mean_return, metrics, executed, rng.random::<u64>())
    };
    let (off, off_return, off_metrics, off_actions, off_rng) = collect(false);
    let (on, on_return, on_metrics, on_actions, on_rng) = collect(true);
    assert!(off_metrics.is_none());
    assert_eq!(off_actions, on_actions);
    assert_eq!(off_rng, on_rng);
    assert_eq!(off_return, on_return);
    assert_eq!(off.action, on.action);
    assert_eq!(off.obs, on.obs);
    assert_eq!(off.old_logprob, on.old_logprob);
    assert_eq!(off.reward, on.reward);
    assert_eq!(off.boundary, on.boundary);
    assert_eq!(off.value, on.value);
    assert_eq!(off.bootstrap, on.bootstrap);
    assert!(
        on.action
            .iter()
            .zip(&on_actions)
            .any(|(raw, executed)| raw != executed)
    );
    let metrics = on_metrics.expect("requested executed-action measurement");
    assert_eq!(metrics.name(), "action.smoothness");
    assert_eq!(metrics.step(), 7);
    assert_eq!(metrics.values()["decisions"], 8.0);
    assert_eq!(metrics.values()["windows"], 2.0);
    assert_eq!(metrics.values()["first_differences"], 6.0);
    assert_eq!(metrics.values()["third_differences"], 2.0);
    assert_eq!(metrics.values()["saturation_fraction"], 1.0);
    assert!(metrics.values()["mean_abs_first_difference"] <= 0.0000021);
}

#[test]
fn discrete_action_measurement_keeps_termination_and_interval_tail_separate() {
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        rollout_steps: 5,
        max_episode_steps: 4,
        ..tiny_config()
    };
    let agent = Ppo::<Discrete>::new(&config, 1, 2, &backend::device());
    let mut lanes =
        Lanes::<Discrete>::native(vec![StepCountEnv::new(Some(2))], None).expect("native succeeds");
    let mut obs = lanes.reset_all().expect("reset_all succeeds");
    let mut rng = StdRng::seed_from_u64(123);
    let (_, _, event) = agent
        .collect(
            &mut lanes,
            &mut obs,
            &mut [0],
            &mut [0.0],
            &mut rng,
            Some(0),
        )
        .expect("collect succeeds");
    let event = event.expect("event is present");
    let values = event.values();
    assert_eq!(values["windows"], 3.0);
    assert_eq!(values["decisions"], 5.0);
    assert_eq!(values["spectral_decisions"], 4.0);
    assert_eq!(values["first_differences"], 2.0);
    assert_eq!(values["third_differences"], 0.0);
    assert!(!values.contains_key("mean_abs_third_difference"));
    assert!(!values.contains_key("saturation_fraction"));
}

#[test]
fn policy_batch_rejects_wrong_rows_with_matching_total_width() {
    let _guard = crate::test_rng_guard();
    let agent = Ppo::<Discrete>::new(&PpoConfig::default(), 2, 2, &backend::device());
    for rows in [vec![vec![0.0], vec![0.0; 3]], vec![vec![0.0; 3], vec![0.0]]] {
        let error = agent
            .learner
            .forward_collect(&rows)
            .expect_err("forward_collect is refused");
        assert!(error.to_string().contains("policy lane 0 observation"));
        let error = agent
            .learner
            .forward_value(&rows)
            .expect_err("forward_value is refused");
        assert!(error.to_string().contains("policy lane 0 observation"));
    }
    assert_eq!(
        agent
            .learner
            .forward_collect(&vec![vec![0.0; 2]; 2])
            .expect("forward_collect succeeds")
            .2
            .len(),
        2
    );
    let rows = [vec![0.5, -1.0], vec![2.0, 0.25]];
    let (_, _, collected) = agent
        .learner
        .forward_collect(&rows)
        .expect("forward_collect succeeds");
    assert_eq!(
        agent
            .learner
            .forward_value(&rows)
            .expect("forward_value succeeds"),
        collected,
        "the bootstrap values equal the collection values bit for bit"
    );
}

/// The CLI path collects from the gymnasium vector stack while the
/// generic entry points keep the native serial backend. With `[train] normalize_*` off, the
/// two must train IDENTICALLY — same curve, same losses, same weights-driving RNG stream.
///
/// `tests/lanes_conformance.rs` checks row-stream equivalence. This test compares complete
/// training runs. Saved traces use public `train_*` entry points on the native side and never build
/// a gym-backed lane set.
#[test]
fn gym_and_native_lane_sources_train_identically() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex init RNG
    let mut run_config = RunConfig::default();
    run_config.train.algo = "ppo".to_string();
    run_config.train.env = "cartpole".to_string();
    let config = PpoConfig {
        hidden: 16,
        rollout_steps: 8,
        iterations: 2,
        epochs: 1,
        minibatches: 1,
        eval_episodes: 1,
        eval_max_steps: 20,
        ..PpoConfig::default()
    };
    let make_env = algo_env::discrete_make_env(&run_config).expect("discrete_make_env succeeds");

    let native = trainer::ppo_run::<Discrete, _, _>(&config, &make_env, None, None, 4)
        .expect("ppo_run succeeds")
        .0;

    let builder = algo_env::discrete_lane_builder(&run_config);
    let source = LaneSource {
        builder: &builder,
        epsilon: run_config.train.normalize_epsilon,
    };
    let gym = trainer::ppo_run::<Discrete, _, _>(&config, &make_env, Some(&source), None, 4)
        .expect("ppo_run succeeds")
        .0;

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
        "the gym-backed CLI collection path must be byte-identical to the native one with \
             normalization off"
    );
}

/// `f32::to_bits` of a curve — equality that no NaN or -0.0 can pass by accident.
#[must_use]
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Drift guard: an omitted `[ppo]` section must reproduce `PpoConfig::default()` (minus the
/// run/[train]-derived seed / gamma / iterations). Mirrors the guard the other families carry.
#[test]
fn default_ppo_section_matches_defaults() {
    let c = super::ppo_config(&RunConfig::default());
    let def = PpoConfig::default();
    assert_eq!(c.hidden, def.hidden);
    assert_eq!(c.learning_rate, def.learning_rate);
    assert_eq!(c.gae_lambda, def.gae_lambda);
    assert_eq!(c.clip, def.clip);
    assert_eq!(c.value_coef, def.value_coef);
    assert_eq!(c.entropy_coef, def.entropy_coef);
    assert_eq!(c.epochs, def.epochs);
    assert_eq!(c.minibatches, def.minibatches);
    assert_eq!(c.rollout_steps, def.rollout_steps);
    assert_eq!(c.max_episode_steps, def.max_episode_steps);
    assert_eq!(c.eval_every, def.eval_every);
    assert_eq!(c.eval_episodes, def.eval_episodes);
    assert_eq!(c.eval_max_steps, def.eval_max_steps);
}

/// A small, fast PPO config for the parity test (few iterations, tiny rollout/net/minibatches)
/// — enough to exercise several fixed-length rollouts and K-epoch updates without the cost of a
/// real solve.
#[must_use]
fn tiny_config() -> PpoConfig {
    PpoConfig {
        seed: 7,
        hidden: 16,
        learning_rate: 3e-4,
        gamma: 0.99,
        gae_lambda: 0.95,
        clip: 0.2,
        value_coef: 0.5,
        entropy_coef: 0.01,
        epochs: 2,
        minibatches: 2,
        rollout_steps: 16,
        iterations: 8,
        max_episode_steps: 100,
        eval_every: 1000, // no periodic eval within 8 iters (only the last-iter eval would run)
        eval_episodes: 1,
        eval_max_steps: 100,
        kl_target: None,
        lr_schedule: crate::ScheduleFamily::default(),
        entropy_schedule: crate::ScheduleFamily::default(),
        schedule: None,
    }
}

/// A stub discrete env that never truncates on its own and terminates only on demand — the two
/// episode shapes the collector must tell apart. `terminate_at = None` is the PENDULUM shape
/// (nothing but `max_episode_steps` ever ends an episode); `Some(k)` terminates on the k-th step
/// of every episode. Its single observation channel is the within-episode step index, so a test
/// can name the exact pre-reset state `s_final` and ask the critic what it is worth.
struct StepCountEnv {
    steps: usize,
    terminate_at: Option<usize>,
}

impl StepCountEnv {
    fn new(terminate_at: Option<usize>) -> Self {
        Self {
            steps: 0,
            terminate_at,
        }
    }
}

impl DiscreteEnv for StepCountEnv {
    fn obs_dim(&self) -> usize {
        1
    }
    fn n_actions(&self) -> usize {
        2
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        self.steps = 0;
        Ok(vec![0.0])
    }
    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        self.steps += 1;
        Ok(EnvStep {
            observation: vec![self.steps as f32],
            reward: 1.0,
            terminated: self.terminate_at == Some(self.steps),
            truncated: false,
        })
    }
}

/// A time-limit cut is NOT an absorbing terminal. The collector must record the
/// `max_episode_steps` boundary as a TRUNCATION carrying `V(s_final)` — the critic's value of the
/// pre-reset observation the autoreset is about to discard — so GAE keeps the `γ·V(s_final)` term
/// there, while a real `terminated` stays absorbing. This pins the distinction between
/// terminated and truncated boundaries, including at every cap on a never-terminating env.
/// Under reward normalization the rollout carries the normalized training rewards,
/// while the reported collection return (completed and running) stays in raw env units.
#[test]
fn collect_reports_raw_returns_under_reward_normalization() {
    use crate::algo_env::DiscreteGymEnvs;
    use crate::toolkit::lanes::NormLayers;
    use gymnasium::Env;
    use gymnasium::envs::{CartPoleConfig, CartPoleEnv};

    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        rollout_steps: 12,
        max_episode_steps: 5,
        hidden: 8,
        ..tiny_config()
    };
    let agent = Ppo::<Discrete>::new(&config, 4, 2, &backend::device());
    let collect = |norm: Option<NormLayers>| {
        let envs = (0..2)
            .map(|seed| {
                CartPoleEnv::new(CartPoleConfig::default().with_seed(seed))
                    .expect("CartPoleEnv::new succeeds")
            })
            .collect();
        let mut lanes = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(envs), norm)
            .expect("Lanes::gym_discrete succeeds");
        let mut obs_state = lanes.reset_all().expect("reset_all succeeds");
        let (mut steps, mut ep_ret) = (vec![0usize; 2], vec![0.0f32; 2]);
        let mut rng = StdRng::seed_from_u64(9);
        let (roll, mean, _) = agent
            .collect(
                &mut lanes,
                &mut obs_state,
                &mut steps,
                &mut ep_ret,
                &mut rng,
                None,
            )
            .expect("collect succeeds");
        (roll.reward, mean, ep_ret)
    };
    let (raw_rewards, raw_mean, raw_running) = collect(None);
    let (normalized_rewards, normalized_mean, normalized_running) = collect(Some(NormLayers {
        obs: false,
        reward: true,
        epsilon: 1e-8,
        reward_gamma: 0.99,
    }));
    assert_ne!(raw_rewards, normalized_rewards);
    assert_eq!(normalized_mean, raw_mean);
    assert_eq!(normalized_running, raw_running);
}

#[test]
fn collect_records_the_step_cap_as_a_bootstrapping_truncation() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex weight-init RNG
    let device = backend::device();
    let config = PpoConfig {
        rollout_steps: 6,
        max_episode_steps: 3,
        hidden: 8,
        ..tiny_config()
    };
    let agent = Ppo::<Discrete>::new(&config, 1, 2, &device);
    let mut rng = StdRng::seed_from_u64(config.seed);

    // (a) The Pendulum shape: only the 3-step cap ever ends an episode, at t = 2 and t = 5.
    let mut lanes =
        Lanes::<Discrete>::native(vec![StepCountEnv::new(None)], None).expect("native succeeds");
    let mut obs_state = lanes.reset_all().expect("reset_all succeeds");
    let (mut steps, mut ep_ret) = (vec![0usize], vec![0.0f32]);
    let (roll, _, _) = agent
        .collect(
            &mut lanes,
            &mut obs_state,
            &mut steps,
            &mut ep_ret,
            &mut rng,
            None,
        )
        .expect("collect succeeds");
    // `s_final` is the observation the cap fires on — within-episode step index 3.
    let v_final = agent
        .learner
        .forward_collect(&[vec![3.0]])
        .expect("forward_collect succeeds")
        .2[0];
    for t in [2usize, 5] {
        assert_eq!(
            roll.boundary[t][0],
            Boundary::Truncated(v_final),
            "the max_episode_steps cap at t={t} must bootstrap V(s_final), not absorb"
        );
    }
    for t in [0usize, 1, 3, 4] {
        assert_eq!(
            roll.boundary[t][0],
            Boundary::Ongoing,
            "t={t} is mid-episode — no boundary at all"
        );
    }

    // (b) The same cap, but the env really terminates one step earlier (t = 1, 3, 5): absorbing.
    let mut lanes =
        Lanes::<Discrete>::native(vec![StepCountEnv::new(Some(2))], None).expect("native succeeds");
    let mut obs_state = lanes.reset_all().expect("reset_all succeeds");
    let (mut steps, mut ep_ret) = (vec![0usize], vec![0.0f32]);
    let (roll, _, _) = agent
        .collect(
            &mut lanes,
            &mut obs_state,
            &mut steps,
            &mut ep_ret,
            &mut rng,
            None,
        )
        .expect("collect succeeds");
    for t in [1usize, 3, 5] {
        assert_eq!(
            roll.boundary[t][0],
            Boundary::Terminated,
            "a real termination at t={t} is absorbing — no bootstrap"
        );
    }
}

/// The step-at-a-time `PpoStepTrainer` is byte-for-byte equivalent to driving [`ppo_run`] to
/// completion (over the collection/update path): same backend seed, same env-generic factory,
/// same training RNG seed => identical per-`iter` loop body, same RNG order (collect action
/// draws → K-epoch minibatch shuffles), same collection curve AND per-iteration loss. This is
/// the behaviour-preservation LOCK for the PPO web step API — if `step`'s body diverges from
/// `ppo_run`'s loop body (a reordered RNG draw, a different boundary rule, a dropped update) the
/// `mean_returns` / `losses` curves diverge and this fails. The stepper OMITS the native
/// periodic eval, which draws no training RNG, so `real_returns` is intentionally NOT compared.
/// Mirrors `sac_continuous/trainer.rs`'s `sac_continuous_stepper_matches_run`.
#[test]
fn ppo_stepper_matches_run() {
    // Burn's Flex backend keeps a PROCESS-GLOBAL seed RNG that BOTH weight init and the
    // training/optimiser path consume, so a concurrent lib-test thread would desync the two
    // paths — hold the crate-wide guard for the whole comparison. Both paths re-seed the backend
    // to `config.seed` at the top of their setup (`ppo_run` and `PpoStepTrainer::try_new` both call
    // `TmBackend::seed` first), and both build the SAME env-generic factory, so their global-RNG
    // and env-RNG streams are identical by construction.
    let _guard = crate::test_rng_guard();
    let config = tiny_config();
    let make_env = |seed: u64| CartPole::try_new(seed).map(EnvSelected::CartPole);
    let num_envs = 2;

    // Path 1: the native bespoke loop (its own `TmBackend::seed` + RNG seed at setup).
    let reference = trainer::train_ppo(&config, &make_env, num_envs).expect("train_ppo succeeds");

    // Path 2: the same run driven one iteration at a time by the stepper (same factory, wrapped
    // in the `Box` the stepper now owns for its display fleet).
    let make_env_box: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> = Box::new(make_env);
    let mut stepper = PpoStepTrainer::try_new(&config, make_env_box, num_envs, false)
        .expect("PpoStepTrainer::try_new succeeds");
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
        "stepper produced a different number of iterations than ppo_run ({} vs {})",
        stepper.mean_returns().len(),
        reference.mean_returns.len(),
    );
    assert_eq!(
        reference.mean_returns.as_slice(),
        stepper.mean_returns(),
        "PpoStepTrainer::step mean-return curve diverged from ppo_run's (its body must match the \
             native per-iter loop exactly — same RNG order, same boundary rule, same collection)"
    );
    assert_eq!(
        reference.losses, stepper_losses,
        "PpoStepTrainer::step per-iteration losses diverged from ppo_run's (the K-epoch minibatch \
             shuffle RNG order and update must match)"
    );
    assert_eq!(
        stepper.updates(),
        config.iterations,
        "stepper should report one update per iteration"
    );
}

#[test]
fn ppo_browser_measurement_preserves_updates_and_requires_event_drain() {
    use rand::RngExt;
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config();
    config.iterations = 3;
    let run = |measure: bool| {
        let make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> =
            Box::new(|seed| CartPole::try_new(seed).map(EnvSelected::CartPole));
        let mut stepper = PpoStepTrainer::try_new(&config, make_env, 2, measure)
            .expect("PpoStepTrainer::try_new succeeds");
        let mut updates = Vec::new();
        let mut events: Vec<MetricEvent> = Vec::new();
        while !stepper.finished() {
            let update = stepper
                .step()
                .expect("step succeeds")
                .expect("the inner value is present");
            updates.push((update.mean_return, update.loss));
            if measure {
                let count = stepper.updates();
                stepper.step().expect_err("step is refused");
                assert_eq!(stepper.updates(), count);
                events.push(
                    stepper
                        .take_smoothness_event()
                        .expect("take_smoothness_event succeeds"),
                );
            } else {
                assert!(stepper.take_smoothness_event().is_none());
            }
        }
        (updates, events, stepper.rng.random::<u64>())
    };
    let plain = run(false);
    let measured = run(true);
    assert_eq!(measured.0, plain.0);
    assert_eq!(measured.2, plain.2);
    assert_eq!(measured.1.len(), config.iterations);
    for (iteration, event) in measured.1.iter().enumerate() {
        assert_eq!(event.name(), "action.smoothness");
        assert_eq!(event.step(), iteration as u64);
    }
}

/// The browser's score curve holds only iterations in which an episode ended. On MountainCar
/// (which a random policy never finishes) with a 40-step cap and 16-step rollouts, one lane ends
/// exactly one episode, in the third iteration, with return -40. `mean_returns` keeps the running
/// partial return of the other three iterations, which is not an episode score.
#[test]
fn ppo_episode_returns_skip_iterations_without_an_episode_end() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let config = PpoConfig {
        rollout_steps: 16,
        max_episode_steps: 40,
        iterations: 4,
        ..tiny_config()
    };
    let make_env_box: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> =
        Box::new(|seed: u64| MountainCar::try_new(seed).map(EnvSelected::MountainCar));
    let mut stepper = PpoStepTrainer::try_new(&config, make_env_box, 1, false)
        .expect("PpoStepTrainer::try_new succeeds");
    while !stepper.finished() {
        stepper.step().expect("step succeeds");
    }

    assert_eq!(stepper.mean_returns().len(), 4);
    assert_eq!(stepper.mean_returns()[2], -40.0);
    assert_eq!(stepper.episode_returns(), &[-40.0]);
}

/// The decoupled real-time DISPLAY view for PPO: after a few training iterations (so the policy
/// isn't pure init), `display_step(m, steps)` returns exactly `m` observation rows, each a finite
/// CartPole obs vector — and it does NOT advance training (the update count is unchanged around
/// the call). Built through the same `build_step_trainer` path the browser uses, so it exercises
/// the real `Box<make_env>` wiring end-to-end (display envs lazily built from the owned factory).
/// Mirrors `reinforce/reinforce_step_trainer.rs`'s `reinforce_display_step_yields_greedy_envs`.
#[test]
fn ppo_display_step_yields_greedy_envs() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let mut cfg = RunConfig::default();
    cfg.train.algo = "ppo".to_string();
    cfg.train.env = "cartpole".to_string();
    cfg.run.seed = 7;
    cfg.run.steps = 20; // plenty of head-room for the ~3 warm-up iterations below
    cfg.run.num_envs = 2; // PPO's browser grid is natively vectorised
    cfg.ppo.hidden = 16;
    cfg.ppo.rollout_steps = 16;
    cfg.ppo.epochs = 2;
    cfg.ppo.minibatches = 2;
    cfg.ppo.max_episode_steps = 100;
    cfg.ppo.eval_every = 1000; // no periodic eval within the warm-up

    // `build_step_trainer` returns `Box<dyn StepTrainer>`, so `display_step` goes through the trait.
    let mut trainer = crate::build_step_trainer(&cfg).expect("build_step_trainer succeeds");

    // Step a few iterations so the policy has moved off its random init (not required for the
    // shape/finiteness assertions, but exercises the "improving policy" intent of the API).
    for _ in 0..3 {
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

/// Acquires a family training context, tolerating a transient hold by a fail-fast lib test
/// that does not take [`crate::test_rng_guard`] (see `crate::runtime::context::tests`).
#[must_use]
fn family_context_eventually(seed: u64) -> RuntimeContext {
    for _ in 0..2000 {
        match RuntimeContext::for_family_training(seed) {
            Ok(context) => return context,
            Err(crate::OniroError::Busy) => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
        }
    }
    panic!("the runtime lease stayed foreign-held for two seconds");
}

/// Every direct discrete-PPO entry point enters through the private
/// [`crate::runtime::RuntimeContext`], which adopts the process-wide lease — one guard,
/// not two. Holding a family context therefore refuses every direct entry with the exact same
/// `Busy` before any env or backend work (the counted factory proves it), the public lease seam
/// sees the same hold, and the family training context owns the family config's seed.
#[test]
fn ppo_direct_entries_enter_through_the_runtime_context() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let config = PpoConfig {
        seed: 61,
        ..PpoConfig::default()
    };
    let context = family_context_eventually(config.seed);
    assert_eq!(
        context.seed(),
        Some(61),
        "the family training context owns the family config's seed"
    );

    let constructed = Cell::new(0usize);
    let make_env = |seed: u64| {
        constructed.set(constructed.get() + 1);
        CartPole::try_new(seed)
    };

    let busy = trainer::train_ppo(&config, &make_env, 2)
        .expect_err("a held context must refuse a second direct run");
    assert!(matches!(busy, crate::OniroError::Busy));
    assert_eq!(
        busy.to_string(),
        "oniro runtime is busy",
        "busy semantics (including the message) must not change"
    );
    assert!(matches!(
        trainer::run_ppo(&config, &make_env, Path::new("no-such-ckpt-dir"), None, 2),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        trainer::eval_ppo(&config, &make_env, Path::new("no-such-ckpt-dir"), 1),
        Err(crate::OniroError::Busy)
    ));
    assert!(
        matches!(
            crate::try_acquire_runtime_lease().map(|_| ()),
            Err(crate::OniroError::Busy)
        ),
        "the public runtime-lease seam must see the family context's hold — one guard, not two"
    );
    assert_eq!(constructed.get(), 0, "Busy must precede env construction");
    drop(context);

    // Reverse direction: the public lease blocks the family boundary through the same guard.
    let lease = loop {
        match crate::try_acquire_runtime_lease() {
            Ok(lease) => break lease,
            Err(crate::OniroError::Busy) => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(other) => panic!("lease acquisition must only fail Busy, got: {other}"),
        }
    };
    assert!(matches!(
        trainer::train_ppo(&config, &make_env, 2),
        Err(crate::OniroError::Busy)
    ));
    drop(lease);
}

/// Everything in a family source file BEFORE its unit-test module. Tests legitimately reach
/// for the public lease seam (`crate::try_acquire_runtime_lease`) to prove the reverse
/// direction; production entry points must not take the private lease themselves.
#[must_use]
fn ppo_production_section(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    let source = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
    match source.find("\nmod tests {") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

/// No PPO-family entry point may take a bare [`crate::runtime::RuntimeLease`]. The private
/// [`crate::runtime::RuntimeContext`] adopts that same single guard, so a re-introduced bare
/// acquisition would either be a second guard or bypass admission. The counts pin that every
/// entry uses the shared context.
#[test]
fn ppo_family_entry_points_admit_through_the_runtime_context_only() {
    for (relative, training, evaluation) in [
        ("src/ppo/trainer.rs", 2usize, 1usize),
        ("src/ppo.rs", 0, 0),
        ("src/ppo/ppo_config.rs", 0, 0),
        ("src/ppo/ppo_step_trainer.rs", 0, 0),
        ("src/ppo/registry.rs", 0, 0),
        ("src/ppo_continuous.rs", 2, 1),
        ("src/wedge/ppo.rs", 0, 0),
        ("src/wedge/ppo/trainer.rs", 6, 2),
        // The resident collector bodies sit behind those entry points and admit nothing.
        ("src/wedge/ppo/discrete.rs", 0, 0),
        ("src/wedge/ppo/continuous.rs", 0, 0),
    ] {
        let production = ppo_production_section(relative);
        assert!(
            !production.contains("RuntimeLease::try_acquire"),
            "{relative} still takes a bare runtime lease; the `ppo` family admits through \
                 `RuntimeContext::for_family_training` / `for_evaluation`, which ADOPT that same \
                 single runtime-lease guard"
        );
        assert_eq!(
            (production
                .matches("RuntimeContext::for_family_training")
                .count()
                + production
                    .matches("RuntimeContext::admit_family_training")
                    .count()),
            training,
            "{relative} must construct exactly {training} family training contexts — one per \
                 direct training entry point"
        );
        assert_eq!(
            (production.matches("RuntimeContext::for_evaluation").count()
                + production
                    .matches("RuntimeContext::admit_evaluation")
                    .count()),
            evaluation,
            "{relative} must construct exactly {evaluation} evaluation contexts — one per \
                 direct evaluation entry point"
        );
    }
}

/// `ppo.eval_max_steps` is range-checked by
/// [`PpoConfig::validate`] because `PpoConfig` is a public struct with public fields, so the
/// library entry points accept one that never passed through TOML/`RunConfig` validation
/// (`crate::validation`, the only place the `[ppo]` section's `#[param(range(1..=5000))]`
/// bound is actually enforced — the derive attribute only publishes JSON-Schema
/// `minimum`/`maximum`). The value is read: it caps the greedy-eval episode loop, so `0` would
/// silently return a zero-step "success" for every episode. Dropping the check would reopen it.
#[test]
fn the_library_api_rejects_a_zero_eval_step_cap_that_toml_validation_never_sees() {
    let _guard = crate::test_rng_guard(); // the entries below admit through the runtime lease
    let degenerate = PpoConfig {
        eval_max_steps: 0,
        ..PpoConfig::default()
    };
    // The TOML path is a DIFFERENT, applicability-aware check (`validate_scalar_config`) on a
    // DIFFERENT type, and a directly constructed `PpoConfig` never reaches it — hence the
    // family-local check.
    let mut toml_config = RunConfig::default();
    toml_config.train.algo = "ppo".to_string();
    toml_config.ppo.eval_max_steps = 0;
    assert!(
        matches!(
            validation::validate_scalar_config(&toml_config),
            Err(crate::OniroError::InvalidConfig(ref message))
                if message.contains("ppo.eval_max_steps")
        ),
        "the TOML path rejects it here"
    );

    let constructed = Cell::new(0usize);
    let make_env = |seed: u64| {
        constructed.set(constructed.get() + 1);
        CartPole::try_new(seed)
    };
    let expect_rejected = |label: &str, error: crate::OniroError| {
        assert!(
            matches!(&error, crate::OniroError::InvalidConfig(message)
                    if message.contains("ppo.eval_max_steps")),
            "{label}: expected the ppo.eval_max_steps range error, got {error:?}"
        );
    };
    expect_rejected(
        "train_ppo",
        trainer::train_ppo(&degenerate, &make_env, 2)
            .expect_err("eval_max_steps = 0 must be reported, not trained with"),
    );
    expect_rejected(
        "eval_ppo",
        trainer::eval_ppo(&degenerate, &make_env, Path::new("no-such-ckpt-dir"), 1).expect_err(
            "eval_max_steps = 0 must be reported, not silently evaluated for zero steps",
        ),
    );
    expect_rejected(
        "train_ppo_continuous",
        ppo_continuous::train_ppo_continuous(&degenerate, &|seed| Pendulum::try_new(seed), 2)
            .expect_err("the continuous face shares the check"),
    );
    assert_eq!(
        constructed.get(),
        0,
        "the range check must fire before the first env is built"
    );
}
