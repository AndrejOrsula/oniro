use super::super::learner::ReinforceHyper;
use super::{
    EpisodeGen, ReinforceConfig, ReinforceGen, ReinforceRunOptions, ReinforceVectorizedOptions,
};
use crate::algo_env::EnvSelected;
use crate::space::Discrete;
use crate::toolkit::backend;
use crate::toolkit::env::{CartPole, DiscreteEnv};
use crate::toolkit::lanes::{LaneSource, Lanes};
use crate::toolkit::smoothness::ActionMeasurements;
use crate::{RunConfig, algo_env, toolkit};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[test]
fn vectorized_discrete_update_resets_unfinished_lane_before_next_policy() {
    use crate::toolkit::env::EnvStep;

    struct LaneEnv {
        lane: usize,
        steps: usize,
        partial_resets: Rc<RefCell<usize>>,
    }
    impl DiscreteEnv for LaneEnv {
        fn obs_dim(&self) -> usize {
            1
        }
        fn n_actions(&self) -> usize {
            2
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            if self.lane == 1 && self.steps > 0 {
                *self.partial_resets.borrow_mut() += 1;
            }
            self.steps = 0;
            Ok(vec![0.0])
        }
        fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
            self.steps += 1;
            Ok(EnvStep {
                observation: vec![0.0],
                reward: 1.0,
                terminated: self.lane == 0,
                truncated: false,
            })
        }
    }

    let _guard = crate::test_rng_guard();
    let config = ReinforceConfig {
        seed: 123,
        iterations: 2,
        episodes_per_update: 1,
        hidden: 8,
        ..ReinforceConfig::default()
    };
    let partial_resets = Rc::new(RefCell::new(0));
    let make_env = |seed: u64| {
        Ok(LaneEnv {
            lane: (seed.wrapping_sub(config.seed + 1) as usize).min(1),
            steps: 0,
            partial_resets: partial_resets.clone(),
        })
    };

    super::reinforce_run_vectorized_gen::<Discrete, _, _>(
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
            num_envs: 2,
            lane_source: None,
        },
    )
    .expect("vectorized discrete training succeeds");

    assert_eq!(
        *partial_resets.borrow(),
        1,
        "the unfinished second lane must be reset between policy updates"
    );
}

#[test]
fn action_measurement_closes_abandoned_vector_tails_before_explicit_reset() {
    use crate::toolkit::env::EnvStep;

    struct Lane {
        truncates: bool,
    }
    impl DiscreteEnv for Lane {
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
            Ok(EnvStep {
                observation: vec![0.0],
                reward: 1.0,
                terminated: false,
                truncated: self.truncates,
            })
        }
    }

    let _guard = crate::test_rng_guard();
    let agent = ReinforceGen::<Discrete>::new(
        &ReinforceConfig {
            hidden: 8,
            ..ReinforceConfig::default()
        }
        .hyper(),
        1,
        2,
        &backend::device(),
    );
    let mut lanes = Lanes::<Discrete>::native(
        vec![Lane { truncates: true }, Lane { truncates: false }],
        None,
    )
    .expect("native succeeds");
    let mut measurements =
        ActionMeasurements::try_new(2, None).expect("ActionMeasurements::try_new succeeds");
    let mut rng = StdRng::seed_from_u64(123);
    for _ in 0..2 {
        let (episodes, _) = agent
            .collect_episodes_vectorized(&mut lanes, 1, &mut rng, Some(&mut measurements))
            .expect("collect_episodes_vectorized succeeds");
        assert_eq!(episodes.len(), 1);
    }
    let metrics = measurements.finish(0).expect("finish succeeds");
    assert_eq!(metrics.values()["decisions"], 4.0);
    assert_eq!(metrics.values()["windows"], 4.0);
    assert_eq!(metrics.values()["first_differences"], 0.0);
    assert!(!metrics.values().contains_key("spectral_sm"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks measured reset sweeps tails and seeded parity"
)]
fn measured_reset_per_update_driver_counts_full_sweeps_tails_and_seeded_parity() {
    use crate::toolkit::env::EnvStep;

    const SEED: u64 = 123;
    const UPDATES: usize = 2;
    const LANES: usize = 2;

    struct UnequalLane {
        lane: usize,
        step: usize,
        cycle: Rc<Cell<usize>>,
        resets: Rc<RefCell<[usize; LANES]>>,
        actions: Rc<RefCell<Vec<(usize, usize, usize)>>>,
    }
    impl DiscreteEnv for UnequalLane {
        fn obs_dim(&self) -> usize {
            1
        }
        fn n_actions(&self) -> usize {
            2
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            self.resets.borrow_mut()[self.lane] += 1;
            if self.lane == 1 {
                self.cycle.set(self.cycle.get() + 1);
            }
            self.step = 0;
            Ok(vec![0.0])
        }
        fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
            self.step += 1;
            self.actions
                .borrow_mut()
                .push((self.cycle.get(), self.lane, action));
            Ok(EnvStep {
                observation: vec![self.step as f32],
                reward: 1.0,
                terminated: self.lane == 0 && self.step == 3,
                truncated: self.lane == 1 && self.step == 4,
            })
        }
    }

    let _guard = crate::test_rng_guard();
    let hyper = ReinforceConfig {
        hidden: 8,
        episodes_per_update: 1,
        max_episode_steps: 6,
        ..ReinforceConfig::default()
    }
    .hyper();
    let run = |enabled: bool| {
        let cycle = Rc::new(Cell::new(0));
        let resets = Rc::new(RefCell::new([0; LANES]));
        let actions = Rc::new(RefCell::new(Vec::new()));
        let make_env = |seed: u64| {
            let lane = usize::try_from(seed.wrapping_sub(SEED + 1)).expect("lane seed fits usize");
            assert!(lane < LANES, "the driver constructs exactly two lane seeds");
            Ok(UnequalLane {
                lane,
                step: 0,
                cycle: cycle.clone(),
                resets: resets.clone(),
                actions: actions.clone(),
            })
        };
        let mut events = Vec::new();
        let (agent, returns, losses, _real_returns, _norm) =
            super::reinforce_run_vectorized_gen_measured::<Discrete, _, _>(
                &make_env,
                ReinforceVectorizedOptions {
                    run: ReinforceRunOptions {
                        hyper: &hyper,
                        seed: SEED,
                        episodes_per_update: 1,
                        iterations: UPDATES,
                        eval_every: 0,
                        eval_episodes: 0,
                        eval_seed: SEED,
                        resume: None,
                    },
                    num_envs: LANES,
                    lane_source: None,
                },
                enabled.then_some(&mut events),
            )
            .expect("reset-per-update REINFORCE succeeds");
        let action_trace = actions.borrow().clone();
        let reset_counts = *resets.borrow();
        let final_policy = agent.learner.params(&[0.0]).expect("params succeeds");
        (
            returns,
            losses,
            events,
            action_trace,
            reset_counts,
            final_policy,
        )
    };

    let (off_returns, off_losses, off_events, off_actions, off_resets, off_policy) = run(false);
    let (returns, losses, events, actions, resets, policy) = run(true);
    assert!(
        off_events.is_empty(),
        "disabled measurement emits no events"
    );
    assert_eq!(returns, off_returns);
    assert_eq!(losses, off_losses);
    assert_eq!(
        actions, off_actions,
        "measurement preserves sampled actions"
    );
    assert_eq!(
        policy, off_policy,
        "measurement preserves the seeded learner"
    );
    assert_eq!(resets, off_resets);

    // Lane 0 ends after three steps; lane 1 would end after four. Each update takes three
    // complete two-lane sweeps, then discards lane 1's open tail at collection return.
    assert_eq!(events.len(), UPDATES);
    assert_eq!(actions.len(), UPDATES * LANES * 3);
    assert_eq!(
        resets[1], UPDATES,
        "lane 1 resets at each collection boundary"
    );
    for (update, event) in events.iter().enumerate() {
        let cycle = update + 1;
        let swept_actions = actions
            .iter()
            .filter(|(action_cycle, _, _)| *action_cycle == cycle)
            .count();
        assert_eq!(swept_actions, LANES * 3);
        for lane in 0..LANES {
            assert_eq!(
                actions
                    .iter()
                    .filter(|(action_cycle, action_lane, _)| {
                        *action_cycle == cycle && *action_lane == lane
                    })
                    .count(),
                3,
                "every lane's action in the full sweep, including lane 1's discarded tail, is measured"
            );
        }
        assert_eq!(event.step(), update as u64);
        assert_eq!(event.phase(), "train");
        assert_eq!(event.name(), "action.smoothness");
        let values = event.values();
        assert_eq!(values["decisions"], swept_actions as f64);
        assert_eq!(values["windows"], 2.0);
        assert_eq!(values["first_differences"], 4.0);
        assert_eq!(values["third_differences"], 0.0);
        assert_eq!(values["spectral_decisions"], 6.0);
        assert!(values.contains_key("spectral_sm"));
        assert!(!values.contains_key("saturation_fraction"));
    }
}

#[test]
fn action_measurement_counts_every_swept_action_including_lanes_past_their_quota() {
    use crate::toolkit::env::EnvStep;

    struct TerminalEnv(Rc<RefCell<Vec<usize>>>);
    impl DiscreteEnv for TerminalEnv {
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
            self.0.borrow_mut().push(action);
            Ok(EnvStep {
                observation: vec![0.0],
                reward: 1.0,
                terminated: true,
                truncated: false,
            })
        }
    }

    let _guard = crate::test_rng_guard();
    let hyper = ReinforceConfig {
        hidden: 8,
        ..ReinforceConfig::default()
    }
    .hyper();
    for iterations in [1, 3] {
        let run = |enabled: bool| {
            let received = Rc::new(RefCell::new(Vec::new()));
            let make_env = |_| Ok(TerminalEnv(received.clone()));
            let mut events = Vec::new();
            let (agent, returns, losses, _, _) =
                super::reinforce_run_vectorized_gen_measured::<Discrete, _, _>(
                    &make_env,
                    ReinforceVectorizedOptions {
                        run: ReinforceRunOptions {
                            hyper: &hyper,
                            seed: 123,
                            episodes_per_update: 1,
                            iterations,
                            eval_every: 0,
                            eval_episodes: 0,
                            eval_seed: 123,
                            resume: None,
                        },
                        num_envs: 3,
                        lane_source: None,
                    },
                    enabled.then_some(&mut events),
                )
                .expect("reinforce_run_vectorized_gen_measured succeeds");
            let executed = received.borrow().clone();
            (
                returns,
                losses,
                events,
                executed,
                agent.learner.params(&[0.0]).expect("params succeeds"),
            )
        };
        let (off_returns, off_losses, off_events, off_actions, off_policy) = run(false);
        let (on_returns, on_losses, events, on_actions, on_policy) = run(true);
        assert!(off_events.is_empty());
        assert_eq!(off_returns, on_returns);
        assert_eq!(off_losses, on_losses);
        assert_eq!(off_actions, on_actions);
        assert_eq!(off_policy, on_policy);
        // One episode per update fills lane 0's quota in the first sweep; lanes 1 and 2 still
        // step, and their actions count.
        assert_eq!(events.len(), iterations);
        assert_eq!(on_actions.len(), iterations * 3);
        for (index, event) in events.iter().enumerate() {
            assert_eq!(event.step(), index as u64);
            assert_eq!(event.values()["decisions"], 3.0);
            assert_eq!(event.values()["windows"], 3.0);
            assert_eq!(event.values()["first_differences"], 0.0);
            assert!(!event.values().contains_key("spectral_sm"));
            assert!(!event.values().contains_key("saturation_fraction"));
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential scenario; each expectation states its reason on its own line"
)]
fn action_measurement_reads_executed_single_and_vector_actions_without_changing_collection() {
    use crate::space::{Continuous, ContinuousHostMeta};
    use crate::toolkit::env::{ContinuousEnv, EnvStep};
    use crate::toolkit::smoothness::ActionMeasurements;
    use rand::RngExt;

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
    let hyper = ReinforceConfig {
        hidden: 8,
        max_episode_steps: 4,
        ..ReinforceConfig::default()
    }
    .hyper();
    let meta = ContinuousHostMeta::new(1, vec![-0.000001], vec![0.000001]);
    let agent = ReinforceGen::<Continuous>::new(&hyper, 1, meta, &backend::device());
    for vector in [false, true] {
        let n = if vector { 2 } else { 1 };
        let collect = |enabled: bool| {
            let received = Rc::new(RefCell::new(Vec::new()));
            let mut rng = StdRng::seed_from_u64(123);
            let mut measurements = enabled.then(|| {
                ActionMeasurements::try_new(n, Some(&[(-0.000001, 0.000001)]))
                    .expect("ActionMeasurements::try_new succeeds")
            });
            let (episodes, mean_return) = if vector {
                let mut lanes = Lanes::<Continuous>::native(
                    (0..n).map(|_| SaturatingEnv(received.clone())).collect(),
                    None,
                )
                .expect("native succeeds");
                agent
                    .collect_episodes_vectorized(&mut lanes, 1, &mut rng, measurements.as_mut())
                    .expect("collect_episodes_vectorized succeeds")
            } else {
                let (episode, ret) = agent
                    .collect_episode(
                        &mut SaturatingEnv(received.clone()),
                        &mut rng,
                        measurements.as_mut(),
                    )
                    .expect("collect_episode succeeds");
                (vec![episode], ret)
            };
            let executed = received.borrow().clone();
            let metrics = measurements.map(|m| m.finish(7).expect("finish succeeds"));
            (
                episodes,
                mean_return,
                metrics,
                executed,
                rng.random::<u64>(),
            )
        };
        let (off, off_return, off_metrics, off_actions, off_rng) = collect(false);
        let (on, on_return, on_metrics, on_actions, on_rng) = collect(true);
        assert!(off_metrics.is_none());
        assert_eq!(off_actions, on_actions);
        assert_eq!(off_rng, on_rng);
        assert_eq!(off_return, on_return);
        assert_eq!(on.len(), 1, "exactly the requested episode count");
        assert_eq!(off.len(), on.len());
        for (off, on) in off.iter().zip(&on) {
            assert_eq!(off.obs, on.obs);
            assert_eq!(off.act, on.act);
            assert_eq!(off.rewards, on.rewards);
            assert!(on.act.iter().any(|raw| raw.abs() > 0.000001));
        }
        let metrics = on_metrics.expect("on_metrics is present");
        assert_eq!(metrics.step(), 7);
        assert_eq!(metrics.values()["decisions"], (n * 4) as f64);
        assert_eq!(metrics.values()["windows"], n as f64);
        assert_eq!(metrics.values()["first_differences"], (n * 3) as f64);
        assert_eq!(metrics.values()["third_differences"], n as f64);
        assert_eq!(metrics.values()["saturation_fraction"], 1.0);
        assert!(metrics.values()["mean_abs_first_difference"] <= 0.0000021);
    }
}

#[test]
fn policy_batch_rejects_wrong_rows_with_matching_total_width() {
    let _guard = crate::test_rng_guard();
    let agent = ReinforceGen::<Discrete>::new(
        &ReinforceConfig::default().hyper(),
        2,
        2,
        &backend::device(),
    );
    for rows in [vec![vec![0.0], vec![0.0; 3]], vec![vec![0.0; 3], vec![0.0]]] {
        let error = agent
            .learner
            .params_batch(&rows)
            .expect_err("params_batch is refused");
        assert!(error.to_string().contains("policy lane 0 observation"));
    }
    assert_eq!(
        agent
            .learner
            .params_batch(&vec![vec![0.0; 2]; 2])
            .expect("params_batch succeeds")
            .0
            .len(),
        4
    );
}

#[test]
fn gym_and_native_lane_sources_train_identically() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex init RNG
    let mut run_config = RunConfig::default();
    run_config.train.env = "cartpole".to_string();
    let make_env = algo_env::discrete_make_env(&run_config).expect("discrete_make_env succeeds");
    let bits =
        |values: &[f32]| -> Vec<u32> { values.iter().map(|value| value.to_bits()).collect() };
    let hyper = ReinforceHyper {
        hidden: 16,
        gamma: 0.99,
        learning_rate: 1e-2,
        max_episode_steps: 20,
        entropy_coef: 0.0,
    };
    let run = |source: Option<&LaneSource<'_, Discrete>>| {
        super::reinforce_run_vectorized_gen::<Discrete, _, _>(
            &make_env,
            ReinforceVectorizedOptions {
                run: ReinforceRunOptions {
                    hyper: &hyper,
                    seed: 3,
                    episodes_per_update: 2,
                    iterations: 2,
                    eval_every: 0,
                    eval_episodes: 0,
                    eval_seed: 3,
                    resume: None,
                },
                num_envs: 4,
                lane_source: source,
            },
        )
        .expect("reinforce_run_vectorized_gen succeeds")
    };

    let (_, native_returns, native_losses, _, native_norm) = run(None);
    assert!(native_norm.is_none(), "a native lane set carries no state");

    let builder = algo_env::discrete_lane_builder(&run_config);
    let source = LaneSource {
        builder: &builder,
        epsilon: run_config.train.normalize_epsilon,
    };
    let (_, gym_returns, gym_losses, _, gym_norm) = run(Some(&source));
    assert!(gym_norm.is_none(), "normalization off means no state");

    assert_eq!(
        (bits(&gym_returns), bits(&gym_losses)),
        (bits(&native_returns), bits(&native_losses)),
        "the gym-backed CLI collection path must be byte-identical to the native one"
    );
}

/// A zeroed `[train]` knob must be REPORTED, not detonate the backend. `episodes_per_update = 0`
/// and `max_episode_steps = 0` both hand `ReinforceLearner::update` a ZERO-row batch, whose
/// `.mean()` over an empty tensor is undefined. Every REINFORCE entry taking a [`ReinforceConfig`]
/// validates it first, so these surface as `InvalidConfig` naming the offending field. An
/// out-of-range `gamma` is in the same list: `1/(1-γ)` — the λ-return magnitude cap in
/// [`crate::toolkit::returns`] — is infinite at γ = 1 and negative above it, so a discount outside
/// `[0, 1)` bounds nothing and must be rejected here rather than train to completion on
/// divergent returns.
#[test]
fn degenerate_train_config_is_rejected_instead_of_panicking() {
    let _guard = crate::test_rng_guard(); // the reference run below touches the global init RNG
    let make_env = |seed: u64| CartPole::try_new(seed).map(EnvSelected::CartPole);
    let base = ReinforceConfig {
        seed: 0,
        iterations: 1,
        episodes_per_update: 1,
        max_episode_steps: 5,
        hidden: 8,
        learning_rate: 1e-2,
        gamma: 0.99,
    };
    // The base config trains; the rejections below therefore concern only the zeroed field.
    super::train_reinforce(&base, &make_env).expect("the base config must train");

    for (field, config) in [
        (
            "episodes_per_update",
            ReinforceConfig {
                episodes_per_update: 0,
                ..base.clone()
            },
        ),
        (
            "max_episode_steps",
            ReinforceConfig {
                max_episode_steps: 0,
                ..base.clone()
            },
        ),
        (
            "hidden",
            ReinforceConfig {
                hidden: 0,
                ..base.clone()
            },
        ),
        (
            "iterations",
            ReinforceConfig {
                iterations: 0,
                ..base.clone()
            },
        ),
        ("gamma", ReinforceConfig { gamma: 1.5, ..base }),
    ] {
        let err = super::train_reinforce(&config, &make_env)
            .expect_err("a zeroed trainer knob must be rejected, not trained on");
        assert!(
            err.to_string().contains(field),
            "the error must name the offending field {field}, got: {err}"
        );
    }
}

#[test]
fn reinforce_config_rejects_non_finite_learning_rate() {
    let error = ReinforceConfig {
        learning_rate: f64::NAN,
        ..ReinforceConfig::default()
    }
    .validate()
    .expect_err("NaN learning rate must be rejected");
    assert!(
        matches!(error, crate::OniroError::InvalidConfig(message) if message.contains("learning_rate"))
    );
}

/// Save → load round-trips the EXACT policy weights. A freshly-initialised agent that loads a
/// saved checkpoint produces identical forward-pass logits (and therefore identical greedy
/// returns) to the agent that saved it, and differs before the load. This
/// proves `ReinforceLearner::load_policy` actually applies the stored weights through the name-keyed
/// safetensors path rather than silently leaving the random init in place.
#[test]
fn policy_checkpoint_round_trips() {
    use burn::tensor::{Tensor, TensorData};

    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let config = ReinforceConfig::default();
    let device = backend::device();
    let make_env = |seed| CartPole::try_new(seed);
    let (obs_dim, n_actions) = {
        let env = make_env(0).expect("make_env succeeds");
        (env.obs_dim(), env.n_actions())
    };
    // Build a `ReinforceGen<Discrete>` seeded at `init_seed` (200-step eval horizon).
    let hyper = ReinforceHyper {
        max_episode_steps: 200,
        ..config.hyper()
    };
    let mk = |init_seed: u64| {
        device.seed(init_seed);
        ReinforceGen::<Discrete>::new(&hyper, obs_dim, n_actions, &device)
    };

    // Source agent (init seed 1) — checkpoint its policy.
    let source = mk(1);
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let path = tmp.path().join("policy.safetensors");
    toolkit::save_module(source.learner.policy(), &path).expect("save_module succeeds");

    // A differently-initialised agent (init seed 2) — distinct weights pre-load.
    let mut loaded = mk(2);

    // Exact-weight probe: forward-pass logits on a fixed observation (continuous
    // floats — two independent inits differ with probability 1).
    let probe = vec![0.1f32, -0.2, 0.3, -0.4];
    let logits = |agent: &ReinforceGen<Discrete>| {
        let input = Tensor::<2>::from_data(TensorData::new(probe.clone(), [1, obs_dim]), &device);
        agent
            .learner
            .policy()
            .forward(input)
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds")
    };
    let eval = |agent: &ReinforceGen<Discrete>| {
        agent
            .evaluate_episodes_shared_env(&make_env, 7, 5, None)
            .expect("evaluate_episodes_shared_env succeeds")
    };

    let source_logits = logits(&source);
    let pre_load_logits = logits(&loaded);
    let source_returns = eval(&source);

    loaded
        .learner
        .load_policy(&path)
        .expect("load_policy succeeds");
    let post_load_logits = logits(&loaded);
    let post_load_returns = eval(&loaded);

    assert_ne!(
        source_logits, pre_load_logits,
        "independent inits must differ — else the round-trip proves nothing"
    );
    assert_eq!(
        source_logits, post_load_logits,
        "loaded policy must reproduce the source logits exactly"
    );
    assert_eq!(
        source_returns, post_load_returns,
        "loaded policy must reproduce the source greedy returns"
    );
}

/// REINFORCE: every lane contributes a fixed quota of its own episodes, so the batch
/// does not over-represent the short episodes that finish first. Stopping at the first four
/// finished episodes would take three one-step episodes and one three-step episode.
#[test]
fn vectorized_collection_takes_a_fixed_episode_quota_per_lane() {
    use crate::toolkit::env::EnvStep;

    struct Fixed {
        len: usize,
        step: usize,
    }
    impl DiscreteEnv for Fixed {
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
        fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
            self.step += 1;
            Ok(EnvStep {
                observation: vec![0.0],
                reward: 1.0,
                terminated: self.step >= self.len,
                truncated: false,
            })
        }
    }

    let _guard = crate::test_rng_guard();
    let agent = ReinforceGen::<Discrete>::new(
        &ReinforceConfig {
            hidden: 8,
            ..ReinforceConfig::default()
        }
        .hyper(),
        1,
        2,
        &backend::device(),
    );
    let mut lanes = Lanes::<Discrete>::native(
        vec![Fixed { len: 1, step: 0 }, Fixed { len: 3, step: 0 }],
        None,
    )
    .expect("native succeeds");
    let mut rng = StdRng::seed_from_u64(0);
    for count in [4, 5] {
        let (episodes, mean) = agent
            .collect_episodes_vectorized(&mut lanes, count, &mut rng, None)
            .expect("collect_episodes_vectorized succeeds");
        let mut lengths: Vec<usize> = episodes.iter().map(|ep| ep.rewards.len()).collect();
        lengths.sort_unstable();
        let (expected, expected_mean): (&[usize], f32) = if count == 4 {
            (&[1, 1, 3, 3], 2.0)
        } else {
            (&[1, 1, 1, 3, 3], 9.0 / 5.0)
        };
        assert_eq!(lengths, expected, "count {count}");
        assert_eq!(mean, expected_mean, "count {count}");
    }
}

/// REINFORCE: under reward normalization the episodes carry the normalized training
/// rewards, while the reported collection return stays in raw environment units.
#[test]
fn vectorized_collection_reports_raw_returns_under_reward_normalization() {
    use crate::algo_env::DiscreteGymEnvs;
    use crate::toolkit::lanes::NormLayers;
    use gymnasium::Env;
    use gymnasium::envs::{CartPoleConfig, CartPoleEnv};

    let _guard = crate::test_rng_guard();
    let agent = ReinforceGen::<Discrete>::new(
        &ReinforceConfig {
            hidden: 8,
            ..ReinforceConfig::default()
        }
        .hyper(),
        4,
        2,
        &backend::device(),
    );
    let collect = |norm: Option<NormLayers>| {
        let envs = (0..2)
            .map(|seed| {
                CartPoleEnv::new(CartPoleConfig::default().with_seed(seed))
                    .expect("CartPoleEnv::new succeeds")
            })
            .collect();
        let mut lanes = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(envs), norm)
            .expect("Lanes::gym_discrete succeeds");
        let mut rng = StdRng::seed_from_u64(9);
        agent
            .collect_episodes_vectorized(&mut lanes, 4, &mut rng, None)
            .expect("collect_episodes_vectorized succeeds")
    };
    let (raw_episodes, raw_mean) = collect(None);
    let (normalized_episodes, normalized_mean) = collect(Some(NormLayers {
        obs: false,
        reward: true,
        epsilon: 1e-8,
        reward_gamma: 0.99,
    }));
    let lengths = |episodes: &[EpisodeGen<Discrete>]| {
        episodes
            .iter()
            .map(|ep| ep.rewards.len())
            .collect::<Vec<_>>()
    };
    assert_eq!(lengths(&raw_episodes), lengths(&normalized_episodes));
    assert_eq!(normalized_mean, raw_mean);
    assert_ne!(raw_episodes[0].rewards, normalized_episodes[0].rewards);
}

/// REINFORCE: a classic-control env seeds its reset RNG with
/// `StdRng::seed_from_u64(seed)`, the action RNG's own construction, so the collection envs
/// are seeded `seed + 1 + i`, never `seed`.
#[test]
fn reinforce_collection_envs_are_seeded_apart_from_the_action_stream() {
    let config = ReinforceConfig {
        seed: 5,
        iterations: 1,
        episodes_per_update: 1,
        max_episode_steps: 4,
        hidden: 8,
        ..ReinforceConfig::default()
    };
    for num_envs in [1, 3] {
        let seeds = RefCell::new(Vec::new());
        let make_env = |seed: u64| {
            seeds.borrow_mut().push(seed);
            CartPole::try_new(seed)
        };
        let _guard = crate::test_rng_guard();
        let (agent, ..) = if num_envs == 1 {
            super::reinforce_run_gen::<Discrete, _, _>(
                &make_env,
                ReinforceRunOptions {
                    hyper: &config.hyper(),
                    seed: config.seed,
                    episodes_per_update: 1,
                    iterations: 1,
                    eval_every: 0,
                    eval_episodes: 0,
                    eval_seed: config.seed,
                    resume: None,
                },
            )
            .map(|(agent, a, b, c)| (agent, a, b, c, None))
            .expect("map succeeds")
        } else {
            super::reinforce_run_vectorized_gen::<Discrete, _, _>(
                &make_env,
                ReinforceVectorizedOptions {
                    run: ReinforceRunOptions {
                        hyper: &config.hyper(),
                        seed: config.seed,
                        episodes_per_update: 1,
                        iterations: 1,
                        eval_every: 0,
                        eval_episodes: 0,
                        eval_seed: config.seed,
                        resume: None,
                    },
                    num_envs,
                    lane_source: None,
                },
            )
            .expect("reinforce_run_vectorized_gen succeeds")
        };
        drop(agent);
        let expected: &[u64] = if num_envs == 1 { &[6] } else { &[6, 6, 7, 8] };
        assert_eq!(*seeds.borrow(), expected, "num_envs {num_envs}");
    }
}
