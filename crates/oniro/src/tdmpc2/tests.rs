use super::registry::{self, Tdmpc2Algo};
use super::td_mpc2::{self, TdMpc2};
use super::td_mpc2_config::TdMpc2Config;
use super::trainer;
use crate::registry::{Algo, TrainOutcome};
use crate::round_loop::{LaneSet, RoundUpdate};
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::space::Discrete;
use crate::tdmpc2_continuous::TdMpc2ContinuousConfig;
use crate::toolkit::backend;
use crate::toolkit::env::{CartPole, DiscreteEnv, EnvStep, Pendulum};
use crate::toolkit::lanes::Lanes;
use crate::toolkit::replay::EpisodeData;
use crate::{FamilyRun, RunConfig, TdMpc2Section, Tier, algo_env, tdmpc2_continuous};
use burn::tensor::{Tensor, TensorData};
use rand::rngs::StdRng;
use std::cell::Cell;
use std::path::Path;
use std::time::Duration;
use std::{fs, thread};

/// A synthetic replay episode: `len` steps, action 0 each step (one-hot `[1,0,..]`), sequential
/// observations, distinct rewards. `terminated` marks a real termination vs a
/// truncation/step-cap.
#[must_use]
pub(super) fn ep(len: usize, terminated: bool, obs_dim: usize, n_actions: usize) -> EpisodeData {
    let mut actions = vec![0.0f32; len * n_actions];
    for t in 0..len {
        actions[t * n_actions] = 1.0; // argmax -> action 0 every step
    }
    EpisodeData {
        observations: (0..len * obs_dim).map(|i| i as f32).collect(),
        actions,
        rewards: (0..len).map(|t| -(t as f32) - 1.0).collect(),
        len,
        terminated,
    }
}

/// The LIVE collection path (`observe_transition`, the same method every collector
/// funnels through) never lets the replay exceed `replay_capacity_episodes`, evicts oldest
/// first, and with the `None` default retains every episode. Asserted on the real trainer
/// struct, not on the helper alone, so a future push site that skips `apply_replay_cap` at
/// THIS seam fails here.
#[test]
fn the_replay_cap_bounds_live_collection_and_the_default_does_not() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex init RNG
    let device = backend::device();
    let mut config = TdMpc2Config {
        latent: 8,
        hidden: 16,
        replay_capacity_episodes: Some(2),
        ..TdMpc2Config::default()
    };
    let mut agent = TdMpc2::new(&config, 4, 2, &device);
    for episode in 0..5 {
        // One-step episodes: `done = true` flushes immediately; reward marks the episode.
        agent.observe_transition(&[0.0, 0.0, 0.0, 0.0], 0, episode as f32, true, true);
        assert!(
            agent.replay.len() <= 2,
            "the capped replay must never exceed its cap"
        );
    }
    let retained: Vec<f32> = agent.replay.iter().map(|e| e.rewards[0]).collect();
    assert_eq!(retained, vec![3.0, 4.0], "oldest episodes must go first");

    config.replay_capacity_episodes = None;
    let mut unbounded = TdMpc2::new(&config, 4, 2, &device);
    for episode in 0..5 {
        unbounded.observe_transition(&[0.0, 0.0, 0.0, 0.0], 0, episode as f32, true, true);
    }
    assert_eq!(
        unbounded.replay.len(),
        5,
        "the None default must retain every episode — this is the byte-exactness contract"
    );
}

/// a chain of resumed segments carrying one `[run] schedule_steps` span walks the
/// exploration and `lr_decay` schedules exactly as one unsegmented run does. Without the span
/// each segment's own `rounds` finishes both schedules inside the first segment.
#[test]
fn a_segment_chain_on_one_schedule_span_matches_the_unsegmented_schedules() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    let (total, segment) = (12, 4);
    let base = TdMpc2Config {
        latent: 8,
        hidden: 16,
        lr_decay: true,
        ..TdMpc2Config::default()
    };
    // One run of `rounds` rounds resumed at cumulative round `start`, as `resume` restores it.
    let trace = |config: TdMpc2Config, start: usize| -> Vec<(u64, u64)> {
        let mut agent = TdMpc2::new(&config, 4, 2, &device);
        agent.round = start;
        (0..config.rounds)
            .map(|_| {
                let point = (
                    agent.explore_eps().to_bits(),
                    agent.scheduled_lr().to_bits(),
                );
                agent.round_completed().expect("round health read");
                point
            })
            .collect()
    };
    let whole = trace(
        TdMpc2Config {
            rounds: total,
            ..base
        },
        0,
    );
    let (mut spanned, mut per_run) = (Vec::new(), Vec::new());
    for offset in (0..total).step_by(segment) {
        let segment_config = TdMpc2Config {
            rounds: segment,
            ..base.clone()
        };
        spanned.extend(trace(
            TdMpc2Config {
                schedule: Some(crate::ScheduleSpan {
                    offset,
                    horizon: total,
                }),
                ..segment_config.clone()
            },
            offset,
        ));
        per_run.extend(trace(segment_config, offset));
    }
    assert_eq!(spanned, whole);
    assert_ne!(
        per_run, whole,
        "without a schedule span, each resumed segment restarts its schedule"
    );
}

/// The discrete TD term is a per-head MSE sum. A shared prediction leaf gives every head the
/// same fixed error, so both the isolated loss and its gradient provide a deterministic width
/// fixture without depending on model initialisation or replay sampling.
#[must_use]
fn discrete_td_contribution(num_q: usize) -> (f32, f32) {
    let device = backend::device();
    let value_coef = 0.4f32;
    let prediction =
        Tensor::<2>::from_data(TensorData::new(vec![1.25f32], [1, 1]), &device).require_grad();
    let target = Tensor::<2>::from_data(TensorData::new(vec![0.5f32], [1, 1]), &device);
    let valid = Tensor::<2>::ones([1, 1], &device);
    let total = td_mpc2::sum_td_mse(
        Tensor::<1>::zeros([1], &device),
        (0..num_q).map(|_| prediction.clone()),
        &target,
        Some(&valid),
    )
    .mul_scalar(value_coef);
    let loss = total
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds")[0];
    let gradient = prediction
        .grad(&total.backward())
        .expect("the shared prediction must receive the TD gradient")
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds")[0];
    (loss, gradient)
}

#[test]
fn discrete_td_value_coef_is_per_head_and_scales_with_ensemble_width() {
    let (one_loss, one_gradient) = discrete_td_contribution(1);
    let (three_loss, three_gradient) = discrete_td_contribution(3);
    assert!((three_loss - 3.0 * one_loss).abs() < 1e-6);
    assert!((three_gradient - 3.0 * one_gradient).abs() < 1e-6);
    assert!(three_loss.is_finite() && three_gradient.is_finite());
}

/// Regression guard for `collect_round_vectorized`'s per-env episode buffering. A fake
/// identity-encoding env stamps `[env_id, t]` into every observation and terminates after a
/// fixed number of steps (ignoring the action, so episode boundaries are deterministic). After
/// a vectorized round over `num_envs = 2` envs with DIFFERENT episode lengths, EVERY flushed
/// `EpisodeData` must be single-env coherent: all its rows share one `env_id` and its t-column
/// counts 0,1,2,…. The pre-fix collector funnelled both envs through the agent's shared
/// `cur_*` buffer and flushed a mixed blob the instant either env finished — this fails loudly
/// on that interleave.
#[expect(clippy::too_many_lines, reason = "checks vector coherence")]
#[test]
fn collect_round_vectorized_keeps_episodes_single_env() {
    use rand::SeedableRng;
    struct IdEnv {
        id: f32,
        t: usize,
        ep_len: usize,
    }
    impl DiscreteEnv for IdEnv {
        fn obs_dim(&self) -> usize {
            2
        }
        fn n_actions(&self) -> usize {
            2
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            self.t = 0;
            Ok(vec![self.id, 0.0])
        }
        fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
            self.t += 1;
            Ok(EnvStep {
                observation: vec![self.id, self.t as f32],
                reward: self.id,
                terminated: self.t >= self.ep_len,
                truncated: false,
            })
        }
    }

    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::device();
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "cartpole".to_string();
    rc.run.seed = 1;
    rc.train.max_episode_steps = 50;
    rc.tdmpc2.latent = 8;
    rc.tdmpc2.hidden = 16;
    rc.tdmpc2.horizon = 2;
    rc.tdmpc2.train_horizon = 1;
    rc.tdmpc2.batch_size = 8;
    let cfg = registry::tdmpc2_config(&rc);
    device.seed(cfg.seed);
    let mut agent = TdMpc2::new(&cfg, 2, 2, &device);

    // Two envs, DIFFERENT episode lengths so any cross-env interleave is unmistakable.
    let envs = vec![
        IdEnv {
            id: 10.0,
            t: 0,
            ep_len: 2,
        },
        IdEnv {
            id: 20.0,
            t: 0,
            ep_len: 4,
        },
    ];
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    // Discrete TD-MPC2 collects from the PERSISTENT pool and never rebuilds; a factory that
    // would build the same two envs satisfies the `LaneSet` without ever being called.
    let rebuild = |_base_seed: u64| -> crate::Result<Lanes<Discrete>> {
        Lanes::<Discrete>::native(
            vec![
                IdEnv {
                    id: 10.0,
                    t: 0,
                    ep_len: 2,
                },
                IdEnv {
                    id: 20.0,
                    t: 0,
                    ep_len: 4,
                },
            ],
            None,
        )
    };
    let mut lanes = Lanes::<Discrete>::native(envs, None).expect("native succeeds");
    agent
        .collect_round_vectorized(
            &mut LaneSet {
                lanes: &mut lanes,
                rebuild: &rebuild,
            },
            4,
            &mut rng,
        )
        .expect("collect_round_vectorized succeeds");

    assert!(
        agent.replay.len() >= 4,
        "expected >= 4 flushed episodes, got {}",
        agent.replay.len()
    );
    for (e, episode) in agent.replay.iter().enumerate() {
        let rows: Vec<&[f32]> = episode.observations.chunks(2).collect();
        assert_eq!(
            rows.len(),
            episode.len,
            "episode {e}: len {} != row count {}",
            episode.len,
            rows.len()
        );
        let id = rows[0][0];
        for (t, row) in rows.iter().enumerate() {
            assert_eq!(
                row[0], id,
                "episode {e}: row {t} env_id {} != {id} — episodes interleaved",
                row[0]
            );
            assert_eq!(
                row[1], t as f32,
                "episode {e}: row {t} t-column {} not sequential — mixed episodes",
                row[1]
            );
        }
        assert!(
            episode.rewards.iter().all(|&r| r == id),
            "episode {e}: a reward != env_id {id}"
        );
        assert!(
            episode.terminated,
            "episode {e}: these fixed-length episodes terminate, not truncate"
        );
    }
}

/// Model-based vector lanes: at `num_envs > 1` the CLI path builds its lane pool from the
/// gymnasium vector stack while `train_tdmpc2_vectorized` keeps the native serial one. The
/// two must collect — and therefore train — identically. (TD-MPC2 is registry-REFUSED for
/// `[train] normalize_*`: its prefill and its `num_envs == 1` path step a persistent env
/// outside the substrate, so a normalized run would mix two observation scales in one replay.)
#[test]
fn gym_and_native_lane_sources_train_identically() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex init RNG
    let device = backend::device();
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "cartpole".to_string();
    rc.run.seed = 5;
    rc.run.steps = 2;
    rc.run.num_envs = 2;
    rc.train.max_episode_steps = 20;
    rc.tdmpc2.latent = 8;
    rc.tdmpc2.hidden = 16;
    rc.tdmpc2.horizon = 2;
    rc.tdmpc2.train_horizon = 1;
    rc.tdmpc2.batch_size = 8;
    rc.tdmpc2.prefill_episodes = 1;
    rc.tdmpc2.episodes_per_round = 1;
    rc.tdmpc2.updates_per_round = 1;
    rc.tdmpc2.eval_every = 1;
    rc.tdmpc2.eval_episodes = 1;
    let config = registry::tdmpc2_config(&rc);
    let make_env = algo_env::discrete_make_env(&rc).expect("discrete_make_env succeeds");
    let bits =
        |values: &[f32]| -> Vec<u32> { values.iter().map(|value| value.to_bits()).collect() };

    device.seed(config.seed);
    let (native, _) =
        trainer::tdmpc2_run(&config, &make_env, None, None, 2).expect("tdmpc2_run succeeds");

    let builder = algo_env::discrete_lane_builder(&rc);
    let source = crate::toolkit::lanes::LaneSource {
        builder: &builder,
        epsilon: rc.train.normalize_epsilon,
    };
    device.seed(config.seed);
    let (gym, _) = trainer::tdmpc2_run(&config, &make_env, Some(&source), None, 2)
        .expect("tdmpc2_run succeeds");

    assert_eq!(
        (bits(&gym.real_returns), bits(&gym.losses)),
        (bits(&native.real_returns), bits(&native.losses)),
        "the gym-backed CLI collection path must be byte-identical to the native one"
    );
}

/// The step-at-a-time [`TdMpc2StepTrainer`] is byte-for-byte equivalent to driving `tdmpc2_run`
/// to completion: SAME backend seed, SAME random prefill, SAME config, SAME training
/// RNG — so its greedy-eval curve (the driver's `outcome.eval_returns`) must equal
/// `tdmpc2_run`'s `outcome.eval_returns` elementwise, in order. This is the correctness LOCK
/// for the TD-MPC2 web step API: if `step_trainer`'s setup diverges from `tdmpc2_run`'s (a
/// reordered seed, a different prefill, a changed config) the two curves diverge and this
/// fails. Kept SMALL (few rounds,
/// tiny nets/replay/prefill, `horizon = 2` so the enumerated planner is `n_actions^2 = 4`
/// sequences) — TD-MPC2's enumerated planner is compute-heavy.
#[test]
fn tdmpc2_stepper_matches_run() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::device();
    let make_env = |seed| CartPole::try_new(seed);

    // SMALL fast config, built THROUGH the same `[run]`/`[train]`/`[tdmpc2]` sections the
    // browser drives — so the reference path (`tdmpc2_run(&tdmpc2_config(&rc), ..)`) and the
    // stepper path (`Tdmpc2Algo.step_trainer(&rc)`, which internally calls
    // `tdmpc2_config(&rc)`) run the
    // IDENTICAL `TdMpc2Config` by construction. 3 online rounds, tiny nets + replay + prefill,
    // horizon 2 (planner enumerates only n_actions^2 sequences).
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "cartpole".to_string();
    rc.run.seed = 5;
    rc.run.steps = 3; // >= 2 rounds
    rc.train.max_episode_steps = 30;
    rc.tdmpc2.latent = 8;
    rc.tdmpc2.hidden = 16;
    rc.tdmpc2.horizon = 2;
    rc.tdmpc2.train_horizon = 1;
    rc.tdmpc2.batch_size = 8;
    rc.tdmpc2.prefill_episodes = 3;
    rc.tdmpc2.episodes_per_round = 1;
    rc.tdmpc2.updates_per_round = 2;
    rc.tdmpc2.eval_every = 1;
    rc.tdmpc2.eval_episodes = 2;
    let config = registry::tdmpc2_config(&rc);

    // Reference path: the single-source-of-truth `tdmpc2_run`. Its `outcome.eval_returns` are
    // the greedy-eval trace the stepper mirrors — extract them as the reference curve.
    // `eval_every=1` below evaluates every round, so this trace has one entry per round.
    device.seed(config.seed);
    let (outcome_run, _) =
        trainer::tdmpc2_run(&config, &make_env, None, None, 1).expect("tdmpc2_run succeeds");
    let curve_run: Vec<f32> = outcome_run.real_returns;

    // Stepper path: RE-SEED the backend identically, then step a `TdMpc2StepTrainer` (built via
    // the SAME registry `step_trainer` wiring the browser uses, from the SAME `rc`) to
    // completion. Its prefill + online setup replicate `tdmpc2_run` exactly, so the greedy-eval
    // traces match. `mean_returns()` exposes the stepper's mirror of `outcome.eval_returns`.
    device.seed(config.seed);
    let mut stepper = Tdmpc2Algo.step_trainer(&rc).expect("step_trainer succeeds");
    while !stepper.finished() {
        stepper.step().expect("step succeeds");
    }
    let curve_step: Vec<f32> = stepper.mean_returns().to_vec();

    // Sanity: eval actually fired (empty-vs-empty would pass the equality vacuously).
    assert!(
        !curve_run.is_empty(),
        "expected a non-empty eval trace (eval_every = 1)"
    );
    assert_eq!(
        curve_run.len(),
        curve_step.len(),
        "TdMpc2StepTrainer produced a different number of eval points than tdmpc2_run ({} vs {})",
        curve_step.len(),
        curve_run.len()
    );
    assert_eq!(
        curve_run, curve_step,
        "TdMpc2StepTrainer's greedy-eval curve diverged from tdmpc2_run's — its setup \
             (seed / prefill / config / RNG) must replicate tdmpc2_run's exactly"
    );

    let mut measured_rc = rc.clone();
    measured_rc.smoothing.measure = true;
    device.seed(config.seed);
    let mut measured = Tdmpc2Algo
        .step_trainer(&measured_rc)
        .expect("step_trainer succeeds");
    let mut events = Vec::new();
    while !measured.finished() {
        if measured.step().expect("step succeeds").is_some() {
            let updates = measured.updates();
            measured.step().expect_err("step is refused");
            assert_eq!(measured.updates(), updates);
            events.push(
                measured
                    .take_smoothness_event()
                    .expect("take_smoothness_event succeeds"),
            );
        }
    }
    assert_eq!(measured.mean_returns(), curve_run);
    assert_eq!(events.len(), rc.run.steps as usize);
    assert!(events.iter().all(|event| event.values()["decisions"] > 0.0));
}

/// The decoupled real-time DISPLAY view for TD-MPC2: after a few training steps, `display_step`
/// returns exactly `m` finite CartPole obs rows (each advanced GREEDILY by the STATELESS
/// enumerated MPC planner) and does NOT advance training. Built through the same
/// `build_step_trainer` path the browser uses, exercising the real `Box<make_env>` wiring
/// end-to-end.
#[test]
fn tdmpc2_display_step_yields_greedy_envs() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let mut cfg = RunConfig::default();
    cfg.train.algo = "tdmpc2".to_string();
    cfg.train.env = "cartpole".to_string();
    cfg.run.seed = 5;
    cfg.run.steps = 2; // a couple of online rounds is plenty for the shape/finiteness checks
    cfg.train.max_episode_steps = 30;
    // Keep the (mandatory) prefill + planner tiny so the test is fast.
    cfg.tdmpc2.latent = 8;
    cfg.tdmpc2.hidden = 16;
    cfg.tdmpc2.horizon = 2;
    cfg.tdmpc2.batch_size = 8;
    cfg.tdmpc2.prefill_episodes = 3;
    cfg.tdmpc2.episodes_per_round = 1;
    cfg.tdmpc2.updates_per_round = 1;
    cfg.tdmpc2.eval_every = 1;

    // `build_step_trainer` returns `Box<dyn StepTrainer>`, so `display_step` goes through the
    // trait.
    let mut trainer = crate::build_step_trainer(&cfg).expect("build_step_trainer succeeds");

    // Step a couple of times so the model has moved off its random init.
    for _ in 0..2 {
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
}

// The batched planner must agree with the single-row planner row-by-row: this
// guards the `[N·n_seq]` env-major expansion in the shared enumerated core (a wrong reshape
// would silently score/pick the wrong sequence, still finite). Compared on ONE
// agent, so the assertion holds whatever the (seeded) random init produced.
//
// The test drives the shared planner at `rows = N` and again at `rows = 1`. A wrong env-major
// reshape makes the N-row result differ from the per-row one.
#[test]
fn plan_batch_matches_plan_per_env() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::device();
    device.seed(7);
    let config = TdMpc2Config {
        horizon: 3,
        ..TdMpc2Config::default()
    };
    let agent = TdMpc2::new(&config, 4, 2, &device);
    let latent = config.latent;
    let n = 5;
    // A few distinct latents from a fixed pseudo-random stream (no rng-crate dep).
    let mut data = Vec::with_capacity(n * latent);
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..n * latent {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        data.push(((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5);
    }
    let z_all = Tensor::<2>::from_data(TensorData::new(data.clone(), [n, latent]), &device);
    let batched = agent
        .model
        .plan_latents(&z_all)
        .expect("test tensor read succeeds");
    assert_eq!(batched.len(), n);
    for i in 0..n {
        let zi = Tensor::<2>::from_data(
            TensorData::new(data[i * latent..(i + 1) * latent].to_vec(), [1, latent]),
            &device,
        );
        assert_eq!(
            batched[i],
            agent
                .model
                .plan_latents(&zi)
                .expect("test tensor read succeeds")[0],
            "batched plan disagrees with single-env plan at env {i}"
        );
    }
}

// ---- config validation (the `[tdmpc2]` values nothing else range-checks) --------------------

/// Degenerate `[tdmpc2]` values must fail as `InvalidConfig` BEFORE any training work rather
/// than panic deep inside the loop (the contract `TdMpc2ContinuousConfig::validate` already
/// gives the continuous sibling): `horizon = 0` enumerates ONE EMPTY sequence so
/// `plan_actions[best][0]` indexes an empty `Vec`, `num_q = 0` builds an ensemble whose
/// `ensemble_min` expects a first member, and `prefill_episodes = 0` with
/// `episodes_per_round = 0` leaves the replay empty at the first update
/// (`rng.random_range(0..0)`). None of these is caught by the `#[param(range(..))]` schema
/// bounds — those are UI metadata the plain-serde TOML load path never enforces.
#[test]
fn validate_rejects_degenerate_config() {
    assert!(
        TdMpc2Config::default().validate().is_ok(),
        "the shipped defaults must validate"
    );
    let rejects = |label: &str, mutate: fn(&mut TdMpc2Config)| {
        let mut config = TdMpc2Config::default();
        mutate(&mut config);
        match config.validate() {
            Err(crate::OniroError::InvalidConfig(msg)) => assert!(
                msg.starts_with("tdmpc2: "),
                "{label}: message must carry the section prefix, got {msg:?}"
            ),
            other => panic!("{label}: expected InvalidConfig, got {other:?}"),
        }
    };
    rejects("horizon", |c| c.horizon = 0);
    rejects("train_horizon", |c| c.train_horizon = 0);
    rejects("num_q", |c| c.num_q = 0);
    rejects("batch_size", |c| c.batch_size = 0);
    rejects("max_episode_steps", |c| c.max_episode_steps = 0);
    rejects("eval_episodes", |c| c.eval_episodes = 0);
    rejects("empty replay", |c| {
        c.prefill_episodes = 0;
        c.episodes_per_round = 0;
    });
    // Only the COMBINATION starves the replay — either one alone still fills it.
    let prefill_only = TdMpc2Config {
        episodes_per_round: 0,
        ..TdMpc2Config::default()
    };
    prefill_only.validate().expect("validate succeeds");
}

/// The enumerated planner materialises `n_actions ^ horizon` sequences, so the bound depends on
/// the env's action count and is checked once that is known. `usize::pow` panics on overflow in
/// debug and WRAPS in release (2^64 wraps to exactly 0 — an EMPTY table the planner then
/// indexes), and well below that the table is simply intractable.
///
/// This pins the WORK half of the planner budget — the candidate count, which is what the
/// per-plan compute cost scales with. The ALLOCATION half is
/// `validate_planner_bounds_the_plan_table_allocation_not_only_the_candidate_count`, and it is
/// the tighter of the two: `horizon = 20` on a binary-action env sits exactly ON the candidate
/// cap yet asks for 348 MiB of tables, so the largest binary-action plan that survives BOTH
/// budgets is `horizon = 17` (37.50 MiB).
#[test]
fn validate_planner_bounds_the_enumeration_table() {
    let at = |horizon| TdMpc2Config {
        horizon,
        ..TdMpc2Config::default()
    };
    assert!(
        at(5).validate_planner(2, 1).is_ok(),
        "the tuned CartPole plan"
    );
    assert!(
        at(17).validate_planner(2, 1).is_ok(),
        "the largest binary-action plan inside both budgets"
    );
    // Past the candidate cap itself: 2^21 candidate rollouts on EVERY env step.
    let work = at(21)
        .validate_planner(2, 1)
        .expect_err("2^21 candidates is past the work budget")
        .to_string();
    for expected in ["2097152", "1048576-sequence planner work budget"] {
        assert!(
            work.contains(expected),
            "the work refusal must report the estimate AND the budget, got: {work}"
        );
    }
    // The same horizon on a 3-action env (Acrobot / MountainCar) asks for 3^20 ≈ 3.5e9 rows.
    assert!(at(20).validate_planner(3, 1).is_err());
    // Overflows `usize::pow` outright.
    assert!(at(64).validate_planner(2, 1).is_err());
}

/// The candidate cap bounds the number of rollouts the planner EVALUATES; it does not
/// bound the memory the enumeration TABLES occupy, because those grow with `horizon` and
/// `n_actions` as well as with the sequence count. At the schema's own `horizon = 20` maximum
/// on a binary-action env the count cap admits exactly `2^20` sequences whose tables measure
/// 364,904,448 bytes (348 MiB). The refusal must name that estimate next to the budget it
/// broke.
#[test]
fn validate_planner_bounds_the_plan_table_allocation_not_only_the_candidate_count() {
    let at = |horizon| TdMpc2Config {
        horizon,
        ..TdMpc2Config::default()
    };
    let err = at(20)
        .validate_planner(2, 1)
        .expect_err("2^20 sequences of length 20 need 348 MiB of plan tables");
    let message = err.to_string();
    for expected in ["364904448", "67108864"] {
        assert!(
            message.contains(expected),
            "the refusal must report the estimate AND the budget, got: {message}"
        );
    }
}

#[test]
fn validate_planner_prices_the_runtime_latent_batch_not_only_tables() {
    let config = TdMpc2Config {
        latent: 512,
        horizon: 17,
        ..TdMpc2Config::default()
    };
    let error = config
        .validate_planner(2, 1)
        .expect_err("the expanded 131072 x 512 latent batch must exceed the planner peak budget");
    let message = error.to_string();
    for expected in ["runtime", "131072", "512"] {
        assert!(
            message.contains(expected),
            "the refusal must identify the executable runtime shape; missing {expected:?} in {message:?}"
        );
    }

    let fleet_error = TdMpc2Config {
        horizon: 17,
        ..TdMpc2Config::default()
    }
    .validate_planner(2, 1024)
    .expect_err("the planner peak must scale with the executing environment fleet");
    assert!(
        fleet_error.to_string().contains("num_envs=1024"),
        "fleet refusal must name the multiplying environment count: {fleet_error}"
    );
}

/// End-to-end: the trainer REJECTS a degenerate config (`horizon = 0`, which leaves the planner no
/// first action to execute) with an error instead of aborting the process partway through.
#[test]
fn train_tdmpc2_rejects_horizon_zero_rather_than_panicking() {
    let _guard = crate::test_rng_guard();
    let make_env = |seed| CartPole::try_new(seed);
    let config = TdMpc2Config {
        horizon: 0,
        ..TdMpc2Config::default()
    };
    assert!(matches!(
        trainer::train_tdmpc2(&config, &make_env),
        Err(crate::OniroError::InvalidConfig(_))
    ));
}

/// The GPU tier must reject the same degenerate configs as CPU. The resident trainer returns
/// `Vec<f32>` and relies on assertions for invalid config; `horizon = 0` can still reach an
/// out-of-bounds panic. `Tier::Auto` may choose different tiers on different machines, so both
/// tiers must reject the same config. This test selects `Tier::Gpu` without GPU hardware. Without
/// this check, the call reaches `wedge_algo`, which returns the "needs the wedge feature" error
/// without `wedge`, or aborts in a `wedge` build.
#[test]
fn gpu_tier_rejects_degenerate_config_rather_than_aborting() {
    let _guard = crate::test_rng_guard();
    let gpu_run = |mutate: fn(&mut RunConfig)| {
        let mut rc = RunConfig::default();
        rc.train.algo = "tdmpc2".to_string();
        rc.run.tier = Tier::Gpu;
        mutate(&mut rc);
        rc
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let expect_invalid = |label: &str, result: crate::Result<TrainOutcome>| match result {
        Err(crate::OniroError::InvalidConfig(msg)) => assert!(
            msg.contains("horizon"),
            "{label}: expected the horizon rejection, got {msg:?}"
        ),
        other => panic!(
            "{label}: expected InvalidConfig, got {:?}",
            other.map(|_| ())
        ),
    };
    let discrete = gpu_run(|rc| {
        rc.train.env = "cartpole".to_string();
        rc.tdmpc2.horizon = 0;
    });
    expect_invalid(
        "discrete",
        Tdmpc2Algo.train(
            &discrete,
            &WriteDirectory::open(dir.path(), "fixture").expect("WriteDirectory::open succeeds"),
            None,
        ),
    );
    let continuous = gpu_run(|rc| {
        rc.train.env = "pendulum".to_string();
        rc.tdmpc2_continuous.horizon = 0;
    });
    expect_invalid(
        "continuous",
        Tdmpc2Algo.train(
            &continuous,
            &WriteDirectory::open(dir.path(), "fixture").expect("WriteDirectory::open succeeds"),
            None,
        ),
    );
}

/// `metrics.jsonl` must carry the greedy real-eval curve, not just the last point: the run pays
/// real eval episodes for it, and REINFORCE / PPO / SAC (and tdmpc2's own GPU tier) all emit a
/// `return` key. `eval_every = 2` over 3 rounds evaluates at rounds 0 and 2 only, so this also
/// pins the ALIGNMENT — a non-eval round must carry `loss` alone rather than a shifted return.
#[test]
fn run_tdmpc2_emits_the_eval_return_on_eval_rounds() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let make_env = |seed| CartPole::try_new(seed);
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "cartpole".to_string();
    rc.run.seed = 5;
    rc.run.steps = 3; // 3 rounds
    rc.train.max_episode_steps = 20;
    rc.tdmpc2.latent = 8;
    rc.tdmpc2.hidden = 16;
    rc.tdmpc2.horizon = 2;
    rc.tdmpc2.batch_size = 8;
    rc.tdmpc2.prefill_episodes = 2;
    rc.tdmpc2.episodes_per_round = 1;
    rc.tdmpc2.updates_per_round = 2;
    rc.tdmpc2.eval_every = 2;
    rc.tdmpc2.eval_episodes = 1;
    let config = registry::tdmpc2_config(&rc);
    let dir = tempfile::tempdir().expect("tempdir");
    let FamilyRun {
        events,
        final_metric,
        ..
    } = trainer::run_tdmpc2(&config, &make_env, dir.path(), None, 1).expect("run_tdmpc2 succeeds");

    assert_eq!(events.len(), 3, "one event per round");
    for (round, event) in events.iter().enumerate() {
        assert!(
            event.values().contains_key("loss"),
            "round {round} lost its loss"
        );
        let evaluated = round == 0 || round == 2; // `(round % 2 == 0) || last round`
        assert_eq!(
            event.values().contains_key("return"),
            evaluated,
            "round {round}: eval-return presence must follow the eval cadence"
        );
    }
    assert_eq!(
        events[2].values()["return"],
        final_metric,
        "the last eval round's return is the run's final_metric"
    );
}

// ---- `tdmpc2_config` adapter-contract guards. ----------------------------------------------

#[test]
fn tdmpc2_config_maps_the_section() {
    let mut rc = RunConfig::default();
    rc.run.seed = 7;
    rc.run.steps = 9;
    rc.train.gamma = 0.5;
    rc.train.max_episode_steps = 123;
    rc.tdmpc2 = TdMpc2Section {
        latent: 16,
        hidden: 32,
        num_q: 3,
        horizon: 4,
        train_horizon: 2,
        learning_rate: 1e-3,
        batch_size: 64,
        q_ema_tau: 0.9,
        grad_clip: Some(7.5),
        lr_decay: true,
        length_weighted_replay: true,
        consistency_coef: 2.0,
        reward_coef: 3.0,
        continue_coef: 4.0,
        value_coef: 5.0,
        continue_pos_weight: 6.0,
        prefill_episodes: 7,
        episodes_per_round: 8,
        updates_per_round: 9,
        explore_start: 0.4,
        explore_end: 0.01,
        eval_every: 2,
        eval_episodes: 1,
        replay_capacity_episodes: Some(5),
    };
    let tc = registry::tdmpc2_config(&rc);
    assert_eq!(tc.seed, 7); // from [run]
    assert_eq!(tc.rounds, 9); // from run.steps
    assert_eq!(tc.gamma, 0.5); // from [train]
    assert_eq!(tc.max_episode_steps, 123); // from [train]
    assert_eq!(tc.latent, 16);
    assert_eq!(tc.hidden, 32);
    assert_eq!(tc.num_q, 3);
    assert_eq!(tc.horizon, 4);
    assert_eq!(tc.train_horizon, 2);
    assert_eq!(tc.learning_rate, 1e-3);
    assert_eq!(tc.batch_size, 64);
    assert_eq!(tc.q_ema_tau, 0.9);
    assert_eq!(tc.grad_clip, Some(7.5));
    assert!(tc.lr_decay);
    assert!(tc.length_weighted_replay);
    assert_eq!(tc.consistency_coef, 2.0);
    assert_eq!(tc.reward_coef, 3.0);
    assert_eq!(tc.continue_coef, 4.0);
    assert_eq!(tc.value_coef, 5.0);
    assert_eq!(tc.continue_pos_weight, 6.0);
    assert_eq!(tc.prefill_episodes, 7);
    assert_eq!(tc.episodes_per_round, 8);
    assert_eq!(tc.updates_per_round, 9);
    assert_eq!(tc.explore_start, 0.4);
    assert_eq!(tc.explore_end, 0.01);
    assert_eq!(tc.eval_every, 2);
    assert_eq!(tc.eval_episodes, 1);
    assert_eq!(tc.replay_capacity_episodes, Some(5));
}

// Drift guard: an omitted `[tdmpc2]` section must reproduce `TdMpc2Config::default()`
// exactly (minus the run/[train]-derived fields).
#[test]
fn default_tdmpc2_section_matches_tdmpc2_defaults() {
    let tc = registry::tdmpc2_config(&RunConfig::default());
    let def = TdMpc2Config::default();
    assert_eq!(tc.latent, def.latent);
    assert_eq!(tc.hidden, def.hidden);
    assert_eq!(tc.num_q, def.num_q);
    assert_eq!(tc.horizon, def.horizon);
    assert_eq!(tc.train_horizon, def.train_horizon);
    assert_eq!(tc.learning_rate, def.learning_rate);
    assert_eq!(tc.batch_size, def.batch_size);
    assert_eq!(tc.q_ema_tau, def.q_ema_tau);
    assert_eq!(tc.grad_clip, def.grad_clip);
    assert_eq!(tc.lr_decay, def.lr_decay);
    assert_eq!(tc.length_weighted_replay, def.length_weighted_replay);
    assert_eq!(tc.consistency_coef, def.consistency_coef);
    assert_eq!(tc.reward_coef, def.reward_coef);
    assert_eq!(tc.continue_coef, def.continue_coef);
    assert_eq!(tc.value_coef, def.value_coef);
    assert_eq!(tc.continue_pos_weight, def.continue_pos_weight);
    assert_eq!(tc.prefill_episodes, def.prefill_episodes);
    assert_eq!(tc.episodes_per_round, def.episodes_per_round);
    assert_eq!(tc.updates_per_round, def.updates_per_round);
    assert_eq!(tc.explore_start, def.explore_start);
    assert_eq!(tc.explore_end, def.explore_end);
    assert_eq!(tc.eval_every, def.eval_every);
    assert_eq!(tc.eval_episodes, def.eval_episodes);
    assert_eq!(tc.replay_capacity_episodes, def.replay_capacity_episodes);
}

// ---- The private runtime context at the family boundary ------------------------------------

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

/// Every direct CPU-tier TD-MPC2 entry point enters through the private
/// [`crate::runtime::RuntimeContext`], which adopts the process-wide lease — ONE guard,
/// not two. Holding a family context therefore refuses every direct entry with the exact same
/// `Busy` before any env or backend work (the counted factories prove it), the public runtime
/// seam sees the same hold, and the family training context owns the family config's seed.
///
/// Both CPU faces are covered here: the discrete entries in this file and the continuous arm's
/// four in `tdmpc2_continuous.rs`. (The resident pair is pinned by the sibling test in
/// `crate::wedge::tdmpc2`.)
#[expect(clippy::too_many_lines, reason = "checks direct busy paths")]
#[test]
fn tdmpc2_direct_entries_enter_through_the_runtime_context() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let config = TdMpc2Config {
        seed: 61,
        ..TdMpc2Config::default()
    };
    let continuous = TdMpc2ContinuousConfig {
        seed: 61,
        ..TdMpc2ContinuousConfig::default()
    };
    let context = family_context_eventually(config.seed);
    assert_eq!(
        context.seed(),
        Some(61),
        "the family training context owns the family config's seed"
    );

    let constructed = Cell::new(0usize);
    let make_cartpole = |seed: u64| {
        constructed.set(constructed.get() + 1);
        CartPole::try_new(seed)
    };
    let make_pendulum = |seed: u64| {
        constructed.set(constructed.get() + 1);
        Pendulum::try_new(seed)
    };

    let busy = trainer::train_tdmpc2(&config, &make_cartpole)
        .expect_err("a held context must refuse a second direct run");
    assert!(matches!(busy, crate::OniroError::Busy));
    assert_eq!(
        busy.to_string(),
        "oniro runtime is busy",
        "busy semantics (including the message) must not change"
    );
    assert!(matches!(
        trainer::train_tdmpc2_vectorized(&config, &make_cartpole, 2),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        trainer::run_tdmpc2(
            &config,
            &make_cartpole,
            Path::new("no-such-ckpt-dir"),
            None,
            1
        ),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        trainer::eval_tdmpc2(&config, &make_cartpole, Path::new("no-such-ckpt-dir"), 1),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        tdmpc2_continuous::train_tdmpc2_continuous(&continuous, &make_pendulum),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        tdmpc2_continuous::train_tdmpc2_continuous_vectorized(&continuous, &make_pendulum, 2),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        tdmpc2_continuous::run_tdmpc2_continuous(
            &continuous,
            &make_pendulum,
            Path::new("no-such-ckpt-dir"),
            None,
            1
        ),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        tdmpc2_continuous::eval_tdmpc2_continuous(
            &continuous,
            &make_pendulum,
            Path::new("no-such-ckpt-dir"),
            1
        ),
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
        trainer::train_tdmpc2(&config, &make_cartpole),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        tdmpc2_continuous::train_tdmpc2_continuous(&continuous, &make_pendulum),
        Err(crate::OniroError::Busy)
    ));
    drop(lease);
}

/// Production section before its first test-only module. Tests use the public runtime seam
/// (`crate::try_acquire_runtime_lease`) to verify the reverse direction; production entry points
/// acquire the lease through the private [`crate::runtime::RuntimeContext`].
#[must_use]
fn tdmpc2_production_section(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    let source = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
    match source.find("#[cfg(test)]") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

/// Runtime admission rule: no TD-MPC2-family entry point may take a bare
/// [`crate::runtime::RuntimeLease`]. The private [`crate::runtime::RuntimeContext`] adopts
/// that same single guard, so a bare acquisition would either be a second guard or an
/// un-admitted site. Counts verify that each entry admits through context.
///
/// The fourteen CPU facade and leaf entry points are checked individually: each CPU trainer leaf
/// owns its three direct training entries and one direct evaluation entry. The facades and
/// remaining leaves own none. On the resident faces the third training entry is the async
/// browser trainer, which holds the context across its `.await` exactly as the lease did.
#[test]
fn tdmpc2_family_entry_points_admit_through_the_runtime_context_only() {
    for (relative, training, evaluation) in [
        ("src/tdmpc2.rs", 0usize, 0usize),
        ("src/tdmpc2/td_mpc2_config.rs", 0, 0),
        ("src/tdmpc2/td_mpc2.rs", 0, 0),
        ("src/tdmpc2/trainer.rs", 3, 1),
        ("src/tdmpc2/browser_memory.rs", 0, 0),
        ("src/tdmpc2/collection.rs", 0, 0),
        ("src/tdmpc2/model.rs", 0, 0),
        ("src/tdmpc2/model/planner.rs", 0, 0),
        ("src/tdmpc2/registry.rs", 0, 0),
        ("src/tdmpc2/population.rs", 0, 0),
        ("src/tdmpc2_continuous.rs", 0, 0),
        ("src/tdmpc2_continuous/td_mpc2_continuous_config.rs", 0, 0),
        ("src/tdmpc2_continuous/td_mpc2_continuous.rs", 0, 0),
        ("src/tdmpc2_continuous/trainer.rs", 3, 1),
        ("src/tdmpc2_continuous/collection.rs", 0, 0),
        ("src/wedge/tdmpc2.rs", 3, 1),
        ("src/wedge/tdmpc2_continuous.rs", 0, 0),
        ("src/wedge/tdmpc2_continuous/training.rs", 3, 1),
    ] {
        let production = tdmpc2_production_section(relative);
        assert!(
            !production.contains("RuntimeLease::try_acquire"),
            "{relative} still takes a bare runtime lease; the `tdmpc2` family admits \
                 through `RuntimeContext::for_family_training` / `for_evaluation`, which ADOPT \
                 that same single runtime-lease guard"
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
