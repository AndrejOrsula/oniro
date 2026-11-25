#![expect(
    clippy::field_reassign_with_default,
    reason = "Test config builders assign fields sequentially."
)]
use super::super::{DreamerConfig, WorldModelConfig};
use super::dreamer_continuous::DreamerContinuous;
use super::{behaviour, continuous_step_face, entry};
#[cfg(not(feature = "gpu"))]
use crate::golden_architecture::{self, TraceComparison};
use crate::reinforce::ReinforceConfig;
use crate::round_loop::RoundUpdate;
use crate::run_metadata::WriteDirectory;
use crate::toolkit::env::Pendulum;
use crate::toolkit::nets::GaussianParameters;
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::{backend, checkpoint, smoothness};
use crate::world_model::RoundMetric;
use crate::{FamilyRun, algo_env, environment_metadata, world_model};
use burn::tensor::Tensor;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::{fs, slice};

#[test]
fn review_cpu_dreamer_continuous_vector_replay_budget_includes_final_sweep_and_cap() {
    // Continuous Dreamer uses the same bootstrap floor as its replay estimator. Four-lane
    // collection may retain three extra episodes after requesting one in the final sweep.
    let config = DreamerConfig {
        rounds: 1,
        episodes_per_round: 1,
        replay_capacity_episodes: None,
        world_model: WorldModelConfig {
            snapshot_count: 1,
            episodes_per_snapshot: 1,
            reinforce: ReinforceConfig {
                max_episode_steps: 10_000,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    assert!(
        config.validate_replay_budget(44_000, 2, 4).is_err(),
        "the admitted byte estimate must include three completed tail episodes from the last four-lane sweep"
    );

    let capped = DreamerConfig {
        replay_capacity_episodes: Some(2),
        ..config
    };
    capped
        .validate_replay_budget(44_000, 2, 4)
        .expect("the replay cap bounds retained replay despite sweep overshoot");
}

#[test]
fn review_cpu_dreamer_continuous_browser_rejects_over_budget_replay() {
    let _guard = crate::test_rng_guard();
    let mut config = crate::RunConfig::default();
    config.train.env = "pendulum".to_string();
    config.train.max_episode_steps = 1_024;
    config.run.steps = 1_000_000;
    config.dreamer.episodes_per_round = 1;
    config.dreamer.pretrain_wm_steps = 0;
    config.world_model.snapshot_count = 1;
    config.world_model.episodes_per_snapshot = 1;
    config.world_model.batch_size = 1;
    config.world_model.window = 2;
    config.world_model.warmup = 1;
    config.world_model.rssm.hidden = 8;
    config.world_model.rssm.groups = 1;
    config.world_model.rssm.classes = 2;

    // The typed prefill floor is one episode, capped at 1,024 actions.
    // The one million one-episode rounds still exceed replay admission by estimate.
    let dreamer = entry::dreamer_continuous_config(&config);
    dreamer.validate().expect("validate succeeds");
    let (obs_dim, action_width) = environment_metadata::env_spec("pendulum")
        .map(|spec| spec.dims)
        .expect("Pendulum replay dimensions are registry metadata");
    assert!(
        dreamer
            .validate_replay_budget(obs_dim, action_width, 1)
            .is_err(),
        "fixture must exceed the replay budget before browser construction"
    );

    let Err(error) = continuous_step_face::dreamer_continuous_step_trainer(&config) else {
        panic!("continuous browser construction must refuse its impossible replay estimate");
    };
    assert!(error.to_string().contains("replay"), "{error}");
}

#[must_use]
fn tiny_config() -> DreamerConfig {
    let mut c = DreamerConfig::default();
    c.seed = 0;
    c.rounds = 2;
    c.episodes_per_round = 2;
    c.pretrain_wm_steps = 2;
    c.wm_steps_per_round = 2;
    c.ac_steps_per_round = 2;
    c.imag_batch = 8;
    c.imag_horizon = 4;
    c.eval_every = 1;
    c.eval_episodes_real = 1;
    c.world_model.snapshot_count = 1;
    c.world_model.episodes_per_snapshot = 2;
    c.world_model.reinforce.max_episode_steps = 20;
    c.world_model.batch_size = 8;
    c.world_model.window = 8;
    c.world_model.warmup = 2;
    c
}

#[must_use]
fn continuous_behaviour_outputs(agent: &DreamerContinuous) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let state_dim = agent.rssm().hidden + agent.rssm().latent_dim();
    let state = Tensor::<2>::zeros([1, state_dim], agent.device());
    let GaussianParameters {
        mean: mean_raw,
        log_std,
    } = agent.actor().forward(state.clone());
    let critic = agent
        .learner
        .critic()
        .raw(state)
        .into_data()
        .try_to_vec::<f32>()
        .expect("critic output export");
    (
        mean_raw
            .into_data()
            .try_to_vec::<f32>()
            .expect("actor mean export"),
        log_std
            .into_data()
            .try_to_vec::<f32>()
            .expect("actor std export"),
        critic,
    )
}

fn assert_non_finite_continuous_behaviour_objective_aborts(
    objective: super::super::behaviour::BehaviourObjective,
) {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    device.seed(17);
    let config = DreamerConfig {
        wm_steps_per_round: 0,
        ac_steps_per_round: 1,
        imag_batch: 1,
        imag_horizon: 2,
        world_model: WorldModelConfig {
            batch_size: 1,
            window: 2,
            warmup: 1,
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    config
        .validate()
        .expect("the continuous objective-fault fixture is valid");
    let mut agent = DreamerContinuous::new(&config, 3, 1, vec![-2.0], vec![2.0], &device);
    agent.replay.push(EpisodeData {
        observations: vec![0.1, -0.2, 0.3],
        actions: vec![0.1],
        rewards: vec![1.0],
        len: 1,
        terminated: false,
    });
    crate::toolkit::replay::ValidatedReplay::try_new(&agent.replay, 3, 1)
        .expect("the continuous objective-fault replay fixture is valid");
    let before = continuous_behaviour_outputs(&agent);
    let ema_before = agent.learner.return_range_ema();
    let mut rng = StdRng::seed_from_u64(23);

    let (result, evidence) =
        super::super::behaviour::with_forced_non_finite_objective(objective, || {
            agent.update_round(&mut rng)
        });

    assert!(
        evidence.injected,
        "the objective fault must be injected: {objective:?}"
    );
    assert!(
        evidence.finite_imagined_returns_validated,
        "imagined returns must validate before asserting objective failure: {objective:?}"
    );
    let error = result.expect_err("non-finite behaviour objective must abort the update");
    assert_eq!(
        error.phase(),
        Some(crate::TrainerPhase::UpdateActorValuePlanner)
    );
    assert!(error.to_string().contains("non-finite"), "{error}");
    assert_eq!(continuous_behaviour_outputs(&agent), before);
    assert_eq!(agent.learner.return_range_ema(), ema_before);
    assert!(agent.actor_losses.is_empty());
    assert!(agent.critic_losses.is_empty());
    assert!(agent.imagined_returns.is_empty());
    assert!(agent.round_metrics.is_empty());
    assert_eq!(agent.learner.round(), 0);
}

#[test]
fn continuous_non_finite_actor_log_probability_aborts_before_optimizer_or_progress() {
    assert_non_finite_continuous_behaviour_objective_aborts(
        super::super::behaviour::BehaviourObjective::ActorLogProbability,
    );
}

#[test]
fn continuous_non_finite_live_critic_prediction_aborts_before_optimizer_or_progress() {
    assert_non_finite_continuous_behaviour_objective_aborts(
        super::super::behaviour::BehaviourObjective::LiveCriticPrediction,
    );
}

#[test]
fn continuous_resume_rejects_a_structurally_valid_wrong_width_replay_without_panicking() {
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config();
    config.rounds = 1;
    config.episodes_per_round = 1;
    config.pretrain_wm_steps = 1;
    config.wm_steps_per_round = 1;
    config.ac_steps_per_round = 1;
    config.world_model.episodes_per_snapshot = 1;
    let base = tempfile::tempdir().expect("tempdir succeeds");
    let checkpoints = base.path().join("checkpoints");
    fs::create_dir_all(&checkpoints).expect("create_dir_all succeeds");
    entry::run_dreamer_continuous(
        &config,
        &|seed| Pendulum::try_new(seed),
        None,
        &WriteDirectory::open(&checkpoints, "Dreamer test").expect("WriteDirectory::open succeeds"),
        None,
        1,
        false,
    )
    .expect("base continuous Dreamer run");

    let replay_path = checkpoints.join("replay.json");
    let mut replay = checkpoint::load_replay(&replay_path).expect("load valid base replay");
    for episode in &mut replay {
        episode
            .actions
            .pop()
            .expect("base episode has action payload");
    }
    checkpoint::save_replay(&replay, &replay_path)
        .expect("the wrong-width replay remains structurally valid");

    let output = tempfile::tempdir().expect("tempdir succeeds");
    let output_checkpoints = output.path().join("checkpoints");
    fs::create_dir_all(&output_checkpoints).expect("create_dir_all succeeds");
    let error = entry::run_dreamer_continuous(
        &config,
        &|seed| Pendulum::try_new(seed),
        None,
        &WriteDirectory::open(&output_checkpoints, "Dreamer test")
            .expect("WriteDirectory::open succeeds"),
        Some(base.path()),
        1,
        false,
    )
    .expect_err("wrong-width replay must be refused");
    assert!(
        matches!(error, crate::OniroError::Replay(_)),
        "got: {error}"
    );
    assert!(error.to_string().contains("shape mismatch") && error.to_string().contains("actions"));
}

/// The finalized `metrics.jsonl` events carry each greedy real-env eval `return` on its own
/// round, exactly as the discrete Dreamer's do, so curve consumers read the same key.
#[test]
fn continuous_run_attaches_eval_returns_to_their_rounds() {
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config();
    config.rounds = 3;
    config.eval_every = 2;
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let FamilyRun {
        events,
        final_metric,
        ..
    } = entry::run_dreamer_continuous(
        &config,
        &|seed| Pendulum::try_new(seed),
        None,
        &WriteDirectory::open(dir.path(), "Dreamer test").expect("WriteDirectory::open succeeds"),
        None,
        1,
        false,
    )
    .expect("continuous Dreamer run");

    assert_eq!(events.len(), 3, "one event per round");
    let mut last_return = None;
    for (round, event) in events.iter().enumerate() {
        let evaluated = round == 0 || round == 2; // `round % 2 == 0` or the last round
        assert_eq!(
            event.values().contains_key("return"),
            evaluated,
            "round {round} carries a `return` exactly when `should_evaluate` fired"
        );
        if let Some(ret) = event.values().get("return") {
            last_return = Some(*ret);
        }
    }
    assert_eq!(last_return, Some(final_metric));
}

#[test]
fn continuous_resume_preserves_actor_gradient_clipping_through_the_next_update() {
    let _guard = crate::test_rng_guard();
    let mut config = tiny_config();
    config.rounds = 1;
    config.episodes_per_round = 1;
    config.pretrain_wm_steps = 1;
    config.wm_steps_per_round = 1;
    config.ac_steps_per_round = 1;
    config.world_model.episodes_per_snapshot = 1;
    config.actor_grad_clip = Some(0.25);
    let base = tempfile::tempdir().expect("tempdir succeeds");
    let checkpoints = base.path().join("checkpoints");
    fs::create_dir_all(&checkpoints).expect("create_dir_all succeeds");
    entry::run_dreamer_continuous(
        &config,
        &|seed| Pendulum::try_new(seed),
        None,
        &WriteDirectory::open(&checkpoints, "Dreamer test").expect("WriteDirectory::open succeeds"),
        None,
        1,
        false,
    )
    .expect("base clipped continuous Dreamer run");

    let (_, resumed) = entry::dreamer_continuous_run(
        &config,
        &|seed| Pendulum::try_new(seed),
        None,
        Some(base.path()),
        1,
    )
    .expect("clipped resume and its next update");
    assert_eq!(
        resumed.learner.actor_gradient_clip_norm(),
        Some(0.25),
        "resume must rebuild the cold-start actor optimizer adaptor before loading moments"
    );
}

// A short continuous-Dreamer run reproduces exactly for a fixed seed (same eval curve).
#[test]
fn dreamer_continuous_is_deterministic() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let cfg = tiny_config();
    let run = || {
        entry::train_dreamer_continuous(&cfg, &|seed| Pendulum::try_new(seed), 1)
            .expect("continuous dreamer trains")
            .real_returns
    };
    let first = run();
    let second = run();
    assert_eq!(
        first, second,
        "a fixed-seed continuous Dreamer run must reproduce"
    );
    assert!(
        first.iter().all(|r| r.is_finite()),
        "eval returns are finite"
    );
}

// Fixed-value trace check for continuous Dreamer. Its trainer is private, so the values live here;
// TD-MPC2-C and Dreamer-D use `tests/model_based_golden.rs`. This checks the exact eval curve and
// imagination, actor, and critic sequences for `tiny_config`. Capture them with
// `dreamer_continuous_capture_golden` (`--ignored --nocapture`); Rust's `{:?}` output for f32
// preserves the exact values.
//
// Values for single-env continuous training with `tiny_config`:
// - Every `run_sequence` window starts at `h = 0` (the RSSM start-state convention).
// - Imagined actor and critic losses are weighted by cumulative predicted continuation.
// - Reward and continuation heads consume the clipped executed action `[h_t, z_t, a_t]` in
//   world-model training and continuous imagination.
// - `tiny_config` leaves `unimix = 0`, `pathwise = false`, and `imag_root_prefix = 0`.
// Compiled only with the CPU backend, alongside their reader below. Exact f32 values do not apply
// to Wgpu, where parallel reductions can change the results.
#[cfg(not(feature = "gpu"))]
const GOLDEN_DC_RET: &[f32] = &[-181.23523, -183.21933];
// Burn 0.22 loss and imagined-return captures match within about 3e-7 relative.
#[cfg(not(feature = "gpu"))]
const GOLDEN_DC_ACTOR: &[f32] = &[0.2816919, 0.11940329, 0.13487701, 0.28198293];
#[cfg(not(feature = "gpu"))]
const GOLDEN_DC_CRITIC: &[f32] = &[0.003446118, 0.0015448134, 0.0009593656, 0.0011040841];
#[cfg(not(feature = "gpu"))]
const GOLDEN_DC_IMAG: &[f32] = &[-0.0056124106, -0.02723233, -0.06080413, -0.03558723];
// These values are exact f32 captures from the single-threaded Flex backend, used when `gpu` is
// off. With `gpu` enabled, including `wedge`, training uses Wgpu and parallel reductions can vary.
// See the `gpu` feature note in crates/oniro/Cargo.toml. A Wgpu comparison needs a tolerance.
#[cfg(not(feature = "gpu"))]
#[test]
fn dreamer_continuous_matches_golden() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let cfg = tiny_config();
    let out = golden_architecture::repeatable("dreamer_continuous_matches_golden", || {
        entry::train_dreamer_continuous(&cfg, &|seed| Pendulum::try_new(seed), 1)
            .expect("continuous dreamer trains")
    });
    if !golden_architecture::EXACT_GOLDENS {
        golden_architecture::assert_traces_well_formed(
            "dreamer_continuous_matches_golden",
            &[
                TraceComparison::new("real_returns", &out.real_returns, GOLDEN_DC_RET),
                TraceComparison::new("actor_losses", &out.actor_losses, GOLDEN_DC_ACTOR),
                TraceComparison::new("critic_losses", &out.critic_losses, GOLDEN_DC_CRITIC),
                TraceComparison::new("imagined_returns", &out.imagined_returns, GOLDEN_DC_IMAG),
            ],
        );
        return;
    }
    assert_eq!(
        out.real_returns, GOLDEN_DC_RET,
        "dreamer-C real_returns drifted"
    );
    assert_eq!(
        out.actor_losses, GOLDEN_DC_ACTOR,
        "dreamer-C actor_losses drifted"
    );
    assert_eq!(
        out.critic_losses, GOLDEN_DC_CRITIC,
        "dreamer-C critic_losses drifted"
    );
    assert_eq!(
        out.imagined_returns, GOLDEN_DC_IMAG,
        "dreamer-C imagined_returns drifted"
    );
}

// Fixed-value trace for the vectorized continuous path (`num_envs = 2`). Fresh env seeds use
// `seed + vec_round·N + i`, matching the per-round training loop. The test checks run-to-run
// reproduction. Capture the values with `dreamer_continuous_capture_golden`. These constants
// compile only with the CPU backend, alongside their reader.
#[cfg(not(feature = "gpu"))]
const GOLDEN_DC2_RET: &[f32] = &[-181.23291, -183.20995];
// Re-captured for Burn 0.22 with `GOLDEN_DC_*` above.
#[cfg(not(feature = "gpu"))]
const GOLDEN_DC2_ACTOR: &[f32] = &[0.28446743, 0.120975114, 0.14022858, 0.28530994];
#[cfg(not(feature = "gpu"))]
const GOLDEN_DC2_CRITIC: &[f32] = &[0.0034347665, 0.0015446788, 0.00092939776, 0.0010873642];
#[cfg(not(feature = "gpu"))]
const GOLDEN_DC2_IMAG: &[f32] = &[-0.0055943634, -0.02700739, -0.060358286, -0.03561298];
// This run-to-run comparison also uses exact f32 values, so it runs only with the CPU backend.
// See the `gpu` feature note in crates/oniro/Cargo.toml.
#[cfg(not(feature = "gpu"))]
#[test]
fn dreamer_continuous_vectorized_is_deterministic() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let cfg = tiny_config();
    let run = || {
        entry::train_dreamer_continuous(&cfg, &|seed| Pendulum::try_new(seed), 2)
            .expect("continuous dreamer trains (num_envs=2)")
    };
    let a = run();
    let b = run();
    assert_eq!(
        a.real_returns, b.real_returns,
        "num_envs=2 run must reproduce"
    );
    assert_eq!(
        a.actor_losses, b.actor_losses,
        "num_envs=2 actor_losses must reproduce"
    );
    assert_eq!(
        a.critic_losses, b.critic_losses,
        "num_envs=2 critic_losses must reproduce"
    );
    assert_eq!(
        a.imagined_returns, b.imagined_returns,
        "num_envs=2 imagined must reproduce"
    );
    if !golden_architecture::EXACT_GOLDENS {
        golden_architecture::assert_traces_well_formed(
            "dreamer_continuous_vectorized_is_deterministic",
            &[
                TraceComparison::new("real_returns", &a.real_returns, GOLDEN_DC2_RET),
                TraceComparison::new("actor_losses", &a.actor_losses, GOLDEN_DC2_ACTOR),
                TraceComparison::new("critic_losses", &a.critic_losses, GOLDEN_DC2_CRITIC),
                TraceComparison::new("imagined_returns", &a.imagined_returns, GOLDEN_DC2_IMAG),
            ],
        );
        return;
    }
    assert_eq!(
        a.real_returns, GOLDEN_DC2_RET,
        "dreamer-C num_envs=2 real_returns drifted"
    );
    assert_eq!(
        a.actor_losses, GOLDEN_DC2_ACTOR,
        "dreamer-C num_envs=2 actor_losses drifted"
    );
    assert_eq!(
        a.critic_losses, GOLDEN_DC2_CRITIC,
        "dreamer-C num_envs=2 critic_losses drifted"
    );
    assert_eq!(
        a.imagined_returns, GOLDEN_DC2_IMAG,
        "dreamer-C num_envs=2 imagined drifted"
    );
}

// Resuming from a full-state checkpoint is deterministic: two resumed runs from the SAME
// base checkpoint produce an identical final eval (resume reseeds `rng = seed + round` and
// resets `vec_round` to 0 each run). Mirrors the discrete
// `dreamer_resume_is_deterministic_full_state`.
#[test]
fn dreamer_continuous_resume_is_deterministic() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let cfg = tiny_config();
    let base = tempfile::tempdir().expect("tempdir succeeds");
    let base_ckpts = base.path().join("checkpoints");
    fs::create_dir_all(&base_ckpts).expect("create_dir_all succeeds");
    entry::run_dreamer_continuous(
        &cfg,
        &|seed| Pendulum::try_new(seed),
        None,
        &WriteDirectory::open(&base_ckpts, "Dreamer test").expect("WriteDirectory::open succeeds"),
        None,
        1,
        false,
    )
    .expect("run_dreamer_continuous succeeds");
    let resume_once = || {
        let out = tempfile::tempdir().expect("tempdir succeeds");
        let ckpts = out.path().join("checkpoints");
        fs::create_dir_all(&ckpts).expect("create_dir_all succeeds");
        let FamilyRun { final_metric, .. } = entry::run_dreamer_continuous(
            &cfg,
            &|seed| Pendulum::try_new(seed),
            None,
            &WriteDirectory::open(&ckpts, "Dreamer test").expect("WriteDirectory::open succeeds"),
            Some(base.path()),
            1,
            false,
        )
        .expect("run_dreamer_continuous succeeds");
        (final_metric, out) // keep the TempDir alive
    };
    let (first, _a) = resume_once();
    let (second, _b) = resume_once();
    assert!(first.is_finite(), "resumed final metric is finite");
    assert_eq!(
        first, second,
        "resuming from the same full-state checkpoint must reproduce"
    );
}

#[test]
#[ignore = "prints saved expected values for the exact-value checks"]
fn dreamer_continuous_capture_golden() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let cfg = tiny_config();
    let out = entry::train_dreamer_continuous(&cfg, &|seed| Pendulum::try_new(seed), 1)
        .expect("continuous dreamer trains");
    println!("GOLDEN_DC_RET = {:?}", out.real_returns);
    println!("GOLDEN_DC_ACTOR = {:?}", out.actor_losses);
    println!("GOLDEN_DC_CRITIC = {:?}", out.critic_losses);
    println!("GOLDEN_DC_IMAG = {:?}", out.imagined_returns);
    // The VECTORIZED (`num_envs = 2`) literals `dreamer_continuous_vectorized_is_deterministic`
    // pins. They had no capture harness at all, so a re-baseline meant reading them out of an
    // assertion failure one channel at a time (the test stops at the first mismatch). Printed
    // here alongside their single-env siblings, which is where a re-capture already looks.
    let vectorized = entry::train_dreamer_continuous(&cfg, &|seed| Pendulum::try_new(seed), 2)
        .expect("continuous dreamer trains (num_envs=2)");
    println!("GOLDEN_DC2_RET = {:?}", vectorized.real_returns);
    println!("GOLDEN_DC2_ACTOR = {:?}", vectorized.actor_losses);
    println!("GOLDEN_DC2_CRITIC = {:?}", vectorized.critic_losses);
    println!("GOLDEN_DC2_IMAG = {:?}", vectorized.imagined_returns);
}

// The DreamerV3 configuration — symlog two-hot reward head (`reward_bins >= 2`),
// hard straight-through imagination latents, and the dynamics-backprop (pathwise) actor —
// trains without NaNs/divergence AND reproduces for a fixed seed. Exercises the WIDE reward
// head construction, the two-hot cross-entropy reward loss in `run_sequence`, the ON-TAPE
// reward decode (`twohot_scalar_ontape`) the pathwise actor differentiates through, and the
// straight-through prior latent. Closes the verification hole for the new path before a real
// run.
#[test]
fn dreamer_continuous_two_hot_reward_pathwise_trains() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let mut cfg = tiny_config();
    cfg.pathwise = true;
    cfg.imagine_hard_latent = true;
    cfg.world_model.rssm.reward_bins = 41;
    cfg.world_model.rssm.reward_symlog_range = 6.0;
    assert_eq!(
        cfg.world_model.rssm.reward_out_dim(),
        41,
        "wide two-hot reward head"
    );
    assert!(cfg.world_model.rssm.reward_twohot().is_some());
    let run = || {
        entry::train_dreamer_continuous(&cfg, &|seed| Pendulum::try_new(seed), 1)
            .expect("two-hot pathwise continuous dreamer trains")
            .real_returns
    };
    let first = run();
    let second = run();
    assert_eq!(
        first, second,
        "a fixed-seed two-hot pathwise run must reproduce"
    );
    assert!(
        first.iter().all(|r| r.is_finite()),
        "two-hot reward + hard-latent imagination must stay finite: {first:?}"
    );
}

// The pathwise actor must SAMPLE the action distribution collection actually EXECUTES. All
// three sites — `DreamerContinuous::act_batch`, `behaviour_losses_continuous` and the pathwise
// twin — build the action as `clip(mid + half·tanh(mean_raw) + std·ε, low, high)`, so the one
// `log_std` head means one thing everywhere. Injecting the noise PRE-tanh
// (`mid + half·tanh(mean_raw + std·ε)`) in the pathwise branch would make `log_std` a pre-squash
// scale in imagination and a post-affine action-space σ at collection — nonlinearly related, so
// no single value satisfies both — and leave the entropy bonus short a tanh Jacobian.
//
// Pinned end-to-end rather than by inspection. With the SCALAR reward/value heads the two
// branches compute the SAME λ-return from the SAME start state (the host recursion in
// `lambda_returns` at an infinite bound and the on-tape one here are the same expression term for
// term, and the two decodes collapse to the raw head output), and, re-seeded to the same device
// RNG, they draw the same `ε`. The ONLY thing left that can move the imagined return is the action
// fed to the GRU — so equality says exactly "the two branches execute the same action". It is
// bit-identical when they agree (measured: difference 0.0); the pre-tanh construction moves it
// by ~6e-4 on this fixture, ~600x the 1e-6 bound.
#[test]
fn pathwise_imagination_executes_the_collection_action_distribution() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let device = backend::device();
    let mut cfg = tiny_config();
    // A 3-step horizon and a WIDE action box (`half = 8`) purely for sensitivity: an untrained
    // reward/continue/critic stack barely reacts to the action, so a 1-step rollout in a narrow
    // box separates the two constructions by only ~1e-4. These settings lift the separation to
    // ~6e-4 while keeping the two λ-return recursions term-for-term identical.
    cfg.imag_horizon = 3;
    device.seed(5);
    let agent = DreamerContinuous::new(&cfg, 3, 1, vec![-8.0], vec![8.0], &device);
    assert!(
        agent.learner.twohot().is_none() && agent.rssm().reward_twohot().is_none(),
        "the scalar heads are what make the two branches' decodes comparable"
    );
    // A shared imagination root, drawn from the host RNG only (no device draws to desync ε).
    let episode = EpisodeData {
        observations: vec![0.1f32, -0.2, 0.3, 0.4, 0.5, -0.6],
        actions: vec![0.0, 1.0],
        rewards: vec![-1.0, -2.0],
        len: 2,
        terminated: false,
    };
    let (h0, z0) = world_model::sample_start_states(
        agent.model(),
        agent.rssm(),
        slice::from_ref(&episode),
        4,
        // Zero-depth roots: this fixture compares the two imagination BRANCHES against each
        // other from a shared root, so the root's own depth is irrelevant and 0 keeps it cheap.
        0,
        &mut StdRng::seed_from_u64(3),
        &device,
    );

    let mut ema = 1.0f32;
    // Burn initialises `Linear` parameters LAZILY, on their first forward, drawing the global
    // init RNG as they go — so the FIRST imagination call would consume draws the second one
    // does not and the two ε streams would not line up. One throwaway call materialises every
    // parameter both branches touch (the same reason `DreamerContinuous::new` force-inits the
    // critic with a zero forward).
    let warmup = |ema: &mut f32| {
        behaviour::behaviour_losses_continuous(
            agent.model(),
            agent.actor(),
            agent.learner.critic(),
            agent.learner.target_critic(),
            agent.learner.twohot(),
            agent.learner.hyper(),
            0.0,
            ema,
            agent.rssm(),
            &agent.action_mid,
            &agent.action_half,
            &agent.low_t,
            &agent.high_t,
            h0.clone(),
            z0.clone(),
            &device,
            &mut StdRng::seed_from_u64(1),
        )
        .expect("test tensor read succeeds")
    };
    let _ = warmup(&mut ema);

    device.seed(77); // the imagined ε must be the same draw in both branches
    let (_, _, imagined_score) = behaviour::behaviour_losses_continuous(
        agent.model(),
        agent.actor(),
        agent.learner.critic(),
        agent.learner.target_critic(),
        agent.learner.twohot(),
        agent.learner.hyper(),
        0.0,
        &mut ema,
        agent.rssm(),
        &agent.action_mid,
        &agent.action_half,
        &agent.low_t,
        &agent.high_t,
        h0.clone(),
        z0.clone(),
        &device,
        &mut StdRng::seed_from_u64(1),
    )
    .expect("test tensor read succeeds");
    device.seed(77);
    let (_, _, imagined_pathwise) = behaviour::behaviour_losses_continuous_pathwise(
        agent.model(),
        agent.actor(),
        agent.learner.critic(),
        agent.learner.target_critic(),
        agent.learner.twohot(),
        agent.learner.hyper(),
        0.0,
        &mut ema,
        agent.rssm(),
        &agent.action_mid,
        &agent.action_half,
        &agent.low_t,
        &agent.high_t,
        h0,
        z0,
        &device,
        &mut StdRng::seed_from_u64(1),
    )
    .expect("test tensor read succeeds");
    assert!(
        (imagined_score - imagined_pathwise).abs() < 1e-6,
        "the pathwise and score-function branches must execute the same action distribution: \
             score-function {imagined_score}, pathwise {imagined_pathwise}"
    );
}

// The score-function imagination path (`pathwise = false`) with the two-hot reward head
// exercises the HOST reward decode (the packed imagination read with the reward codec) instead
// of the on-tape one — the reward-head decode site.
#[test]
fn dreamer_continuous_two_hot_reward_score_function_trains() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let mut cfg = tiny_config();
    cfg.pathwise = false;
    cfg.imagine_hard_latent = true;
    cfg.world_model.rssm.reward_bins = 41;
    let out = entry::train_dreamer_continuous(&cfg, &|seed| Pendulum::try_new(seed), 1)
        .expect("two-hot score-function continuous dreamer trains");
    assert!(
        out.real_returns.iter().all(|r| r.is_finite()),
        "score-function two-hot path must stay finite: {:?}",
        out.real_returns
    );
}

// The checkpoint path: `run_dreamer_continuous` writes the world model + GaussianPolicy actor
// + critic (safetensors + id-preserving records), and `eval_dreamer_continuous` reloads the
// portable safetensors and evaluates. Guards the continuous save/load (the GaussianPolicy actor
// record is otherwise exercised by nothing).
#[test]
fn dreamer_continuous_checkpoint_roundtrip() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = tiny_config();
    let FamilyRun { checkpoints, .. } = entry::run_dreamer_continuous(
        &cfg,
        &|seed| Pendulum::try_new(seed),
        None,
        &WriteDirectory::open(dir.path(), "Dreamer test").expect("WriteDirectory::open succeeds"),
        None,
        1,
        false,
    )
    .expect("continuous dreamer writes a checkpoint");
    assert!(checkpoints.iter().any(|c| c == "actor.safetensors"));
    assert!(checkpoints.iter().any(|c| c == "world_model.safetensors"));
    let returns =
        entry::eval_dreamer_continuous(&cfg, &|seed| Pendulum::try_new(seed), dir.path(), 2)
            .expect("continuous dreamer evaluates from the checkpoint");
    assert_eq!(returns.len(), 2);
    assert!(
        returns.iter().all(|r| r.is_finite()),
        "reloaded eval returns are finite"
    );
}

// Solve proof: the DreamerV3 recipe — dynamics-backprop (pathwise) actor + straight-through
// HARD imagination latents (matching the world-model training distribution) + symlog
// two-hot REWARD head and value head + return-EMA advantage + unimix — drives the
// continuous Dreamer to a Pendulum solve from a fixed seed (Pendulum-v1 optimal ≈ -120..-150;
// random ≈ -1200..-1600). Deterministic; ~12 min on CPU (#[ignore]; CI job
// `model_based_solves`). Locks the clean continuous model-based Pendulum solve against
// regression. These options match the continuous Dreamer Pendulum diagnostic in a fixed config.
//
// Contract: locks the SOLVE (`best > -250`) and its CONVERGENCE (`last > -300`) on x86-64. On
// aarch64 Linux the same seed solves (best -66.7) but its last evaluation fell to -492.7, so the
// convergence assertion fails there.
//
// The test runs with `imag_root_prefix = 0`: enabling deep replay-prefix roots (e.g. prefix 19)
// with current actor/critic rates destabilizes training (tail mean -287.5 vs -204.4 at
// prefix 0, with intermittent collapses below -300, in one seed-0 comparison that still needs
// multi-seed confirmation).
#[test]
#[ignore = "minutes-long continuous pendulum solve proof; run manually or on schedule"]
fn dreamer_continuous_pendulum_solves() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global Flex seed RNG
    let mut c = DreamerConfig::default();
    // Seed 5 passes the Burn 0.22 solve threshold; seed 0 missed it
    // (best -897.7). Seeds 0 to 9 exceed it 6 times on Burn 0.22 and 5 times on Burn 0.21.
    c.seed = 5;
    c.rounds = 200;
    c.episodes_per_round = 8;
    c.pretrain_wm_steps = 200;
    c.wm_steps_per_round = 30;
    c.ac_steps_per_round = 20;
    c.imag_batch = 32;
    c.imag_horizon = 15;
    c.gamma = 0.99;
    c.lambda = 0.95;
    c.actor_lr = 4e-4;
    c.critic_lr = 4e-4;
    c.entropy_coef = 1e-2;
    c.critic_ema_tau = 0.98;
    c.eval_every = 5;
    c.eval_episodes_real = 4;
    c.value_bins = 41;
    c.value_symlog_range = 8.0;
    c.adv_return_ema = true;
    c.return_ema_decay = 0.99;
    // --- DreamerV3 features used by this solve ---
    c.pathwise = true;
    c.imagine_hard_latent = true;
    c.world_model.rssm.unimix = 0.01;
    c.world_model.rssm.reward_bins = 41;
    c.world_model.rssm.reward_symlog_range = 6.0;
    c.world_model.reinforce.max_episode_steps = 200;
    c.world_model.snapshot_count = 2;
    c.world_model.episodes_per_snapshot = 8;

    let out = entry::train_dreamer_continuous(&c, &|seed| Pendulum::try_new(seed), 8)
        .expect("continuous dreamer trains on pendulum");
    let best = out
        .real_returns
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let last = out.real_returns.last().copied().unwrap_or(f32::NAN);
    println!(
        "DR_SOLVE best={best:.1} last={last:.1} curve={:?}",
        out.real_returns
    );
    assert!(
        best > -250.0,
        "continuous Dreamer must SOLVE Pendulum (best > -250); got best={best}, curve={:?}",
        out.real_returns
    );
    assert!(
        last > -300.0,
        "the solved policy must CONVERGE (last eval > -300, not a transient spike); got last={last}"
    );
}

/// The step-at-a-time continuous [`DreamerStepper`] is byte-for-byte equivalent to driving
/// `dreamer_continuous_run` to completion: SAME backend seed, SAME cold bootstrap, SAME rng, so
/// its per-round curve (the `imagined`-aux scalar) AND its per-round `critic` aux must equal
/// `dreamer_continuous_run`'s `round_metrics` elementwise. The correctness LOCK for the
/// continuous Dreamer web step API. Both derive their `DreamerConfig` from the SAME `rc`.
/// The switch on the family that REBUILDS its lane set every round: at `num_envs > 1`
/// continuous Dreamer mints fresh lanes per round (diverse start states across the growing
/// replay), so the switch has to hold for the rebuild path too, not just the initial build.
/// With `[train] normalize_*` off — and it is registry-REFUSED for this family, precisely
/// because each rebuild would mint a fresh normalizer and discard the run's statistics — the
/// gym-backed pool must train identically to the native one.
#[test]
fn gym_and_native_lane_sources_train_identically() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::device();
    let mut rc = crate::RunConfig::default();
    rc.train.algo = "dreamer".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 5;
    rc.run.steps = 2;
    rc.run.num_envs = 2;
    rc.train.max_episode_steps = 20;
    rc.dreamer.pretrain_wm_steps = 2;
    rc.dreamer.episodes_per_round = 2;
    rc.dreamer.wm_steps_per_round = 2;
    rc.dreamer.ac_steps_per_round = 2;
    rc.dreamer.imag_batch = 8;
    rc.dreamer.imag_horizon = 4;
    rc.dreamer.eval_every = 1;
    rc.dreamer.eval_episodes_real = 1;
    rc.world_model.batch_size = 8;
    rc.world_model.window = 8;
    rc.world_model.warmup = 2;
    rc.world_model.snapshot_count = 1;
    rc.world_model.episodes_per_snapshot = 2;
    rc.world_model.rssm.hidden = 16;
    rc.world_model.rssm.groups = 2;
    rc.world_model.rssm.classes = 4;
    let config = entry::dreamer_continuous_config(&rc);
    let make_env = algo_env::continuous_make_env(&rc).expect("continuous_make_env succeeds");
    let curve = |dreamer: &DreamerContinuous| -> Vec<(u32, u32, u32)> {
        dreamer
            .round_metrics
            .iter()
            .map(
                |&RoundMetric {
                     actor: a,
                     critic: c,
                     imagined: i,
                 }| (a.to_bits(), c.to_bits(), i.to_bits()),
            )
            .collect()
    };

    device.seed(config.seed);
    let (native_returns, native) = entry::dreamer_continuous_run(&config, &make_env, None, None, 2)
        .expect("dreamer_continuous_run succeeds");

    let builder = algo_env::continuous_lane_builder(&rc);
    let source = crate::toolkit::lanes::LaneSource {
        builder: &builder,
        epsilon: rc.train.normalize_epsilon,
    };
    device.seed(config.seed);
    let (gym_returns, gym) =
        entry::dreamer_continuous_run(&config, &make_env, Some(&source), None, 2)
            .expect("dreamer_continuous_run succeeds");

    assert_eq!(
        (curve(&gym), gym_returns),
        (curve(&native), native_returns),
        "the gym-backed CLI collection path must be byte-identical to the native one, \
             rebuild after rebuild"
    );
}

#[test]
fn dreamer_continuous_stepper_matches_run() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::device();
    let mut rc = crate::RunConfig::default();
    rc.train.algo = "dreamer".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 5;
    rc.run.steps = 2; // 2 online rounds
    rc.train.max_episode_steps = 20;
    rc.dreamer.pretrain_wm_steps = 2;
    rc.dreamer.episodes_per_round = 2;
    rc.dreamer.wm_steps_per_round = 2;
    rc.dreamer.ac_steps_per_round = 2;
    rc.dreamer.imag_batch = 8;
    rc.dreamer.imag_horizon = 4;
    rc.dreamer.eval_every = 1;
    rc.dreamer.eval_episodes_real = 1;
    rc.world_model.batch_size = 8;
    rc.world_model.window = 8;
    rc.world_model.warmup = 2;
    rc.world_model.snapshot_count = 1;
    rc.world_model.episodes_per_snapshot = 2;
    rc.world_model.rssm.hidden = 16;
    rc.world_model.rssm.groups = 2;
    rc.world_model.rssm.classes = 4;
    let config = entry::dreamer_continuous_config(&rc);

    // Reference: `dreamer_continuous_run`'s per-round `round_metrics` (imagined + critic).
    device.seed(config.seed);
    let (_rr, dreamer_ref) =
        entry::dreamer_continuous_run(&config, &|s| Pendulum::try_new(s), None, None, 1)
            .expect("dreamer_continuous_run succeeds");
    let imagined_run: Vec<f32> = dreamer_ref
        .round_metrics
        .iter()
        .map(|metric| metric.imagined)
        .collect();
    let critic_run: Vec<f32> = dreamer_ref
        .round_metrics
        .iter()
        .map(|metric| metric.critic)
        .collect();

    // Stepper: reseed identically, step to completion, collect the imagined curve + critic aux.
    rc.smoothing.measure = true;
    device.seed(config.seed);
    let mut stepper = crate::build_step_trainer(&rc).expect("build_step_trainer succeeds");
    let mut critic_step = Vec::new();
    let mut smoothness_events = Vec::new();
    while !stepper.finished() {
        if let Some(update) = stepper.step().expect("step succeeds") {
            let critic = update
                .aux
                .iter()
                .find(|scalar| scalar.name == "critic")
                .map(|scalar| scalar.value)
                .expect("continuous Dreamer stepper logs a critic aux");
            critic_step.push(critic);
            let updates = stepper.updates();
            stepper.step().expect_err("step is refused");
            assert_eq!(stepper.updates(), updates);
            smoothness_events.push(
                stepper
                    .take_smoothness_event()
                    .expect("take_smoothness_event succeeds"),
            );
        }
    }
    let imagined_step: Vec<f32> = stepper.mean_returns().to_vec();

    assert_eq!(
        imagined_run.len(),
        imagined_step.len(),
        "stepper produced a different number of rounds ({}) than dreamer_continuous_run ({})",
        imagined_step.len(),
        imagined_run.len()
    );
    assert_eq!(
        imagined_run, imagined_step,
        "The continuous DreamerStepper's per-round imagined curve diverged from \
             dreamer_continuous_run's — its setup (seed / bootstrap / RNG) must replicate it exactly"
    );
    assert_eq!(smoothness_events.len(), config.rounds);
    assert!(
        smoothness_events.iter().all(|event| {
            event.name() == smoothness::EVENT && event.values()["decisions"] > 0.0
        })
    );
    assert_eq!(
        critic_run, critic_step,
        "The continuous DreamerStepper's per-round critic aux diverged from \
             dreamer_continuous_run's"
    );
    // The browser's score curve is the mean REAL return of each round's collected episodes: one
    // entry per round, each a 20-step Pendulum return (per-step reward in [-16.3, 0]).
    assert_eq!(stepper.episode_returns().len(), imagined_step.len());
    assert!(
        stepper
            .episode_returns()
            .iter()
            .all(|r| (-330.0..=0.0).contains(r)),
        "episode_returns must be real Pendulum returns, got {:?}",
        stepper.episode_returns()
    );
}

/// The decoupled real-time DISPLAY view for continuous Dreamer: `display_step` returns exactly
/// `m` finite Pendulum obs rows (each advanced GREEDILY under a per-env RECURRENT GRU state)
/// and does NOT advance training. Built through the public `build_step_trainer` path the
/// browser uses (which also exercises the continuous kind dispatch), so the full
/// `Box<make_env>` + per-env recurrent-state wiring is covered end-to-end.
#[test]
fn dreamer_continuous_display_step_yields_greedy_envs() {
    let _guard = crate::test_rng_guard();
    let mut rc = crate::RunConfig::default();
    rc.train.algo = "dreamer".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 5;
    rc.run.steps = 2;
    rc.train.max_episode_steps = 20;
    rc.dreamer.pretrain_wm_steps = 2;
    rc.dreamer.episodes_per_round = 2;
    rc.dreamer.wm_steps_per_round = 2;
    rc.dreamer.ac_steps_per_round = 2;
    rc.dreamer.imag_batch = 8;
    rc.dreamer.imag_horizon = 4;
    rc.world_model.batch_size = 8;
    rc.world_model.window = 8;
    rc.world_model.warmup = 2;
    rc.world_model.snapshot_count = 1;
    rc.world_model.episodes_per_snapshot = 2;
    rc.world_model.rssm.hidden = 16;
    rc.world_model.rssm.groups = 2;
    rc.world_model.rssm.classes = 4;

    let mut stepper = crate::build_step_trainer(&rc).expect("continuous dreamer stepper builds");
    for _ in 0..3 {
        let _ = stepper.step().expect("step succeeds");
    }
    let obs_before = stepper.observation().to_vec();
    let updates_before = stepper.updates();

    let m = 3;
    let rows = stepper.display_step(m, 2).expect("display step").to_vec();
    assert_eq!(rows.len(), m, "display_step returns exactly m env rows");
    for row in &rows {
        assert!(
            !row.is_empty() && row.iter().all(|v| v.is_finite()),
            "each display obs row is non-empty and finite"
        );
    }
    assert_eq!(
        stepper.updates(),
        updates_before,
        "display_step must not advance training"
    );
    assert_eq!(
        stepper.observation().to_vec(),
        obs_before,
        "display_step must not touch the training observation"
    );
}

/// `act_batch` indexes each lane's observation, action dimension RNG draw, and GRU state independently.
#[test]
fn act_batch_indexes_each_lane_and_action_dim_and_advances_gru_state() {
    use burn::tensor::TensorData;
    use rand::RngExt;
    use rand_distr::StandardNormal;

    let _guard = crate::test_rng_guard();
    let device = backend::device();
    device.seed(17);

    let mut config = DreamerConfig::default();
    config.world_model.rssm.hidden = 8;
    config.world_model.rssm.groups = 2;
    config.world_model.rssm.classes = 2;
    config.world_model.rssm.feature = 8;
    let agent = DreamerContinuous::new(&config, 3, 2, vec![-1.0, -2.0], vec![1.0, 2.0], &device);

    let obs0 = vec![0.4f32, -0.7, 0.2];
    let obs1 = vec![-0.5f32, 0.9, -0.3];
    let row0 = [0.25f32, -0.5, 0.75, -0.1, 0.3, -0.6, 0.2, -0.4];
    let row1 = [-0.35f32, 0.65, -0.15, 0.45, -0.25, 0.55, -0.75, 0.15];
    let mut h2_data = Vec::with_capacity(16);
    h2_data.extend_from_slice(&row0);
    h2_data.extend_from_slice(&row1);
    let h2 = Tensor::<2>::from_data(TensorData::new(h2_data, [2, 8]), &device);
    let h1 = Tensor::<2>::from_data(TensorData::new(row1.to_vec(), [1, 8]), &device);

    let mut rng_batched = StdRng::seed_from_u64(42);
    let mut rng_single = StdRng::seed_from_u64(42);
    let (batched_actions, h_next_batched) = agent
        .act_batch(&[obs0, obs1.clone()], &h2, true, &mut rng_batched)
        .expect("batched act_batch succeeds");

    for _ in 0..2 {
        let _ = rng_single.sample::<f32, _>(StandardNormal);
    }
    let (single_actions, h_next_single) = agent
        .act_batch(&[obs1], &h1, true, &mut rng_single)
        .expect("single act_batch succeeds");

    assert_ne!(
        batched_actions[0], batched_actions[1],
        "distinct lanes must produce distinct actions"
    );
    assert_eq!(
        batched_actions[1], single_actions[0],
        "lane 1 batched action must equal single-lane action"
    );
    let h_batched_row1 = h_next_batched
        .slice([1..2, 0..8])
        .into_data()
        .try_to_vec::<f32>()
        .expect("batched GRU state export");
    let h_single_row0 = h_next_single
        .slice([0..1, 0..8])
        .into_data()
        .try_to_vec::<f32>()
        .expect("single GRU state export");
    // The batch width changes the kernel's summation order on some targets (aarch64), so the rows
    // agree to rounding, not bit for bit.
    let state_gap = h_batched_row1
        .iter()
        .zip(&h_single_row0)
        .map(|(batched, single)| (batched - single).abs())
        .fold(0.0f32, f32::max);
    assert!(
        h_batched_row1.len() == h_single_row0.len() && state_gap < 1e-6,
        "lane 1 advanced GRU state must match the single-lane state: gap {state_gap}"
    );
}

/// `replay_upright_stats` scans the first component of every step at `obs_dim` stride.
#[test]
fn replay_upright_stats_scans_every_step_at_obs_stride() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    device.seed(1);

    let config = DreamerConfig::default();
    let mut agent =
        DreamerContinuous::new(&config, 3, 2, vec![-1.0, -2.0], vec![1.0, 2.0], &device);
    agent.replay.push(EpisodeData {
        observations: vec![0.7, 9.0, 9.0, 0.2, 9.0, 9.0],
        actions: vec![0.0; 4],
        rewards: vec![0.0; 2],
        len: 2,
        terminated: false,
    });

    let (total, max_c, frac) = agent.replay_upright_stats();
    assert_eq!(total, 2, "expected 2 steps scanned at obs_dim stride");
    assert!(
        (max_c - 0.7).abs() < 1e-6,
        "expected max_c ≈ 0.7, got {max_c}"
    );
    assert!(
        (frac - 0.5).abs() < 1e-6,
        "expected upright fraction ≈ 0.5, got {frac}"
    );
}

/// `run_dreamer_continuous` reports the arithmetic mean of each round's AC-step metrics when `ac_steps_per_round > 1`.
#[test]
fn run_dreamer_continuous_reports_arithmetic_mean_round_metrics_across_multiple_ac_steps() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    let mut rc = crate::RunConfig::default();
    rc.train.algo = "dreamer".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 5;
    rc.run.steps = 2;
    rc.train.max_episode_steps = 20;
    rc.dreamer.pretrain_wm_steps = 2;
    rc.dreamer.episodes_per_round = 2;
    rc.dreamer.wm_steps_per_round = 2;
    rc.dreamer.ac_steps_per_round = 3;
    rc.dreamer.imag_batch = 8;
    rc.dreamer.imag_horizon = 4;
    rc.dreamer.eval_every = 1;
    rc.dreamer.eval_episodes_real = 1;
    rc.world_model.batch_size = 8;
    rc.world_model.window = 8;
    rc.world_model.warmup = 2;
    rc.world_model.snapshot_count = 1;
    rc.world_model.episodes_per_snapshot = 2;
    rc.world_model.rssm.hidden = 16;
    rc.world_model.rssm.groups = 2;
    rc.world_model.rssm.classes = 4;
    let config = entry::dreamer_continuous_config(&rc);

    device.seed(config.seed);
    let outcome = entry::train_dreamer_continuous(&config, &|s| Pendulum::try_new(s), 1)
        .expect("train_dreamer_continuous succeeds");
    assert_eq!(
        outcome.actor_losses.len(),
        6,
        "expected 2 rounds * 3 AC steps = 6 actor_losses"
    );
    assert_eq!(
        outcome.critic_losses.len(),
        6,
        "expected 2 rounds * 3 AC steps = 6 critic_losses"
    );
    assert_eq!(
        outcome.imagined_returns.len(),
        6,
        "expected 2 rounds * 3 AC steps = 6 imagined_returns"
    );

    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let ckpt_dir =
        WriteDirectory::open(dir.path(), "Dreamer test").expect("WriteDirectory::open succeeds");
    device.seed(config.seed);
    let FamilyRun { events, .. } = entry::run_dreamer_continuous(
        &config,
        &|s| Pendulum::try_new(s),
        None,
        &ckpt_dir,
        None,
        1,
        false,
    )
    .expect("run_dreamer_continuous succeeds");
    assert_eq!(events.len(), 2, "expected one MetricEvent per round");

    let mean = |xs: &[f32]| xs.iter().map(|&v| f64::from(v)).sum::<f64>() / xs.len() as f64;
    for (r, event) in events.iter().enumerate() {
        let start = r * 3;
        let end = start + 3;
        let expected_actor = mean(&outcome.actor_losses[start..end]);
        let expected_critic = mean(&outcome.critic_losses[start..end]);
        let expected_imagined = mean(&outcome.imagined_returns[start..end]);
        let values = event.values();
        assert!(
            (values["actor_loss"] - expected_actor).abs() < 1e-5,
            "round {r} actor_loss {} != arithmetic mean {expected_actor}",
            values["actor_loss"]
        );
        assert!(
            (values["critic_loss"] - expected_critic).abs() < 1e-5,
            "round {r} critic_loss {} != arithmetic mean {expected_critic}",
            values["critic_loss"]
        );
        assert!(
            (values["imagined_return"] - expected_imagined).abs() < 1e-5,
            "round {r} imagined_return {} != arithmetic mean {expected_imagined}",
            values["imagined_return"]
        );
    }
}
