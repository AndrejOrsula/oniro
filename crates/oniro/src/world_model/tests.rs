use crate::{DreamerSection, FamilyRun, RunConfig, algo_env};
use std::slice;

// Dreamer's batched RECURRENT act reduces EXACTLY to single-env `act` at N=1:
// stacking one `[1, hidden]` GRU state is a no-op, so both the chosen action and
// the advanced state match `act`. Anchors the recurrent-state batching (the
// trickiest of the five) against single-env `act` for explore and greedy.
#[test]
fn act_batch_matches_act_at_n1() {
    use super::*;
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = device();
    device.seed(4);
    let config = DreamerConfig::default();
    let agent = Dreamer::new(&config, 4, 2, 1.0, &device);
    let obs = vec![0.1f32, -0.2, 0.3, -0.4];
    for &explore in &[true, false] {
        let mut h1 = agent.begin_episode();
        let mut h2 = agent.begin_episode();
        let mut r1 = StdRng::seed_from_u64(9);
        let mut r2 = StdRng::seed_from_u64(9);
        let single = agent
            .act(&obs, &mut h1, explore, &mut r1)
            .expect("finite actor logits produce an action");
        let batched = agent
            .act_batch(
                slice::from_ref(&obs),
                slice::from_mut(&mut h2),
                explore,
                &mut r2,
            )
            .expect("finite actor logits produce actions");
        assert_eq!(
            vec![single],
            batched,
            "act_batch disagrees with act at N=1 (explore={explore})"
        );
        let d1 = h1
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds");
        let d2 = h2
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds");
        assert_eq!(
            d1, d2,
            "advanced GRU state diverges at N=1 (explore={explore})"
        );
    }
}

// `RssmConfig::unimix` (DreamerV3's uniform mix into the categorical latent) is applied by the
// world-model TRAINING recursion (`run_sequence`), so the acting path must apply it too — else
// the actor is deployed on a latent distribution the posterior/heads were never fit on. Two
// agents with IDENTICAL weights (same backend seed) must therefore advance the recurrent state
// differently when only `unimix` differs. Greedy `act` draws no RNG, so the comparison is exact.
#[test]
fn unimix_reaches_the_acting_latent() {
    use super::*;
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = device();
    let obs = vec![0.1f32, -0.2, 0.3, -0.4];
    let advance = |unimix: f32| {
        device.seed(4);
        let mut config = DreamerConfig::default();
        config.world_model.rssm.unimix = unimix;
        let agent = Dreamer::new(&config, 4, 2, 1.0, &device);
        let mut h = agent.begin_episode();
        agent
            .act(&obs, &mut h, false, &mut StdRng::seed_from_u64(9))
            .expect("finite actor logits advance the recurrent state");
        h.into_data().try_to_vec::<f32>().expect("GRU state export")
    };
    assert_ne!(
        advance(0.0),
        advance(0.5),
        "unimix must reach the acting latent (and so the advanced GRU state)"
    );
}

// …and it must reach the imagination START latent too, not just the acting one. Every LATER
// imagination step draws its latent from `soft_latent_unimix(prior, unimix)` (world_model.rs) and
// the world model was trained on unimixed latents (`run_sequence`), so a plain-softmax `z0` roots
// the whole rollout one step outside the trained distribution. Same weights (same backend seed),
// same replay obs, same rng — only `unimix` differs, so the start latent must differ. Both
// Dreamers read `config.unimix` through `sample_start_states` when rooting rollouts.
#[test]
fn unimix_reaches_the_imagination_start_latent() {
    use super::*;
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = device();
    let episode = EpisodeData {
        observations: vec![0.1f32, -0.2, 0.3, -0.4],
        actions: vec![0.0],
        rewards: vec![1.0],
        len: 1,
        terminated: false,
    };
    let start_latent = |unimix: f32| {
        device.seed(4);
        let mut config = DreamerConfig::default();
        config.world_model.rssm.unimix = unimix;
        let agent = Dreamer::new(&config, 4, 2, 1.0, &device);
        let (_h0, z0) = sample_start_states(
            agent.model(),
            agent.rssm(),
            slice::from_ref(&episode),
            1,
            // The fixture's episode is one step long, so there is no prefix to replay at any
            // depth: this isolates `unimix`'s reach into the ROOT latent.
            config.imag_root_prefix,
            &mut StdRng::seed_from_u64(9),
            &device,
        );
        z0.into_data()
            .try_to_vec::<f32>()
            .expect("start latent export")
    };
    assert_ne!(
        start_latent(0.0),
        start_latent(0.5),
        "unimix must reach the imagination start latent"
    );
}

/// THE discriminating root fixture: an imagined rollout must be rooted in the
/// recurrent state the policy would ACTUALLY be in at the replayed step.
///
/// The episode below is produced by deploying the agent — `Dreamer::act` from
/// `begin_episode`'s `h = 0`, recording exactly what `observe_transition` records (the
/// observation and the EXECUTED action) plus, step by step, the recurrent state `act` was
/// holding. `sample_start_states` then draws its roots from that episode, and every drawn root
/// must equal the deployed state at the step it drew. The `(episode, step)` draws are replayed
/// through the named [`sample_root_indices`] contract on an identically-seeded RNG clone, so
/// the comparison is exact rather than statistical.
///
/// This fails for mid-episode roots if the recurrent state is reset to zero:
/// unconditionally `h = 0` while the deployed state at step `t > 0` is `t` GRU applications
/// deep. MEASURED by forcing the zero-depth root back in: `root row 0 drew replay step 1:
/// hidden unit 0 is 0, but the deployed recurrent state there is 0.019795367` — four orders of
/// magnitude past the 1e-6 bound. The second half of the test pins the `imag_root_prefix = 0`
/// path (which restores exactly that) and pins that the two are DIFFERENT, which is what makes
/// the first half a real oracle rather than a tautology.
///
/// The prefix depth is set EXPLICITLY here, not read from `DreamerConfig::default()`. That
/// default is `0` — the mechanism ships off because deep roots destabilize solve recipes tuned
/// for `h = 0` (see `DreamerConfig::imag_root_prefix`) — and a fixture that inherited it would
/// silently stop testing the recursion the day the default moved, which is the one thing this
/// test exists to prevent.
#[test]
fn imagination_roots_match_the_deployed_recurrent_trajectory() {
    use super::*;
    use crate::toolkit::env::{CartPole, DiscreteEnv};

    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = device();
    device.seed(4);
    let mut config = DreamerConfig::default();
    config.world_model.rssm.hidden = 16;
    config.world_model.rssm.groups = 2;
    config.world_model.rssm.classes = 4;
    let agent = Dreamer::new(&config, 4, 2, 1.0, &device);

    // Deploy the actor for a real episode, recording the replay row AND the recurrent state.
    let mut env = CartPole::try_new(7).expect("cartpole builds");
    let mut observation = env.reset().expect("cartpole resets");
    let mut episode_state = agent.begin_episode();
    let mut act_rng = StdRng::seed_from_u64(11);
    let mut observations: Vec<f32> = Vec::new();
    let mut actions: Vec<f32> = Vec::new();
    // `deployed[t]` is the state `act` held BEFORE choosing the action at step `t`.
    let mut deployed = vec![episode_state.clone()];
    for _ in 0..6 {
        observations.extend_from_slice(&observation);
        let action = agent
            .act(&observation, &mut episode_state, true, &mut act_rng)
            .expect("finite actor logits produce an action");
        let mut onehot = vec![0.0f32; 2];
        onehot[action] = 1.0;
        actions.extend_from_slice(&onehot);
        deployed.push(episode_state.clone());
        let step = env.step(action).expect("cartpole steps");
        observation = step.observation;
        if step.terminated || step.truncated {
            break;
        }
    }
    let len = actions.len() / 2;
    assert!(
        len >= 4,
        "the fixture needs a few deployed steps, got {len}"
    );
    let episode = EpisodeData {
        observations,
        actions,
        rewards: vec![1.0; len],
        len,
        terminated: false,
    };
    let replay = slice::from_ref(&episode);

    let batch = 8;
    let hidden = config.world_model.rssm.hidden;
    // Deep enough to cover every step this fixture's episode can draw, so `min(t, prefix)`
    // is always `t` and each root is the EXACT deployed state rather than a capped one.
    let deep_prefix = 32;
    assert!(
        deep_prefix >= len,
        "the fixture's prefix must cover the whole episode ({len} steps)"
    );
    let roots = |prefix: usize| -> Vec<f32> {
        let (h0, _z0) = sample_start_states(
            agent.model(),
            agent.rssm(),
            replay,
            batch,
            prefix,
            &mut StdRng::seed_from_u64(23),
            &device,
        );
        h0.into_data().try_to_vec::<f32>().expect("root export")
    };
    let picks = sample_root_indices(replay, batch, &mut StdRng::seed_from_u64(23));
    assert!(
        picks.iter().any(|&(_, t)| t > 0),
        "the fixture must draw at least one MID-episode root, got {picks:?}"
    );

    let recovered = roots(deep_prefix);
    for (i, &(_, t)) in picks.iter().enumerate() {
        let expected = deployed[t]
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("deployed state export");
        let hidden_units = expected
            .iter()
            .zip(&recovered[i * hidden..(i + 1) * hidden])
            .enumerate();
        for (unit, (want, got)) in hidden_units {
            assert!(
                (want - got).abs() < 1e-6,
                "root row {i} drew replay step {t}: hidden unit {unit} is {got}, but the \
                     deployed recurrent state there is {want} — the imagined rollout is not \
                     starting where the policy would be"
            );
        }
    }

    // The escape hatch, and the proof that the assertion above has teeth.
    let zero_depth = roots(0);
    assert!(
        zero_depth.iter().all(|v| *v == 0.0),
        "imag_root_prefix = 0 must restore the zero-depth imagination root exactly"
    );
    assert_ne!(
        zero_depth, recovered,
        "the recovered roots must differ from the zero-depth ones, else the fixture proves \
             nothing"
    );
}

/// Loader test: when a Dreamer world-model checkpoint disagrees with the
/// configured RSSM shape, the failure must NAME the knob that moved it.
///
/// The architecture fingerprint includes `rssm_reward_bins`, so `oniro run --resume`
/// path is refused earlier, at the run-identity check. This layer is what catches the entry
/// points that never build a `RunIdentity` — the typed-API `train_dreamer(.., resume)` and
/// `eval_dreamer` — and it is the only one that can say WHY. Without it the reader gets
/// `Component("checkpoint load failed: ValidationFailed(\"Import errors: [ShapeMismatch {
/// path: \\"reward.fc2.weight\\", expected: [16, 41], found: [16, 1] }, ..")`: accurate, but it
/// leaves them to work out that a config key did that.
#[test]
fn a_reward_head_mismatch_names_the_knob_that_moved_it() {
    use super::*;
    use crate::toolkit;
    use crate::toolkit::rssm::Rssm;

    let _guard = crate::test_rng_guard(); // Rssm::new draws the global Flex seed RNG
    let device = device();
    let scalar_head = RssmConfig {
        hidden: 8,
        groups: 2,
        classes: 2,
        feature: 8,
        obs_dim: 3,
        n_actions: 1,
        ..RssmConfig::default()
    };
    let two_hot_head = RssmConfig {
        reward_bins: 41,
        ..scalar_head
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("world_model.safetensors");
    toolkit::save_module(&Rssm::new(&scalar_head, &device), path.as_path())
        .expect("the scalar-head world model saves");

    // Same everything except the reward-head width: the load must refuse and say so.
    let mut wide = Rssm::new(&two_hot_head, &device);
    let Err(error) = load_world_model_checkpoint(&mut wide, path.as_path(), &two_hot_head) else {
        panic!("a 1-wide reward head must not load into a 41-wide one");
    };
    match &error {
        crate::OniroError::ArtifactCompatibility(message) => {
            assert!(
                message.contains("world_model.rssm.reward_bins = 41")
                    && message.contains("41-wide reward head"),
                "the refusal must name the knob and the width it selected: {message}"
            );
            assert!(
                message.contains("ShapeMismatch"),
                "the underlying store failure must be preserved, not swallowed: {message}"
            );
        }
        other => panic!("expected a typed ArtifactCompatibility failure, got {other:?}"),
    }

    // The dual: a matching shape still loads, so the guard is not refusing everything.
    let mut same = Rssm::new(&scalar_head, &device);
    load_world_model_checkpoint(&mut same, path.as_path(), &scalar_head)
        .expect("an unchanged RSSM shape must still load");
}

// The return-EMA advantage scale must reject the complete imagined-return trace: a diverged
// world model cannot be turned into an apparently successful curve by ranking only its finite
// subset. CPU round owners convert this typed failure into a run error before optimization.
#[test]
fn return_spread_rejects_non_finite_returns_instead_of_filtering_them() {
    let finite = vec![vec![0.0f32, 4.0]];
    assert_eq!(
        super::return_spread(&finite).expect("finite returns have a spread"),
        4.0,
        "5–95% spread of [0, 4]"
    );
    let poisoned = vec![vec![0.0f32, 4.0], vec![f32::NAN, f32::INFINITY]];
    let error = super::return_spread(&poisoned)
        .expect_err("a mixed finite/non-finite trace must fail explicitly");
    assert!(
        matches!(
            &error,
            crate::OniroError::Component(message)
                if message.contains("imagined return") && message.contains("non-finite")
        ),
        "non-finite imagined returns must be a typed Oniro error: {error}"
    );
}

#[test]
fn run_stability_summarises_the_tail() {
    let curve = [9.0f32, 9.0, 10.0, 90.0, 50.0, 70.0];
    let s = super::run_stability(&curve, 3); // last 3: [90, 50, 70]
    assert!((s.tail_mean - 70.0).abs() < 1e-4);
    assert!((s.best - 90.0).abs() < 1e-4);
    assert!((s.final_return - 70.0).abs() < 1e-4);
    assert!(s.wobble > 0.0, "a jittery tail has nonzero wobble");

    let flat = [42.0f32, 42.0, 42.0];
    assert_eq!(
        super::run_stability(&flat, 5).wobble,
        0.0,
        "a flat tail has zero wobble"
    );
    assert_eq!(
        super::run_stability(&[], 3).tail_mean,
        0.0,
        "empty curve is zeros"
    );
}

#[test]
fn run_stability_best_is_a_value_of_the_curve() {
    assert_eq!(
        super::run_stability(&[f32::NEG_INFINITY], 1).best,
        f32::NEG_INFINITY,
        "an all-negative-infinity curve's best is negative infinity, not f32::MIN"
    );
    assert_eq!(super::run_stability(&[-3.0f32, -7.0], 2).best, -3.0);
}

/// The step-at-a-time discrete [`DreamerStepper`] is byte-for-byte equivalent to driving
/// [`dreamer_run`] to completion: SAME backend seed, SAME curriculum + bootstrap, SAME
/// [`DreamerConfig`], SAME training RNG — so its per-round curve (the `imagined`-aux scalar) must
/// equal `dreamer_run`'s per-round `round_metrics` elementwise, in order. This is the correctness
/// LOCK for the Dreamer web step API: if `step_trainer`'s setup diverges from `dreamer_run`'s (a
/// reordered seed, a different bootstrap, a different round cadence) the two curves diverge and
/// this fails. Kept small (≥2 rounds, tiny hidden/latent/replay/bootstrap) so the bootstrap is fast.
#[test]
fn dreamer_stepper_matches_run() {
    use super::*;
    use crate::toolkit::env::CartPole;

    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = device();
    let make_env = |seed| CartPole::try_new(seed);

    // SMALL fast config, built THROUGH the same `[run]`/`[dreamer]`/`[world_model]` sections the
    // browser drives — so the reference path (`dreamer_run(&dreamer_config(&rc), ..)`) and the
    // stepper path (`DreamerAlgo.step_trainer(&rc)`, which internally calls `dreamer_config(&rc)`)
    // run the IDENTICAL `DreamerConfig` by construction. 2 online rounds, tiny nets + replay +
    // bootstrap; the curriculum REINFORCE + world-model pretrain dominate cost, so keep minimal.
    let mut rc = RunConfig::default();
    rc.train.algo = "dreamer".to_string();
    rc.train.env = "cartpole".to_string();
    rc.run.seed = 5;
    rc.run.steps = 2; // >= 2 rounds
    rc.train.max_episode_steps = 40;
    rc.dreamer.pretrain_wm_steps = 3;
    rc.dreamer.episodes_per_round = 2;
    rc.dreamer.wm_steps_per_round = 2;
    rc.dreamer.ac_steps_per_round = 2;
    rc.dreamer.imag_batch = 8;
    rc.dreamer.imag_horizon = 4;
    rc.dreamer.eval_every = 1;
    rc.dreamer.eval_episodes_real = 2;
    rc.world_model.batch_size = 8;
    rc.world_model.window = 8;
    rc.world_model.warmup = 2;
    rc.world_model.snapshot_count = 2;
    rc.world_model.episodes_per_snapshot = 2;
    rc.world_model.rssm.hidden = 16;
    rc.world_model.rssm.groups = 2;
    rc.world_model.rssm.classes = 4;
    let config = dreamer_config(&rc);

    // Reference path: the single-source-of-truth `dreamer_run`. Its per-round `round_metrics`
    // triple carries the `imagined` mean the stepper records (and the `critic` mean) — extract
    // BOTH as reference curves.
    device.seed(config.seed);
    let (_real_returns, dreamer_ref) =
        dreamer_run(&config, &make_env, None, None, 1).expect("dreamer_run succeeds");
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

    // Stepper path: RE-SEED the backend identically, then step a discrete `DreamerStepper`
    // (built via the SAME registry `step_trainer` wiring the browser uses, from the SAME `rc`)
    // to completion. Its bootstrap + online setup replicate `dreamer_run` exactly, so curves match.
    // Capture the per-round `critic` aux from each landed `StepUpdate` too.
    device.seed(config.seed);
    let mut stepper = DreamerAlgo
        .step_trainer(&rc)
        .expect("step_trainer succeeds");
    let mut critic_step = Vec::new();
    while !stepper.finished() {
        if let Some(update) = stepper.step().expect("step succeeds") {
            let critic = update
                .aux
                .iter()
                .find(|scalar| scalar.name == "critic")
                .map(|scalar| scalar.value)
                .expect("DreamerStepper logs a critic aux");
            critic_step.push(critic);
        }
    }
    let imagined_step: Vec<f32> = stepper.mean_returns().to_vec();

    assert_eq!(
        imagined_run.len(),
        imagined_step.len(),
        "DreamerStepper produced a different number of rounds than dreamer_run \
             ({} vs {})",
        imagined_step.len(),
        imagined_run.len()
    );
    assert_eq!(
        imagined_run, imagined_step,
        "DreamerStepper's per-round imagined curve diverged from dreamer_run's — its setup \
             (seed / bootstrap / RNG) must replicate dreamer_run's exactly"
    );
    assert_eq!(
        critic_run, critic_step,
        "DreamerStepper's per-round critic aux diverged from dreamer_run's"
    );
    // The browser's score curve is the mean REAL return of each round's collected episodes: one
    // entry per round, each a CartPole episode length within the 40-step cap.
    assert_eq!(stepper.episode_returns().len(), imagined_step.len());
    assert!(
        stepper
            .episode_returns()
            .iter()
            .all(|r| (1.0..=40.0).contains(r)),
        "episode_returns must be real CartPole returns, got {:?}",
        stepper.episode_returns()
    );
}

/// At `num_envs > 1` the CLI path builds its lane pool from the gymnasium vector stack while
/// the generic `dreamer_run` entry points keep the native serial one. The two must collect —
/// and therefore train — identically. Discrete Dreamer constructs this pool once and reuses it
/// across rounds; collection bookkeeping is fresh each round, but the environments are not
/// rebuilt. Compare with
/// `world_model::continuous::gym_and_native_lane_sources_train_identically`, whose continuous
/// collector does rebuild lanes each round, and
/// `tdmpc2::gym_and_native_lane_sources_train_identically`, which also uses a persistent pool.
/// Dreamer is registry-REFUSED for `[train] normalize_*`, so this test compares the gym-backed
/// and native lane sources without normalization state.
#[test]
fn gym_and_native_lane_sources_train_identically() {
    use super::*;
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = device();
    let mut rc = RunConfig::default();
    rc.train.algo = "dreamer".to_string();
    rc.train.env = "cartpole".to_string();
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
    let config = dreamer_config(&rc);
    let make_env = discrete_make_env(&rc).expect("discrete_make_env succeeds");
    let curve = |dreamer: &Dreamer| -> Vec<(u32, u32, u32)> {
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
    let (native_returns, native) =
        dreamer_run(&config, &make_env, None, None, 2).expect("dreamer_run succeeds");

    let builder = algo_env::discrete_lane_builder(&rc);
    let source = crate::toolkit::lanes::LaneSource {
        builder: &builder,
        epsilon: rc.train.normalize_epsilon,
    };
    device.seed(config.seed);
    let (gym_returns, gym) =
        dreamer_run(&config, &make_env, Some(&source), None, 2).expect("dreamer_run succeeds");

    assert_eq!(
        (curve(&gym), gym_returns),
        (curve(&native), native_returns),
        "seeded persistent-lane collection must be byte-identical between gym-backed and native paths"
    );
}

// ---- config validation (the `[dreamer]`/`[world_model]` values nothing else range-checks) ----

/// Degenerate `[dreamer]` / `[world_model]` values must fail as `InvalidConfig` BEFORE any
/// training work rather than abort the process deep inside the loop — the contract
/// `TdMpc2ContinuousConfig::validate` already gave the TD-MPC2 family. The two curriculum fields
/// are the sharpest case: `episodes_per_snapshot = 0` trips `collect_curriculum`'s own assert
/// (a process abort with no error channel) and `snapshot_count = 0` slips past that assert only
/// to fail in `try_sample_window_batch` on the first pretrain step.
/// `value_bins = 0` must stay ACCEPTED — it is the shipped default and selects the scalar critic.
#[test]
fn validate_rejects_degenerate_dreamer_config() {
    use super::*;
    let defaults = DreamerConfig::default();
    assert!(
        defaults.validate().is_ok() && defaults.validate_curriculum().is_ok(),
        "the shipped defaults must validate (including `value_bins = 0`, the scalar critic)"
    );
    let rejects = |label: &str, mutate: fn(&mut DreamerConfig)| {
        let mut config = DreamerConfig::default();
        mutate(&mut config);
        let result = config
            .validate()
            .and_then(|()| config.validate_curriculum());
        match result {
            Err(crate::OniroError::InvalidConfig(msg)) => assert!(
                msg.contains(label),
                "{label}: message must name the rejected field, got {msg:?}"
            ),
            other => panic!("{label}: expected InvalidConfig, got {other:?}"),
        }
    };
    let mut zero_warmup = defaults;
    zero_warmup.world_model.warmup = 0;
    zero_warmup.validate().expect("validate succeeds");
    zero_warmup
        .validate_curriculum()
        .expect("validate_curriculum succeeds");

    rejects("world_model.batch_size", |c| c.world_model.batch_size = 0);
    rejects("world_model.window", |c| c.world_model.window = 0);
    rejects("imag_batch", |c| c.imag_batch = 0);
    rejects("imag_horizon", |c| c.imag_horizon = 0);
    rejects("ac_steps_per_round", |c| c.ac_steps_per_round = 0);
    rejects("eval_episodes_real", |c| c.eval_episodes_real = 0);
    rejects("dreamer", |c| {
        c.wm_steps_per_round = 0;
        c.pretrain_wm_steps = 0;
    });
    rejects("snapshot_count", |c| c.world_model.snapshot_count = 0);
    rejects("episodes_per_snapshot", |c| {
        c.world_model.episodes_per_snapshot = 0;
    });
    // Only the COMBINATION starves the world model — either schedule alone still trains it.
    let pretrain_only = DreamerConfig {
        wm_steps_per_round: 0,
        ..DreamerConfig::default()
    };
    pretrain_only.validate().expect("validate succeeds");
}

/// End-to-end: `dreamer_run` rejects a degenerate config before the empty-curriculum window
/// sampler can be reached.
#[test]
fn dreamer_run_rejects_an_empty_curriculum_rather_than_panicking() {
    use super::*;
    use crate::toolkit::env::CartPole;
    let make_env = |seed| CartPole::try_new(seed);
    let config = DreamerConfig {
        world_model: WorldModelConfig {
            snapshot_count: 0,
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    assert!(matches!(
        dreamer_run(&config, &make_env, None, None, 1),
        Err(crate::OniroError::InvalidConfig(_))
    ));
}

/// `metrics.jsonl` must carry Dreamer's greedy real-eval curve, not just the last point: the run
/// pays real eval episodes for it, and REINFORCE / PPO / SAC / TD-MPC2 (and Dreamer's own GPU
/// tier) all emit a `return` key. `eval_every = 2` over 3 rounds evaluates at rounds 0 and 2
/// only, so this also pins the ALIGNMENT — a non-eval round must carry its losses alone rather
/// than a shifted return.
#[test]
fn run_dreamer_emits_the_eval_return_on_eval_rounds() {
    use super::*;
    use crate::toolkit::env::CartPole;

    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let make_env = |seed| CartPole::try_new(seed);
    // The `dreamer_stepper_matches_run` fast config, at 3 rounds with a mixed eval cadence.
    let mut rc = RunConfig::default();
    rc.train.algo = "dreamer".to_string();
    rc.train.env = "cartpole".to_string();
    rc.run.seed = 5;
    rc.run.steps = 3; // 3 rounds
    rc.train.max_episode_steps = 40;
    rc.dreamer.pretrain_wm_steps = 3;
    rc.dreamer.episodes_per_round = 2;
    rc.dreamer.wm_steps_per_round = 2;
    rc.dreamer.ac_steps_per_round = 2;
    rc.dreamer.imag_batch = 8;
    rc.dreamer.imag_horizon = 4;
    rc.dreamer.eval_every = 2;
    rc.dreamer.eval_episodes_real = 1;
    rc.world_model.batch_size = 8;
    rc.world_model.window = 8;
    rc.world_model.warmup = 2;
    rc.world_model.snapshot_count = 2;
    rc.world_model.episodes_per_snapshot = 2;
    rc.world_model.rssm.hidden = 16;
    rc.world_model.rssm.groups = 2;
    rc.world_model.rssm.classes = 4;
    let config = dreamer_config(&rc);

    let dir = tempfile::tempdir().expect("tempdir");
    let FamilyRun {
        events,
        final_metric,
        ..
    } = run_dreamer(&config, &make_env, dir.path(), None, 1).expect("run_dreamer succeeds");

    assert_eq!(events.len(), 3, "one event per round");
    let mut last_return = None;
    for (round, event) in events.iter().enumerate() {
        assert!(
            event.values().contains_key("actor_loss"),
            "round {round} lost its actor_loss"
        );
        let evaluated = round == 0 || round == 2; // `(round % 2 == 0) || last round`
        assert_eq!(
            event.values().contains_key("return"),
            evaluated,
            "round {round} carries a `return` exactly when `should_evaluate` fired"
        );
        if let Some(ret) = event.values().get("return") {
            last_return = Some(*ret);
        }
    }
    assert_eq!(
        last_return,
        Some(final_metric),
        "the last attached return must be the run's final_metric (same eval point)"
    );
}

/// `run_dreamer` reports the arithmetic mean of each round's AC-step metrics when `ac_steps_per_round > 1`.
#[test]
fn run_dreamer_reports_arithmetic_mean_round_metrics_across_multiple_ac_steps() {
    use super::*;
    use crate::toolkit::env::CartPole;

    let _guard = crate::test_rng_guard();
    let device = device();
    let make_env = |seed| CartPole::try_new(seed);
    let mut rc = RunConfig::default();
    rc.train.algo = "dreamer".to_string();
    rc.train.env = "cartpole".to_string();
    rc.run.seed = 5;
    rc.run.steps = 2;
    rc.train.max_episode_steps = 40;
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
    rc.world_model.snapshot_count = 2;
    rc.world_model.episodes_per_snapshot = 2;
    rc.world_model.rssm.hidden = 16;
    rc.world_model.rssm.groups = 2;
    rc.world_model.rssm.classes = 4;
    let config = dreamer_config(&rc);

    device.seed(config.seed);
    let outcome = train_dreamer(&config, &make_env).expect("train_dreamer succeeds");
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
    device.seed(config.seed);
    let FamilyRun { events, .. } =
        run_dreamer(&config, &make_env, dir.path(), None, 1).expect("run_dreamer succeeds");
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

/// The decoupled real-time DISPLAY view for Dreamer: after a few training steps, `display_step`
/// returns exactly `m` finite CartPole obs rows (each advanced GREEDILY under a per-env RECURRENT
/// GRU state) and does NOT advance training. Built through the same `build_step_trainer` path the
/// browser uses, exercising the real `Box<make_env>` + per-env recurrent-state wiring end-to-end.
#[test]
fn dreamer_display_step_yields_greedy_envs() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let mut cfg = RunConfig::default();
    cfg.train.algo = "dreamer".to_string();
    cfg.train.env = "cartpole".to_string();
    cfg.run.seed = 5;
    cfg.run.steps = 2; // a couple of online rounds is plenty for the shape/finiteness checks
    // Keep the (mandatory) bootstrap tiny so the test is fast.
    cfg.dreamer.pretrain_wm_steps = 2;
    cfg.dreamer.episodes_per_round = 2;
    cfg.dreamer.wm_steps_per_round = 1;
    cfg.dreamer.ac_steps_per_round = 1;
    cfg.dreamer.imag_batch = 8;
    cfg.dreamer.imag_horizon = 3;
    cfg.dreamer.eval_every = 1;
    cfg.train.max_episode_steps = 40;
    cfg.world_model.snapshot_count = 2;
    cfg.world_model.episodes_per_snapshot = 2;
    cfg.world_model.rssm.hidden = 16;
    cfg.world_model.rssm.groups = 2;
    cfg.world_model.rssm.classes = 4;

    // `build_step_trainer` returns `Box<dyn StepTrainer>`, so `display_step` goes through the trait.
    let mut trainer = crate::build_step_trainer(&cfg).expect("build_step_trainer succeeds");

    // Step a couple of times so the actor has moved off its random init.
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

    // A second call at the same `m` reuses the fleet (no growth) and still returns 4 finite rows.
    let obs2 = trainer.display_step(4, 2).expect("display step").to_vec();
    assert_eq!(obs2.len(), 4);
    for o in &obs2 {
        assert_eq!(o.len(), 4);
        assert!(o.iter().all(|x| x.is_finite()));
    }
}

// ---- `dreamer_config`/`world_model` section-mapping guards. ---------------------------------

use super::{DreamerConfig, RssmConfig, WorldModelConfig, dreamer_config};

#[test]
fn dreamer_config_maps_the_dreamer_section() {
    let mut rc = RunConfig::default();
    rc.run.seed = 7;
    rc.run.steps = 9;
    rc.train.gamma = 0.5;
    rc.train.max_episode_steps = 123;
    rc.dreamer = DreamerSection {
        imag_horizon: 11,
        imag_root_prefix: 7,
        imag_batch: 33,
        actor_lr: 1e-3,
        critic_lr: 2e-3,
        lambda: 0.8,
        entropy_coef: 0.05,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 5,
        pretrain_wm_steps: 6,
        eval_every: 2,
        eval_episodes_real: 1,
        critic_ema_tau: 0.5,
        value_bins: 41,
        value_symlog_range: 7.0,
        entropy_coef_end: Some(1e-4),
        adv_return_ema: true,
        return_ema_decay: 0.9,
        pathwise: true,
        imagine_hard_latent: true,
        actor_grad_clip: Some(2.5),
        replay_capacity_episodes: Some(5),
    };

    let dc = dreamer_config(&rc);
    assert_eq!(dc.seed, 7); // from [run]
    assert_eq!(dc.rounds, 9); // from run.steps
    assert_eq!(dc.gamma, 0.5); // from [train]
    assert_eq!(dc.world_model.reinforce.max_episode_steps, 123); // from [train]
    assert!(dc.pathwise);
    assert!(dc.imagine_hard_latent);
    assert_eq!(dc.actor_grad_clip, Some(2.5));
    assert_eq!(dc.imag_horizon, 11);
    assert_eq!(dc.imag_root_prefix, 7);
    assert_eq!(dc.imag_batch, 33);
    assert_eq!(dc.actor_lr, 1e-3);
    assert_eq!(dc.critic_lr, 2e-3);
    assert_eq!(dc.lambda, 0.8);
    assert_eq!(dc.entropy_coef, 0.05);
    assert_eq!(dc.episodes_per_round, 3);
    assert_eq!(dc.wm_steps_per_round, 4);
    assert_eq!(dc.ac_steps_per_round, 5);
    assert_eq!(dc.pretrain_wm_steps, 6);
    assert_eq!(dc.eval_every, 2);
    assert_eq!(dc.eval_episodes_real, 1);
    assert_eq!(dc.critic_ema_tau, 0.5);
    assert_eq!(dc.value_bins, 41);
    assert_eq!(dc.value_symlog_range, 7.0);
    assert_eq!(dc.entropy_coef_end, Some(1e-4));
    assert!(dc.adv_return_ema);
    assert_eq!(dc.return_ema_decay, 0.9);
    assert_eq!(dc.replay_capacity_episodes, Some(5));
}

// Guards the load-bearing invariant: an omitted `[dreamer]` section must
// reproduce `DreamerConfig::default()` exactly (minus run/[train]-derived fields).
// Catches future drift between `DreamerSection::default` and `DreamerConfig`.
#[test]
fn default_dreamer_section_matches_dreamer_defaults() {
    let dc = dreamer_config(&RunConfig::default());
    let def = DreamerConfig::default();
    assert_eq!(dc.imag_horizon, def.imag_horizon);
    assert_eq!(dc.imag_root_prefix, def.imag_root_prefix);
    assert_eq!(dc.imag_batch, def.imag_batch);
    assert_eq!(dc.actor_lr, def.actor_lr);
    assert_eq!(dc.critic_lr, def.critic_lr);
    assert_eq!(dc.lambda, def.lambda);
    assert_eq!(dc.entropy_coef, def.entropy_coef);
    assert_eq!(dc.episodes_per_round, def.episodes_per_round);
    assert_eq!(dc.wm_steps_per_round, def.wm_steps_per_round);
    assert_eq!(dc.ac_steps_per_round, def.ac_steps_per_round);
    assert_eq!(dc.pretrain_wm_steps, def.pretrain_wm_steps);
    assert_eq!(dc.eval_every, def.eval_every);
    assert_eq!(dc.eval_episodes_real, def.eval_episodes_real);
    assert_eq!(dc.critic_ema_tau, def.critic_ema_tau);
    assert_eq!(dc.value_bins, def.value_bins);
    assert_eq!(dc.value_symlog_range, def.value_symlog_range);
    assert_eq!(dc.entropy_coef_end, def.entropy_coef_end);
    assert_eq!(dc.adv_return_ema, def.adv_return_ema);
    assert_eq!(dc.return_ema_decay, def.return_ema_decay);
    assert_eq!(dc.replay_capacity_episodes, def.replay_capacity_episodes);
}

// An omitted `[world_model]` section must reproduce `WorldModelConfig::default()`
// (minus the run-derived seed + the [train]-derived curriculum cap). Catches drift
// between `WorldModelSection`/`RssmSection::default` and the typed configs.
#[test]
fn default_world_model_section_matches_world_model_defaults() {
    let w = dreamer_config(&RunConfig::default()).world_model;
    let def = WorldModelConfig::default();
    assert_eq!(w.iterations, def.iterations);
    assert_eq!(w.batch_size, def.batch_size);
    assert_eq!(w.window, def.window);
    assert_eq!(w.warmup, def.warmup);
    assert_eq!(w.horizon, def.horizon);
    assert_eq!(w.learning_rate, def.learning_rate);
    assert_eq!(w.snapshot_count, def.snapshot_count);
    assert_eq!(w.episodes_per_snapshot, def.episodes_per_snapshot);
    assert_eq!(w.eval_episodes, def.eval_episodes);
    assert_eq!(w.overshoot_scale, def.overshoot_scale);
    assert_eq!(w.continue_scale, def.continue_scale);
    let rssm_def = RssmConfig::default();
    assert_eq!(w.rssm.hidden, rssm_def.hidden);
    assert_eq!(w.rssm.groups, rssm_def.groups);
    assert_eq!(w.rssm.classes, rssm_def.classes);
    assert_eq!(w.rssm.feature, rssm_def.feature);
    assert_eq!(w.rssm.free_bits, rssm_def.free_bits);
    assert_eq!(w.rssm.kl_balance, rssm_def.kl_balance);
    assert_eq!(w.rssm.kl_scale, rssm_def.kl_scale);
    // The three DreamerV3 recipe knobs round-trip through TOML; their
    // section defaults must still be `RssmConfig::default()`'s, so a config that does not name
    // them trains byte-identically to before the exposure, as the saved expected values confirm.
    assert_eq!(w.rssm.unimix, rssm_def.unimix);
    assert_eq!(w.rssm.reward_bins, rssm_def.reward_bins);
    assert_eq!(w.rssm.reward_symlog_range, rssm_def.reward_symlog_range);
    assert_eq!(
        (rssm_def.unimix, rssm_def.reward_bins),
        (0.0, 0),
        "the shipped recipe defaults are OFF; changing them is a deliberate re-baseline"
    );
}

/// The DreamerV3 recipe knobs round-trip from TOML into the typed `RssmConfig`
/// used by both CPU Dreamers.
#[test]
fn world_model_rssm_recipe_round_trips_from_toml() {
    use super::*;
    let rc = RunConfig::from_toml_str(
        "[train]\nalgo = \"dreamer\"\nenv = \"cartpole\"\n\
             [world_model.rssm]\nunimix = 0.01\nreward_bins = 41\nreward_symlog_range = 5.5\n",
    )
    .expect("the recipe keys must parse");
    assert_eq!(rc.world_model.rssm.unimix, 0.01);
    assert_eq!(rc.world_model.rssm.reward_bins, 41);
    assert_eq!(rc.world_model.rssm.reward_symlog_range, 5.5);

    let rssm = dreamer_config(&rc).world_model.rssm;
    assert_eq!(rssm.unimix, 0.01, "unimix must reach the typed RSSM config");
    assert_eq!(rssm.reward_bins, 41);
    assert_eq!(rssm.reward_symlog_range, 5.5);
    // …and the derived codec, i.e. the TESTED recipe is what the mapping selects.
    let codec = rssm
        .reward_twohot()
        .expect("reward_bins >= 2 selects the two-hot reward head");
    assert_eq!(codec.bins(), 41);
    assert_eq!(rssm.reward_out_dim(), 41, "the reward head widens with it");
}

/// The fail-closed half of the exposure: the two-hot reward head is decodable by the
/// CPU CONTINUOUS Dreamer alone, so every other Dreamer entry point must refuse it by name
/// rather than misread a `[batch, bins]` head as a scalar column. Discrete CPU here (the
/// resident validators enforce the same condition under `--features wedge`); the accepted case
/// is the shipped scalar default.
#[test]
fn discrete_dreamer_refuses_the_two_hot_reward_head() {
    use super::*;
    use crate::toolkit::env::CartPole;
    let make_env = |seed| CartPole::try_new(seed);
    let mut config = DreamerConfig::default();
    config.world_model.rssm.reward_bins = 41;
    let Err(error) = dreamer_run(&config, &make_env, None, None, 1) else {
        panic!("a wide reward head has no discrete decode");
    };
    match error {
        crate::OniroError::InvalidConfig(message) => {
            assert!(
                message.contains("world_model.rssm.reward_bins") && message.contains("continuous"),
                "the refusal must name the field and its one supported home: {message}"
            );
        }
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    // `1` is the other scalar-head spelling and must stay accepted (it is in schema range).
    let mut scalar = DreamerConfig::default();
    scalar.world_model.rssm.reward_bins = 1;
    scalar
        .world_model
        .rssm
        .require_scalar_reward_head("test")
        .expect("require_scalar_reward_head succeeds");
    DreamerConfig::default()
        .world_model
        .rssm
        .require_scalar_reward_head("test")
        .expect("require_scalar_reward_head succeeds");
}

#[test]
fn world_model_config_maps_the_section() {
    let mut rc = RunConfig::default();
    rc.train.max_episode_steps = 321;
    rc.world_model.window = 13;
    rc.world_model.overshoot_scale = 2.5;
    rc.world_model.rssm.hidden = 64;
    rc.world_model.rssm.groups = 4;
    rc.world_model.rssm.kl_scale = 0.5;
    rc.world_model.rssm.unimix = 0.02;
    rc.world_model.rssm.reward_bins = 21;
    rc.world_model.rssm.reward_symlog_range = 4.5;
    let w = dreamer_config(&rc).world_model;
    assert_eq!(w.window, 13);
    assert_eq!(w.overshoot_scale, 2.5);
    assert_eq!(w.rssm.hidden, 64);
    assert_eq!(w.rssm.groups, 4);
    assert_eq!(w.rssm.kl_scale, 0.5);
    assert_eq!(w.rssm.unimix, 0.02);
    assert_eq!(w.rssm.reward_bins, 21);
    assert_eq!(w.rssm.reward_symlog_range, 4.5);
    // The curriculum's episode cap follows `[train]`.
    assert_eq!(w.reinforce.max_episode_steps, 321);
}
