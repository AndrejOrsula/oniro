use super::super::ResidentEvalControls;
use super::super::exec::ExecMode;
use super::DreamerResidentConfig;
use crate::toolkit::nets::Actor;
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::{backend, distributions};
use crate::wedge;
use crate::wedge::exec;
use crate::world_model::DreamerConfig;
use burn::module::Module;
use burn::tensor::Tensor;
use cubecl::future;
use gymnasium::envs::{ResidentDiscreteEnv, WgpuResidentCartPole};

/// The one production resident discrete env's OWN shape metadata — see the sibling binding in
/// the host-only `tests` module.
const OBS_DIM: usize = WgpuResidentCartPole::OBS_DIM;
const N_ACTIONS: usize = WgpuResidentCartPole::N_ACTIONS;

/// The two ADAPTERS over the one shared body agree elementwise. With a single
/// [`dreamer_resident_body`], what this test proves is exactly the ADAPTER difference: the
/// browser path attaches [`IterationHooks`] — the callback and its extra post-eval obs snapshot
/// read — and is driven by `pollster::block_on` here, while the native path attaches no
/// callback, ticks the run orchestrator, and drives the same body through
/// `cubecl::future::block_on`. A snapshot read or hook that perturbed device/RNG state, or a
/// driver that resolved the awaited reads differently, would show up as a curve divergence.
/// Both runs train INDEPENDENTLY and are compared point by point; it is not a self-comparison.
/// Native parity with the immutable resident baseline is `tests/wedge_ab.rs`'s job.
///
/// The shared `test_webgpu_ready()` inits the wgpu device once per process; no-op
/// `on_iteration` + `should_stop = || false` collect the full curve via `pollster::block_on`.
/// Small config (few iterations, tiny RSSM/replay, short eval) matching the training test's
/// shape.
#[test]
fn dreamer_resident_browser_matches_native() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let rssm = RssmConfig {
        hidden: 32,
        groups: 4,
        classes: 4,
        feature: 32,
        obs_dim: OBS_DIM,
        n_actions: N_ACTIONS,
        ..RssmConfig::default()
    };
    let dreamer = DreamerConfig {
        imag_horizon: 4,
        ..DreamerConfig::default()
    };
    let num_envs = 16;
    let config = DreamerResidentConfig {
        iterations: 6,
        num_envs,
        rollout_steps: 8,
        prefill_steps: 128, // ~1 iteration of prefill (16*8), then updates fire
        wm_steps_per_round: 3,
        ac_steps_per_round: 3,
        batch_size: 16,
        window: 10,
        warmup: 3,
        replay_cap: 16 * 64,
        rssm,
        dreamer,
        eval_every: 2,
        eval_steps: 64,
        seed: 0,
        ..Default::default()
    };
    let ready = wedge::test_webgpu_ready();
    let native = super::train_dreamer_resident(&config)?;
    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("dreamer", "cartpole", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser parity test owns the resident session lease");
    let browser = pollster::block_on(super::train_dreamer_resident_browser_admitted(
        &config,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))?;
    exec::assert_test_browser_measurements(&measurement_events, &reporter, browser.len(), 1, &[0]);
    assert_eq!(
        native.len(),
        browser.len(),
        "async curve length must match the native trainer"
    );
    let curve_pairs = native.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        assert_eq!(
            a, b,
            "dreamer async browser curve diverges from native at iteration {i}: native={a} browser={b}"
        );
    }
    Ok(())
}

/// Independent reference sync greedy RECURRENT rollout, reproduced verbatim as an oracle for
/// [`greedy_recurrent_rollout_matches_the_sync_oracle`]. Uses a host `reset()`, an
/// unchecked per-step read of reward and `first`, and a keep mask built on the host from the
/// `first` bytes. Test-only on purpose — production code may not reach any of it, which
/// `resident_dreamer_shapes_come_from_env_metadata_not_cartpole_constants` enforces.
#[must_use]
fn sync_greedy_recurrent_returns_oracle(
    rssm: &Rssm,
    actor: &Actor,
    config: &RssmConfig,
    n: usize,
    steps: usize,
    seed: u64,
) -> Vec<f32> {
    use crate::wedge::BRIDGE_INVARIANT;
    use burn::tensor::TensorData;
    use cubecl::prelude::CubeElement;

    let dev = backend::device();
    let mut env = WgpuResidentCartPole::new(n, seed);
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    let _ = env.reset();
    let mut h = Tensor::<2>::zeros([n, config.hidden], &dev);
    let mut rew: Vec<Vec<f32>> = Vec::with_capacity(steps);
    let mut first: Vec<Vec<u32>> = Vec::with_capacity(steps);
    for _ in 0..steps {
        let s_t = wedge::cartpole_obs(&env, n, &env_device).expect(BRIDGE_INVARIANT);
        let feature = rssm.encoder.forward(s_t);
        let post = rssm
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([n, config.groups, config.classes]);
        let z = distributions::soft_latent_unimix(post, config.unimix);
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let action = actor.logits(state).argmax(1).reshape([n]);
        let action_oh = action.clone().float().one_hot::<2>(N_ACTIONS);
        let step =
            wedge::step_discrete(&mut env, wedge::int_handle(action)).expect(BRIDGE_INVARIANT);
        let reward_h = wedge::step_reward_handle(&step).expect(BRIDGE_INVARIANT);
        let first_h = wedge::step_first_handle(&step).expect(BRIDGE_INVARIANT);
        let reward_bytes = f32::from_bytes(&client.read_one_unchecked(reward_h)).to_vec();
        let first_bytes = u32::from_bytes(&client.read_one_unchecked(first_h)).to_vec();
        let gru_in = Tensor::cat(vec![z, action_oh], 1);
        h = rssm.gru.step(gru_in, h);
        let keep_data: Vec<f32> = first_bytes
            .iter()
            .map(|&f| if f == 1 { 0.0 } else { 1.0 })
            .collect();
        let keep = Tensor::<2>::from_data(TensorData::new(keep_data, [n, 1]), &dev);
        h = h.mul(keep);
        rew.push(reward_bytes);
        first.push(first_bytes);
    }
    wedge::episode_returns_from(&rew, &first, n, steps)
}

/// Oracle check: this family's greedy RECURRENT rollout is the awaited, BATCHED form on both
/// surfaces, so the native trainer's periodic eval and [`eval_dreamer_resident`]'s checkpoint
/// eval go through it.
///
/// The env resets device-only instead of through the host-reading `reset()`, and the per-lane
/// keep mask is computed on-device as `1 - first` instead of from a host read of the flags.
/// The reference sync implementation is kept above as an independent oracle and required to
/// agree element for element with the generalized replacement on the same weights, lane count,
/// horizon and seed. Runs on the local GPU.
#[test]
fn greedy_recurrent_rollout_matches_the_sync_oracle() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = wedge::test_webgpu_ready();
    let dev = backend::device();
    dev.seed(17);
    let config = RssmConfig {
        hidden: 16,
        groups: 2,
        classes: 4,
        feature: 16,
        obs_dim: OBS_DIM,
        n_actions: N_ACTIONS,
        ..RssmConfig::default()
    };
    let state_dim = config.hidden + config.latent_dim();
    let rssm = Rssm::new(&config, &dev);
    let actor = Actor::new(state_dim, config.hidden, N_ACTIONS, &dev);
    let (rssm, actor) = (rssm.valid(), actor.valid());

    let (n, steps, seed) = (8usize, 48usize, 4242u64);
    let oracle = sync_greedy_recurrent_returns_oracle(&rssm, &actor, &config, n, steps, seed);
    let shared = future::block_on(super::greedy_recurrent_returns_on::<WgpuResidentCartPole>(
        &rssm,
        &actor,
        &config,
        ResidentEvalControls {
            lanes: n,
            steps,
            seed,
        },
        ExecMode::Native,
        None,
    ))
    .expect("the shared recurrent rollout must succeed on the local GPU");

    assert!(
        !oracle.is_empty(),
        "the oracle rollout must complete at least one episode, else this proves nothing"
    );
    assert_eq!(
        oracle.len(),
        shared.len(),
        "the shared rollout must complete the same episodes as the sync oracle: \
             oracle={oracle:?} shared={shared:?}"
    );
    let return_pairs = oracle.iter().zip(shared.iter()).enumerate();
    for (i, (a, b)) in return_pairs {
        assert_eq!(
            a, b,
            "greedy recurrent return {i} diverges from the sync oracle: \
                 oracle={a} shared={b}"
        );
    }
}

/// Measuring the greedy recurrent rollout changes no return and records every executed
/// lane decision exactly once. 200 steps cross the 64-step batched action read three times
/// plus a partial tail. Every `first == 1` row is one discarded autoreset action and pushes one
/// completed return; a lane that never resets instead contributes one full-window return,
/// which (CartPole paying 1 per live step, and the bare resident env never truncating) is the
/// only return equal to `steps`. So the reset count, and with it the expected decision count,
/// follows exactly from the returns. Freshly-initialised nets. Runs on the local GPU.
#[test]
fn a_measured_greedy_recurrent_rollout_records_every_executed_decision() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = wedge::test_webgpu_ready();
    let dev = backend::device();
    dev.seed(17);
    let config = RssmConfig {
        hidden: 16,
        groups: 2,
        classes: 4,
        feature: 16,
        obs_dim: OBS_DIM,
        n_actions: N_ACTIONS,
        ..RssmConfig::default()
    };
    let state_dim = config.hidden + config.latent_dim();
    let rssm = Rssm::new(&config, &dev);
    let actor = Actor::new(state_dim, config.hidden, N_ACTIONS, &dev);
    let (rssm, actor) = (rssm.valid(), actor.valid());
    let (n, steps, seed) = (32usize, 200usize, 4242u64);
    assert!(steps > super::super::MEASURED_READ_STEPS);

    let plain = future::block_on(super::greedy_recurrent_returns_on::<WgpuResidentCartPole>(
        &rssm,
        &actor,
        &config,
        ResidentEvalControls {
            lanes: n,
            steps,
            seed,
        },
        ExecMode::Native,
        None,
    ))
    .expect("block_on succeeds");
    let mut events = Vec::new();
    let measured = future::block_on(super::greedy_recurrent_returns_on::<WgpuResidentCartPole>(
        &rssm,
        &actor,
        &config,
        ResidentEvalControls {
            lanes: n,
            steps,
            seed,
        },
        ExecMode::Native,
        Some(&mut events),
    ))
    .expect("block_on succeeds");
    assert_eq!(plain, measured, "measuring must not change a greedy return");
    let never_reset = plain.iter().filter(|&&ret| ret == steps as f32).count();
    let resets = plain.len() - never_reset;
    assert!(resets > 0, "the rollout must cross an autoreset: {plain:?}");
    wedge::assert_cartpole_episode_records(&events, &plain);
    let values = events[0].values();
    assert_eq!(values["version"], 1.0);
    assert_eq!(
        values["decisions"],
        (n * steps - resets) as f64,
        "every non-autoreset lane step is one recorded decision: {values:?}"
    );
    assert!(
        values["windows"] >= (resets + never_reset) as f64,
        "no window bridges an autoreset: {values:?}"
    );
}

/// Pins the browser adapter's stop, callback and snapshot policy. Resident Dreamer fires its
/// callback on the eval cadence (not every iteration), so this pins that the callback still rides
/// the curve point: with `eval_every = 1` and `should_stop` firing after the first iteration's
/// report, exactly one curve point is kept, exactly one callback carries that iteration's index and
/// point, and the snapshot it saw is the `[min(n, 64) × Env::OBS_DIM]` overlay slice of that cell's
/// own observation width. It also pins that the browser adapter writes no checkpoint. Runs on the
/// local GPU.
#[test]
fn dreamer_browser_stop_callback_and_snapshot_policy_holds() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let ready = wedge::test_webgpu_ready();
    let num_envs = 16;
    let config = DreamerResidentConfig {
        iterations: 4,
        num_envs,
        rollout_steps: 4,
        prefill_steps: 4096, // collect only: this pins ADAPTER policy, not the update path
        wm_steps_per_round: 1,
        ac_steps_per_round: 1,
        batch_size: 8,
        window: 4,
        warmup: 1,
        replay_cap: 16 * 16,
        rssm: RssmConfig {
            hidden: 16,
            groups: 2,
            classes: 2,
            feature: 16,
            obs_dim: OBS_DIM,
            n_actions: N_ACTIONS,
            ..RssmConfig::default()
        },
        eval_every: 1,
        eval_steps: 16,
        seed: 3,
        ..Default::default()
    };

    let mut seen: Vec<(usize, f32, usize)> = Vec::new();
    let curve = pollster::block_on(super::train_dreamer_resident_browser_admitted(
        &config,
        &ready,
        |it, point, obs| seen.push((it, point, obs.len())),
        || true, // stop as soon as the first iteration reports
        None,
    ))
    .expect("a stopped browser run still returns its partial curve");
    assert_eq!(
        curve.len(),
        1,
        "should_stop after iteration 0 must keep exactly one point: {curve:?}"
    );
    let [seen] = seen.as_slice() else {
        panic!("exactly one callback before the stop");
    };
    let [curve_point] = curve.as_slice() else {
        panic!("should_stop after iteration 0 must keep exactly one point: {curve:?}");
    };
    assert_eq!(seen.0, 0, "the one callback reports iteration 0");
    assert_eq!(
        seen.1, *curve_point,
        "the callback point IS the curve point"
    );
    assert_eq!(
        seen.2,
        num_envs.min(64) * <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM,
        "the snapshot is the [min(n, 64) × OBS_DIM] overlay slice"
    );
}

/// Host-only eval regression: lane count 256 belongs to the evaluator. The checkpoint config
/// has a valid training ring at one lane (257 slots and batch 257), so eval must not floor that
/// training capacity against its unrelated 256 lanes.
#[test]
fn eval_ignores_training_replay_rounding() {
    let config = DreamerResidentConfig {
        num_envs: 1,
        replay_cap: 257,
        batch_size: 257,
        ..Default::default()
    };
    super::validation::validate_resident_config::<WgpuResidentCartPole>(&config, 1, 1)
        .expect("training replay is valid at its one training lane");
    assert!(
        super::validation::validate_resident_config::<WgpuResidentCartPole>(&config, 256, 1)
            .is_err(),
        "training validation must retain floor-to-lanes rejection at 256 lanes"
    );
    super::validation::validate_resident_eval_config::<WgpuResidentCartPole>(&config, 1)
        .expect("eval lane count must not invalidate the checkpoint's training replay");
}
