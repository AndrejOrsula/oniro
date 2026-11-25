use super::super::ResidentEvalControls;
use super::super::exec::ExecMode;
use super::{PlannerTables, TdMpc2ResidentConfig};
use crate::toolkit::backend;
use crate::toolkit::nets::{LatentModel, QEnsemble, TdMpc2Nets};
use crate::wedge::exec;
use crate::{toolkit, wedge};
use burn::module::Module;
use cubecl::future;
use gymnasium::envs::{ResidentDiscreteEnv, WgpuResidentCartPole};

/// The resident discrete env's shape metadata (see the sibling `tests` module), bound locally so
/// these tests need no module-level CartPole constants.
const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;

/// Independent reference sync greedy PLANNED rollout, kept as an oracle for
/// [`greedy_planned_rollout_matches_the_sync_oracle`]. Uses a host-reading `reset()`, a hardwired
/// `WgpuResidentCartPole`, and an unchecked per-step `read_one_unchecked` of reward and `first`.
/// Test-only on purpose — production code may not reach any of it, which
/// `resident_tdmpc2_shapes_come_from_env_metadata_not_cartpole_constants` enforces.
#[must_use]
fn sync_greedy_plan_returns_oracle(
    model: &LatentModel,
    q: &QEnsemble,
    planner: &PlannerTables,
    gamma: f32,
    n: usize,
    steps: usize,
    seed: u64,
) -> Vec<f32> {
    use cubecl::CubeElement;
    let dev = backend::device();
    let mut env = WgpuResidentCartPole::new(n, seed);
    let env_device = ResidentDiscreteEnv::device(&env).clone();
    let client = wedge::wgpu_client(&env_device);
    let _ = env.reset();
    let mut rew: Vec<Vec<f32>> = Vec::with_capacity(steps);
    let mut first: Vec<Vec<u32>> = Vec::with_capacity(steps);
    for _ in 0..steps {
        let s_t = wedge::cartpole_obs(&env, n, &env_device).expect(wedge::BRIDGE_INVARIANT);
        let z0 = model.encode(s_t, None);
        let action = super::plan_batch(model, q, planner, gamma, &z0, &dev);
        let step = wedge::step_discrete(&mut env, wedge::int_handle(action))
            .expect(wedge::BRIDGE_INVARIANT);
        let reward = wedge::step_reward_handle(&step).expect(wedge::BRIDGE_INVARIANT);
        let first_h = wedge::step_first_handle(&step).expect(wedge::BRIDGE_INVARIANT);
        rew.push(f32::from_bytes(&client.read_one_unchecked(reward)).to_vec());
        first.push(u32::from_bytes(&client.read_one_unchecked(first_h)).to_vec());
    }
    wedge::episode_returns_from(&rew, &first, n, steps)
}

/// Oracle check: this family's greedy PLANNED rollout is the awaited, BATCHED form on both
/// surfaces, so the native trainer's periodic eval and [`eval_tdmpc2_resident`]'s checkpoint eval
/// go through it.
///
/// The env resets device-only instead of through the host-reading `reset()`, and the `2·steps`
/// per-step scalar reads are batched into one `read_async` round-trip instead of `2·steps`
/// `read_one_unchecked` blocks. Neither may move a single return: the reference sync implementation
/// above is an independent oracle and must agree ELEMENT FOR ELEMENT with the shared rollout on the
/// same weights, lane count, horizon and seed. Worth pinning directly (and not only through the
/// sealed A/B) because for TD-MPC2 the training curve IS this eval: a drift here is a drift in
/// every reported point. Untrained weights are fine — this compares two rollouts of the SAME model,
/// not learning. Runs on the local GPU.
#[test]
fn greedy_planned_rollout_matches_the_sync_oracle() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = wedge::test_webgpu_ready();
    let dev = backend::device();
    dev.seed(17);
    let (latent, hidden, num_q, horizon) = (16usize, 32usize, 2usize, 3usize);
    let nets: TdMpc2Nets = TdMpc2Nets {
        model: LatentModel::new(
            OBS_DIM,
            <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
            latent,
            hidden,
            &dev,
            None,
        ),
        q: QEnsemble::new(
            num_q,
            latent,
            hidden,
            <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
            &dev,
        ),
    };
    let (model, q) = (nets.model.valid(), nets.q.valid());
    let planner = PlannerTables::new(
        <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
        horizon,
        8,
        latent,
        hidden,
        num_q,
        &dev,
    );

    let (n, steps, seed) = (8usize, 48usize, 4242u64);
    let oracle = sync_greedy_plan_returns_oracle(&model, &q, &planner, 0.99, n, steps, seed);
    let shared = future::block_on(super::greedy_plan_returns_on::<WgpuResidentCartPole>(
        &model,
        &q,
        &planner,
        0.99,
        ResidentEvalControls {
            lanes: n,
            steps,
            seed,
        },
        ExecMode::Native,
        None,
    ))
    .expect("the shared planned rollout must succeed on the local GPU");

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
            "greedy planned return {i} diverges from the sync oracle: \
                 oracle={a} shared={b}"
        );
    }
}

/// measuring the resident discrete TD-MPC2 checkpoint eval changes no return and
/// records every executed planned decision exactly once. The eval's fixed 256 lanes run 100
/// steps, crossing the 64-step batched action read once plus a partial tail. The resident
/// CartPole never truncates (its cap lives in the host `TimeLimit` wrapper), so every
/// `first == 1` row is a pole-drop autoreset launch (a discarded action) that pushes one
/// completed return, while a lane that never resets contributes one full-window return — the
/// only return equal to `steps`, since CartPole pays 1 per live step. The reset count, and
/// with it the exact decision count, follows from the returns. Untrained weights are fine.
/// Runs on the local GPU.
#[test]
fn a_measured_planned_discrete_eval_records_every_executed_decision() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = wedge::test_webgpu_ready();
    let dev = backend::device();
    dev.seed(23);
    let config = TdMpc2ResidentConfig {
        seed: 11,
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 2,
        ..Default::default()
    };
    let nets: TdMpc2Nets = TdMpc2Nets {
        model: LatentModel::new(
            OBS_DIM,
            <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
            config.latent,
            config.hidden,
            &dev,
            None,
        ),
        q: QEnsemble::new(
            config.num_q,
            config.latent,
            config.hidden,
            <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
            &dev,
        ),
    };
    let temp = tempfile::tempdir()?;
    let checkpoint = temp.path().join("policy.safetensors");
    toolkit::save_module::<_>(&nets, &checkpoint)?;
    let (n, steps) = (256usize, 100usize);
    assert!(
        steps > wedge::MEASURED_READ_STEPS,
        "the horizon must cross a batched action read"
    );

    let plain = super::eval_tdmpc2_resident_admitted_on::<WgpuResidentCartPole>(
        &config,
        &checkpoint,
        steps,
        None,
    )?;
    let mut events = Vec::new();
    let measured = super::eval_tdmpc2_resident_admitted_on::<WgpuResidentCartPole>(
        &config,
        &checkpoint,
        steps,
        Some(&mut events),
    )?;
    assert_eq!(
        plain, measured,
        "measuring must not change a planned return"
    );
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
    Ok(())
}

/// Pins the browser adapter's stop, callback and snapshot POLICY. TD-MPC2 fires its callback on the
/// EVAL cadence (like SAC and Dreamer, unlike the on-policy families), so this pins that the
/// callback still rides the curve point: with `eval_every = 1` and `should_stop` firing after the
/// first iteration reports, exactly one curve point is kept, exactly one callback carries that
/// iteration's index and point, and the snapshot it saw is the `[min(n, 64) × Env::OBS_DIM]`
/// overlay slice of that cell's own observation width. Also pins the ORDER the shared body imposes:
/// the stop is polled AFTER the callback, so a run stopped at iteration 0 still reports iteration
/// 0. Runs on the local GPU; a collection-only schedule (`prefill_steps` above the whole run) keeps
/// it small and fast.
#[test]
fn browser_stop_callback_and_snapshot_policy_holds() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let ready = wedge::test_webgpu_ready();
    let num_envs = 16;
    let config = TdMpc2ResidentConfig {
        seed: 5,
        num_envs,
        iterations: 5,
        rollout_steps: 4,
        prefill_steps: 100_000, // collection only — keeps this test small and fast
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 2,
        train_horizon: 1,
        batch_size: 16,
        updates_per_iter: 1,
        replay_cap: 16 * 32,
        eval_every: 1,
        eval_steps: 16,
        ..Default::default()
    };

    let mut seen: Vec<(usize, f32, usize)> = Vec::new();
    let curve = pollster::block_on(super::train_tdmpc2_resident_browser_admitted(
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
    assert_eq!(seen.len(), 1, "exactly one callback before the stop");
    assert_eq!(seen[0].0, 0, "the one callback reports iteration 0");
    assert_eq!(seen[0].1, curve[0], "the callback point IS the curve point");
    assert_eq!(
        seen[0].2,
        num_envs.min(64) * OBS_DIM,
        "the snapshot is the [min(n, 64) × Env::OBS_DIM] overlay slice"
    );
}

/// The async browser trainer ([`train_tdmpc2_resident_browser`]) reproduces
/// `train_tdmpc2_resident` with the greedy PLANNED-eval reads AWAITED (via the inlined
/// planned eval) and a device-only reset. The on-device planned collection + windowed
/// 4-term update read NOTHING to host; the host-RNG replay-window order is unchanged and the
/// planner is RNG-free, so its curve is ELEMENTWISE-EQUAL to the native trainer's on the local
/// GPU. The shared `test_webgpu_ready()` inits the wgpu device once per process (every browser
/// parity test shares one lib-test binary); no-op `on_iteration` + `should_stop = || false` collect
/// the full curve via `pollster::block_on`. SMALL fast config — TD-MPC2 planning is compute-heavy.
#[test]
fn tdmpc2_resident_browser_matches_native() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let num_envs = 16;
    let config = TdMpc2ResidentConfig {
        seed: 7,
        num_envs,
        rollout_steps: 8,
        prefill_steps: 128, // ~1 iteration of prefill (16*8), then updates fire
        latent: 16,
        hidden: 32,
        num_q: 2,
        plan_horizon: 3,
        train_horizon: 1,
        iterations: 12,
        batch_size: 32,
        updates_per_iter: 2,
        replay_cap: 16 * 64,
        eval_every: 4,
        eval_steps: 40,
        ..Default::default()
    };
    let ready = wedge::test_webgpu_ready();
    let native = super::train_tdmpc2_resident(&config)?;
    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("tdmpc2", "cartpole", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser parity test owns the resident session lease");
    let browser = pollster::block_on(super::train_tdmpc2_resident_browser_admitted(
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
            "tdmpc2 async browser curve diverges from native at iteration {i}: native={a} browser={b}"
        );
    }
    Ok(())
}
