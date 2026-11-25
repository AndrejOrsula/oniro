use super::super::exec::{ExecMode, RESIDENT_DISCRETE_ENV};
use super::continuous::{ContinuousEpisodes, DONE_PROBE, DoneProbe};
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::sac_continuous::SacConfig;
use crate::toolkit::backend;
use crate::toolkit::backend::Device;
use crate::toolkit::nets::PolicyNet;
use crate::wedge::exec::{SacResidentEvalFn, SacResidentRunFn};
use crate::wedge::{ResidentRun, exec};
use crate::{WebGpuReady, sac_continuous, wedge};
use burn::tensor::{Tensor, TensorData};
use cubecl::future;
use gymnasium::envs::{
    ResidentContinuousEnv, ResidentDiscreteEnv, WgpuResidentCartPole, WgpuResidentPendulum,
    WgpuResidentPointMass,
};
use std::path::{Path, PathBuf};
use std::time::Duration;
use std::{fs, ptr, thread};

/// Host-only: warmup uses the same per-lane condition as the CPU collector (`total_steps + lane <
/// warmup_steps`), so `warmup_steps` random actions are taken exactly, not rounded up to a
/// whole iteration of lanes.
#[test]
fn warmup_takes_exactly_warmup_steps_random_lanes() {
    assert_eq!(
        super::continuous::warmup_lanes(3, 0, 2),
        2,
        "steps 0 and 1 are random"
    );
    assert_eq!(
        super::continuous::warmup_lanes(3, 2, 2),
        1,
        "step 2 is random, step 3 is the policy's"
    );
    assert_eq!(
        super::continuous::warmup_lanes(3, 4, 2),
        0,
        "past warmup every lane is the policy's"
    );
    assert_eq!(super::continuous::warmup_lanes(0, 0, 4), 0, "no warmup");
    for (warmup, n) in [(1000_usize, 32_usize), (16, 8), (7, 3), (0, 5)] {
        let random: usize = (0..warmup.div_ceil(n.max(1)) + 2)
            .map(|iteration| super::continuous::warmup_lanes(warmup, iteration * n, n))
            .sum();
        assert_eq!(random, warmup, "warmup {warmup} over {n} lanes");
    }
}

/// Host-only eval regression: a checkpoint trained with one lane can use all 257 replay slots
/// for a batch of 257. Neither discrete nor continuous policy evaluation samples that replay,
/// so their fixed evaluation lane count must not make the training config invalid.
#[test]
fn review_wedge_sac_eval_ignores_training_replay_rounding() {
    let config = SacConfig {
        replay_cap: 257,
        batch_size: 257,
        ..SacConfig::default()
    };
    super::validate_sac_discrete_config::<WgpuResidentCartPole>(&config, 1, 16)
        .expect("discrete training config is valid at its one training lane");
    super::validate_sac_continuous_config::<WgpuResidentPendulum>(&config, 1, 16)
        .expect("continuous training config is valid at its one training lane");
    assert!(
        super::validate_sac_discrete_config::<WgpuResidentCartPole>(&config, 256, 16).is_err(),
        "discrete training validation must retain floor-to-lanes rejection at 256 lanes"
    );
    assert!(
        super::validate_sac_continuous_config::<WgpuResidentPendulum>(&config, 256, 16).is_err(),
        "continuous training validation must retain floor-to-lanes rejection at 256 lanes"
    );
    super::validate_sac_discrete_eval_config::<WgpuResidentCartPole>(&config, 16)
        .expect("discrete eval must not validate training replay at 256 lanes");
    super::validate_sac_continuous_eval_config::<WgpuResidentPendulum>(&config, 16)
        .expect("continuous eval must not validate training replay at 256 lanes");
}

/// Shared one-time WebGPU init for these parity tests. All browser parity tests across the wedge
/// route through [`crate::wedge::test_webgpu_ready`], so the adapter is probed once per lib test
/// binary.
#[must_use]
fn ready() -> WebGpuReady {
    wedge::test_webgpu_ready()
}

/// Everything in this file BEFORE its unit-test module — the same production/test split
/// `crate::wedge::ppo::trainer::tests::wedge_ppo_production_section` uses, so a marker that only a TEST
/// mentions cannot satisfy (or break) a production-shape assertion.
#[must_use]
fn wedge_sac_production_section() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/wedge/sac.rs");
    let mut source = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("expected src/wedge/sac.rs to exist: {error}"));
    for child in ["src/wedge/sac/discrete.rs", "src/wedge/sac/continuous.rs"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(child);
        source.push_str(
            &fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("expected {child} to exist: {error}")),
        );
    }
    match source.find("\nmod tests {") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

/// Pin one per-iteration body per action kind and adapter dispatch to those bodies.
/// The sealed resident A/B test and parity tests cover behavioral equivalence.
#[test]
fn resident_sac_has_one_execution_body_per_action_kind() {
    let production = wedge_sac_production_section();
    for (marker, what) in [
        (
            "for iteration in 0..config.iterations",
            "per-iteration loop",
        ),
        (
            "replay.filled() >= config.batch_size && (iteration + 1) * n >= config.warmup_steps",
            "update-readiness condition",
        ),
        ("rng.random_range(0..replay.filled())", "replay-index draw"),
        (
            "log_alpha + config.alpha_lr * (mean_logp + target_entropy)",
            "temperature step",
        ),
        (
            "q_target.soft_update(&q, 1.0 - config.tau)",
            "Polyak target update",
        ),
        (
            "eval_due(config.eval_every, iteration, config.iterations)",
            "eval schedule",
        ),
    ] {
        assert_eq!(
            production.matches(marker).count(),
            2,
            "src/wedge/sac/discrete.rs and sac/continuous.rs must implement the {what} exactly twice — once for the discrete \
                 body and once for the continuous one. A third or fourth occurrence means a \
                 sync/browser TWIN is back, and a fix to {marker:?} would again have to be applied \
                 in more than one place"
        );
    }

    // Each action kind's browser seam is the shared body with the UI hooks attached...
    for body in ["sac_resident_body::<", "sac_resident_continuous_body::<"] {
        assert!(
            production.contains(body),
            "the browser seam must delegate to the shared async body {body:?}"
        );
    }
    // ...and each native entry is the BLOCKING adapter over that same body, driven by cubecl's
    // own executor (`read_sync` IS `block_on(read_async)`), not a second implementation.
    assert!(
        production.contains("use cubecl::future;"),
        "adapters must use cubecl's executor"
    );
    assert_eq!(
        // The trailing `(` keeps this a CALL-SITE count: the prose references in the adapters'
        // rustdoc are written `cubecl::future::block_on` without one.
        production.matches("future::block_on(").count(),
        2,
        "each action kind's native entry must be a blocking adapter over the shared async body"
    );
}

/// Pin SAC dispatch through the typed discrete env table and its validated shape metadata.
#[test]
fn resident_sac_dispatches_from_the_typed_discrete_env_table() {
    let cartpole = exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)
        .expect("cartpole is the one production resident discrete env");
    assert_eq!(cartpole.obs_dim, WgpuResidentCartPole::OBS_DIM);
    assert_eq!(cartpole.n_actions, WgpuResidentCartPole::N_ACTIONS);
    let expected_sac_run: SacResidentRunFn =
        super::run_sac_resident_admitted_on::<WgpuResidentCartPole>;
    let expected_sac_eval: SacResidentEvalFn =
        super::eval_sac_resident_admitted_on::<WgpuResidentCartPole>;
    // The row's SAC entries ARE this family's monomorphized adapters, so the table — not a
    // hardwired `WgpuResidentCartPole::new` — is what the admitted entry points reach.
    assert!(
        ptr::fn_addr_eq(cartpole.sac_run, expected_sac_run),
        "the cartpole row must dispatch SAC training into the shared discrete body"
    );
    assert!(
        ptr::fn_addr_eq(cartpole.sac_eval, expected_sac_eval),
        "the cartpole row must dispatch SAC evaluation into the generalized eval"
    );

    // An env with no resident DISCRETE state surface is refused with the table's roster rather
    // than silently falling back onto CartPole — the same refusal reinforce and PPO get.
    let error = exec::resident_discrete_env("pendulum")
        .expect_err("a continuous env name must not dispatch a discrete trainer");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
    assert!(
        error
            .to_string()
            .contains("resident-discrete envs: cartpole"),
        "the refusal must name the table's roster: {error}"
    );
}

/// Pin that the shared discrete greedy evaluation matches the established sync evaluation.
/// SAC's reported training curve uses this evaluation, so every point must match.
#[test]
fn the_shared_discrete_eval_matches_the_sync_greedy_eval_it_replaced() {
    use burn::module::Module;
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = ready();
    let dev = backend::device();
    dev.seed(11);
    let actor = PolicyNet::new(
        <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM,
        16,
        <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
        &dev,
    );
    let valid = actor.valid();
    let (n, steps, seed) = (32usize, 24usize, 4242u64);

    let shared = future::block_on(exec::greedy_mean_return::<WgpuResidentCartPole>(
        &valid,
        n,
        steps,
        seed,
        super::ERRORS,
        ExecMode::Native,
    ))
    .expect("the shared discrete eval must run");
    let replaced = wedge::eval_greedy(&valid, n, steps, seed);
    assert_eq!(
        shared, replaced,
        "the shared awaited/batched greedy eval must reproduce the sync `eval_greedy` it \
             replaced on the resident SAC curve"
    );
    assert!(
        shared.is_finite() && shared > 0.0,
        "the compared eval must be a real rollout, got {shared}"
    );
}

/// Pins the browser adapters' stop, callback and snapshot POLICY for BOTH action kinds. SAC fires
/// its callback on the EVAL cadence (unlike the on-policy families, which report every iteration),
/// so this pins that the callback still rides the curve point: with `eval_every = 1` and
/// `should_stop` firing after the first iteration's report, exactly one curve point is kept,
/// exactly one callback carries that iteration's index/point, and the snapshot it saw is the
/// `[min(n, 64) × OBS_DIM]` overlay slice of that cell's own observation width. Runs on the local
/// GPU.
#[test]
fn browser_stop_callback_and_snapshot_policy_holds() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let ready = ready();
    let num_envs = 16;
    let config = SacConfig {
        seed: 7,
        hidden: 16,
        iterations: 5,
        replay_cap: 64,
        batch_size: 8,
        warmup_steps: 100_000, // collection only — keeps this test small and fast
        eval_every: 1,
        ..SacConfig::default()
    };

    let mut seen: Vec<(usize, f32, usize)> = Vec::new();
    let curve = pollster::block_on(super::train_sac_resident_browser_admitted(
        &config,
        num_envs,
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
        "the discrete snapshot is the [min(n, 64) × OBS_DIM] overlay slice"
    );

    let mut seen_c: Vec<(usize, f32, usize)> = Vec::new();
    let curve_c = pollster::block_on(wedge::train_sac_resident_continuous_browser_admitted::<
        WgpuResidentPendulum,
    >(
        &config,
        num_envs,
        &ready,
        |it, point, obs| seen_c.push((it, point, obs.len())),
        || true,
        None,
    ))
    .expect("a stopped continuous browser run still returns its partial curve");
    assert_eq!(
        curve_c.len(),
        1,
        "should_stop after iteration 0 must keep exactly one point: {curve_c:?}"
    );
    let [seen_c] = seen_c.as_slice() else {
        panic!("exactly one callback before the stop");
    };
    let [curve_point_c] = curve_c.as_slice() else {
        panic!("should_stop after iteration 0 must keep exactly one point: {curve_c:?}");
    };
    assert_eq!(seen_c.0, 0, "the one callback reports iteration 0");
    assert_eq!(
        seen_c.1, *curve_point_c,
        "the callback point IS the curve point"
    );
    assert_eq!(
        seen_c.2,
        num_envs.min(64) * <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM,
        "the continuous snapshot is the [min(n, 64) × E::OBS_DIM] overlay slice"
    );
}

/// Run continuous SAC on MountainCarContinuous to pin generic training, checkpoint reload,
/// generalized evaluation, and browser parity on a second production shape.
/// Pendulum and MountainCarContinuous exercise observation widths 3 and 2, respectively.
/// rollouts to two per arm.
#[test]
fn resident_sac_continuous_generalizes_across_two_production_shapes() {
    use gymnasium::envs::WgpuResidentMountainCarContinuous;

    assert_ne!(
        <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM,
        <WgpuResidentMountainCarContinuous as ResidentContinuousEnv>::OBS_DIM,
        "the second production shape must differ from the first or it proves nothing"
    );
    assert_ne!(
        <WgpuResidentPendulum as ResidentContinuousEnv>::ACTION_HIGH,
        <WgpuResidentMountainCarContinuous as ResidentContinuousEnv>::ACTION_HIGH,
        "the two production cells must also differ in their action box"
    );

    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let ready = ready();
    let num_envs = 8;
    let config = SacConfig {
        seed: 21,
        hidden: 16,
        iterations: 6,
        replay_cap: 64,
        batch_size: 8,
        warmup_steps: 16,
        updates_per_iter: 1,
        eval_every: 5,
        ..SacConfig::default()
    };

    let dir = tempfile::tempdir().expect("checkpoint tempdir");
    let ResidentRun {
        curve,
        checkpoints: saved,
    } = wedge::run_sac_resident_continuous_admitted::<WgpuResidentMountainCarContinuous>(
        &config,
        num_envs,
        Some(&WriteDirectory::open(dir.path(), "fixture").expect("WriteDirectory::open succeeds")),
        None,
        None,
    )
    .expect("the generalized body must run the second production shape");
    assert_eq!(curve.len(), 2, "one point per eval: iterations 0 and 5");
    assert!(
        curve.iter().all(|point| point.is_finite()),
        "second-shape curve must stay finite: {curve:?}"
    );
    assert_eq!(
        saved,
        [
            "policy.safetensors",
            "policy_state.bpk",
            "policy_optim.bpk",
            "critic_state.bpk",
            "critic_optim.bpk",
            "target_q.safetensors",
            "sac_state.json",
        ],
        "the whole learner must be saved for every shape"
    );

    let eval = wedge::eval_sac_resident_continuous_admitted::<WgpuResidentMountainCarContinuous>(
        &config,
        &dir.path().join("policy.safetensors"),
        32,
        None,
    )
    .expect("the generalized eval must reload and run the second shape");
    assert!(
        !eval.is_empty() && eval.iter().all(|value| value.is_finite()),
        "second-shape eval returns must be non-empty and finite: {eval:?}"
    );

    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("sac", "mountaincarcontinuous", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser shape test owns the resident session lease");
    let browser = pollster::block_on(wedge::train_sac_resident_continuous_browser_admitted::<
        WgpuResidentMountainCarContinuous,
    >(
        &config,
        num_envs,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))
    .expect("the browser adapter must run the second production shape too");
    exec::assert_test_browser_measurements(&measurement_events, &reporter, browser.len(), 1, &[]);
    assert_eq!(
        curve.len(),
        browser.len(),
        "second-shape browser curve length must match the native adapter"
    );
    let curve_pairs = curve.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        assert_eq!(
            a, b,
            "second-shape browser curve diverges from native at iteration {i}: \
                 native={a} browser={b}"
        );
    }
}

/// Feed one collected step's `terminated` device flag (one lane) to `episodes` and read the
/// derived TD `done` back to the host. `_first` is carried only so the tables below can SHOW
/// where the autoreset rows are; the derivation uses only `terminated`.
fn done_row(
    episodes: &mut ContinuousEpisodes,
    terminated: f32,
    _first: f32,
    device: &Device,
) -> f32 {
    let terminated = Tensor::<1>::from_floats([terminated], device);
    episodes
        .done(terminated)
        .into_data()
        .try_to_vec::<f32>()
        .expect("done export")[0]
}

/// The continuous resident envs report their TIME LIMIT on the `truncated` channel, so a capped
/// step reaches the collector with `terminated == 0` and must reach the replay with `done == 0`
/// — and so must the fabricated autoreset row that follows it, which is where the convention
/// this replaced, `clamp(terminated + first, 0, 1)`, still gets it wrong: on Pendulum (whose
/// every boundary is the 200-step cap) that rule marked every 201st transition done, collapsing
/// its critic target to `y = r` and training `Q → 0` at an ordinary in-distribution state. A
/// REAL terminal (and ITS autoreset row) must still zero the bootstrap.
#[test]
fn continuous_done_bootstraps_through_a_time_limit_truncation() {
    let _ready = ready();
    let dev = backend::device();

    // Pendulum-shaped lane: the cap at step 3 arrives on `truncated`, so `terminated` is 0
    // throughout, and the kernel resets on the FOLLOWING step (`first = 1`, reward 0, fresh
    // init obs). Nothing here is a real terminal, so nothing here may be done.
    let mut episodes = ContinuousEpisodes::new(1, &dev);
    let capped = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 1.0), (0.0, 0.0)];
    let done: Vec<f32> = capped
        .iter()
        .map(|(t, f)| done_row(&mut episodes, *t, *f, &dev))
        .collect();
    assert_eq!(
        done,
        vec![0.0; 5],
        "a time-limit truncation and the autoreset row after it must keep their TD bootstrap \
             (the replaced `clamp(terminated + first, 0, 1)` rule marked step 4 done)"
    );

    // MountainCarContinuous-shaped lane: a REAL goal terminal. It — and the autoreset row that
    // follows it, which correctly teaches Q(terminal) = 0 — stays done.
    let mut episodes = ContinuousEpisodes::new(1, &dev);
    let terminal = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)];
    let done: Vec<f32> = terminal
        .iter()
        .map(|(t, f)| done_row(&mut episodes, *t, *f, &dev))
        .collect();
    assert_eq!(
        done,
        vec![0.0, 1.0, 1.0, 0.0],
        "a REAL terminal (and its autoreset row) must still zero the TD bootstrap"
    );
}

/// The derivation must be WIRED INTO the collectors, not merely available. The test above pins
/// it; a collect block that reverted to the raw `clamp(terminated + first, 0, 1)` rule would just
/// stop calling [`ContinuousEpisodes::done`] and still pass it — and the sync/browser parity locks
/// compare the two collect blocks against EACH OTHER, so they would regress together.
///
/// So drive TWO REAL resident runs with ONE lane and read [`DONE_PROBE`], which keeps the LAST
/// call's inputs and output. `env.reset()` consumes the all-lanes autoreset, so loop iteration
/// `i` is the kernel's step `sc = i + 1`:
///
/// * `iterations == cap` ends ON the capped step. Premise: Pendulum has no terminal state, so
///   the collector is handed `terminated == 0` there (its cap rides `truncated`), and the stored
///   `done` must be 0.
/// * `iterations == cap + 1` ends on the fabricated AUTORESET row that follows the cap, where
///   `first == 1` (pinned launch-by-launch by
///   `the_device_truncation_channel_matches_the_host_step_mirror`). This is the
///   discriminating case: the raw rule scores it done, and the collector must not — a
///   truncation's successor is an ordinary bootstrapping row.
///
/// `warmup_steps` above the whole run keeps the test in pure collection, so no replay updates run;
/// `eval_every: 0` skips greedy evaluation.
#[test]
fn the_continuous_collector_routes_its_done_through_the_device_truncation_channel()
-> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = ready();
    let cap = WgpuResidentPendulum::MAX_EPISODE_STEPS;
    let host = |t: Tensor<1>| t.into_data().try_to_vec::<f32>().expect("probe export");
    let run = |iterations: usize| -> crate::Result<DoneProbe> {
        let config = SacConfig {
            seed: 13,
            hidden: 16,
            iterations,
            replay_cap: cap + 1,
            batch_size: 8,
            warmup_steps: 100_000, // collection only — above this bounded test run
            eval_every: 0,         // no greedy-eval rollouts (they run their own envs)
            ..SacConfig::default()
        };
        DONE_PROBE.with(|probe| *probe.borrow_mut() = None);
        wedge::train_sac_resident_continuous::<WgpuResidentPendulum>(&config, 1)?;
        DONE_PROBE.with(|probe| {
            probe.borrow().clone().ok_or_else(|| {
                crate::OniroError::Component(
                    "the collector must derive its TD `done` through ContinuousEpisodes::done"
                        .into(),
                )
            })
        })
    };

    // The capped step itself.
    let DoneProbe {
        calls,
        terminated,
        done,
    } = run(cap)?;
    assert_eq!(
        calls, cap,
        "the collector must derive a `done` for every collected step"
    );
    assert_eq!(
        host(terminated),
        vec![0.0],
        "premise: step {cap} is the kernel's capped step, a TRUNCATION — resident Pendulum has \
             no terminal state, so `terminated` is 0 there"
    );
    assert_eq!(
        host(done),
        vec![0.0],
        "the capped step must keep its TD bootstrap"
    );

    // The autoreset row that follows it — where the raw `clamp(terminated + first, 0, 1)` rule
    // would score a `done`.
    let DoneProbe {
        calls,
        terminated,
        done,
    } = run(cap + 1)?;
    assert_eq!(calls, cap + 1, "one `done` per collected step");
    assert_eq!(
        host(terminated),
        vec![0.0],
        "premise: the autoreset row is not itself a terminal"
    );
    assert_eq!(
        host(done),
        vec![0.0],
        "the row after a TRUNCATION is an ordinary bootstrapping transition, not a `done` (the \
             raw `clamp(terminated + first, 0, 1)` rule marks it done)"
    );
    Ok(())
}

/// Both resident SAC arms must checkpoint the whole LEARNER, not just the actor: SAC's actor loss
/// is backprop THROUGH Q, so a resume that hands a restored actor a freshly-initialised critic
/// optimises it toward a random value function, and a `log_alpha` snapping back to `init_alpha`
/// re-tunes a temperature the whole run spent settling. Three checks per arm: the critic artefacts
/// are WRITTEN; a resume really consumes them (the re-saved `log_alpha` is the TUNED one, with a
/// cold run as the contrast so it cannot pass by accident); and deleting one makes the resume FAIL
/// rather than silently cold-starting that piece — the discipline `tests/wedge_run.rs` already
/// pins for `policy_optim.bpk`. Tiny configs: this is the IO contract, not a solve.
#[test]
fn resident_sac_checkpoints_and_resumes_the_critic_and_temperature() {
    const CRITIC_ARTEFACTS: [&str; 4] = [
        "critic_state.bpk",
        "critic_optim.bpk",
        "target_q.safetensors",
        "sac_state.json",
    ];
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let _ready = ready();
    // n=4, batch 8: the ring fills at iteration 2 and warmup ends at iteration 4, so
    // iterations 4..8 run real updates — enough to move `log_alpha` off `ln(init_alpha)`.
    let config = SacConfig {
        seed: 9,
        hidden: 16,
        iterations: 8,
        replay_cap: 64,
        batch_size: 8,
        warmup_steps: 16,
        eval_every: 0,
        ..SacConfig::default()
    };
    // The frozen twin: one iteration, no update can run, so whatever it re-saves is what it LOADED.
    let frozen = SacConfig {
        iterations: 1,
        warmup_steps: 100_000,
        ..config
    };
    let cold_alpha = config.init_alpha.max(1e-4).ln();

    let tmp = tempfile::tempdir().expect("tempdir");
    for arm in ["discrete", "continuous"] {
        // `run_*` takes the CHECKPOINT dir but resumes from the RUN dir (it appends
        // `checkpoints`), so give each of the three runs its own run dir.
        let run = |name: &str| tmp.path().join(arm).join(name);
        let ck = |name: &str| run(name).join("checkpoints");
        for name in ["a", "b", "c"] {
            fs::create_dir_all(ck(name)).expect("checkpoint dir");
        }
        let train = |cfg: &SacConfig, out: PathBuf, from: Option<&Path>| match arm {
            "discrete" => super::run_sac_resident(cfg, 4, &out, from),
            _ => wedge::run_sac_resident_continuous::<WgpuResidentPendulum>(cfg, 4, &out, from),
        };

        let ResidentRun {
            checkpoints: saved, ..
        } = train(&config, ck("a"), None).expect("train + checkpoint");
        for f in CRITIC_ARTEFACTS {
            assert!(
                saved.contains(&f.to_string()) && ck("a").join(f).is_file(),
                "resident {arm} SAC must checkpoint {f} — without it a resume cold-starts the learner"
            );
        }
        let tuned = sac_continuous::load_scalars(&ck("a").join("sac_state.json"))
            .expect("saved scalars")
            .log_alpha;
        assert_ne!(
            tuned, cold_alpha,
            "premise: {arm} training must move the temperature off init_alpha"
        );

        train(&frozen, ck("b"), Some(&run("a"))).expect("a full checkpoint must resume");
        assert_eq!(
            sac_continuous::load_scalars(&ck("b").join("sac_state.json"))
                .expect("resumed scalars")
                .log_alpha,
            tuned,
            "resident {arm} resume must continue from the TUNED temperature, not init_alpha"
        );
        train(&frozen, ck("c"), None).expect("cold run");
        assert_eq!(
            sac_continuous::load_scalars(&ck("c").join("sac_state.json"))
                .expect("cold scalars")
                .log_alpha,
            cold_alpha,
            "contrast: a COLD {arm} run starts from ln(init_alpha), so the check above is real"
        );

        fs::remove_file(ck("a").join("critic_optim.bpk")).expect("drop the moments");
        assert!(
            train(&frozen, ck("b"), Some(&run("a"))).is_err(),
            "resident {arm} full-state resume must REQUIRE the critic's Adam moments"
        );
    }
}

/// An invalid resident config must be REPORTED, not panicked on: the continuous impl is
/// `Result`-typed and its caller chain (`wedge_algo::sac_train_resident_continuous` →
/// `Algo::train` → the CLI) turns the `InvalidConfig` into a clean non-zero exit, exactly as the
/// discrete twin already did with `?`. The guard runs BEFORE any device work, so this needs no
/// GPU adapter — which is also the point: a rejected config never brings one up.
#[test]
fn resident_continuous_reports_an_invalid_config_instead_of_panicking() {
    // These entries acquire the runtime lease BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    // The corner `validate_resident` exists for: raw replay_cap 100 >= batch_size 90 (the base
    // `validate` passes), but floored to a multiple of num_envs 70 it is 70 < 90, so the ring
    // could never fill a batch and every update would be silently skipped.
    let config = SacConfig {
        replay_cap: 100,
        batch_size: 90,
        ..SacConfig::default()
    };
    let err = wedge::run_sac_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config, 70, None, None, None,
    )
    .expect_err("a floored replay_cap below batch_size must be an Err, not a panic");
    assert!(
        matches!(err, crate::OniroError::InvalidConfig(_)),
        "expected a descriptive InvalidConfig, got {err:?}"
    );
}

#[test]
fn direct_resident_sac_wrappers_report_invalid_config_without_device_work() {
    // These entries acquire the runtime lease BEFORE validating, so a concurrent
    // lease holder yields `Busy` where this asserts `InvalidConfig`. Serialise on the
    // process-wide lease, exactly as `wedge::reinforce`'s tests already do.
    let _guard = crate::test_rng_guard();
    let config = SacConfig {
        iterations: 0,
        ..SacConfig::default()
    };
    let discrete = super::train_sac_resident(&config, 1)
        .expect_err("invalid resident SAC config must be returned");
    assert!(matches!(discrete, crate::OniroError::InvalidConfig(_)));

    let continuous = wedge::train_sac_resident_continuous::<WgpuResidentPendulum>(&config, 1)
        .expect_err("invalid resident continuous SAC config must be returned");
    assert!(matches!(continuous, crate::OniroError::InvalidConfig(_)));
}

/// A `WebGpuReady` for the admission test below WITHOUT initialising wgpu: every entry it calls
/// is refused before it touches `device()`, and the token is a proof marker the body never
/// dereferences, so building one by hand keeps that test host-only (and avoids racing
/// [`ready`]'s one-shot init). Do NOT copy this into a test that actually trains.
#[must_use]
fn unchecked_ready() -> WebGpuReady {
    WebGpuReady {
        adapter_name: "no device (admission test)".to_string(),
        is_software: false,
        max_buffer_size: u64::MAX,
        max_storage_buffer_binding_size: u64::MAX,
    }
}

/// A held family context refuses every direct resident SAC entry with `Busy` before
/// validation or device access.
#[test]
fn resident_direct_entries_enter_through_the_runtime_context() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let config = SacConfig::default();
    let context = loop {
        match RuntimeContext::for_family_training(config.seed) {
            Ok(context) => break context,
            Err(crate::OniroError::Busy) => {
                // Tolerate a transient hold by a fail-fast lib test that does not take
                // `test_rng_guard` (see `crate::runtime::context::tests`).
                thread::sleep(Duration::from_millis(1));
            }
            Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
        }
    };

    let busy = super::train_sac_resident(&config, 4)
        .expect_err("a held context must refuse a second direct run");
    assert!(matches!(busy, crate::OniroError::Busy));
    assert_eq!(
        busy.to_string(),
        "oniro runtime is busy",
        "busy semantics (including the message) must not change"
    );
    assert!(matches!(
        super::run_sac_resident(&config, 4, Path::new("no-such-ckpt-dir"), None),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        super::eval_sac_resident(&config, Path::new("no-such-policy"), 16),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::train_sac_resident_continuous::<WgpuResidentPendulum>(&config, 4),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::run_sac_resident_continuous::<WgpuResidentPendulum>(
            &config,
            4,
            Path::new("no-such-ckpt-dir"),
            None
        ),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::eval_sac_resident_continuous::<WgpuResidentPendulum>(
            &config,
            Path::new("no-such-policy"),
            16
        ),
        Err(crate::OniroError::Busy)
    ));

    // The two async browser entries hold the context across the await.
    let ready = unchecked_ready();
    let browser_busy = pollster::block_on(super::train_sac_resident_browser(
        &config,
        4,
        &ready,
        |_it, _return, _obs| {},
        || false,
    ))
    .expect_err("a held context must refuse the direct browser entry");
    assert!(matches!(browser_busy, crate::OniroError::Busy));
    assert!(matches!(
        pollster::block_on(wedge::train_sac_resident_continuous_browser::<
            WgpuResidentPendulum,
        >(
            &config, 4, &ready, |_it, _return, _obs| {}, || false,
        )),
        Err(crate::OniroError::Busy)
    ));
    assert!(
        matches!(
            crate::try_acquire_runtime_lease().map(|_| ()),
            Err(crate::OniroError::Busy)
        ),
        "the public runtime-lease seam must see the family context's hold — one guard, not two"
    );
    drop(context);
}

/// Independently trained native and browser adapters must produce the same curve.
/// This pins that browser hooks and the observation snapshot do not perturb training.
#[test]
fn sac_resident_browser_matches_native() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let num_envs = 16;
    let config = SacConfig {
        seed: 5,
        hidden: 32,
        iterations: 40,
        replay_cap: 512,
        batch_size: 32,
        warmup_steps: 64,
        updates_per_iter: 2,
        eval_every: 8,
        ..SacConfig::default()
    };
    // Bring the wgpu device up the graceful async way BEFORE either trainer touches it (shared
    // once-per-process; see `ready`). The `WebGpuReady` token proves the async init ran.
    let ready = ready();
    let native = super::train_sac_resident(&config, num_envs)?;
    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("sac", "cartpole", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser parity test owns the resident session lease");
    let browser = pollster::block_on(super::train_sac_resident_browser_admitted(
        &config,
        num_envs,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))?;
    exec::assert_test_browser_measurements(&measurement_events, &reporter, browser.len(), 1, &[]);
    assert_eq!(
        native.len(),
        browser.len(),
        "async curve length must match the native trainer"
    );
    let curve_pairs = native.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        assert_eq!(
            a, b,
            "sac async browser curve diverges from native at iteration {i}: native={a} browser={b}"
        );
    }
    Ok(())
}

/// Independently trained native and browser adapters must produce the same continuous curve.
/// This pins that hooks and awaited reads preserve device and RNG state.
#[test]
fn sac_resident_continuous_browser_matches_native() -> crate::Result<()> {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let num_envs = 16;
    let config = SacConfig {
        seed: 3,
        hidden: 32,
        reward_scale: 0.1,
        iterations: 40,
        replay_cap: 512,
        batch_size: 32,
        warmup_steps: 64,
        updates_per_iter: 2,
        alpha_lr: 1e-4,
        eval_every: 8,
        ..SacConfig::default()
    };
    let ready = ready();
    let native = wedge::train_sac_resident_continuous::<WgpuResidentPendulum>(&config, num_envs)?;
    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("sac", "pendulum", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser parity test owns the resident session lease");
    let browser = pollster::block_on(wedge::train_sac_resident_continuous_browser_admitted::<
        WgpuResidentPendulum,
    >(
        &config,
        num_envs,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))?;
    exec::assert_test_browser_measurements(&measurement_events, &reporter, browser.len(), 1, &[]);
    assert_eq!(
        native.len(),
        browser.len(),
        "async curve length must match the native trainer"
    );
    let curve_pairs = native.iter().zip(browser.iter()).enumerate();
    for (i, (a, b)) in curve_pairs {
        assert_eq!(
            a, b,
            "continuous sac async browser curve diverges from native at iteration {i}: native={a} browser={b}"
        );
    }
    Ok(())
}

/// 130 Pendulum steps stay below its 200-step episode cap, so no autoreset action is
/// discarded and every one of the 256 lanes contributes exactly one decision per step.
#[test]
fn a_measured_continuous_sac_eval_records_every_executed_decision() {
    let _guard = crate::test_rng_guard();
    let config = SacConfig {
        seed: 82,
        hidden: 16,
        iterations: 1,
        replay_cap: 64,
        batch_size: 8,
        warmup_steps: 64,
        updates_per_iter: 1,
        eval_every: 2,
        ..SacConfig::default()
    };
    let dir = tempfile::tempdir().expect("checkpoint tempdir");
    wedge::run_sac_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config,
        8,
        Some(&WriteDirectory::open(dir.path(), "fixture").expect("WriteDirectory::open succeeds")),
        None,
        None,
    )
    .expect("create continuous SAC eval fixture");

    let (n, steps) = (256usize, 130usize);
    assert!(steps > super::super::MEASURED_READ_STEPS);
    assert!(steps < WgpuResidentPendulum::MAX_EPISODE_STEPS);
    let path = dir.path().join("policy.safetensors");
    let plain = wedge::eval_sac_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config, &path, steps, None,
    )
    .expect("plain continuous SAC eval");
    let mut events = Vec::new();
    let measured = wedge::eval_sac_resident_continuous_admitted::<WgpuResidentPendulum>(
        &config,
        &path,
        steps,
        Some(&mut events),
    )
    .expect("measured continuous SAC eval");
    assert_eq!(plain, measured, "measurement must preserve eval returns");
    assert_eq!(plain.len(), n, "no lane resets inside the window");
    wedge::assert_one_episode_per_lane(&events, &plain, steps);
    let values = events[0].values();
    assert_eq!(values["version"], 1.0);
    assert_eq!(
        values["decisions"],
        (n * steps) as f64,
        "every lane step is one recorded decision: {values:?}"
    );
}

/// `greedy_resident_action` scales and shifts `tanh(mean)` per dimension on asymmetric bounds.
#[test]
fn greedy_resident_action_scales_and_shifts_non_uniform_asymmetric_bounds() {
    let _guard = crate::test_rng_guard();
    let _ready = ready();
    let dev = backend::device();
    let (low, high) = ([0.0f32, -2.0], [2.0f32, 4.0]);
    let raw = [1.0f32, -1.0, 0.5, 0.25];
    let mean = Tensor::<2>::from_data(TensorData::new(raw.to_vec(), [2, 2]), &dev);
    let out = super::continuous::greedy_resident_action(mean, &low, &high, 2);
    assert_eq!(
        out.dims(),
        [4],
        "flattened greedy action must have [n * act_dim] length"
    );
    let values = out
        .into_data()
        .try_to_vec::<f32>()
        .expect("greedy action data must be f32");
    let pairs = values.iter().zip(raw.iter()).enumerate();
    for (i, (&actual, &raw_i)) in pairs {
        let dim = i % 2;
        let expected = 0.5 * (low[dim] + high[dim]) + 0.5 * (high[dim] - low[dim]) * raw_i.tanh();
        assert!(
            (actual - expected).abs() < 1e-5,
            "element {i} mismatch: actual={actual}, expected={expected}"
        );
    }
}

/// Leaving `target_entropy` unset in resident continuous SAC defaults to `-ACT_DIM`.
#[test]
fn resident_continuous_sac_default_target_entropy_equals_negative_action_dim() -> crate::Result<()>
{
    let _guard = crate::test_rng_guard();
    let _ready = ready();
    let tmp = tempfile::tempdir().expect("tempdir");
    let run_with_target = |label: &str, target_entropy: Option<f32>| -> crate::Result<f32> {
        let ck = tmp.path().join(label);
        fs::create_dir_all(&ck).expect("checkpoint dir");
        let cfg = SacConfig {
            seed: 9,
            hidden: 16,
            iterations: 8,
            replay_cap: 64,
            batch_size: 8,
            warmup_steps: 16,
            eval_every: 0,
            target_entropy,
            ..SacConfig::default()
        };
        wedge::run_sac_resident_continuous::<WgpuResidentPointMass>(&cfg, 4, &ck, None)?;
        Ok(sac_continuous::load_scalars(&ck.join("sac_state.json"))?.log_alpha)
    };
    // PointMass has two action dimensions, so a default hardcoded to -1 would differ from -ACT_DIM.
    assert_eq!(
        WgpuResidentPointMass::ACT_DIM,
        2,
        "the test needs a multi-dim action space"
    );
    let act_dim = WgpuResidentPointMass::ACT_DIM as f32;
    let default_log_alpha = run_with_target("default_ent", None)?;
    let neg_dim_log_alpha = run_with_target("neg_dim", Some(-act_dim))?;
    let pos_dim_log_alpha = run_with_target("pos_dim", Some(act_dim))?;
    assert!(
        (default_log_alpha - neg_dim_log_alpha).abs() < 1e-6,
        "default target_entropy must match -ACT_DIM: default={default_log_alpha}, neg_dim={neg_dim_log_alpha}"
    );
    assert_ne!(
        default_log_alpha, pos_dim_log_alpha,
        "default target_entropy must differ from +ACT_DIM: default={default_log_alpha}, pos_dim={pos_dim_log_alpha}"
    );
    Ok(())
}

/// Both discrete and continuous resident SAC switch from random warmup to policy actions once `warmup_steps` elapses.
#[test]
fn resident_sac_warmup_transitions_to_policy_after_warmup_steps() -> crate::Result<()> {
    let _guard = crate::test_rng_guard();
    let _ready = ready();
    let make_config = |warmup_steps: usize| SacConfig {
        seed: 11,
        hidden: 16,
        iterations: 16,
        replay_cap: 128,
        batch_size: 128,
        warmup_steps,
        eval_every: 16,
        ..SacConfig::default()
    };
    let short_cfg = make_config(16);
    let long_cfg = make_config(200);

    let mut discrete_short_events = Vec::new();
    let mut discrete_long_events = Vec::new();
    super::run_sac_resident_admitted_on::<WgpuResidentCartPole>(
        &short_cfg,
        4,
        None,
        None,
        Some(&mut discrete_short_events),
    )?;
    super::run_sac_resident_admitted_on::<WgpuResidentCartPole>(
        &long_cfg,
        4,
        None,
        None,
        Some(&mut discrete_long_events),
    )?;
    assert_eq!(
        discrete_short_events.len(),
        2,
        "eval_due(16, _, 16) closes intervals at iterations 0 and 15"
    );
    assert_eq!(
        discrete_long_events.len(),
        2,
        "eval_due(16, _, 16) closes intervals at iterations 0 and 15"
    );
    assert_ne!(
        discrete_short_events[1].values(),
        discrete_long_events[1].values(),
        "discrete SAC post-warmup interval must differ from extended random warmup"
    );

    let mut cont_short_events = Vec::new();
    let mut cont_long_events = Vec::new();
    wedge::run_sac_resident_continuous_admitted::<WgpuResidentPendulum>(
        &short_cfg,
        4,
        None,
        None,
        Some(&mut cont_short_events),
    )?;
    wedge::run_sac_resident_continuous_admitted::<WgpuResidentPendulum>(
        &long_cfg,
        4,
        None,
        None,
        Some(&mut cont_long_events),
    )?;
    assert_eq!(
        cont_short_events.len(),
        2,
        "eval_due(16, _, 16) closes intervals at iterations 0 and 15"
    );
    assert_eq!(
        cont_long_events.len(),
        2,
        "eval_due(16, _, 16) closes intervals at iterations 0 and 15"
    );
    assert_ne!(
        cont_short_events[1].values(),
        cont_long_events[1].values(),
        "continuous SAC post-warmup interval must differ from extended random warmup"
    );
    Ok(())
}

/// Continuous SAC warmup scales unit-uniform draws to each dimension's span on non-uniform action boxes.
#[test]
fn resident_continuous_sac_warmup_scales_non_uniform_action_spans() -> crate::Result<()> {
    let _guard = crate::test_rng_guard();
    let _ready = ready();
    let cfg = SacConfig {
        seed: 7,
        hidden: 16,
        iterations: 4,
        replay_cap: 64,
        batch_size: 8,
        warmup_steps: 64,
        eval_every: 4,
        ..SacConfig::default()
    };
    let mut events = Vec::new();
    wedge::run_sac_resident_continuous_admitted::<WgpuResidentPointMass>(
        &cfg,
        8,
        None,
        None,
        Some(&mut events),
    )?;
    assert_eq!(
        events.len(),
        2,
        "eval_due(4, _, 4) closes intervals at iterations 0 and 3"
    );
    let dim1_diff = events[1].values()["dimension.1.mean_abs_first_difference"];
    assert!(
        dim1_diff > 0.5,
        "dimension 1 warmup action span [-2, 2] must yield mean_abs_first_difference > 0.5, got {dim1_diff}"
    );
    Ok(())
}
