use super::{
    FailingStepCartPole, SnapshotFailCartPole, SnapshotFailureScope, SnapshotFailureState,
    StepFailureScope,
};
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::wedge;
use crate::wedge::reinforce::tests::{SNAPSHOT_FAILURE_STATE, STEP_FAILURE_MARKERS};
use crate::wedge::reinforce::{
    self, ActionMeasurements, ExecMode, IterationHooks, ResidentDiscreteExt,
};
use crate::wedge::{ResidentConfig, ResidentRun, exec};
use cubecl::future;
use cubecl::wgpu::WgpuDevice;
use gymnasium::CubeClWgpuBuffer;
use gymnasium::envs::{ResidentDiscreteEnv, WgpuResidentCartPole};
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, mpsc};
use std::time::Duration;
use std::{fs, thread};

struct MeasurementReporter {
    slot: Option<ActionMeasurements>,
    sender: SyncSender<bool>,
}

impl Deref for MeasurementReporter {
    type Target = Option<ActionMeasurements>;

    fn deref(&self) -> &Self::Target {
        &self.slot
    }
}

impl DerefMut for MeasurementReporter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slot
    }
}

impl Drop for MeasurementReporter {
    fn drop(&mut self) {
        let _ = self.sender.send(self.slot.is_none());
    }
}

#[test]
fn resident_action_grid_records_the_time_major_executed_labels() {
    let mut measurements =
        ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
    let actions = [vec![0], vec![1]];
    let firsts = [vec![0], vec![0]];
    wedge::record_resident_discrete_action_grid(
        "REINFORCE",
        &mut measurements,
        &actions,
        &firsts,
        2,
        1,
        2,
    )
    .expect("record_resident_discrete_action_grid succeeds");
    let actions = [vec![0], vec![1]];
    let firsts = [vec![0], vec![0]];

    // The owner's open lane window spans this second rollout boundary.
    wedge::record_resident_discrete_action_grid(
        "REINFORCE",
        &mut measurements,
        &actions,
        &firsts,
        2,
        1,
        2,
    )
    .expect("record_resident_discrete_action_grid succeeds");
    let event = measurements.finish(0).expect("finish succeeds");
    let values = event.values();

    assert_eq!(values["decisions"], 4.0);
    assert_eq!(values["windows"], 1.0);
    assert_eq!(values["first_differences"], 3.0);
    assert_eq!(values["mean_abs_first_difference"], 1.0);
    assert_eq!(values["third_differences"], 1.0);
    assert_eq!(values["mean_abs_third_difference"], 4.0);
    assert!((values["spectral_sm"] - 1.0 / 6.0).abs() < 1e-12);
}

#[test]
fn resident_action_grid_keeps_lanes_and_next_step_resets_separate() {
    let mut measurements =
        ActionMeasurements::try_new(2, None).expect("ActionMeasurements::try_new succeeds");
    let actions = [vec![0, 1], vec![1, 0], vec![1, 1], vec![0, 0]];
    let firsts = [vec![0, 0], vec![1, 0], vec![0, 1], vec![1, 1]];

    wedge::record_resident_discrete_action_grid(
        "REINFORCE",
        &mut measurements,
        &actions,
        &firsts,
        4,
        2,
        2,
    )
    .expect("record_resident_discrete_action_grid succeeds");
    let event = measurements.finish(0).expect("finish succeeds");
    let values = event.values();

    assert_eq!(values["decisions"], 4.0);
    assert_eq!(values["windows"], 3.0);
    assert_eq!(values["spectral_decisions"], 2.0);
    assert_eq!(values["first_differences"], 1.0);
    assert_eq!(values["mean_abs_first_difference"], 1.0);
    assert_eq!(values["third_differences"], 0.0);
}

#[test]
fn resident_action_grid_cuts_full_windows_and_retains_the_tail() {
    let mut measurements =
        ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
    let full_rollout = (0..255).map(|index| vec![index % 2]).collect::<Vec<_>>();
    let full_firsts = vec![vec![0]; full_rollout.len()];
    wedge::record_resident_discrete_action_grid(
        "REINFORCE",
        &mut measurements,
        &full_rollout,
        &full_firsts,
        full_rollout.len(),
        1,
        2,
    )
    .expect("record_resident_discrete_action_grid succeeds");
    let tail_actions = [vec![1], vec![0]];
    let tail_firsts = [vec![0], vec![0]];
    wedge::record_resident_discrete_action_grid(
        "REINFORCE",
        &mut measurements,
        &tail_actions,
        &tail_firsts,
        2,
        1,
        2,
    )
    .expect("record_resident_discrete_action_grid succeeds");
    let event = measurements.finish(0).expect("finish succeeds");
    let values = event.values();

    assert_eq!(values["windows"], 2.0);
    assert_eq!(values["decisions"], 257.0);
    assert_eq!(values["spectral_decisions"], 256.0);
    assert_eq!(values["first_differences"], 255.0);
    assert_eq!(values["mean_abs_first_difference"], 1.0);
    assert_eq!(values["third_differences"], 253.0);
    assert_eq!(values["mean_abs_third_difference"], 4.0);
}

#[test]
fn resident_action_grid_validates_before_mutating_owner_history() {
    for (actions, firsts, rollout_steps) in [
        (vec![vec![1], vec![3]], vec![vec![1], vec![0]], 2),
        (vec![vec![1], vec![0]], vec![vec![1], vec![2]], 2),
        (vec![vec![1], vec![]], vec![vec![1], vec![0]], 2),
        (vec![vec![1]], vec![vec![1], vec![0]], 2),
    ] {
        let mut measurements =
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
        wedge::record_resident_discrete_action_grid(
            "REINFORCE",
            &mut measurements,
            &[vec![0]],
            &[vec![0]],
            1,
            1,
            2,
        )
        .expect("record_resident_discrete_action_grid succeeds");

        assert!(
            wedge::record_resident_discrete_action_grid(
                "REINFORCE",
                &mut measurements,
                &actions,
                &firsts,
                rollout_steps,
                1,
                2,
            )
            .is_err()
        );

        wedge::record_resident_discrete_action_grid(
            "REINFORCE",
            &mut measurements,
            &[vec![1]],
            &[vec![0]],
            1,
            1,
            2,
        )
        .expect("record_resident_discrete_action_grid succeeds");
        let event = measurements.finish(0).expect("finish succeeds");
        let values = event.values();
        assert_eq!(values["windows"], 1.0);
        assert_eq!(values["decisions"], 2.0);
        assert_eq!(values["first_differences"], 1.0);
        assert_eq!(values["mean_abs_first_difference"], 1.0);
    }
}

#[test]
fn an_unpolled_resident_body_leaves_the_measurement_owner_in_its_slot() {
    let config = ResidentConfig::default();
    let mut measurement_slot = Some(
        ActionMeasurements::try_new(config.num_envs, None)
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let future = reinforce::reinforce_resident_body::<WgpuResidentCartPole>(
        &config,
        None,
        None,
        ExecMode::Native,
        IterationHooks::native(),
        &mut measurement_slot,
    );

    drop(future);
    assert!(measurement_slot.is_some());
}

#[test]
fn an_entered_resident_body_discards_owner_on_pre_device_lane_validation_error() {
    let config = ResidentConfig {
        num_envs: 2,
        ..Default::default()
    };
    let mut measurement_slot =
        Some(ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"));

    let error = pollster::block_on(reinforce::reinforce_resident_body::<WgpuResidentCartPole>(
        &config,
        None,
        None,
        ExecMode::Native,
        IterationHooks::native(),
        &mut measurement_slot,
    ))
    .expect_err("the undersized private owner must fail before device initialization");

    assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
    assert!(
        error
            .to_string()
            .contains("lane index outside the collection")
    );
    assert!(measurement_slot.is_none());
}

#[test]
fn an_entered_resident_body_discards_owner_on_config_validation_error() {
    let config = ResidentConfig {
        iterations: 0,
        ..Default::default()
    };
    let mut measurement_slot = Some(
        ActionMeasurements::try_new(config.num_envs, None)
            .expect("ActionMeasurements::try_new succeeds"),
    );

    let error = pollster::block_on(reinforce::reinforce_resident_body::<WgpuResidentCartPole>(
        &config,
        None,
        None,
        ExecMode::Native,
        IterationHooks::native(),
        &mut measurement_slot,
    ))
    .expect_err("config validation must run after owner transfer");

    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
    assert!(measurement_slot.is_none());
}

#[test]
fn native_typed_step_error_discards_measurement_owner_after_collection_starts() {
    let _guard = crate::test_rng_guard();
    let config = ResidentConfig {
        iterations: 2,
        num_envs: 2,
        rollout_steps: 3,
        hidden: 8,
        update: false,
        ..Default::default()
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));
    STEP_FAILURE_MARKERS.with(|slot| {
        assert!(
            slot.borrow_mut()
                .replace((calls.clone(), completed.clone()))
                .is_none()
        );
    });
    let _step_failure_scope = StepFailureScope;
    let mut measurement_slot = Some(
        ActionMeasurements::try_new(config.num_envs, None)
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let hooks = IterationHooks {
        on_iteration: None,
        should_stop: None,
        tick: false,
        measurement_events: None,
        measurement_callback: None,
        pending_measurement: None,
    };
    let error = future::block_on(reinforce::reinforce_resident_body::<FailingStepCartPole>(
        &config,
        None,
        None,
        ExecMode::Native,
        hooks,
        &mut measurement_slot,
    ))
    .expect_err("the deliberate second step error must fail collection");

    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(completed.load(Ordering::SeqCst), 1);
    assert_eq!(error.phase(), Some(crate::TrainerPhase::Collect));
    assert!(
        error
            .to_string()
            .contains("typed resident step failure sentinel")
    );
    assert!(measurement_slot.is_none());
}

#[test]
fn browser_snapshot_read_error_preserves_phase_and_discards_measurement_owner() {
    let _guard = crate::test_rng_guard();
    let config = ResidentConfig {
        iterations: 1,
        num_envs: 2,
        rollout_steps: 2,
        hidden: 8,
        update: false,
        ..Default::default()
    };
    let state = Arc::new(SnapshotFailureState {
        reads: AtomicUsize::new(0),
        completed_steps: AtomicUsize::new(0),
        fail_on_read: config.rollout_steps + 1,
    });
    SNAPSHOT_FAILURE_STATE.with(|slot| {
        assert!(slot.borrow_mut().replace(state.clone()).is_none());
    });
    let _snapshot_failure_scope = SnapshotFailureScope;
    let callback_count = Arc::new(AtomicUsize::new(0));
    let mut on_iteration = {
        let callback_count = callback_count.clone();
        move |_iteration, _point, _snapshot: &[f32]| {
            callback_count.fetch_add(1, Ordering::SeqCst);
        }
    };
    let hooks = IterationHooks {
        on_iteration: Some(&mut on_iteration),
        should_stop: None,
        tick: false,
        measurement_events: None,
        measurement_callback: None,
        pending_measurement: None,
    };
    let mut measurement_slot = Some(
        ActionMeasurements::try_new(config.num_envs, None)
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let error = future::block_on(reinforce::reinforce_resident_body::<SnapshotFailCartPole>(
        &config,
        None,
        None,
        ExecMode::Browser,
        hooks,
        &mut measurement_slot,
    ))
    .expect_err("the post-rollout snapshot read must fail");

    assert_eq!(
        state.completed_steps.load(Ordering::SeqCst),
        config.rollout_steps,
        "all rollout steps must complete before the snapshot failure"
    );
    assert_eq!(
        state.reads.load(Ordering::SeqCst),
        config.rollout_steps + 1,
        "the failing read must be the callback snapshot read"
    );
    assert_eq!(callback_count.load(Ordering::SeqCst), 0);
    assert!(matches!(&error, crate::OniroError::BackendAdapter(_)));
    assert_eq!(error.phase(), None);
    assert!(
        error
            .to_string()
            .contains("snapshot observation failure sentinel")
    );
    assert!(measurement_slot.is_none());
}

#[test]
fn checkpoint_save_error_after_resident_iteration_discards_measurement_owner() {
    let _guard = crate::test_rng_guard();
    let config = ResidentConfig {
        iterations: 1,
        num_envs: 2,
        rollout_steps: 2,
        hidden: 8,
        update: false,
        ..Default::default()
    };
    let temp = tempfile::tempdir().expect("tempdir succeeds");
    let checkpoint_path = temp.path().join("checkpoints");
    fs::create_dir(&checkpoint_path).expect("create_dir succeeds");
    fs::create_dir(checkpoint_path.join("policy.safetensors")).expect("create_dir succeeds");
    let checkpoint_dir = WriteDirectory::open(&checkpoint_path, "resident checkpoint failure test")
        .expect("WriteDirectory::open succeeds");

    let callback_count = Arc::new(AtomicUsize::new(0));
    let snapshot_len = Arc::new(AtomicUsize::new(0));
    let mut on_iteration = {
        let callback_count = callback_count.clone();
        let snapshot_len = snapshot_len.clone();
        move |_iteration, _point, snapshot: &[f32]| {
            snapshot_len.store(snapshot.len(), Ordering::SeqCst);
            callback_count.fetch_add(1, Ordering::SeqCst);
        }
    };
    let hooks = IterationHooks {
        on_iteration: Some(&mut on_iteration),
        should_stop: None,
        tick: false,
        measurement_events: None,
        measurement_callback: None,
        pending_measurement: None,
    };
    let mut measurement_slot = Some(
        ActionMeasurements::try_new(config.num_envs, None)
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let error = future::block_on(reinforce::reinforce_resident_body::<WgpuResidentCartPole>(
        &config,
        Some(&checkpoint_dir),
        None,
        ExecMode::Native,
        hooks,
        &mut measurement_slot,
    ))
    .expect_err("the conflicting first checkpoint target must fail save");

    assert_eq!(callback_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        snapshot_len.load(Ordering::SeqCst),
        config.num_envs * WgpuResidentCartPole::OBS_DIM,
        "callback evidence proves the iteration and snapshot completed before save"
    );
    assert_eq!(error.phase(), Some(crate::TrainerPhase::Checkpoint));
    assert!(
        error
            .to_string()
            .contains("checkpoint commit rename failed")
    );
    assert!(measurement_slot.is_none());
}

#[test]
fn native_callback_unwind_after_iteration_discards_measurement_owner() {
    let config = ResidentConfig {
        iterations: 2,
        num_envs: 2,
        rollout_steps: 1,
        hidden: 8,
        update: false,
        ..Default::default()
    };
    let callback_count = Arc::new(AtomicUsize::new(0));
    let snapshot_len = Arc::new(AtomicUsize::new(0));
    let (measurement_tx, measurement_rx) = mpsc::sync_channel(1);
    let panic = thread::scope(|scope| {
        scope
            .spawn(|| {
                let _guard = crate::test_rng_guard();
                let mut measurement_slot = MeasurementReporter {
                    slot: Some(
                        ActionMeasurements::try_new(config.num_envs, None)
                            .expect("ActionMeasurements::try_new succeeds"),
                    ),
                    sender: measurement_tx,
                };
                let mut on_iteration = {
                    let callback_count = callback_count.clone();
                    let snapshot_len = snapshot_len.clone();
                    move |_iteration, _point, snapshot: &[f32]| {
                        snapshot_len.store(snapshot.len(), Ordering::SeqCst);
                        callback_count.fetch_add(1, Ordering::SeqCst);
                        panic!("intentional resident callback unwind");
                    }
                };
                let hooks = IterationHooks {
                    on_iteration: Some(&mut on_iteration),
                    should_stop: None,
                    tick: false,
                    measurement_events: None,
                    measurement_callback: None,
                    pending_measurement: None,
                };
                future::block_on(reinforce::reinforce_resident_body::<WgpuResidentCartPole>(
                    &config,
                    None,
                    None,
                    ExecMode::Native,
                    hooks,
                    &mut measurement_slot,
                ))
            })
            .join()
            .expect_err("the test callback must unwind out of the body")
    });
    assert_eq!(
        panic.downcast_ref::<&str>().copied(),
        Some("intentional resident callback unwind")
    );
    assert_eq!(callback_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        snapshot_len.load(Ordering::SeqCst),
        config.num_envs * WgpuResidentCartPole::OBS_DIM,
        "the positive callback marker proves a completed iteration snapshot"
    );
    assert!(
        measurement_rx
            .recv()
            .expect("the measurement reporter runs during unwind"),
        "native callback unwind drops the locally owned measurements"
    );
}

/// Every direct resident-REINFORCE entry point enters through the private
/// [`crate::runtime::RuntimeContext`], which adopts the process runtime lease (one guard), so a
/// held family context refuses all four with the exact same `Busy` before validation or any
/// device work. (The reverse direction for the browser entry is the sibling test below.)
#[test]
fn resident_direct_entries_enter_through_the_runtime_context() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let config = ResidentConfig::default();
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

    let busy = wedge::train_reinforce_resident(&config)
        .expect_err("a held context must refuse a second direct run");
    assert!(matches!(busy, crate::OniroError::Busy));
    assert_eq!(
        busy.to_string(),
        "oniro runtime is busy",
        "busy semantics (including the message) must not change"
    );
    assert!(matches!(
        wedge::run_reinforce_resident(&config, Path::new("no-such-ckpt-dir"), None),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        wedge::eval_resident(&config, Path::new("no-such-policy"), 16),
        Err(crate::OniroError::Busy)
    ));
    let ready = crate::WebGpuReady {
        adapter_name: "test".to_owned(),
        is_software: false,
        max_buffer_size: 1,
        max_storage_buffer_binding_size: 1,
    };
    let browser_busy = pollster::block_on(wedge::train_reinforce_resident_browser(
        &config,
        &ready,
        |_it, _return, _obs| {},
        || false,
    ))
    .expect_err("a held context must refuse the direct browser entry");
    assert!(matches!(browser_busy, crate::OniroError::Busy));
    drop(context);
}

#[test]
fn direct_browser_entry_fails_busy_before_validation_or_device_work() {
    let _guard = crate::test_rng_guard();
    let lease = crate::try_acquire_runtime_lease().expect("test owns runtime admission");
    let ready = crate::WebGpuReady {
        adapter_name: "test".to_owned(),
        is_software: false,
        max_buffer_size: 1,
        max_storage_buffer_binding_size: 1,
    };
    let error = pollster::block_on(wedge::train_reinforce_resident_browser(
        &ResidentConfig::default(),
        &ready,
        |_it, _return, _obs| {},
        || false,
    ))
    .expect_err("a direct browser trainer must reject overlapping ownership");
    assert!(matches!(error, crate::OniroError::Busy));
    drop(lease);
}

/// The ONE resident env PERSISTS across iterations, so an episode may outlive a rollout and be
/// CLOSED by a later window. Rebuilding + resetting the env each iteration made that
/// arithmetically impossible: every window then began at an episode start, and with a window
/// shorter than a typical episode NO lane ever closed one anywhere in the run.
///
/// The signature that discriminates the two is the SHAPE of the curve, not its magnitude. With
/// the env rebuilt per iteration, `mean_episode_return_carry` never sees a completion, so it
/// takes its "nothing completed" branch on EVERY window and reports `carry.sum()/N` — and with
/// resident CartPole paying r=1 on every non-autoreset launch that is exactly
/// `(i + 1) · rollout_steps`, a pure arithmetic ramp `4, 8, 12, …, 48` carrying no policy
/// information at all. (Measured: restoring only the per-iteration rebuild yields precisely
/// that.) So "some point exceeds `rollout_steps`" proves NOTHING — the ramp clears the window
/// at index 1. Departing from the ramp at any index is the real evidence, and only a completed
/// episode can cause it: the completed branch averages whole-episode returns, which are not
/// window multiples.
///
/// Pinned WITHOUT training (`update: false`, so the weights never move) so it measures the
/// COLLECTION discipline and nothing else — no learning rate, no seed luck. A random CartPole
/// episode runs ~20 steps against a 48-step run, so every one of the 64 lanes terminates
/// several times over. Runs on the local GPU; tiny and update-free, so it is cheap.
#[test]
fn resident_reinforce_episodes_outlive_the_rollout_window() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = ResidentConfig {
        iterations: 12,
        num_envs: 64,
        rollout_steps: 4,
        hidden: 16,
        update: false,
        ..Default::default()
    };
    let curve =
        wedge::train_reinforce_resident(&config).expect("native REINFORCE training should succeed");
    let cap = config.rollout_steps as f32;
    // The ramp points are exact small integers in f32 (`64 · 48 / 64`), so 1e-3 is pure slack.
    assert!(
        curve
            .iter()
            .enumerate()
            .any(|(i, &point)| (point - (i + 1) as f32 * cap).abs() > 1e-3),
        "a persistent env must CLOSE episodes that earlier windows opened; a curve that is \
             exactly the {cap}-per-iteration ramp is the no-completion fallback reporting \
             in-progress returns, i.e. every lane was restarted each iteration: {curve:?}"
    );
}

/// The two ADAPTERS over the one shared body agree elementwise. With a single
/// [`reinforce::reinforce_resident_body`], what this test proves is the adapter difference: the
/// browser path attaches [`IterationHooks`] — the callback and its extra post-update obs snapshot
/// read — and is driven by `pollster::block_on` here, while the native path attaches no
/// callback and drives the same body through `cubecl::future::block_on`. A snapshot read or
/// hook that perturbed device/RNG state, or a driver that resolved the awaited reads
/// differently, would show up as a curve divergence. Both runs train independently and are
/// compared point by point.
///
/// The sealed resident A/B capture/compare pair (`tests/wedge_ab.rs`) pins the native path
/// bit-exact. The no-op `on_iteration` and `should_stop = || false` make the browser adapter
/// collect the full curve. Runs on the local GPU.
#[test]
fn reinforce_resident_browser_matches_native() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = ResidentConfig {
        iterations: 20,
        num_envs: 32,
        rollout_steps: 16,
        hidden: 32,
        ..Default::default()
    };

    // Probe the wgpu device the same graceful way the browser does. `init` returns `Some` here
    // (a Vulkan/wgpu adapter is available); both trainers then run on that same device via the
    // wedge's lazy `WgpuDevice::default()` + `crate::wedge::wgpu_client(...)`, a get-or-init, so the
    // order of this call relative to them does not matter. The `WebGpuReady` token is what the
    // browser stepper requires as proof the device is available.
    let ready = wedge::test_webgpu_ready();

    let native =
        wedge::train_reinforce_resident(&config).expect("native REINFORCE training should succeed");

    let (measurement_callback, measurement_events, reporter) =
        exec::test_browser_measurement_callback("reinforce", "cartpole", config.seed);
    let _lease = crate::try_acquire_runtime_lease()
        .expect("browser parity test owns the resident session lease");
    let browser = pollster::block_on(wedge::train_reinforce_resident_browser_admitted(
        &config,
        &ready,
        |_it, _r, _obs| {},
        || false,
        Some(measurement_callback),
    ))
    .expect("async REINFORCE browser training should succeed");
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
            "async browser curve diverges from native at iteration {i}: native={a} browser={b}"
        );
    }
}

/// Pins the browser adapter's stop, callback and snapshot POLICY: `should_stop` firing after the
/// first iteration's report keeps exactly one curve point, delivers exactly one callback carrying
/// that iteration's index/point, and the snapshot the callback saw is the `[min(n, 64) × OBS_DIM]`
/// overlay slice. Runs on the local GPU.
#[test]
fn browser_stop_callback_and_snapshot_policy_holds() {
    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let ready = wedge::test_webgpu_ready();
    let config = ResidentConfig {
        iterations: 5,
        num_envs: 16,
        rollout_steps: 4,
        hidden: 16,
        ..Default::default()
    };
    let mut seen: Vec<(usize, f32, usize)> = Vec::new();
    let curve = pollster::block_on(wedge::train_reinforce_resident_browser(
        &config,
        &ready,
        |it, point, obs| seen.push((it, point, obs.len())),
        || true, // stop as soon as the first iteration reports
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
        config.num_envs.min(64) * WgpuResidentCartPole::OBS_DIM,
        "the snapshot is the [min(n, 64) × OBS_DIM] overlay slice"
    );
}

/// The resident discrete env table is the family's dispatch source, its rows carry the env
/// types' own validated metadata (no drift), and an unknown selector is refused with the
/// table-generated roster rather than silently falling back.
#[test]
fn the_typed_discrete_env_table_carries_validated_metadata() {
    let mut names: Vec<&str> = exec::RESIDENT_DISCRETE_ENVS
        .iter()
        .map(|entry| entry.name)
        .collect();
    let rows = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(
        names.len(),
        rows,
        "duplicate env row would make dispatch order-dependent"
    );

    let cartpole = exec::resident_discrete_env("cartpole")
        .expect("cartpole is the one production resident discrete env");
    assert_eq!(cartpole.obs_dim, WgpuResidentCartPole::OBS_DIM);
    assert_eq!(cartpole.n_actions, WgpuResidentCartPole::N_ACTIONS);
    assert_eq!(
        cartpole.obs_dim,
        <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM
    );
    assert_eq!(
        cartpole.n_actions,
        <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS
    );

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

/// Second-shape verification: the `gymnasium` crate ships exactly ONE discrete
/// state-observation resident env (CartPole; Flappy is pixel-only — it has no
/// `obs_packed_buffer`), so no production cell can exercise a second discrete shape yet.
/// The generalization is therefore proven against a test-only second shape: resident
/// Pendulum (`OBS_DIM = 3`, not CartPole's 4) driven bang-bang through a discrete adapter
/// whose action map runs on device, so the shared body's "no host round-trip in collection"
/// contract is unchanged. Runs on the local GPU.
#[test]
fn resident_reinforce_generalizes_beyond_cartpole_shape() {
    use gymnasium::envs::{DeviceStep, ResidentContinuousEnv, WgpuResidentPendulum};
    use gymnasium::{DeviceDType, GymnasiumError};

    /// Bang-bang discretization of resident Pendulum: `{0, 1}` → torque `{−1, +1}`,
    /// mapped on-device (bridge the `[N]` u32 action lease to an Int tensor, affine-map it
    /// to f32, hand the `[N, 1]` torque lease to the continuous env).
    struct BangBangPendulum(WgpuResidentPendulum);

    impl ResidentDiscreteEnv for BangBangPendulum {
        const OBS_DIM: usize = <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM;
        const N_ACTIONS: usize = 2;

        fn try_new_on(
            num_envs: usize,
            seed: u64,
            device: WgpuDevice,
        ) -> Result<Self, GymnasiumError> {
            Ok(Self(
                <WgpuResidentPendulum as ResidentContinuousEnv>::try_new_on(
                    num_envs, seed, device,
                )?,
            ))
        }
        fn num_envs(&self) -> usize {
            ResidentContinuousEnv::num_envs(&self.0)
        }
        fn device(&self) -> &WgpuDevice {
            ResidentContinuousEnv::device(&self.0)
        }
        fn try_reset_device(&mut self) -> Result<(), GymnasiumError> {
            ResidentContinuousEnv::try_reset(&mut self.0)
        }
        fn obs_packed_buffer(&self) -> Result<CubeClWgpuBuffer, GymnasiumError> {
            ResidentContinuousEnv::obs_packed_buffer(&self.0)
        }
        fn step_device(&mut self, action: CubeClWgpuBuffer) -> Result<DeviceStep, GymnasiumError> {
            let n = ResidentContinuousEnv::num_envs(&self.0);
            let device = ResidentContinuousEnv::device(&self.0).clone();
            let bridge = |error: crate::OniroError| {
                GymnasiumError::ValueError(format!("bang-bang action bridge: {error}"))
            };
            let index = wedge::bridge_i1(action, n, &device).map_err(bridge)?;
            let torque = (index.float() * 2.0 - 1.0).reshape([n, 1]);
            let handle = wedge::float_handle(torque);
            // The `action_lease` caller contract holds: `torque` was built on the default device
            // this env's own selector is pinned to.
            let lease = wedge::action_lease(handle, vec![n, 1], DeviceDType::F32, &device)
                .map_err(bridge)?;
            ResidentContinuousEnv::step_device(&mut self.0, lease)
        }
        async fn step_device_async(
            &mut self,
            _action: CubeClWgpuBuffer,
        ) -> Result<DeviceStep, GymnasiumError> {
            Err(GymnasiumError::UnsupportedEnvironmentCapability {
                environment_id: "native bang-bang fixture".to_string(),
                capability: "asynchronous resident stepping",
            })
        }
    }

    impl ResidentDiscreteExt for BangBangPendulum {}

    let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
    let config = ResidentConfig {
        iterations: 6,
        num_envs: 16,
        rollout_steps: 8,
        hidden: 16,
        ..Default::default()
    };
    assert_ne!(
        <BangBangPendulum as ResidentDiscreteEnv>::OBS_DIM,
        WgpuResidentCartPole::OBS_DIM,
        "the second shape must differ from CartPole's or it proves nothing"
    );

    let dir = tempfile::tempdir().expect("checkpoint tempdir");
    let ResidentRun {
        curve,
        checkpoints: saved,
    } = wedge::run_reinforce_resident_admitted_on::<BangBangPendulum>(
        &config,
        Some(&WriteDirectory::open(dir.path(), "fixture").expect("WriteDirectory::open succeeds")),
        None,
        None,
    )
    .expect("the generalized body must run a second discrete shape");
    assert_eq!(curve.len(), config.iterations, "one point per iteration");
    assert!(
        curve.iter().all(|point| point.is_finite()),
        "second-shape curve must stay finite: {curve:?}"
    );
    assert_eq!(
        saved,
        ["policy.safetensors", "policy_state.bpk", "policy_optim.bpk"],
        "checkpoint policy must be saved for every shape"
    );

    let eval = wedge::eval_resident_admitted_on::<BangBangPendulum>(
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
}
