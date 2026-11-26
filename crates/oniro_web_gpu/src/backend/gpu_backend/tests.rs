use super::super::session;
use super::{GpuBackend, ResidentDispatcher};
use eframe::egui;
use futures_util::future;
use oniro::browser_measurement::{
    BrowserMeasurementIdentity, BrowserMeasurementStatus, BrowserMeasurementTier,
    BrowserSmoothnessReporter,
};
use oniro::wedge;
use oniro_web_ui::{CurveCrossing, PlaygroundBackend, RunOptions, RunSpec};
use session::{PendingRun, Session, StopPolicy, TerminalGuard, TerminalOutcome};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Mutex;
use wasm_bindgen::JsValue;
use wasm_bindgen::closure::Closure;
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

/// Everything `WebLogger` would have shown the console, captured instead. `log`'s
/// global logger slot is write-once, exactly like `tracing`'s, so it is installed once for the
/// whole module by the observability test below.
static CONSOLE: Mutex<Vec<(log::Level, String, String)>> = Mutex::new(Vec::new());

struct CapturingConsole;

impl log::Log for CapturingConsole {
    fn enabled(&self, _metadata: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        CONSOLE.lock().expect("console capture").push((
            record.level(),
            record.target().to_string(),
            record.args().to_string(),
        ));
    }

    fn flush(&self) {}
}

static CAPTURING_CONSOLE: CapturingConsole = CapturingConsole;

#[must_use]
fn console() -> Vec<(log::Level, String, String)> {
    CONSOLE.lock().expect("console capture").clone()
}

#[must_use]
fn console_has(target: &str, needle: &str) -> bool {
    console_count(target, needle) > 0
}

#[must_use]
fn console_count(target: &str, needle: &str) -> usize {
    console()
        .iter()
        .filter(|(_, t, message)| t == target && message.contains(needle))
        .count()
}

/// Take and release the process runtime while a second caller asks for it, producing exactly
/// ONE core admission-refusal event.
fn provoke_one_admission_refusal() {
    let held = oniro::try_acquire_runtime_lease().expect("test owns the core runtime");
    let refused = oniro::try_acquire_runtime_lease();
    assert!(refused.is_err(), "a second lease must be refused");
    drop(refused);
    drop(held);
}

#[must_use]
fn test_ready(max_buffer_size: u64, max_storage_buffer_binding_size: u64) -> oniro::WebGpuReady {
    oniro::WebGpuReady::from_capability(oniro::WebGpuCapability {
        adapter_name: "test adapter".to_string(),
        is_software: false,
        max_buffer_size,
        max_storage_buffer_binding_size,
    })
}

#[must_use]
fn test_spec(seed: u64) -> RunSpec {
    RunSpec {
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed,
        iterations: 2,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    }
}

async fn yield_microtask() {
    JsFuture::from(js_sys::Promise::resolve(&JsValue::NULL))
        .await
        .expect("resolved microtask promise");
}

async fn wait_for_terminal(session: &Rc<RefCell<Session>>) {
    for _ in 0..16 {
        yield_microtask().await;
        if session.borrow().active_tasks == 0 {
            return;
        }
    }
    panic!("injected resident task did not terminalize");
}

#[must_use]
fn failing_dispatcher(calls: Rc<Cell<usize>>) -> ResidentDispatcher {
    let dispatcher: ResidentDispatcher = Rc::new(move |mut on_iter, _stop| {
        calls.set(calls.get() + 1);
        on_iter(0, 3.0, &[0.0; 4]);
        Box::pin(async { Err("injected start dispatch failure".to_string()) })
    });
    dispatcher
}

#[must_use]
fn curve_dispatcher(curve: Vec<f32>, displayed: Vec<f32>) -> ResidentDispatcher {
    Rc::new(move |mut on_iter, _stop| {
        let displayed = displayed.clone();
        let curve = curve.clone();
        Box::pin(async move {
            let indexed_values = displayed.iter().copied().enumerate();
            for (index, value) in indexed_values {
                on_iter(index, value, &[0.0; 4]);
            }
            Ok(curve)
        })
    })
}

#[must_use]
fn cancelling_dispatcher(calls: Rc<Cell<usize>>) -> ResidentDispatcher {
    let dispatcher: ResidentDispatcher = Rc::new(move |_on_iter, stop| {
        calls.set(calls.get() + 1);
        Box::pin(async move {
            loop {
                yield_microtask().await;
                if stop() {
                    return Ok(Vec::new());
                }
            }
        })
    });
    dispatcher
}

#[must_use]
fn panicking_dispatcher() -> ResidentDispatcher {
    Rc::new(move |_on_iter, _stop| {
        Box::pin(async move {
            const {
                assert!(
                    cfg!(panic = "abort"),
                    "the fixture must exercise the browser target's shipped panic strategy"
                );
            }
            // Invoke the panic through a JavaScript callback boundary. `panic=abort` becomes a
            // wasm trap; JavaScript catches that trap so this test can drive the next UI tick,
            // while the production panic hook marks the resident owner as failed.
            let callback = Closure::<dyn FnMut()>::new(|| {
                panic!("injected resident dispatcher panic");
            });
            let catcher = js_sys::Function::new_with_args(
                "callback",
                "try { callback(); return true; } catch (_) { return false; }",
            );
            let trapped = catcher
                .call1(&JsValue::UNDEFINED, callback.as_ref())
                .expect("catching wrapper returns normally")
                .as_bool()
                .expect("catching wrapper returns a boolean");
            callback.forget();
            if !trapped {
                return Err("injected panic did not produce a wasm trap".to_string());
            }
            future::pending::<Result<Vec<f32>, String>>().await
        })
    })
}

#[wasm_bindgen_test]
async fn injected_success_validates_curve_and_final_display_before_completion() {
    let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
        .with_resident_dispatcher(curve_dispatcher(vec![1.0, 2.0], vec![1.0, 2.0]));
    backend.start(&test_spec(0));
    wait_for_terminal(&backend.session).await;
    backend.tick(&egui::Context::default(), 1.0, 1);
    assert_eq!(
        backend.curve().values(),
        &[1.0, 2.0],
        "successful dispatcher curve must be retained"
    );
    assert!(backend.is_done(), "successful resident run must complete");
    assert!(
        backend.error().is_none(),
        "successful run must not record an error"
    );
    assert_eq!(
        backend.session.borrow().terminal_count,
        1,
        "successful run must terminalize once"
    );
}

#[wasm_bindgen_test]
async fn injected_malformed_and_short_curves_fail_before_completion() {
    for (curve, displayed) in [(vec![1.0, 2.0], vec![1.0, 3.0]), (vec![1.0], vec![1.0])] {
        let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
            .with_resident_dispatcher(curve_dispatcher(curve, displayed));
        backend.start(&test_spec(0));
        wait_for_terminal(&backend.session).await;
        backend.tick(&egui::Context::default(), 1.0, 1);
        assert!(
            !backend.is_done(),
            "invalid curve must not complete the run"
        );
        assert!(
            backend.error().is_some(),
            "invalid curve must record an error"
        );
        assert!(
            matches!(
                backend.session.borrow().terminal,
                Some(TerminalOutcome::Failed(_))
            ),
            "invalid curve must terminalize as a failure"
        );
        assert_eq!(
            backend.session.borrow().terminal_count,
            1,
            "invalid run must terminalize once"
        );
    }
}

#[wasm_bindgen_test]
async fn start_injected_failure_terminalizes_through_tick() {
    let calls = Rc::new(Cell::new(0));
    let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
        .with_resident_dispatcher(failing_dispatcher(calls.clone()));

    backend.start(&test_spec(0));
    assert_eq!(
        backend.session.borrow().active_tasks,
        1,
        "start must admit one active task"
    );
    wait_for_terminal(&backend.session).await;
    backend.tick(&egui::Context::default(), 1.0, 1);

    assert_eq!(calls.get(), 1, "failed dispatcher must be invoked once");
    assert_eq!(
        backend.session.borrow().tasks_spawned,
        1,
        "failed run must spawn one task"
    );
    assert_eq!(
        backend.session.borrow().allocations,
        1,
        "failed run must allocate one owner"
    );
    assert_eq!(
        backend.session.borrow().terminal_count,
        1,
        "failed task must terminalize once"
    );
    assert_eq!(
        backend.session.borrow().active_tasks,
        0,
        "failed task must release its active slot"
    );
    assert_eq!(
        backend.curve().values(),
        &[3.0],
        "failure must preserve the dispatched curve point"
    );
    assert!(!backend.is_running(), "failed dispatch must stop running");
    assert!(
        !backend.is_done(),
        "failed dispatch must not complete successfully"
    );
    assert_eq!(
        backend.error(),
        Some("injected start dispatch failure"),
        "dispatch failure must reach backend error state"
    );
}

#[wasm_bindgen_test]
fn injected_device_request_failure_reaches_unavailable_ui_state() {
    let backend = GpuBackend::new_with_init_result(Err(oniro::WebGpuInitError::DeviceRequest {
        adapter: "browser test adapter".to_string(),
        reason: "injected request rejection".to_string(),
    }));

    assert!(
        !backend.tier_available(),
        "device request failure must disable the tier"
    );
    assert!(
        backend
            .error()
            .is_some_and(|error| error.contains("injected request rejection")),
        "device request failure must expose its reason"
    );
    assert!(
        !backend.is_running(),
        "unavailable tier must not be running"
    );
    assert!(!backend.is_done(), "unavailable tier must not be complete");
}

#[wasm_bindgen_test]
async fn injected_device_loss_fails_task_and_releases_runtime_lease() {
    let calls = Rc::new(Cell::new(0));
    let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
        .with_resident_dispatcher(cancelling_dispatcher(calls.clone()));
    let mut spec = test_spec(0);
    spec.algo = "ppo".to_string();
    spec.measure = true;
    backend.start(&spec);
    assert!(
        wedge::measuring(),
        "admitted measured run must enable measurement"
    );
    yield_microtask().await;
    assert_eq!(
        calls.get(),
        1,
        "device loss fixture must start its dispatcher once"
    );

    backend.inject_device_failure("injected browser device loss");
    backend.tick(&egui::Context::default(), 1.0, 1);
    wait_for_terminal(&backend.session).await;
    backend.tick(&egui::Context::default(), 1.0, 1);

    assert!(
        !backend.tier_available(),
        "device loss must disable the tier"
    );
    assert!(
        !backend.is_running(),
        "device loss must stop the resident run"
    );
    assert!(!backend.is_done(), "device loss must not complete the run");
    assert!(
        backend
            .error()
            .is_some_and(|error| error.contains("injected browser device loss")),
        "device loss must expose its reason"
    );
    assert_eq!(
        backend.session.borrow().active_tasks,
        0,
        "device loss must release its active task"
    );
    assert_eq!(
        backend.session.borrow().terminal_count,
        1,
        "device loss must terminalize once"
    );
    assert!(
        backend.active_task.is_none(),
        "device loss must release the active task"
    );
    assert!(!wedge::measuring(), "device loss must disable measurement");
    oniro::try_acquire_runtime_lease().expect("runtime lease should be released after device loss");

    backend.tick(&egui::Context::default(), 1.0, 1);
    assert_eq!(
        backend.session.borrow().terminal_count,
        1,
        "later tick must not duplicate terminalization"
    );
    assert_eq!(
        backend.session.borrow().active_tasks,
        0,
        "later tick must leave no active task"
    );
    assert!(
        backend.active_task.is_none(),
        "terminal tick must leave no active task"
    );
    assert!(
        !wedge::measuring(),
        "terminal tick must leave measurement disabled"
    );
}

#[wasm_bindgen_test]
async fn start_cancellation_restart_keeps_one_active_task() {
    let calls = Rc::new(Cell::new(0));
    let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
        .with_resident_dispatcher(cancelling_dispatcher(calls.clone()));

    backend.start(&test_spec(0));
    backend.tick(&egui::Context::default(), 1.0, 1);
    assert!(backend.is_running(), "initial resident task must run");
    assert_eq!(
        backend.session.borrow().active_tasks,
        1,
        "initial start must own one active task"
    );

    for seed in 1..=16 {
        backend.start(&test_spec(seed));
        assert_eq!(
            backend.session.borrow().active_tasks,
            1,
            "restart must retain one active owner"
        );
        assert_eq!(
            backend.session.borrow().allocations,
            1,
            "restart must not allocate before cancellation"
        );
    }
    // Restart arrived before the first scheduled poll, so cancellation must prevent even the
    // obsolete dispatcher from starting.
    yield_microtask().await;
    assert_eq!(
        calls.get(),
        0,
        "cancelled obsolete dispatcher must not start"
    );

    wait_for_terminal(&backend.session).await;
    backend.tick(&egui::Context::default(), 1.0, 1);
    for _ in 0..16 {
        if calls.get() == 1 {
            break;
        }
        yield_microtask().await;
    }
    assert_eq!(calls.get(), 1, "replacement dispatcher must start once");
    assert_eq!(
        backend.session.borrow().tasks_spawned,
        2,
        "restart must spawn only the original and replacement"
    );
    assert_eq!(
        backend.session.borrow().allocations,
        2,
        "restart must allocate one replacement owner"
    );
    assert_eq!(
        backend.session.borrow().active_tasks,
        1,
        "replacement must be the sole active owner"
    );
    assert!(backend.is_running(), "replacement resident task must run");

    backend.stop();
    wait_for_terminal(&backend.session).await;
    backend.tick(&egui::Context::default(), 1.0, 1);
    let state = backend.session.borrow();
    assert_eq!(
        state.terminal_count, 2,
        "original and replacement tasks must each terminalize"
    );
    assert_eq!(
        state.active_tasks, 0,
        "stopped replacement must release its active slot"
    );
    assert_eq!(state.allocations, 2, "stop must not allocate another owner");
    assert!(
        !backend.is_running(),
        "stopped resident task must no longer run"
    );
    assert!(backend.is_done(), "stopped resident task must be terminal");
    assert_eq!(
        backend.error(),
        None,
        "clean cancellation must not record an error"
    );
}

#[wasm_bindgen_test]
fn restart_waits_for_terminal_drop_before_allocating_again() {
    let session = Rc::new(RefCell::new(Session::default()));
    let first = session
        .borrow_mut()
        .begin(10)
        .expect("first resident session should start");
    let first_spec = RunSpec {
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 10,
        num_envs: 64,
        shown_lanes: 1,
        measure: false,
    };
    assert_eq!(
        session.borrow().active_tasks,
        1,
        "first owner must occupy the active slot"
    );
    for seed in 1..=100 {
        let mut spec = first_spec.clone();
        spec.seed = seed;
        assert!(
            session
                .borrow_mut()
                .request_start(spec, RunOptions::default())
                .is_none(),
            "restart request must queue while the current owner stops"
        );
        assert_eq!(
            session.borrow().active_tasks,
            1,
            "restart requests must never allocate a second owner"
        );
    }
    assert!(
        session.borrow().is_stopping(first),
        "restart must stop the first owner"
    );
    assert_eq!(
        session.borrow().allocations,
        1,
        "restart request must not allocate a second owner"
    );
    assert_eq!(
        session
            .borrow()
            .pending
            .as_ref()
            .map(|pending| pending.spec.seed),
        Some(100),
        "latest restart request must replace earlier pending requests"
    );

    let mut guard = TerminalGuard::new(session.clone(), first);
    guard.complete(TerminalOutcome::Cancelled);
    let PendingRun { spec: pending, .. } = session
        .borrow_mut()
        .take_pending()
        .expect("restart request should be pending");
    let second = session
        .borrow_mut()
        .begin(pending.iterations)
        .expect("restarted resident session should start");
    assert_ne!(
        first, second,
        "replacement run must receive a new generation"
    );
    assert_eq!(
        session.borrow().active_tasks,
        1,
        "replacement run must own the active slot"
    );
    assert_eq!(
        session.borrow().allocations,
        2,
        "replacement run must allocate exactly one new owner"
    );
}

#[wasm_bindgen_test]
fn pending_spec_is_exact_and_reset_clears_render_identity() {
    let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)));
    let generation = backend
        .session
        .borrow_mut()
        .begin(10)
        .expect("session should start before reset");
    backend.render_env = "cartpole".to_string();
    let mut queued = test_spec(73);
    queued.iterations = 91;
    queued.num_envs = 17;
    assert!(
        backend
            .session
            .borrow_mut()
            .request_start(queued.clone(), RunOptions::default())
            .is_none(),
        "pending request must wait for the current owner"
    );

    assert_eq!(
        backend.pending_spec(),
        Some(queued),
        "queued spec must retain all requested fields"
    );
    backend.reset();
    assert_eq!(
        backend.pending_spec(),
        None,
        "reset must clear the pending spec"
    );
    assert!(
        backend.render_env().is_empty(),
        "reset must clear render identity"
    );
    TerminalGuard::new(backend.session.clone(), generation).complete(TerminalOutcome::Cancelled);
}

#[wasm_bindgen_test]
async fn spawned_long_run_restart_never_has_two_active_owners() {
    let session = Rc::new(RefCell::new(Session::default()));
    let generation = session
        .borrow_mut()
        .begin(10_000)
        .expect("long resident session should start");
    let task_session = session.clone();
    session::spawn_guarded(session.clone(), generation, async move {
        for _ in 0..64 {
            JsFuture::from(js_sys::Promise::resolve(&JsValue::NULL))
                .await
                .expect("resolved microtask promise");
            if task_session.borrow().is_stopping(generation) {
                return Ok(Vec::new());
            }
        }
        Err("spawned fixture never observed cancellation".to_string())
    });
    JsFuture::from(js_sys::Promise::resolve(&JsValue::NULL))
        .await
        .expect("spawned owner begins");
    assert_eq!(
        session.borrow().active_tasks,
        1,
        "spawned long run must begin with one active owner"
    );

    let replacement = RunSpec {
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed: 1,
        iterations: 2,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    };
    assert!(
        session
            .borrow_mut()
            .request_start(replacement, RunOptions::default())
            .is_none(),
        "replacement request must wait for the current owner"
    );
    assert_eq!(
        session.borrow().active_tasks,
        1,
        "replacement request must retain one active owner"
    );
    assert_eq!(
        session.borrow().allocations,
        1,
        "replacement request must wait before allocating"
    );

    for _ in 0..16 {
        JsFuture::from(js_sys::Promise::resolve(&JsValue::NULL))
            .await
            .expect("cancelled owner yields");
        if session.borrow().active_tasks == 0 {
            break;
        }
    }
    assert_eq!(
        session.borrow().active_tasks,
        0,
        "cancelled owner must release the active slot"
    );
    assert_eq!(
        session.borrow().terminal_count,
        1,
        "cancelled owner must terminalize once"
    );
    assert_eq!(
        session.borrow().allocations,
        1,
        "cancellation must not allocate the replacement early"
    );

    let PendingRun { spec: pending, .. } = session
        .borrow_mut()
        .take_pending()
        .expect("restart request should be pending");
    let second = session
        .borrow_mut()
        .begin(pending.iterations)
        .expect("restarted resident session should start");
    assert_eq!(
        session.borrow().active_tasks,
        1,
        "replacement owner must become active"
    );
    assert_eq!(
        session.borrow().allocations,
        2,
        "replacement must allocate one new owner"
    );
    TerminalGuard::new(session.clone(), second).complete(TerminalOutcome::Cancelled);
}

#[wasm_bindgen_test]
async fn rejected_async_failure_terminalizes_once() {
    let session = Rc::new(RefCell::new(Session::default()));
    let generation = session
        .borrow_mut()
        .begin(5)
        .expect("session should start before rejected async failure");
    session::run_guarded(session.clone(), generation, async {
        Err("injected map/device failure".to_string())
    })
    .await;
    // A second terminal attempt for the completed generation is ignored.
    let mut duplicate = TerminalGuard::new(session.clone(), generation);
    duplicate.complete(TerminalOutcome::Succeeded);
    let state = session.borrow();
    assert_eq!(
        state.terminal_count, 1,
        "rejected async task must terminalize once"
    );
    assert_eq!(
        state.active_tasks, 0,
        "rejected async task must release its active slot"
    );
    assert_eq!(
        state.error.as_deref(),
        Some("injected map/device failure"),
        "async failure must reach session error state"
    );
}

#[wasm_bindgen_test]
fn admitted_smoothness_owner_emits_one_terminal_json_after_stop() {
    session::take_measurement_records();
    let session = Rc::new(RefCell::new(Session::default()));
    let generation = session
        .borrow_mut()
        .begin(5)
        .expect("session should start before smoothness reporting");
    let identity = BrowserMeasurementIdentity::try_new(
        generation,
        "dqn",
        "cartpole",
        3,
        BrowserMeasurementTier::Gpu,
    )
    .expect("GPU measurement identity should be valid");
    session.borrow_mut().measurement_reporter = Some(Rc::new(RefCell::new(
        BrowserSmoothnessReporter::new(identity),
    )));
    session.borrow_mut().request_stop(StopPolicy::Stop);
    assert!(
        session::take_measurement_records().is_empty(),
        "stop request is not terminal"
    );

    let mut guard = TerminalGuard::new(session.clone(), generation);
    guard.complete(TerminalOutcome::Cancelled);
    guard.complete(TerminalOutcome::Succeeded);
    let records = session::take_measurement_records();
    let [record] = records.as_slice() else {
        panic!("terminal smoothness report must be emitted once; got {records:?}");
    };
    assert!(
        record.contains("\"kind\":\"summary\""),
        "terminal record must be a summary"
    );
    assert!(
        record.contains("\"status\":\"stopped\""),
        "cancelled run must report stopped status"
    );
    assert!(
        record.contains("\"event\":null"),
        "summary record must not name an event"
    );
    assert_eq!(
        session.borrow().terminal_count,
        1,
        "duplicate completion must not terminalize twice"
    );
}

#[wasm_bindgen_test]
fn rejected_telemetry_cannot_publish_a_staged_smoothness_interval() {
    session::take_measurement_records();
    let session = Rc::new(RefCell::new(Session::default()));
    let generation = session
        .borrow_mut()
        .begin(5)
        .expect("session should start before telemetry rejection");
    let identity = BrowserMeasurementIdentity::try_new(
        generation,
        "dqn",
        "cartpole",
        3,
        BrowserMeasurementTier::Gpu,
    )
    .expect("GPU measurement identity should be valid");
    let reporter = Rc::new(RefCell::new(BrowserSmoothnessReporter::new(identity)));
    let mut callback =
        session::admitted_measurement_callback(session.clone(), generation, reporter.clone());
    let (mut on_iteration, should_stop) =
        session::session_hooks(&session, generation, 4, 2, false, None);
    on_iteration(0, f32::NAN, &[0.0; 8]);
    assert!(should_stop(), "rejected telemetry must stop its owner");
    let event = oniro::MetricEvent::new(0, "train", "action.smoothness")
        .with_value("dimensions", 1.0)
        .with_value("version", 1.0)
        .with_value("window_decisions", 256.0)
        .with_value("windows", 0.0)
        .with_value("decisions", 0.0)
        .with_value("spectral_decisions", 0.0)
        .with_value("first_differences", 0.0)
        .with_value("third_differences", 0.0)
        .with_value("saturation_decisions", 0.0);
    callback(event).expect("valid smoothness event should be accepted");
    assert!(
        session::take_measurement_records().is_empty(),
        "rejected telemetry must publish no record"
    );
    let summary = reporter
        .borrow_mut()
        .finish(BrowserMeasurementStatus::Failed)
        .expect("failed-run summary should serialize");
    assert!(
        summary.contains("\"intervals\":0"),
        "rejected telemetry must publish no interval"
    );
    drop(on_iteration);
    drop(should_stop);
    TerminalGuard::new(session.clone(), generation).complete(TerminalOutcome::Cancelled);
    assert!(
        matches!(session.borrow().terminal, Some(TerminalOutcome::Failed(_))),
        "rejected telemetry must fail the run"
    );
}

#[wasm_bindgen_test]
fn resident_curve_length_uses_each_cells_evaluation_cadence() {
    assert_eq!(
        super::evaluation_curve_points(10, 1),
        10,
        "every iteration is evaluated at cadence one"
    );
    assert_eq!(
        super::evaluation_curve_points(10, 3),
        4,
        "cadence three includes the initial evaluation"
    );
    assert_eq!(
        super::evaluation_curve_points(10, 4),
        4,
        "cadence four includes the initial evaluation"
    );
    assert_eq!(
        super::evaluation_curve_points(10, 10),
        2,
        "cadence ten includes the initial evaluation"
    );
    assert_eq!(
        super::evaluation_curve_points(0, 4),
        0,
        "zero iterations produce no curve points"
    );
    assert_eq!(
        super::evaluation_curve_points(10, 0),
        0,
        "zero cadence disables curve evaluations"
    );
}

#[wasm_bindgen_test]
fn resident_curve_crossing_keeps_the_sparse_point_and_actual_iteration() {
    let session = Rc::new(RefCell::new(Session::default()));
    let generation = session
        .borrow_mut()
        .begin(10)
        .expect("session should start before curve crossing");
    let (mut on_iteration, _) =
        session::session_hooks(&session, generation, 4, 2, false, Some(10.0));
    on_iteration(2, 11.0, &[0.0; 8]);
    on_iteration(7, 12.0, &[0.0; 8]);
    assert_eq!(
        session.borrow().first_crossing,
        Some(CurveCrossing {
            point_index: 0,
            iteration: 3,
        }),
        "the first evaluation point must retain its actual training iteration"
    );
    drop(on_iteration);
    TerminalGuard::new(session.clone(), generation).complete(TerminalOutcome::Succeeded);

    session
        .borrow_mut()
        .begin(10)
        .expect("first-crossing session should start");
    assert_eq!(
        session.borrow().first_crossing,
        None,
        "replacement clears it"
    );
    session.borrow_mut().clear_display();
    assert_eq!(session.borrow().first_crossing, None, "reset clears it");
}

#[wasm_bindgen_test]
fn tick_mirror_appends_new_points_and_refills_rows_in_place() {
    let ctx = egui::Context::default();
    let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)));
    let generation = backend
        .session
        .borrow_mut()
        .begin(10)
        .expect("mirror session should start");
    let (mut on_iteration, _) =
        session::session_hooks(&backend.session, generation, 2, 2, false, None);
    on_iteration(0, 1.0, &[1.0, 2.0, 3.0, 4.0]);
    backend.tick(&ctx, 1.0, 1);
    assert_eq!(
        backend.curve().values(),
        &[1.0],
        "first tick must append the first curve point"
    );
    assert_eq!(
        backend.display_lanes(),
        &[vec![1.0, 2.0], vec![3.0, 4.0]],
        "first tick must split observations into lanes"
    );
    let rows = backend
        .display_obs
        .iter()
        .map(Vec::as_ptr)
        .collect::<Vec<_>>();
    on_iteration(1, 2.0, &[5.0, 6.0, 7.0, 8.0]);
    backend.tick(&ctx, 1.0, 1);
    assert_eq!(
        backend.curve().values(),
        &[1.0, 2.0],
        "second tick must append its curve point"
    );
    assert_eq!(
        backend.display_lanes(),
        &[vec![5.0, 6.0], vec![7.0, 8.0]],
        "second tick must refill each observation lane"
    );
    assert_eq!(
        backend
            .display_obs
            .iter()
            .map(Vec::as_ptr)
            .collect::<Vec<_>>(),
        rows,
        "a steady swarm refills its rows in place"
    );
    drop(on_iteration);
    TerminalGuard::new(backend.session.clone(), generation).complete(TerminalOutcome::Succeeded);

    // A replacement that outgrows the mirror before the next tick must not be appended to the
    // old run's points.
    let generation = backend
        .session
        .borrow_mut()
        .begin(10)
        .expect("replacement mirror session should start");
    let (mut on_iteration, _) =
        session::session_hooks(&backend.session, generation, 2, 2, false, None);
    for (iteration, value) in [7.0, 8.0, 9.0].into_iter().enumerate() {
        on_iteration(iteration, value, &[0.0; 4]);
    }
    backend.tick(&ctx, 1.0, 1);
    assert_eq!(
        backend.curve().values(),
        &[7.0, 8.0, 9.0],
        "replacement tick must contain only replacement points"
    );
    assert_eq!(
        backend.display_lanes(),
        &[vec![0.0; 2], vec![0.0; 2]],
        "replacement tick must refresh both display lanes"
    );
}

#[wasm_bindgen_test]
fn incomplete_guard_is_an_error_not_a_clean_cancellation() {
    let session = Rc::new(RefCell::new(Session::default()));
    let generation = session
        .borrow_mut()
        .begin(5)
        .expect("session should start before terminal guard");

    drop(TerminalGuard::new(session.clone(), generation));

    let state = session.borrow();
    assert_eq!(
        state.terminal_count, 1,
        "incomplete guard must terminalize exactly once"
    );
    assert_eq!(
        state.active_tasks, 0,
        "incomplete guard must release the active slot"
    );
    assert!(
        matches!(state.terminal, Some(TerminalOutcome::Failed(_))),
        "incomplete guard must record failure"
    );
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|error| error.contains("destroyed without a terminal result")),
        "incomplete guard must explain its missing terminal result"
    );
}

#[wasm_bindgen_test]
fn invalid_gpu_telemetry_is_rejected_transactionally() {
    let cases = [
        ("nan return", f32::NAN, vec![0.0; 8]),
        ("infinite return", f32::INFINITY, vec![0.0; 8]),
        ("short snapshot", 1.0, vec![0.0; 4]),
        ("extra snapshot", 1.0, vec![0.0; 12]),
        ("non-divisible snapshot", 1.0, vec![0.0; 7]),
        ("nan observation", 1.0, {
            let mut values = vec![0.0; 8];
            values[3] = f32::NAN;
            values
        }),
        ("infinite observation", 1.0, {
            let mut values = vec![0.0; 8];
            values[3] = f32::NEG_INFINITY;
            values
        }),
    ];

    for (name, mean_return, obs) in cases {
        let session = Rc::new(RefCell::new(Session::default()));
        let generation = session
            .borrow_mut()
            .begin(5)
            .expect("invalid-telemetry session should start");
        let (mut on_iteration, should_stop) =
            session::session_hooks(&session, generation, 4, 2, false, None);
        on_iteration(0, mean_return, &obs);
        assert!(should_stop(), "{name}: invalid payload must stop its owner");
        drop(on_iteration);
        drop(should_stop);

        {
            let state = session.borrow();
            assert!(
                state.curve.is_empty(),
                "{name}: curve commit must be atomic"
            );
            assert!(
                state.obs_snapshot.is_empty(),
                "{name}: snapshot commit must be atomic"
            );
            assert_eq!(state.iter, 0, "{name}: iteration commit must be atomic");
        }
        TerminalGuard::new(session.clone(), generation).complete(TerminalOutcome::Cancelled);
        let state = session.borrow();
        assert!(
            matches!(state.terminal, Some(TerminalOutcome::Failed(_))),
            "{name}: telemetry violation must terminalize as failure"
        );
    }
}

#[wasm_bindgen_test]
fn exact_gpu_telemetry_commits_and_only_measurement_may_suppress_snapshot() {
    let session = Rc::new(RefCell::new(Session::default()));
    let generation = session
        .borrow_mut()
        .begin(5)
        .expect("valid-telemetry session should start");
    let (mut on_iteration, _) = session::session_hooks(&session, generation, 4, 2, false, None);
    on_iteration(2, 7.5, &[0.0; 8]);
    drop(on_iteration);
    {
        let state = session.borrow();
        assert_eq!(
            state.curve,
            [7.5],
            "valid telemetry must commit its return value"
        );
        assert_eq!(
            state.iter, 3,
            "iteration index must become one-based after callback"
        );
        assert_eq!(
            state.obs_snapshot, [0.0; 8],
            "unmeasured telemetry must commit its snapshot"
        );
        assert_eq!(
            state.snapshot_lanes, 2,
            "snapshot must record its lane count"
        );
    }
    TerminalGuard::new(session.clone(), generation).complete(TerminalOutcome::Succeeded);

    let measured = Rc::new(RefCell::new(Session::default()));
    let measured_generation = measured
        .borrow_mut()
        .begin(5)
        .expect("measured session should start");
    let (mut on_iteration, _) =
        session::session_hooks(&measured, measured_generation, 4, 2, true, None);
    on_iteration(0, 1.0, &[]);
    drop(on_iteration);
    let state = measured.borrow();
    assert_eq!(
        state.curve,
        [1.0],
        "measured telemetry must still commit its return value"
    );
    assert!(
        state.obs_snapshot.is_empty(),
        "measured run must suppress observation snapshots"
    );
    assert_eq!(
        state.snapshot_lanes, 0,
        "measured telemetry must not retain snapshot lanes"
    );
    drop(state);
    TerminalGuard::new(measured, measured_generation).complete(TerminalOutcome::Succeeded);
}

#[wasm_bindgen_test]
async fn dropping_backend_aborts_task_and_releases_runtime_lease() {
    let calls = Rc::new(Cell::new(0));
    let session;
    {
        let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
            .with_resident_dispatcher(cancelling_dispatcher(calls.clone()));
        session = backend.session.clone();
        backend.start(&test_spec(0));
        yield_microtask().await;
        assert_eq!(
            calls.get(),
            1,
            "backend drop fixture must start one resident task"
        );
        assert!(
            oniro::try_acquire_runtime_lease().is_err(),
            "active backend must hold the runtime lease"
        );
    }

    for _ in 0..16 {
        yield_microtask().await;
        if session.borrow().active_tasks == 0 {
            break;
        }
    }
    let released = session.borrow().active_tasks == 0 && oniro::try_acquire_runtime_lease().is_ok();
    if !released {
        // Keep the red fixture from leaking its deliberately endless task into later tests.
        session.borrow_mut().request_stop(StopPolicy::Stop);
        wait_for_terminal(&session).await;
    }
    assert!(
        released,
        "dropping the backend must destroy its task and release the core runtime lease"
    );
}

#[wasm_bindgen_test]
async fn panic_abort_dispatcher_is_reported_as_failure() {
    let mut backend = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
        .with_resident_dispatcher(panicking_dispatcher());

    backend.start(&test_spec(0));
    yield_microtask().await;
    assert!(
        backend
            .active_task
            .as_ref()
            .is_some_and(|task| task.signal.panicked.get()),
        "dispatcher panic must be recorded on its active task"
    );

    backend.tick(&egui::Context::default(), 1.0, 1);
    wait_for_terminal(&backend.session).await;
    backend.tick(&egui::Context::default(), 1.0, 1);

    let state = backend.session.borrow();
    assert_eq!(
        state.terminal_count, 1,
        "panic-abort task must terminalize once"
    );
    assert_eq!(
        state.active_tasks, 0,
        "panic-abort task must release its active slot"
    );
    assert!(
        matches!(state.terminal, Some(TerminalOutcome::Failed(_))),
        "panic-abort task must terminalize as failed"
    );
    assert!(
        state
            .error
            .as_deref()
            .is_some_and(|error| error.contains("panic=abort")),
        "panic-abort failure must explain the dispatcher panic"
    );
    assert!(
        !state.done,
        "panic-abort task must not complete successfully"
    );
    drop(state);
    oniro::try_acquire_runtime_lease()
        .expect("runtime lease should be released after task failure");
}

#[wasm_bindgen_test]
fn measured_resident_preflight_refuses_unsupported_cells() {
    for algo in ["dqn", "ppo"] {
        let mut spec = test_spec(0);
        spec.algo = algo.to_string();
        spec.measure = true;
        assert_eq!(
            super::gpu_spec_error(&spec),
            None,
            "{algo} × CartPole is supported"
        );
    }

    let mut unsupported = test_spec(0);
    unsupported.measure = true;
    let error = super::gpu_spec_error(&unsupported)
        .expect("REINFORCE–CartPole does not implement both measurement behaviors");
    assert!(
        error.contains("phase timing measurement is not supported"),
        "unsupported measurement cell must explain the rejection"
    );
}

#[wasm_bindgen_test]
async fn measurement_state_changes_only_for_an_admitted_run() {
    wedge::set_measuring(false);
    let mut rejected = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)));
    let mut rejected_spec = test_spec(0);
    rejected_spec.algo = "unknown".to_string();
    rejected_spec.measure = true;
    rejected.start(&rejected_spec);
    assert!(
        !wedge::measuring(),
        "rejected request must leave measurement disabled"
    );
    drop(rejected);

    let unsupported_calls = Rc::new(Cell::new(0));
    let mut unsupported = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
        .with_resident_dispatcher(cancelling_dispatcher(unsupported_calls.clone()));
    let mut unsupported_spec = test_spec(0);
    unsupported_spec.measure = true;
    unsupported.start(&unsupported_spec);
    let measuring_at_start = wedge::measuring();
    let error_at_start = unsupported.session.borrow().error.clone();
    unsupported.stop();
    wait_for_terminal(&unsupported.session).await;
    unsupported.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        !measuring_at_start,
        "unsupported resident request enabled measurement"
    );
    assert!(
        error_at_start
            .as_deref()
            .is_some_and(|error| { error.contains("phase timing measurement is not supported") }),
        "unsupported measurement request must report its preflight error"
    );
    assert_eq!(
        unsupported_calls.get(),
        0,
        "unsupported measurement must not dispatch a task"
    );

    let calls = Rc::new(Cell::new(0));
    let mut admitted = GpuBackend::new(Some(test_ready(u64::MAX, u64::MAX)))
        .with_resident_dispatcher(cancelling_dispatcher(calls));
    let mut admitted_spec = test_spec(0);
    admitted_spec.algo = "ppo".to_string();
    admitted_spec.measure = true;
    admitted.start(&admitted_spec);
    assert!(
        wedge::measuring(),
        "admitted PPO measurement must be enabled"
    );
    admitted.stop();
    wait_for_terminal(&admitted.session).await;
    admitted.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        !wedge::measuring(),
        "stopped PPO measurement must be disabled"
    );
}

#[wasm_bindgen_test]
async fn failure_crossing_spawn_local_terminalizes_once() {
    let session = Rc::new(RefCell::new(Session::default()));
    let generation = session
        .borrow_mut()
        .begin(5)
        .expect("spawned-failure session should start");
    session::spawn_guarded(session.clone(), generation, async {
        Err("injected spawned map failure".to_string())
    });
    for _ in 0..8 {
        JsFuture::from(js_sys::Promise::resolve(&JsValue::NULL))
            .await
            .expect("resolved microtask promise");
        if session.borrow().active_tasks == 0 {
            break;
        }
    }
    let state = session.borrow();
    assert_eq!(
        state.terminal_count, 1,
        "spawned failure must terminalize once"
    );
    assert_eq!(
        state.active_tasks, 0,
        "spawned failure must release the active slot"
    );
    assert_eq!(
        state.error.as_deref(),
        Some("injected spawned map failure"),
        "spawned failure must reach session error state"
    );
}

mod admission;
