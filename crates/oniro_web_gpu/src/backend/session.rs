//! The resident run session: the one-owner state machine shared between the egui UI and the
//! long-lived async training task, plus the guarded task bridge that publishes exactly one
//! terminal outcome per run. Its console signals keep the facade's `oniro_web_gpu::backend`
//! log target.

#[cfg(target_arch = "wasm32")]
use futures_util::future::{AbortHandle, Abortable};
use oniro::browser_measurement::{BrowserMeasurementStatus, BrowserSmoothnessReporter};
use oniro_web_ui::{CurveCrossing, RunOptions, RunSpec};
#[cfg(target_arch = "wasm32")]
use std::cell::Cell;
use std::cell::RefCell;
#[cfg(target_arch = "wasm32")]
use std::future::Future;
#[cfg(all(test, target_arch = "wasm32"))]
use std::mem;
#[cfg(target_arch = "wasm32")]
use std::panic;
use std::rc::Rc;
#[cfg(target_arch = "wasm32")]
use std::rc::Weak;
#[cfg(target_arch = "wasm32")]
use std::sync::Once;
use web_sys::console;

/// State shared between the egui UI (reads it each frame via the backend's `tick`) and the long-lived
/// async training task (writes it after each on-device iteration). Single-threaded `Rc<RefCell<_>>` —
/// the browser event loop is single-threaded and the task only touches it in short non-`await` bursts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum TerminalOutcome {
    Succeeded,
    Cancelled,
    Failed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StopPolicy {
    Stop,
    Reset,
}

type MeasurementReporter = Rc<RefCell<BrowserSmoothnessReporter>>;

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum TaskTermination {
    ExplicitCancellation,
    BackendDropped,
    DeviceFailed(String),
}

/// Out-of-band task state. The panic bit is a `Cell` deliberately: the panic hook must not borrow
/// a `RefCell` while a trapped poll may already hold one. The browser target ships with
/// `panic="abort"`, so the hook records the failure before the wasm trap crosses into JavaScript.
#[cfg(target_arch = "wasm32")]
pub(super) struct TaskSignal {
    requested: RefCell<Option<TaskTermination>>,
    pub(super) panicked: Cell<bool>,
    active: Cell<bool>,
}

#[cfg(target_arch = "wasm32")]
impl TaskSignal {
    const fn new() -> Self {
        Self {
            requested: RefCell::new(None),
            panicked: Cell::new(false),
            active: Cell::new(true),
        }
    }

    fn request(&self, reason: TaskTermination) {
        let mut requested = self.requested.borrow_mut();
        if requested.is_none() || matches!(reason, TaskTermination::DeviceFailed(_)) {
            *requested = Some(reason);
        }
    }

    #[must_use]
    fn outcome(&self) -> Option<TerminalOutcome> {
        if self.panicked.get() {
            return Some(TerminalOutcome::Failed(
                "resident task panicked under the browser's panic=abort strategy".to_string(),
            ));
        }
        match self.requested.borrow().as_ref() {
            Some(TaskTermination::ExplicitCancellation | TaskTermination::BackendDropped) => {
                Some(TerminalOutcome::Cancelled)
            }
            Some(TaskTermination::DeviceFailed(error)) => {
                Some(TerminalOutcome::Failed(error.clone()))
            }
            None => None,
        }
    }
}

#[cfg(target_arch = "wasm32")]
thread_local! {
    static ACTIVE_PANIC_SIGNALS: RefCell<Vec<Weak<TaskSignal>>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "wasm32")]
static INSTALL_TASK_PANIC_HOOK: Once = Once::new();

/// Mark every live resident owner before the wasm abort trap leaves Rust. Resident panics are
/// reported through the typed terminal path; unrelated panics retain the host's existing hook.
#[cfg(target_arch = "wasm32")]
fn install_task_panic_hook() {
    INSTALL_TASK_PANIC_HOOK.call_once(|| {
        let host_hook = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            let handled = Cell::new(false);
            ACTIVE_PANIC_SIGNALS.with(|signals| {
                signals.borrow_mut().retain(|signal| {
                    if let Some(signal) = signal.upgrade() {
                        if signal.active.get() {
                            signal.panicked.set(true);
                            handled.set(true);
                        }
                        true
                    } else {
                        false
                    }
                });
            });
            // The wasm test harness treats a caught abort trap as a failed test if its hook runs;
            // production still chains the console hook for every panic.
            if !handled.get() || !cfg!(test) {
                host_hook(info);
            }
        }));
    });
}

#[cfg(target_arch = "wasm32")]
fn register_panic_signal(signal: &Rc<TaskSignal>) {
    install_task_panic_hook();
    ACTIVE_PANIC_SIGNALS.with(|signals| {
        let mut signals = signals.borrow_mut();
        signals.retain(|signal| signal.strong_count() > 0);
        signals.push(Rc::downgrade(signal));
    });
}

#[cfg(target_arch = "wasm32")]
pub(super) struct ActiveTask {
    abort: AbortHandle,
    pub(super) signal: Rc<TaskSignal>,
}

#[cfg(target_arch = "wasm32")]
impl ActiveTask {
    pub(super) fn terminate(&self, reason: TaskTermination) {
        self.signal.request(reason);
        self.abort.abort();
    }
}

/// A run the owner asked for while the previous one was still stopping; [`GpuBackend::tick`]
/// starts it once the session reaches `Idle`.
///
/// [`GpuBackend::tick`]: oniro_web_ui::PlaygroundBackend::tick
pub(super) struct PendingRun {
    pub(super) spec: RunSpec,
    pub(super) options: RunOptions,
}

#[derive(Default)]
enum OwnerState {
    #[default]
    Idle,
    Running {
        generation: u64,
    },
    Stopping {
        generation: u64,
        suppress_terminal: bool,
    },
}

#[derive(Default)]
pub(super) struct Session {
    /// Append-only between [`Self::clear_curve`] calls, which is what lets
    /// [`GpuBackend::tick`] copy only the new points into its mirror.
    ///
    /// [`GpuBackend::tick`]: oniro_web_ui::PlaygroundBackend::tick
    pub(super) curve: Vec<f32>,
    curve_epoch: u64,
    pub(super) first_crossing: Option<CurveCrossing>,
    owner: OwnerState,
    pub(super) pending: Option<PendingRun>,
    deferred_error: Option<String>,
    next_generation: u64,
    /// State mirrored by [`GpuBackend::tick`]. `running` remains true while a cancellation is being
    /// awaited; the next model is not allocated until the owner reaches `Idle`.
    ///
    /// [`GpuBackend::tick`]: oniro_web_ui::PlaygroundBackend::tick
    pub(super) running: bool,
    pub(super) iter: usize,
    pub(super) target: usize,
    pub(super) done: bool,
    /// Why the last [`PlaygroundBackend::start`] could not run (e.g. a collection width the resident
    /// trainer would `assert!` on). Surfaced by `error()` so a refused run reports a reason instead
    /// of leaving the page on the warm-up spinner.
    ///
    /// [`PlaygroundBackend::start`]: oniro_web_ui::PlaygroundBackend::start
    pub(super) error: Option<String>,
    /// Latest overlay snapshot: flattened `[snapshot_lanes, OBS_DIM]` row-major.
    pub(super) obs_snapshot: Vec<f32>,
    pub(super) snapshot_lanes: usize,
    pub(super) terminal: Option<TerminalOutcome>,
    pub(super) terminal_count: usize,
    pub(super) active_tasks: usize,
    pub(super) tasks_spawned: usize,
    pub(super) allocations: usize,
    pub(super) measurement_reporter: Option<MeasurementReporter>,
}

impl Session {
    /// Allocate the one owner token. This is called only after the prior task has terminalized and
    /// been dropped from its async boundary; restart requests while a task is live are held in
    /// [`Self::pending`] instead of calling this method.
    pub(super) fn begin(&mut self, target: usize) -> Result<u64, String> {
        if !matches!(self.owner, OwnerState::Idle) {
            return Err("a resident trainer is still stopping".to_string());
        }
        let generation = self
            .next_generation
            .checked_add(1)
            .ok_or_else(|| "resident run generation exhausted".to_string())?;
        self.next_generation = generation;
        self.clear_curve();
        self.first_crossing = None;
        self.obs_snapshot.clear();
        self.snapshot_lanes = 0;
        self.iter = 0;
        self.target = target;
        self.owner = OwnerState::Running { generation };
        self.running = true;
        self.done = false;
        self.error = None;
        self.terminal = None;
        self.measurement_reporter = None;
        self.deferred_error = None;
        self.active_tasks += 1;
        self.tasks_spawned += 1;
        self.allocations += 1;
        Ok(generation)
    }

    /// Refuse a run before a task exists.
    pub(super) fn fail(&mut self, message: String) {
        // The terminal refusal path — a missing roster cell, a busy core runtime, an
        // exhausted generation counter, and a pending run that lost its device all arrive here, so
        // one signal covers every caller instead of one per call site.
        log::warn!(target: "oniro_web_gpu::backend", "run refused: reason={message}");
        self.owner = OwnerState::Idle;
        self.pending = None;
        self.deferred_error = None;
        self.running = false;
        self.done = false;
        self.clear_curve();
        self.first_crossing = None;
        self.obs_snapshot.clear();
        self.snapshot_lanes = 0;
        self.iter = 0;
        self.target = 0;
        self.error = Some(message);
        self.terminal = self.error.clone().map(TerminalOutcome::Failed);
    }

    /// Request a new run. If an owner exists, this only records the latest request and asks the old
    /// task to stop. [`GpuBackend::tick`] starts the pending spec after terminalization.
    ///
    /// [`GpuBackend::tick`]: oniro_web_ui::PlaygroundBackend::tick
    pub(super) fn request_start(
        &mut self,
        spec: RunSpec,
        options: RunOptions,
    ) -> Option<(RunSpec, RunOptions)> {
        match self.owner {
            OwnerState::Idle => Some((spec, options)),
            OwnerState::Running { generation } => {
                // Restart: replacing a live owner is this tier's only restart shape.
                log::info!(
                    target: "oniro_web_gpu::backend",
                    "run restart requested: generation={generation} iterations={}",
                    self.iter
                );
                self.owner = OwnerState::Stopping {
                    generation,
                    suppress_terminal: true,
                };
                self.pending = Some(PendingRun { spec, options });
                self.first_crossing = None;
                self.running = true;
                self.done = false;
                self.error = None;
                None
            }
            OwnerState::Stopping { .. } => {
                self.pending = Some(PendingRun { spec, options });
                self.first_crossing = None;
                None
            }
        }
    }

    /// Stop the owner. A reset suppresses the cancellation result in the UI, but still waits for the
    /// task's terminal guard so a later start cannot overlap its model drop.
    pub(super) fn request_stop(&mut self, policy: StopPolicy) {
        let reset = policy == StopPolicy::Reset;
        match self.owner {
            OwnerState::Idle => {
                if reset {
                    self.running = false;
                    self.done = false;
                    self.error = None;
                    self.pending = None;
                    self.deferred_error = None;
                    self.clear_display();
                }
            }
            OwnerState::Running { generation } | OwnerState::Stopping { generation, .. } => {
                // Cancellation. `reset` distinguishes the viewer's Reset (result suppressed)
                // from Stop (result shown); both cooperatively cancel the live owner.
                if reset {
                    log::info!(
                        target: "oniro_web_gpu::backend",
                        "run reset: generation={generation} iterations={}",
                        self.iter
                    );
                } else {
                    log::info!(
                        target: "oniro_web_gpu::backend",
                        "run cancelled: generation={generation} iterations={}",
                        self.iter
                    );
                }
                self.owner = OwnerState::Stopping {
                    generation,
                    suppress_terminal: reset,
                };
                self.pending = None;
                self.deferred_error = None;
                if reset {
                    self.running = false;
                    self.done = false;
                    self.error = None;
                    self.clear_display();
                } else {
                    self.running = true;
                    self.done = false;
                    self.error = None;
                }
            }
        }
    }

    /// Reject a replacement request while still honouring the one-owner rule: the previous task is
    /// cancelled, and its terminal guard publishes the replacement error only after it has dropped.
    pub(super) fn reject(&mut self, message: String) {
        match self.owner {
            OwnerState::Idle => self.fail(message),
            OwnerState::Running { generation } | OwnerState::Stopping { generation, .. } => {
                // The refusal is DEFERRED behind the live owner's cancellation, so it is named
                // here rather than through `fail` — which this branch never reaches.
                log::warn!(
                    target: "oniro_web_gpu::backend",
                    "run refused: generation={generation} reason={message}"
                );
                self.owner = OwnerState::Stopping {
                    generation,
                    suppress_terminal: false,
                };
                self.pending = None;
                self.deferred_error = Some(message);
                self.first_crossing = None;
                self.running = true;
                self.done = false;
                self.error = None;
            }
        }
    }

    pub(super) const fn take_pending(&mut self) -> Option<PendingRun> {
        if matches!(self.owner, OwnerState::Idle) {
            self.pending.take()
        } else {
            None
        }
    }

    #[must_use]
    pub(super) const fn is_stopping(&self, generation: u64) -> bool {
        matches!(self.owner, OwnerState::Stopping { generation: g, .. } if g == generation)
    }

    #[must_use]
    pub(super) const fn accepts_writes(&self, generation: u64) -> bool {
        matches!(self.owner, OwnerState::Running { generation: g } if g == generation)
    }

    /// Publish exactly one terminal outcome for the owner. A duplicate call (including a late
    /// future drop after an explicit result) is ignored, while every path decrements the active-task
    /// count before a pending restart can be allocated.
    pub(super) fn terminal(&mut self, generation: u64, outcome: TerminalOutcome) -> bool {
        let (suppress, owns) = match self.owner {
            OwnerState::Running { generation: g } if g == generation => (false, true),
            OwnerState::Stopping {
                generation: g,
                suppress_terminal,
            } if g == generation => (suppress_terminal, true),
            _ => (false, false),
        };
        if !owns || self.active_tasks == 0 {
            return false;
        }

        self.owner = OwnerState::Idle;
        self.active_tasks -= 1;
        self.terminal_count += 1;
        let outcome = self
            .deferred_error
            .take()
            .map_or(outcome, TerminalOutcome::Failed);
        let measurement_status = match &outcome {
            TerminalOutcome::Succeeded => BrowserMeasurementStatus::Completed,
            TerminalOutcome::Failed(_) => BrowserMeasurementStatus::Failed,
            TerminalOutcome::Cancelled if self.pending.is_some() => {
                BrowserMeasurementStatus::Restarted
            }
            TerminalOutcome::Cancelled if suppress => BrowserMeasurementStatus::Reset,
            TerminalOutcome::Cancelled => BrowserMeasurementStatus::Stopped,
        };
        // Exactly one terminal signal per run, emitted at the single place the state
        // machine publishes one — an explicit result, a cooperative cancellation and a dropped
        // future all funnel through here, and the duplicate-call guard above already returned.
        // `outcome_kind` is a static word so the console can be indexed on it; the failure text
        // rides in the same line as data.
        let (outcome_kind, detail) = match &outcome {
            TerminalOutcome::Succeeded => ("succeeded", String::new()),
            TerminalOutcome::Cancelled => ("cancelled", String::new()),
            TerminalOutcome::Failed(message) => ("failed", format!(" error={message}")),
        };
        log::info!(
            target: "oniro_web_gpu::backend",
            "run terminal: generation={generation} outcome={outcome_kind} iterations={} \
             last_return={:?} suppressed={hide_terminal}{detail}",
            self.iter,
            self.curve.last(),
            hide_terminal = suppress || self.pending.is_some(),
        );
        self.terminal = Some(outcome.clone());
        if let Some(reporter) = self.measurement_reporter.take() {
            match reporter.borrow_mut().finish(measurement_status) {
                Ok(record) => emit_measurement_record(&record),
                Err(error) => log::warn!(
                    target: "oniro_web_gpu::backend",
                    "browser smoothness summary failed: {error}"
                ),
            }
        }
        let hide = suppress || self.pending.is_some();
        self.running = false;
        if hide {
            self.done = false;
            self.error = None;
        } else {
            match outcome {
                TerminalOutcome::Succeeded | TerminalOutcome::Cancelled => {
                    self.done = true;
                    self.error = None;
                }
                TerminalOutcome::Failed(message) => {
                    self.done = false;
                    self.error = Some(message);
                }
            }
        }
        true
    }

    /// Empty the curve and move its epoch, so a mirror that holds a prefix of the previous curve
    /// refreshes in full instead of appending the next run's points to it.
    fn clear_curve(&mut self) {
        self.curve.clear();
        self.curve_epoch = self.curve_epoch.wrapping_add(1);
    }

    #[must_use]
    pub(super) const fn curve_epoch(&self) -> u64 {
        self.curve_epoch
    }

    pub(super) fn clear_display(&mut self) {
        self.clear_curve();
        self.first_crossing = None;
        self.obs_snapshot.clear();
        self.snapshot_lanes = 0;
        self.iter = 0;
        self.target = 0;
    }
}

/// The `(on_iteration, should_stop)` pair handed to a resident trainer, both bound to ONE run
/// generation: writes from a superseded task are dropped, and `should_stop` reports `true` as soon
/// as a newer run has taken the session over, so the stale task leaves at its next iteration
/// boundary. Factored out of `start` so that discipline is unit-testable without a WebGPU device.
/// `dim` is the obs stride used to split the flat `[M, obs_dim]` snapshot into per-lane rows.
fn validate_gpu_telemetry(
    mean_return: f32,
    obs: &[f32],
    obs_dim: usize,
    expected_lanes: usize,
    allow_suppressed_snapshot: bool,
) -> Result<(), String> {
    if !mean_return.is_finite() {
        return Err("resident telemetry returned a non-finite mean return".to_string());
    }
    if allow_suppressed_snapshot && obs.is_empty() {
        return Ok(());
    }
    let expected = expected_lanes.checked_mul(obs_dim).ok_or_else(|| {
        "resident telemetry observation shape overflows addressable memory".to_string()
    })?;
    if obs_dim == 0 || expected_lanes == 0 || obs.len() != expected {
        return Err(format!(
            "resident telemetry expected exactly {expected_lanes} × {obs_dim} = {expected} \
             observation values, received {}",
            obs.len()
        ));
    }
    if obs.iter().any(|value| !value.is_finite()) {
        return Err("resident telemetry contains a non-finite observation".to_string());
    }
    Ok(())
}

#[must_use]
pub(super) fn admitted_measurement_callback(
    session: Rc<RefCell<Session>>,
    generation: u64,
    reporter: MeasurementReporter,
) -> Box<dyn FnMut(oniro::MetricEvent) -> oniro::Result<()>> {
    Box::new(move |event| {
        {
            let session = session.borrow();
            if session.is_stopping(generation) {
                return Ok(());
            }
            if !session.accepts_writes(generation) {
                return Err(oniro::OniroError::Component(
                    "smoothness interval belongs to an inactive resident session".into(),
                ));
            }
        }
        let record = reporter
            .borrow_mut()
            .record_interval(event)
            .map_err(|error| oniro::OniroError::Component(error.to_string()))?;
        emit_measurement_record(&record);
        Ok(())
    })
}

fn emit_measurement_record(record: &str) {
    #[cfg(all(test, target_arch = "wasm32"))]
    MEASUREMENT_RECORDS.with(|records| records.borrow_mut().push(record.to_string()));
    #[cfg(target_arch = "wasm32")]
    console::log_1(&wasm_bindgen::JsValue::from_str(record));
    #[cfg(not(target_arch = "wasm32"))]
    let _ = record;
}

#[cfg(all(test, target_arch = "wasm32"))]
thread_local! {
    static MEASUREMENT_RECORDS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

#[cfg(all(test, target_arch = "wasm32"))]
pub(super) fn take_measurement_records() -> Vec<String> {
    MEASUREMENT_RECORDS.with(|records| mem::take(&mut *records.borrow_mut()))
}

pub(super) fn session_hooks(
    session: &Rc<RefCell<Session>>,
    generation: u64,
    dim: usize,
    expected_lanes: usize,
    allow_suppressed_snapshot: bool,
    threshold: Option<f32>,
) -> (
    impl FnMut(usize, f32, &[f32]) + use<>,
    impl Fn() -> bool + use<>,
) {
    let s1 = session.clone();
    let s2 = session.clone();
    let on_iter = move |it: usize, r: f32, obs: &[f32]| {
        if !s1.borrow().accepts_writes(generation) {
            return;
        }
        if let Err(error) =
            validate_gpu_telemetry(r, obs, dim, expected_lanes, allow_suppressed_snapshot)
        {
            s1.borrow_mut().reject(error);
            return;
        }
        let mut b = s1.borrow_mut();
        if !b.accepts_writes(generation) {
            return;
        }
        // Lightweight progress log (visible in the browser console / remote-debug stderr).
        // Every 20th callback so it isn't spammy; also the throughput signal for benching.
        if it.is_multiple_of(20) {
            log::info!(target: "oniro_web_gpu::backend", "[oniro] iter {it}");
        }
        let point_index = b.curve.len();
        b.curve.push(r);
        if b.first_crossing.is_none() && threshold.is_some_and(|threshold| r >= threshold) {
            b.first_crossing = Some(CurveCrossing {
                point_index,
                iteration: it + 1,
            });
        }
        b.iter = it + 1;
        b.obs_snapshot.clear();
        b.obs_snapshot.extend_from_slice(obs);
        b.snapshot_lanes = if obs.is_empty() { 0 } else { expected_lanes };
    };
    let stop = move || {
        let s = s2.borrow();
        s.is_stopping(generation) || !s.accepts_writes(generation)
    };
    (on_iter, stop)
}

/// Every spawned future owns this guard. A returned `Result`, a cooperative cancellation, or a
/// dropped/rejected future therefore reaches the same state transition exactly once.
pub(super) struct TerminalGuard {
    session: Rc<RefCell<Session>>,
    generation: u64,
    completed: bool,
    #[cfg(target_arch = "wasm32")]
    signal: Rc<TaskSignal>,
}

impl TerminalGuard {
    #[cfg(any(not(target_arch = "wasm32"), test))]
    pub(super) fn new(session: Rc<RefCell<Session>>, generation: u64) -> Self {
        #[cfg(target_arch = "wasm32")]
        return Self::with_signal(session, generation, Rc::new(TaskSignal::new()));
        #[cfg(not(target_arch = "wasm32"))]
        Self {
            session,
            generation,
            completed: false,
        }
    }

    #[cfg(target_arch = "wasm32")]
    const fn with_signal(
        session: Rc<RefCell<Session>>,
        generation: u64,
        signal: Rc<TaskSignal>,
    ) -> Self {
        Self {
            session,
            generation,
            completed: false,
            signal,
        }
    }

    pub(super) fn complete(&mut self, outcome: TerminalOutcome) {
        if self.completed {
            return;
        }
        self.completed = true;
        self.session.borrow_mut().terminal(self.generation, outcome);
        #[cfg(target_arch = "wasm32")]
        self.signal.active.set(false);
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if !self.completed {
            #[cfg(target_arch = "wasm32")]
            let outcome = self.signal.outcome().unwrap_or_else(|| {
                TerminalOutcome::Failed(
                    "resident task was destroyed without a terminal result".to_string(),
                )
            });
            #[cfg(not(target_arch = "wasm32"))]
            let outcome = TerminalOutcome::Failed(
                "resident task was destroyed without a terminal result".to_string(),
            );
            self.complete(outcome);
        }
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
pub(super) async fn run_guarded<F>(session: Rc<RefCell<Session>>, generation: u64, operation: F)
where
    F: Future<Output = Result<Vec<f32>, String>>,
{
    let mut guard = TerminalGuard::new(session.clone(), generation);
    match operation.await {
        Ok(_) if session.borrow().is_stopping(generation) => {
            guard.complete(TerminalOutcome::Cancelled);
        }
        Ok(_) => guard.complete(TerminalOutcome::Succeeded),
        Err(error) => guard.complete(TerminalOutcome::Failed(error)),
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) fn spawn_guarded<F>(
    session: Rc<RefCell<Session>>,
    generation: u64,
    operation: F,
) -> ActiveTask
where
    F: Future<Output = Result<Vec<f32>, String>> + 'static,
{
    let signal = Rc::new(TaskSignal::new());
    register_panic_signal(&signal);
    let (abort, registration) = AbortHandle::new_pair();
    let task_signal = signal.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let mut guard =
            TerminalGuard::with_signal(session.clone(), generation, task_signal.clone());
        let outcome = match Abortable::new(operation, registration).await {
            Ok(Ok(_)) if session.borrow().is_stopping(generation) => TerminalOutcome::Cancelled,
            Ok(Ok(_)) => task_signal.outcome().unwrap_or(TerminalOutcome::Succeeded),
            Ok(Err(error)) => TerminalOutcome::Failed(error),
            Err(_) => task_signal.outcome().unwrap_or_else(|| {
                TerminalOutcome::Failed(
                    "resident task was aborted without an explicit cancellation reason".to_string(),
                )
            }),
        };
        guard.complete(outcome);
    });
    ActiveTask { abort, signal }
}
