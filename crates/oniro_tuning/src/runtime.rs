//! How the tuner trains and measures one Oniro run.
//!
//! Oniro allows one training or evaluation per process, and Burn's backend RNG is process-global.
//! Sequential studies run in-process; concurrent trials use separate `oniro-tune worker`
//! processes, each with its own runtime lease and RNG.
//!
//! Every operation records the run's *in-run evaluation curve*: greedy `return` values attached to
//! progress events. Curve objectives score these values. Runs with rungs report their current
//! statistic at each rung, allowing ASHA to stop a run early.

use crate::config;
use crate::error::{Result, TuneError};
use atune::study::StopHandle;
use clap::ValueEnum;
use oniro::{MetricEvent, OniroError, RunConfig, RunEvent};
// Functions are imported by name because a `process` module import would hide `std::process`.
#[cfg(unix)]
use rustix::process::{Pid, Signal, kill_process_group};
#[cfg(target_os = "linux")]
use rustix::process::{getppid, set_parent_process_death_signal};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
#[cfg(target_os = "linux")]
use std::env;
use std::fmt::Debug;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};
use std::{io, mem, process, str, thread};

/// Largest worker stdout accepted for one operation (rung reports and the reply), in bytes.
pub(crate) const MAX_REPLY_BYTES: usize = 1024 * 1024;

/// Largest decision line a worker reads back from its parent, in bytes.
const MAX_DECISION_BYTES: u64 = 1024;

/// Largest `checkpoints/meta.json` read for the train-metric objective, in bytes.
const MAX_META_BYTES: usize = 16 * 1024 * 1024;

/// How long a worker may outlive its own deadline before the parent kills it.
const WORKER_GRACE: Duration = Duration::from_secs(10);

/// Stack of the thread that trains a reporting run (the main thread's usual 8 MiB, with headroom).
const TRAINING_STACK_BYTES: usize = 64 * 1024 * 1024;

/// The environment variable a parent sets to its process id, so a worker can tell whether the
/// parent died before the worker armed its parent-death signal.
const PARENT_PID_ENV: &str = "ONIRO_TUNE_PARENT_PID";

/// The progress-event value that carries a run's in-run greedy evaluation return.
pub const CURVE_KEY: &str = "return";

/// The progress-event value that carries the environment transitions a run collected since its
/// previous progress event.
pub(crate) const TRANSITIONS_KEY: &str = "transitions";

/// Most trailing curve points a curve statistic may be restricted to.
pub const MAX_CURVE_WINDOW: usize = 4_096;

/// Process ids of the worker process groups this process is currently waiting on.
static LIVE_WORKERS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Kills every worker process group this process started and has not yet reaped.
///
/// A parent that must exit at once (a second Ctrl-C) calls this first, so no worker outlives it
/// and keeps training into the invocation.
pub fn kill_live_workers() {
    // The guard is a temporary of this statement, so the lock is released before the kills.
    let Some(live) = LIVE_WORKERS.lock().ok().map(|live| live.clone()) else {
        // The worker registry is unusable after a panic; teardown must not inspect poisoned data.
        return;
    };
    #[cfg(unix)]
    for pid in live {
        if let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) {
            let _ = kill_process_group(pid, Signal::KILL);
        }
    }
    #[cfg(not(unix))]
    drop(live);
}

/// Ties a worker's life to its parent's (Linux): the kernel kills the worker when the thread that
/// spawned it exits, and a worker whose parent is already gone exits at once.
///
/// # Errors
///
/// [`TuneError::Worker`] if the parent is already gone or the signal cannot be armed.
pub fn bind_worker_to_parent() -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        set_parent_process_death_signal(Some(Signal::KILL)).map_err(|error| {
            TuneError::Worker(format!("cannot arm the parent-death signal: {error}"))
        })?;
        if let Some(expected) = env::var(PARENT_PID_ENV)
            .ok()
            .and_then(|pid| pid.parse::<i32>().ok())
        {
            let parent = Pid::as_raw(getppid());
            if parent != expected {
                return Err(TuneError::Worker(
                    "the parent oniro-tune exited before this worker started".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// Registers a live worker for [`kill_live_workers`] until dropped.
struct LiveWorker(u32);

impl LiveWorker {
    fn new(pid: u32) -> Self {
        LIVE_WORKERS
            .lock()
            .expect("live worker registry poisoned: a thread panicked while holding it")
            .push(pid);
        Self(pid)
    }
}

impl Drop for LiveWorker {
    fn drop(&mut self) {
        let Ok(mut live) = LIVE_WORKERS.lock() else {
            // Drop skips registry cleanup after a panic rather than reading poisoned state.
            return;
        };
        live.retain(|pid| *pid != self.0);
    }
}

/// Cooperative cancellation shared by a tuning invocation, its trials and its workers.
///
/// Cancelling stops the study from starting trials, interrupts running Oniro operations at their
/// next iteration boundary (worker processes are killed) and records the interrupted trials as
/// failed; the study journal stays consistent and the invocation can be resumed.
#[derive(Debug, Clone, Default)]
pub struct Cancellation(Arc<CancelState>);

/// The state every clone of a [`Cancellation`] shares.
#[derive(Debug, Default)]
struct CancelState {
    cancelled: AtomicBool,
    /// The stop handles of the studies that cancelling stops.
    studies: Mutex<Vec<StopHandle>>,
}

impl Cancellation {
    /// A token that is not cancelled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests cancellation. Idempotent.
    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::SeqCst);
        let studies = self
            .0
            .studies
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for study in studies.iter() {
            study.stop();
        }
    }

    /// Whether cancellation was requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::SeqCst)
    }

    /// Stops a study from starting trials once cancellation is requested, at once if it already
    /// was. The study then asks for no trial, so none is created to record the stop.
    pub(crate) fn stop_on_cancel(&self, study: StopHandle) {
        let mut studies = self
            .0
            .studies
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.is_cancelled() {
            study.stop();
        }
        studies.push(study);
    }
}

/// What a trial's value is measured from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, ValueEnum)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum ObjectiveSource {
    /// The mean greedy return over the configured evaluation episodes.
    ///
    /// Measured by [`oniro::evaluate_run`].
    #[default]
    Eval,
    /// The run's own `final_metric` from `checkpoints/meta.json` (no extra evaluation; its
    /// convention depends on the family and tier).
    TrainMetric,
    /// The best point of the in-run evaluation curve.
    CurveBest,
    /// The last point of the in-run evaluation curve.
    CurveLast,
    /// The mean of the in-run evaluation curve.
    CurveMean,
}

impl ObjectiveSource {
    /// Whether the value is a statistic of the in-run evaluation curve.
    #[must_use]
    pub const fn is_curve(self) -> bool {
        matches!(self, Self::CurveBest | Self::CurveLast | Self::CurveMean)
    }

    /// The curve statistic this source scores with, which is also what a rung reports: a curve
    /// source's own statistic, otherwise the latest point.
    #[must_use]
    pub(crate) const fn statistic(self) -> Statistic {
        match self {
            Self::CurveBest => Statistic::Best,
            Self::CurveMean => Statistic::Mean,
            Self::Eval | Self::TrainMetric | Self::CurveLast => Statistic::Last,
        }
    }
}

/// A statistic over an evaluation curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Statistic {
    Best,
    Last,
    Mean,
}

/// A run's in-run evaluation curve, summarized exactly for every curve statistic: the point count,
/// sum and best over all points, and the trailing points a window can ask for.
///
/// Non-finite points are counted but not stored, so the summary always serializes; any statistic
/// of a curve that held one is NaN, which fails the trial as a non-finite objective.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Curve {
    points: u64,
    non_finite: bool,
    sum: f64,
    best: Option<f64>,
    tail: Vec<f64>,
}

impl Curve {
    /// How many trailing points a summary keeps for `window`.
    #[must_use]
    pub(crate) fn keep(window: Option<usize>) -> usize {
        window.unwrap_or(1).clamp(1, MAX_CURVE_WINDOW)
    }

    /// Appends one point, keeping the trailing `keep` points.
    pub(crate) fn push(&mut self, value: f64, keep: usize) {
        self.points = self.points.saturating_add(1);
        if !value.is_finite() {
            self.non_finite = true;
            return;
        }
        self.sum += value;
        self.best = Some(self.best.map_or(value, |best| best.max(value)));
        self.tail.push(value);
        self.trim(keep);
    }

    /// Appends a later run's curve (the next segment of a chain).
    pub(crate) fn extend(&mut self, later: &Self, keep: usize) {
        self.points = self.points.saturating_add(later.points);
        self.non_finite |= later.non_finite;
        self.sum += later.sum;
        self.best = match (self.best, later.best) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        self.tail.extend_from_slice(&later.tail);
        self.trim(keep);
    }

    /// Whether the run recorded no evaluation at all.
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.points == 0
    }

    fn trim(&mut self, keep: usize) {
        let excess = self.tail.len().saturating_sub(keep.max(1));
        self.tail.drain(..excess);
    }

    /// The number of points recorded.
    #[must_use]
    pub(crate) const fn points(&self) -> u64 {
        self.points
    }

    /// The finite trailing points kept, oldest first.
    #[must_use]
    pub(crate) fn tail(&self) -> &[f64] {
        &self.tail
    }

    /// `statistic` over the whole curve, or over its trailing `window` points; `None` for an empty
    /// curve.
    #[must_use]
    pub(crate) fn statistic(&self, statistic: Statistic, window: Option<usize>) -> Option<f64> {
        if self.points == 0 {
            return None;
        }
        if self.non_finite {
            return Some(f64::NAN);
        }
        let tail = |window: usize| &self.tail[self.tail.len().saturating_sub(window)..];
        match (statistic, window) {
            (Statistic::Last, _) => self.tail.last().copied(),
            (Statistic::Best, None) => self.best,
            #[expect(
                clippy::cast_precision_loss,
                reason = "curve point counts stay far below 2^53, where every integer is exact in f64"
            )]
            (Statistic::Mean, None) => Some(self.sum / self.points as f64),
            (Statistic::Best, Some(window)) => tail(window).iter().copied().reduce(f64::max),
            #[expect(
                clippy::cast_precision_loss,
                reason = "curve point counts stay far below 2^53, where every integer is exact in f64"
            )]
            (Statistic::Mean, Some(window)) => {
                let points = tail(window);
                (!points.is_empty()).then(|| points.iter().sum::<f64>() / points.len() as f64)
            }
        }
    }
}

/// One train-then-measure operation.
#[derive(Debug, Clone)]
pub(crate) struct Operation {
    /// The validated trial config; its `[run] root` is the invocation's `runs/` directory.
    pub config: RunConfig,
    /// The run directory whose checkpoint this operation resumes.
    pub resume_from: Option<PathBuf>,
    /// How the value is measured.
    pub source: ObjectiveSource,
    /// Evaluation episodes for [`ObjectiveSource::Eval`].
    pub episodes: usize,
    /// Trailing curve points a curve statistic is restricted to; `None` uses the whole curve.
    pub curve_window: Option<usize>,
    /// Completed `run.steps` at which the running curve statistic is reported, ascending; empty
    /// when nothing listens.
    pub rungs: Vec<u64>,
    /// Wall-clock budget for the whole operation.
    pub timeout: Duration,
    /// A file-name-safe label, used for worker logs.
    pub label: String,
}

/// A completed operation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Completed {
    /// The directory Oniro claimed for the run.
    pub run_dir: PathBuf,
    /// The measured, finite value.
    pub value: f64,
    /// The run's in-run evaluation curve.
    pub curve: Curve,
    /// The environment transitions the run collected: the sum of its progress events'
    /// `transitions`, or `None` when no event counted any, as for a GPU-resident run.
    pub transitions: Option<u64>,
}

/// Receives a training run's rung reports: `(step, value)`, answering whether the run continues.
pub(crate) type Reporter<'a> = &'a mut dyn FnMut(u64, f64) -> bool;

/// Executes [`Operation`]s. Implementations must be safe to call from every study worker thread.
pub(crate) trait Runtime: Send + Sync + Debug {
    /// Trains and measures `operation`. With a reporter, the run reports at its rungs while it
    /// trains and stops with [`TuneError::Pruned`] once the reporter answers `false`.
    fn run(
        &self,
        operation: &Operation,
        cancel: &Cancellation,
        reporter: Option<Reporter<'_>>,
    ) -> Result<Completed>;
}

/// Runs operations through Oniro's managed lifecycle in this process.
///
/// The study must be sequential: a second concurrent call would meet Oniro's `Busy` lease.
#[derive(Debug, Default)]
pub(crate) struct InProcess;

impl Runtime for InProcess {
    fn run(
        &self,
        operation: &Operation,
        cancel: &Cancellation,
        reporter: Option<Reporter<'_>>,
    ) -> Result<Completed> {
        run_in_process(operation, cancel, reporter)
    }
}

/// Trains and measures in this process. A reporting run trains on a scoped thread while the
/// calling thread answers its rung reports, because the reporter (atune's trial context) lives on
/// the calling thread and Oniro calls its observer on the training thread.
pub(crate) fn run_in_process(
    operation: &Operation,
    cancel: &Cancellation,
    reporter: Option<Reporter<'_>>,
) -> Result<Completed> {
    let Some(reporter) = reporter.filter(|_| !operation.rungs.is_empty()) else {
        return train_and_measure(operation, cancel, None);
    };
    report_while_training(&operation.label, reporter, |gate| {
        train_and_measure(operation, cancel, Some(gate))
    })
}

/// Runs `train` on a scoped thread and answers each rung report here. If the reporter panics,
/// prune the run and wait for its thread before unwinding; otherwise the scope could wait forever
/// for a decision from the panicking reporter.
fn report_while_training<T: Send>(
    label: &str,
    reporter: Reporter<'_>,
    train: impl FnOnce(Gate) -> Result<T> + Send,
) -> Result<T> {
    let (reports, received) = mpsc::channel::<RungReport>();
    let (decide, decisions) = mpsc::channel::<bool>();
    thread::scope(|scope| {
        let training = Builder::new()
            .name("oniro-tune-training".to_owned())
            .stack_size(TRAINING_STACK_BYTES)
            .spawn_scoped(scope, move || train(Gate { reports, decisions }))
            .map_err(|error| {
                TuneError::Worker(format!("could not start the training thread: {error}"))
            })?;
        // Owned by this closure, so a panicking reporter drops it while the scope unwinds, before
        // the scope joins the training thread and resumes the panic.
        let decide = Decide(decide);
        // The receive loop ends when the training thread drops the report sender after the run.
        for RungReport { step, value } in received {
            if decide.0.send(reporter(step, value)).is_err() {
                break;
            }
        }
        training
            .join()
            .map_err(|_| TuneError::Oniro(format!("{label} panicked while training")))?
    })
}

/// An intermediate objective value sent from the training thread.
#[derive(Debug, PartialEq)]
struct RungReport {
    /// The training step at the rung.
    step: u64,
    /// The objective value at that step.
    value: f64,
}

/// The training thread's endpoints for rung reports and scheduler decisions.
struct Gate {
    reports: mpsc::Sender<RungReport>,
    decisions: mpsc::Receiver<bool>,
}

/// The reporter's side of the decision channel. Dropped during a reporter panic, it answers
/// `false`, so the training thread that waits on the decision prunes its run instead of blocking
/// the unwinding scope forever (the scope joins it before the panic reaches the caller).
struct Decide(mpsc::Sender<bool>);

impl Drop for Decide {
    fn drop(&mut self) {
        if thread::panicking() {
            // The training thread may already have finished; then nobody waits for the answer.
            let _ = self.0.send(false);
        }
    }
}

impl Gate {
    /// Sends a rung score and waits for the scheduler decision. If the listener is gone, continue.
    #[must_use]
    fn ask(&self, step: u64, value: f64) -> bool {
        self.reports.send(RungReport { step, value }).is_err()
            || self.decisions.recv().unwrap_or(true)
    }
}

/// Why the observer stopped a run.
#[derive(Debug, Clone, Copy)]
enum Stop {
    Cancelled,
    Timeout,
    Pruned(u64),
}

/// What the observer accumulates while a run trains.
#[derive(Debug, Default)]
struct Watch {
    curve: Curve,
    transitions: Option<u64>,
    stop: Option<Stop>,
}

fn train_and_measure(
    operation: &Operation,
    cancel: &Cancellation,
    gate: Option<Gate>,
) -> Result<Completed> {
    let started = Instant::now();
    let deadline = started.checked_add(operation.timeout).ok_or_else(|| {
        TuneError::ResourceCap("the operation timeout cannot fit an absolute deadline".to_owned())
    })?;
    if cancel.is_cancelled() {
        return Err(TuneError::Cancelled(format!("before {}", operation.label)));
    }
    let watch = Arc::new(Mutex::new(Watch::default()));
    let trained = oniro::run_training_with_observer(
        &operation.config,
        operation.resume_from.as_deref(),
        watcher(operation, cancel, deadline, gate, Arc::clone(&watch)),
    );
    let (curve, transitions, stop) = {
        let mut watch = watch.lock().map_err(|_| {
            OniroError::Component(
                "runtime watch mutex poisoned: a thread panicked while holding it".to_owned(),
            )
        })?;
        (
            mem::take(&mut watch.curve),
            watch.transitions,
            watch.stop.take(),
        )
    };
    let result = match (trained, stop) {
        (Ok(result), _) => result,
        (Err(OniroError::Interrupted(unit)), Some(stop)) => {
            let label = &operation.label;
            return Err(match stop {
                Stop::Cancelled => TuneError::Cancelled(format!("{label} at iteration {unit}")),
                Stop::Timeout => TuneError::Timeout(format!(
                    "{label} exceeded its {:?} budget at iteration {unit}",
                    operation.timeout
                )),
                Stop::Pruned(rung) => TuneError::Pruned(format!("{label} at rung step {rung}")),
            });
        }
        (Err(error), _) => return Err(error.into()),
    };
    // Without an evaluation, no rung could be reported. Completing this run would keep a trial
    // the scheduler never scored.
    if !operation.rungs.is_empty() && curve.is_empty() {
        return Err(TuneError::Oniro(format!(
            "{} recorded no in-run evaluation (`{CURVE_KEY}` on its progress events), so its \
             rungs were never reported: lower the family's evaluation interval",
            operation.label
        )));
    }
    if cancel.is_cancelled() {
        return Err(TuneError::Cancelled(format!(
            "{} after training",
            operation.label
        )));
    }
    if Instant::now() >= deadline {
        return Err(TuneError::Timeout(format!(
            "{} spent its {:?} budget before measuring",
            operation.label, operation.timeout
        )));
    }
    let value = measure(operation, &result, &curve)?;
    // Evaluation has no interruption hook, so the budget is re-checked once it returns: a run
    // that overran while measuring fails the same way in-process and in a worker.
    if Instant::now() >= deadline {
        return Err(TuneError::Timeout(format!(
            "{} exceeded its {:?} budget while measuring",
            operation.label, operation.timeout
        )));
    }
    if !value.is_finite() {
        return Err(TuneError::Oniro(format!(
            "{} measured a non-finite objective {value}",
            operation.label
        )));
    }
    Ok(Completed {
        run_dir: result.run_dir().to_path_buf(),
        value,
        curve,
        transitions,
    })
}

/// Records evaluations and collected transitions, stops on cancellation or timeout, and reports
/// rung scores to the scheduler. A prune decision stops the run.
fn watcher(
    operation: &Operation,
    cancel: &Cancellation,
    deadline: Instant,
    gate: Option<Gate>,
    watch: Arc<Mutex<Watch>>,
) -> impl FnMut(RunEvent<'_>) -> oniro::Result<()> + use<> {
    let cancel = cancel.clone();
    let rungs = operation.rungs.clone();
    let window = operation.curve_window;
    let keep = Curve::keep(window);
    let statistic = operation.source.statistic();
    let mut next = 0;
    move |event: RunEvent<'_>| -> oniro::Result<()> {
        let RunEvent::Progress(metric) = event else {
            return Ok(());
        };
        let mut watch = watch.lock().map_err(|_| {
            OniroError::Component(
                "runtime watch mutex poisoned: a thread panicked while holding it".to_owned(),
            )
        })?;
        if cancel.is_cancelled() || Instant::now() >= deadline {
            watch.stop = Some(if cancel.is_cancelled() {
                Stop::Cancelled
            } else {
                Stop::Timeout
            });
            return Err(OniroError::Interrupted(metric.step()));
        }
        if let Some(value) = tally(metric, &mut watch.transitions) {
            watch.curve.push(value, keep);
        }
        let Some(gate) = &gate else {
            return Ok(());
        };
        // `metric.step()` is the zero-based index of the completed unit. Report each rung once,
        // at the first unit that reaches it, using the score so far. Skip rungs reached before
        // the first evaluation.
        let completed = metric.step().saturating_add(1);
        while let Some(&rung) = rungs.get(next)
            && rung <= completed
        {
            next += 1;
            let Some(value) = watch
                .curve
                .statistic(statistic, window)
                .filter(|value| value.is_finite())
            else {
                continue;
            };
            if !gate.ask(rung, value) {
                watch.stop = Some(Stop::Pruned(rung));
                return Err(OniroError::Interrupted(metric.step()));
            }
        }
        Ok(())
    }
}

/// Adds a progress event's transition count to `transitions` and returns its in-run evaluation,
/// if it carries one.
///
/// Oniro reports the transitions collected since the previous progress event, exact below 2^53.
/// `transitions` stays `None` while the run reports no count.
pub(crate) fn tally(metric: &MetricEvent, transitions: &mut Option<u64>) -> Option<f64> {
    if let Some(&count) = metric.values().get(TRANSITIONS_KEY)
        && count.is_finite()
        && count >= 0.0
    {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the count is finite and non-negative, and `as` saturates above u64::MAX"
        )]
        let count = count as u64;
        *transitions = Some(transitions.unwrap_or(0).saturating_add(count));
    }
    metric.values().get(CURVE_KEY).copied()
}

/// Scores a finished run by the operation's objective source.
fn measure(operation: &Operation, result: &oniro::RunResult, curve: &Curve) -> Result<f64> {
    Ok(match operation.source {
        ObjectiveSource::Eval => {
            oniro::evaluate_run(result.run_dir(), operation.episodes)?.mean_return()
        }
        ObjectiveSource::TrainMetric => read_final_metric(result.run_metadata_path())?,
        source => curve
            .statistic(source.statistic(), operation.curve_window)
            .ok_or_else(|| {
                TuneError::Oniro(format!(
                    "{} recorded no in-run evaluation (`{CURVE_KEY}` on its progress events): \
                     lower the family's evaluation interval or use another objective",
                    operation.label
                ))
            })?,
    })
}

pub(crate) fn read_final_metric(meta: &Path) -> Result<f64> {
    let text = config::read_bounded(meta, MAX_META_BYTES)?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| TuneError::Oniro(format!("{} is not JSON: {error}", meta.display())))?;
    value
        .get("final_metric")
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(|| {
            TuneError::Oniro(format!(
                "{} carries no numeric `final_metric`",
                meta.display()
            ))
        })
}

/// Oniro's compiled compute backend, `cpu` or `gpu`. The GPU backend also moves CPU-tier updates
/// such as Dreamer's world model onto the GPU; values from the two backends are deterministic but
/// not bit-comparable, so one study is driven by one backend.
pub use oniro::compiled_backend;

/// The request a parent writes to a worker's stdin, as one JSON line.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorkerRequest {
    /// The parent's [`compiled_backend`]; a worker built differently refuses the operation.
    pub backend: String,
    pub config_toml: String,
    pub resume_from: Option<PathBuf>,
    pub source: ObjectiveSource,
    pub episodes: usize,
    pub curve_window: Option<usize>,
    pub rungs: Vec<u64>,
    pub timeout_millis: u64,
    pub label: String,
}

/// A JSON line a worker writes to stdout: any number of rung reports, then one reply.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum WorkerReply {
    /// A rung report; the worker then reads one [`WorkerDecision`] line from stdin.
    Report {
        step: u64,
        value: f64,
    },
    Completed {
        run_dir: PathBuf,
        value: f64,
        curve: Curve,
        #[serde(default)]
        transitions: Option<u64>,
    },
    Failed {
        kind: FailureKind,
        message: String,
    },
}

/// The parent's answer to a rung report, as one JSON line on the worker's stdin.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WorkerDecision {
    Continue,
    Prune,
}

/// The class of a worker-side failure, so the parent can rebuild the same [`TuneError`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum FailureKind {
    Config,
    Oniro,
    Timeout,
    Cancelled,
    Pruned,
    Other,
}

impl FailureKind {
    pub(crate) const fn of(error: &TuneError) -> Self {
        match error {
            TuneError::Config(_) => Self::Config,
            TuneError::Oniro(_) => Self::Oniro,
            TuneError::Timeout(_) => Self::Timeout,
            TuneError::Cancelled(_) => Self::Cancelled,
            TuneError::Pruned(_) => Self::Pruned,
            _ => Self::Other,
        }
    }

    #[must_use]
    const fn rebuild(self, message: String) -> TuneError {
        match self {
            Self::Config => TuneError::Config(message),
            Self::Oniro => TuneError::Oniro(message),
            Self::Timeout => TuneError::Timeout(message),
            Self::Cancelled => TuneError::Cancelled(message),
            Self::Pruned => TuneError::Pruned(message),
            Self::Other => TuneError::Worker(message),
        }
    }
}

/// Runs each operation in a fresh `oniro-tune worker` process.
#[derive(Debug)]
pub(crate) struct WorkerProcesses {
    program: PathBuf,
    log_dir: PathBuf,
    grace: Duration,
}

impl WorkerProcesses {
    pub(crate) const fn new(program: PathBuf, log_dir: PathBuf) -> Self {
        Self {
            program,
            log_dir,
            grace: WORKER_GRACE,
        }
    }
}

/// Kills a worker's whole process group and reaps it.
fn kill_worker(child: &mut Child) {
    // The worker leads its own process group: signal the group so nothing it spawned survives
    // holding the reply pipe open.
    #[cfg(unix)]
    let _ = kill_process_group(Pid::from_child(child), Signal::KILL);
    let _ = child.kill();
    let _ = child.wait();
}

/// Owns a running worker: registered for [`kill_live_workers`] until reaped, and killed and reaped
/// on drop otherwise, so an early return or a panic (a reporter's, say) leaves no live worker.
struct WorkerChild {
    child: Child,
    /// `None` once the worker is reaped: its pid may then name an unrelated process, so it is
    /// neither signalled again nor left registered.
    live: Option<LiveWorker>,
}

impl WorkerChild {
    fn new(child: Child) -> Self {
        let live = Some(LiveWorker::new(child.id()));
        Self { child, live }
    }

    /// Polls the worker; an exit status means it has been reaped.
    fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        let status = self.child.try_wait()?;
        if status.is_some() {
            self.live = None;
        }
        Ok(status)
    }

    /// Kills the worker's process group and reaps it.
    fn kill(&mut self) {
        if let Some(live) = self.live.take() {
            kill_worker(&mut self.child);
            drop(live);
        }
    }
}

impl Drop for WorkerChild {
    fn drop(&mut self) {
        self.kill();
    }
}

/// The parent's view of one worker's stdout: rung reports are answered as they arrive, everything
/// else is kept for the final reply.
struct ReplyStream<'r, 'a> {
    label: &'r str,
    reporter: Option<Reporter<'a>>,
    stdin: Option<ChildStdin>,
    /// The requested rungs not yet reported or skipped; a report must name one of them, in order.
    remaining: VecDeque<u64>,
    total: usize,
    rest: Vec<u8>,
}

impl ReplyStream<'_, '_> {
    /// Handles one stdout line; a protocol violation is an error.
    fn line(&mut self, line: &[u8]) -> Result<()> {
        self.total = self.total.saturating_add(line.len());
        if self.total > MAX_REPLY_BYTES {
            return Err(TuneError::Worker(format!(
                "the worker for {} wrote more than {MAX_REPLY_BYTES} bytes to stdout",
                self.label
            )));
        }
        let Ok(WorkerReply::Report { step, value }) = serde_json::from_slice(line) else {
            self.rest.extend_from_slice(line);
            return Ok(());
        };
        let (Some(reporter), Some(stdin)) = (self.reporter.as_mut(), self.stdin.as_mut()) else {
            return Err(TuneError::Worker(format!(
                "the worker for {} reported a rung nobody asked for",
                self.label
            )));
        };
        // A rung reached before the first evaluation is skipped, so reports form an increasing
        // subsequence of the requested rungs.
        while self.remaining.front().is_some_and(|&rung| rung < step) {
            self.remaining.pop_front();
        }
        if self.remaining.pop_front() != Some(step) || !value.is_finite() {
            return Err(TuneError::Worker(format!(
                "the worker for {} reported step {step}, which is not a remaining requested rung, \
                 or a non-finite value",
                self.label
            )));
        }
        let decision = if reporter(step, value) {
            WorkerDecision::Continue
        } else {
            WorkerDecision::Prune
        };
        let mut answer = serde_json::to_vec(&decision)
            .map_err(|error| TuneError::Worker(format!("could not encode a decision: {error}")))?;
        answer.push(b'\n');
        // A worker that has already exited cannot read the answer; its reply says what happened.
        let _ = stdin.write_all(&answer).and_then(|()| stdin.flush());
        Ok(())
    }
}

impl Runtime for WorkerProcesses {
    fn run(
        &self,
        operation: &Operation,
        cancel: &Cancellation,
        reporter: Option<Reporter<'_>>,
    ) -> Result<Completed> {
        if cancel.is_cancelled() {
            return Err(TuneError::Cancelled(format!("before {}", operation.label)));
        }
        let reporter = reporter.filter(|_| !operation.rungs.is_empty());
        let request = WorkerRequest {
            backend: compiled_backend().to_owned(),
            config_toml: operation.config.to_toml_string()?,
            resume_from: operation.resume_from.clone(),
            source: operation.source,
            episodes: operation.episodes,
            curve_window: operation.curve_window,
            rungs: if reporter.is_some() {
                operation.rungs.clone()
            } else {
                Vec::new()
            },
            timeout_millis: u64::try_from(operation.timeout.as_millis()).unwrap_or(u64::MAX),
            label: operation.label.clone(),
        };
        let mut request = serde_json::to_vec(&request)
            .map_err(|error| TuneError::Worker(format!("could not encode the request: {error}")))?;
        request.push(b'\n');
        let mut child = WorkerChild::new(self.spawn(&operation.label)?);
        let deadline = Instant::now() + operation.timeout + self.grace;
        let mut stdin = child
            .child
            .stdin
            .take()
            .ok_or_else(|| TuneError::Worker("the worker has no stdin pipe".to_owned()))?;
        let stdout = child
            .child
            .stdout
            .take()
            .ok_or_else(|| TuneError::Worker("the worker has no stdout pipe".to_owned()))?;
        let WorkerOutput { lines, reader } = read_lines(stdout);
        let written = stdin.write_all(&request).and_then(|()| stdin.flush());
        let mut stream = ReplyStream {
            label: &operation.label,
            remaining: request_rungs(reporter.is_some(), operation),
            stdin: reporter.is_some().then_some(stdin),
            reporter,
            total: 0,
            rest: Vec::new(),
        };
        let status = loop {
            match lines.recv_timeout(Duration::from_millis(20)) {
                Ok(line) => {
                    if let Err(error) = line
                        .map_err(TuneError::from)
                        .and_then(|line| stream.line(&line))
                    {
                        child.kill();
                        let _ = reader.join();
                        return Err(error);
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                // The reader saw end of output; wait for the exit without spinning.
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    thread::sleep(Duration::from_millis(20));
                }
            }
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {}
                Err(error) => {
                    child.kill();
                    let _ = reader.join();
                    return Err(error.into());
                }
            }
            if cancel.is_cancelled() || Instant::now() >= deadline {
                child.kill();
                let _ = reader.join();
                return Err(if cancel.is_cancelled() {
                    TuneError::Cancelled(format!("worker for {} killed", operation.label))
                } else {
                    TuneError::Timeout(format!(
                        "worker for {} outlived its {:?} budget and was killed",
                        operation.label, operation.timeout
                    ))
                });
            }
        };
        reader
            .join()
            .map_err(|_| TuneError::Worker("the reply reader panicked".to_owned()))?;
        for line in lines.try_iter() {
            stream.line(&line?)?;
        }
        if let Err(error) = written {
            return Err(TuneError::Worker(format!(
                "could not send the request to the worker ({status}): {error}"
            )));
        }
        parse_reply(&stream.rest, &operation.label, &status.to_string())
    }
}

impl WorkerProcesses {
    /// Starts one `oniro-tune worker` in its own process group, its stderr appended to the
    /// operation's log.
    fn spawn(&self, label: &str) -> Result<Child> {
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.log_dir.join(format!("{label}.log")))?;
        let mut command = Command::new(&self.program);
        command
            .arg("worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(log))
            .env(PARENT_PID_ENV, process::id().to_string());
        // Own process group: a terminal's Ctrl-C reaches the parent only, which then decides
        // (cancel, kill) instead of every worker dying mid-write on its own.
        #[cfg(unix)]
        CommandExt::process_group(&mut command, 0);
        command.spawn().map_err(|error| {
            TuneError::Worker(format!(
                "could not start worker {}: {error}",
                self.program.display()
            ))
        })
    }
}

/// The line receiver and its worker stdout reader thread.
struct WorkerOutput {
    /// Lines or read errors sent to the parent.
    lines: mpsc::Receiver<io::Result<Vec<u8>>>,
    /// Handle the parent joins once the worker has stopped.
    reader: JoinHandle<()>,
}

/// Forwards a worker's stdout line by line (at most [`MAX_REPLY_BYTES`] in total, plus one byte so
/// an overflow is detectable) from a reader thread, so the parent can answer reports and still
/// watch the deadline.
#[must_use]
fn read_lines(stdout: ChildStdout) -> WorkerOutput {
    let (send_line, lines) = mpsc::channel();
    let reader = thread::spawn(move || {
        let mut stdout = BufReader::new(stdout.take(MAX_REPLY_BYTES as u64 + 1));
        loop {
            let mut line = Vec::new();
            match stdout.read_until(b'\n', &mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if send_line.send(Ok(line)).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = send_line.send(Err(error));
                    break;
                }
            }
        }
    });
    WorkerOutput { lines, reader }
}

/// How many rung reports a worker may send for `operation`.
#[must_use]
fn request_rungs(reporting: bool, operation: &Operation) -> VecDeque<u64> {
    if reporting {
        operation.rungs.iter().copied().collect()
    } else {
        VecDeque::new()
    }
}

/// Parses a worker's final reply: the last non-empty line of its non-report output.
pub(crate) fn parse_reply(bytes: &[u8], label: &str, status: &str) -> Result<Completed> {
    if bytes.len() > MAX_REPLY_BYTES {
        return Err(TuneError::Worker(format!(
            "the worker for {label} wrote more than {MAX_REPLY_BYTES} bytes to stdout"
        )));
    }
    let text = str::from_utf8(bytes)
        .map_err(|_| TuneError::Worker(format!("the worker for {label} replied non-UTF-8")))?;
    let line = text
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .ok_or_else(|| {
            TuneError::Worker(format!(
                "the worker for {label} exited ({status}) without a reply; see logs/{label}.log"
            ))
        })?;
    let reply: WorkerReply = serde_json::from_str(line).map_err(|error| {
        TuneError::Worker(format!(
            "the worker for {label} ({status}) replied malformed JSON: {error}"
        ))
    })?;
    match reply {
        WorkerReply::Completed {
            run_dir,
            value,
            curve,
            transitions,
        } if value.is_finite() => Ok(Completed {
            run_dir,
            value,
            curve,
            transitions,
        }),
        WorkerReply::Completed { value, .. } => Err(TuneError::Worker(format!(
            "the worker for {label} reported a non-finite value {value}"
        ))),
        WorkerReply::Report { .. } => Err(TuneError::Worker(format!(
            "the worker for {label} ended on a rung report instead of a reply"
        ))),
        WorkerReply::Failed { kind, message } => Err(kind.rebuild(message)),
    }
}

/// Serves one operation over the JSON line protocol.
///
/// It reads one JSON request line from `input`, writes a JSON report line to `output` at each
/// requested rung (reading one decision line back from `input` each time), then one JSON reply
/// line.
///
/// # Errors
///
/// Returns `Err` only when no reply could be produced (an unreadable request or a closed output):
/// an I/O error reading the request or writing the reply, [`TuneError::ResourceCap`] for an
/// oversized request, and [`TuneError::Worker`] for a malformed request or an unencodable reply.
pub fn serve_worker(input: &mut dyn BufRead, output: &mut dyn Write) -> Result<()> {
    let limit = config::MAX_CONFIG_BYTES + 64 * 1024;
    let mut bytes = Vec::new();
    (&mut *input)
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut bytes)?;
    if bytes.len() > limit {
        return Err(TuneError::ResourceCap(format!(
            "the worker request exceeds {limit} bytes"
        )));
    }
    let request: WorkerRequest = serde_json::from_slice(&bytes)
        .map_err(|error| TuneError::Worker(format!("malformed worker request: {error}")))?;
    let outcome = {
        let mut report = |step: u64, value: f64| ask_parent(input, &mut *output, step, value);
        execute(&request, &mut report)
    };
    let reply = match outcome {
        Ok(completed) => WorkerReply::Completed {
            run_dir: completed.run_dir,
            value: completed.value,
            curve: completed.curve,
            transitions: completed.transitions,
        },
        Err(error) => WorkerReply::Failed {
            kind: FailureKind::of(&error),
            message: error.to_string(),
        },
    };
    let line = serde_json::to_string(&reply)
        .map_err(|error| TuneError::Worker(format!("could not encode the reply: {error}")))?;
    writeln!(output, "{line}")?;
    output.flush()?;
    Ok(())
}

/// Sends a rung report to the parent and reads its decision; a parent that cannot be reached or
/// answers anything but `continue` stops the run.
fn ask_parent(input: &mut dyn BufRead, output: &mut dyn Write, step: u64, value: f64) -> bool {
    let Ok(report) = serde_json::to_string(&WorkerReply::Report { step, value }) else {
        return false;
    };
    if writeln!(output, "{report}")
        .and_then(|()| output.flush())
        .is_err()
    {
        return false;
    }
    let mut answer = Vec::new();
    if (&mut *input)
        .take(MAX_DECISION_BYTES)
        .read_until(b'\n', &mut answer)
        .is_err()
    {
        return false;
    }
    matches!(
        serde_json::from_slice(&answer),
        Ok(WorkerDecision::Continue)
    )
}

fn execute(request: &WorkerRequest, report: Reporter<'_>) -> Result<Completed> {
    if request.backend != compiled_backend() {
        return Err(TuneError::Worker(format!(
            "this worker is a `{}`-backend build and its driver a `{}`-backend build; Oniro's \
             backend changes run values, so run both from one build",
            compiled_backend(),
            request.backend
        )));
    }
    let config = RunConfig::from_toml_str(&request.config_toml)
        .map_err(|error| TuneError::Config(error.to_string()))?;
    let operation = Operation {
        config,
        resume_from: request.resume_from.clone(),
        source: request.source,
        episodes: request.episodes,
        curve_window: request.curve_window,
        rungs: request.rungs.clone(),
        timeout: Duration::from_millis(request.timeout_millis),
        label: request.label.clone(),
    };
    run_in_process(&operation, &Cancellation::new(), Some(report))
}

#[cfg(test)]
mod tests;
