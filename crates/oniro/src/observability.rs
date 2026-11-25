//! Run observation and host logging hooks.
//!
//! [`crate::RunObserver`] receives progress and final metrics during managed runs. An error from
//! a callback stops the run at that observation point. The filesystem observer also writes metrics
//! to JSONL.
//!
//! Hosts can forward this crate's `tracing` events to their own sink with
//! `install_signal_bridge` when the `observability` feature is enabled.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[cfg(feature = "observability")]
use std::fmt::Debug;
#[cfg(feature = "observability")]
use tracing::field::{Field, Visit};
#[cfg(feature = "observability")]
use tracing::level_filters::LevelFilter;
#[cfg(feature = "observability")]
use tracing::span::{Attributes, Id, Record};
#[cfg(feature = "observability")]
use tracing::subscriber;

/// One persisted and observable training metric.
///
/// The metric identifies a training step, phase, and name. Its values are numeric fields whose
/// keys depend on the metric; the fields are exposed through accessors and serialized by the
/// filesystem observer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricEvent {
    step: u64,
    phase: String,
    name: String,
    values: BTreeMap<String, f64>,
}

impl MetricEvent {
    /// Create a metric with no numeric values.
    pub fn new(step: u64, phase: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            step,
            phase: phase.into(),
            name: name.into(),
            values: BTreeMap::new(),
        }
    }

    /// Add or replace a numeric value under `name`.
    #[must_use]
    pub fn with_value(mut self, name: impl Into<String>, value: f64) -> Self {
        self.values.insert(name.into(), value);
        self
    }

    /// Return the training step associated with this metric.
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Return the metric phase, such as `train`, `eval`, or `config`.
    #[must_use]
    pub fn phase(&self) -> &str {
        &self.phase
    }

    /// Return the metric's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the numeric values keyed by their metric field names.
    #[must_use]
    pub const fn values(&self) -> &BTreeMap<String, f64> {
        &self.values
    }
}

/// Run lifecycle event delivered through [`RunObserver`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum RunEvent<'a> {
    /// One completed iteration or round. During a running job this can use a generic metric name.
    Progress(&'a MetricEvent),
    /// Authoritative algorithm metrics replacing any generic partial curve.
    MetricsFinalized(&'a [MetricEvent]),
    /// Live config updates applied at one iteration boundary (step, phase `config`, name
    /// `config.update`, one value per updated dotted key holding its effective value); see
    /// [`RunObserver::config_updates`]. The finalized metrics repeat it after the algorithm's own
    /// events.
    #[doc(hidden)]
    ConfigUpdated(&'a MetricEvent),
}

/// One live update of a dotted run-config key (`"ppo.learning_rate"`) requested through
/// [`RunObserver::config_updates`].
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigUpdate {
    key: String,
    value: f64,
}

impl ConfigUpdate {
    pub fn new(key: impl Into<String>, value: f64) -> Self {
        Self {
            key: key.into(),
            value,
        }
    }

    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }
}

/// Extension seam for run telemetry, cancellation, and progress delivery.
///
/// Returning an error aborts training at the observation boundary. Implementations should stay
/// lightweight: calls execute synchronously on the training thread. Oniro's filesystem adapter is
/// best-effort for partial progress, but treats final metric persistence as required.
pub trait RunObserver {
    /// Receive one run event on the training thread.
    ///
    /// # Errors
    ///
    /// An implementation returns an error to abort training at this observation boundary; the
    /// run then fails with that error.
    fn observe(&mut self, event: RunEvent<'_>) -> crate::Result<()>;

    /// Live config updates to apply from the next iteration on, requested once per completed
    /// iteration right after its [`RunEvent::Progress`].
    ///
    /// Only the managed lifecycle asks, and only a run whose algorithm and resolved tier accept
    /// live updates applies them: CPU PPO (`ppo.learning_rate`, `ppo.clip`, `ppo.entropy_coef`,
    /// `ppo.value_coef`, `ppo.gae_lambda`), CPU SAC (`sac.learning_rate`, `sac.alpha_lr`,
    /// `sac.tau`), CPU Dreamer (`dreamer.actor_lr`, `dreamer.critic_lr`, `dreamer.entropy_coef`,
    /// `dreamer.lambda`) and CPU TD-MPC2, whose keys are its collection and planner settings
    /// (`tdmpc2.horizon`, `tdmpc2.explore_start`, `tdmpc2.explore_end` on a discrete env;
    /// `tdmpc2_continuous.horizon`, `tdmpc2_continuous.plan_samples`,
    /// `tdmpc2_continuous.plan_pi_samples`, `tdmpc2_continuous.plan_elites`,
    /// `tdmpc2_continuous.plan_iters`, `tdmpc2_continuous.plan_temperature`,
    /// `tdmpc2_continuous.plan_init_std`, `tdmpc2_continuous.plan_min_std` and
    /// `tdmpc2_continuous.explore_std` on a continuous one).
    /// Model-based runs apply them at the next round. An integer field takes only a whole value.
    /// Any other key or run, a non-finite value or one the config's validation refuses aborts
    /// the run with `InvalidConfig`. Applied updates are reported as
    /// [`RunEvent::ConfigUpdated`] and kept in `metrics.jsonl`; the archived `config.toml` and
    /// resume keep the requested config, so a resumed run starts from the config it is given.
    #[doc(hidden)]
    fn config_updates(&mut self, _progress: &MetricEvent) -> crate::Result<Vec<ConfigUpdate>> {
        Ok(Vec::new())
    }

    /// The in-run population controller this observer drives, if any.
    ///
    /// A managed run whose observers offer one controller trains [`PopulationController::members`]
    /// members of its algorithm in one process, sharing the expensive substrate; at most one
    /// observer may offer one. CPU SAC (members share the lanes and replay) and CPU PPO (each
    /// member owns an equal block of the lanes and its normalization statistics) accept a
    /// population. CPU Dreamer (members share the world model and replay) and CPU TD-MPC2
    /// (members share everything learned and differ in collection and planner settings) accept
    /// one only from a controller that opts in ([`PopulationController::experimental`]). Any
    /// other run refuses it before training. Each member starts from the run config with
    /// [`PopulationController::params`] applied, through the same allow-list and validation as
    /// [`Self::config_updates`], which a population run refuses.
    #[doc(hidden)]
    fn population(&mut self) -> Option<&mut dyn PopulationController> {
        None
    }
}

/// One member's measurement at a population boundary.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemberReport {
    /// The member's index, `0..members`.
    pub member: usize,
    /// The run's monotone progress: environment transitions collected so far, shared by every
    /// member.
    pub progress: f64,
    /// The member's greedy evaluation return at this boundary.
    pub fitness: f64,
    /// Whether the member's evaluation and its last update loss are finite (for Dreamer, whether
    /// its evaluation is finite and its actor-critic has not diverged). An unhealthy member must
    /// never donate.
    pub healthy: bool,
}

/// One exploit decision: copy member `donor`'s learner state into `recipient`, then give
/// the recipient the donor's parameters with `updates` applied.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub struct MemberExploit {
    pub recipient: usize,
    pub donor: usize,
    pub updates: Vec<ConfigUpdate>,
}

/// Choose which learner states a population copies at each evaluation.
///
/// The trainer supplies every member's report in member order and applies the returned exploits
/// in list order. Given the same reports, return the same decisions so a seeded run can replay.
#[doc(hidden)]
pub trait PopulationController {
    /// The population size, at least 1 and at most [`MAX_POPULATION_MEMBERS`].
    fn members(&self) -> usize;
    /// The live-key values `member` currently trains with (for example
    /// `sac.learning_rate`), applied to the run config at the start of the run.
    fn params(&self, member: usize) -> crate::Result<Vec<ConfigUpdate>>;
    /// Report every member at the evaluation boundary `step` and return the exploits to apply.
    fn decide(&mut self, step: u64, reports: &[MemberReport]) -> crate::Result<Vec<MemberExploit>>;
    /// The member to deploy: the run's final policy and `final_metric` come from it. `None`
    /// before any boundary, when the run deploys member 0.
    fn best(&self) -> Option<usize>;
    /// The controller's opaque state, stored once in the run's checkpoint.
    fn snapshot(&self) -> crate::Result<serde_json::Value>;
    /// Restore a [`Self::snapshot`] when the run resumes a population checkpoint.
    fn restore(&mut self, snapshot: &serde_json::Value) -> crate::Result<()>;
    /// Opt in to the experimental populations of the model-based families (Dreamer, TD-MPC2),
    /// whose benefit is unmeasured. Default: no, and those families refuse the controller.
    fn experimental(&self) -> bool {
        false
    }
}

/// The largest in-run population a run accepts.
#[doc(hidden)]
pub const MAX_POPULATION_MEMBERS: usize = 16;

impl<F> RunObserver for F
where
    F: for<'a> FnMut(RunEvent<'a>) -> crate::Result<()>,
{
    fn observe(&mut self, event: RunEvent<'_>) -> crate::Result<()> {
        self(event)
    }
}

/// Observer adapter that emits structured `tracing` events.
///
/// It is a no-op when the `observability` feature is disabled.
#[derive(Debug, Default, Clone, Copy)]
pub struct TracingObserver;

impl RunObserver for TracingObserver {
    fn observe(&mut self, event: RunEvent<'_>) -> crate::Result<()> {
        #[cfg(feature = "observability")]
        match event {
            RunEvent::Progress(metric) => tracing::debug!(
                target: "oniro::run",
                step = metric.step(),
                phase = metric.phase(),
                metric = metric.name(),
                values = ?metric.values(),
                "training progress"
            ),
            RunEvent::MetricsFinalized(metrics) => tracing::info!(
                target: "oniro::run",
                metric_count = metrics.len(),
                "training metrics finalized"
            ),
            RunEvent::ConfigUpdated(update) => tracing::info!(
                target: "oniro::run",
                step = update.step(),
                values = ?update.values(),
                "live config updated"
            ),
        }

        #[cfg(not(feature = "observability"))]
        let _ = event;

        Ok(())
    }
}

/// Severity of a signal handed to a host bridge, mirroring `tracing::Level` without putting the
/// facade's own types on this crate's public surface.
///
/// The declaration order follows verbosity, so `signal <= max` reads as "at most this verbose":
/// [`SignalLevel::Error`] is the least verbose and [`SignalLevel::Trace`] the most.
#[cfg(feature = "observability")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SignalLevel {
    /// Error events; least verbose level.
    Error,
    /// Warning events.
    Warn,
    /// Informational events.
    Info,
    /// Debug events.
    Debug,
    /// Trace events; most verbose level.
    Trace,
}

#[cfg(feature = "observability")]
impl SignalLevel {
    const fn from_tracing(level: tracing::Level) -> Self {
        match level {
            tracing::Level::ERROR => Self::Error,
            tracing::Level::WARN => Self::Warn,
            tracing::Level::INFO => Self::Info,
            tracing::Level::DEBUG => Self::Debug,
            tracing::Level::TRACE => Self::Trace,
        }
    }

    #[must_use]
    const fn as_filter(self) -> LevelFilter {
        use tracing::level_filters::LevelFilter;
        match self {
            Self::Error => LevelFilter::ERROR,
            Self::Warn => LevelFilter::WARN,
            Self::Info => LevelFilter::INFO,
            Self::Debug => LevelFilter::DEBUG,
            Self::Trace => LevelFilter::TRACE,
        }
    }
}

/// The `target` prefix a `tracing` event must carry to reach a host bridge.
///
/// This is the bridge's cardinality and volume bound, and it is deliberately a PREFIX of this
/// workspace's own crate names rather than "everything the process emits": the dependency
/// `gymnasium_rs` alone contributes 80 `tracing` call sites (dataset writers, Python transition
/// backends, the TUI runner) that a browser console must not receive, and `wgpu`/`burn` add more.
/// A non-matching call site registers `Interest::never()` on first use and is free from then on.
#[cfg(feature = "observability")]
const BRIDGE_TARGET_PREFIX: &str = "oniro";

/// Forwards this crate's `tracing` events to a host-owned sink.
///
/// Deliberately span-blind: it answers `new_span` with a constant id and ignores enter/exit, so it
/// allocates nothing per span and cannot grow state for a long run. Only events are forwarded.
#[cfg(feature = "observability")]
struct SignalBridge {
    max_level: SignalLevel,
    sink: fn(SignalLevel, &str, &str),
}

#[cfg(feature = "observability")]
impl SignalBridge {
    #[must_use]
    fn accepts(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target().starts_with(BRIDGE_TARGET_PREFIX)
            && SignalLevel::from_tracing(*metadata.level()) <= self.max_level
    }
}

/// Render the message first, followed by ` key=value` fields in declaration order.
///
/// Escape line breaks so one event always fits on one line. Call sites fix the set of field
/// names.
#[cfg(feature = "observability")]
#[derive(Default)]
struct SignalRender {
    message: String,
    fields: String,
}

#[cfg(feature = "observability")]
impl SignalRender {
    #[must_use]
    fn finish(self) -> String {
        let Self {
            mut message,
            fields,
        } = self;
        message.push_str(&fields);
        message.replace('\r', "\\r").replace('\n', "\\n")
    }
}

#[cfg(feature = "observability")]
impl Visit for SignalRender {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            use std::fmt::Write as _;
            let _ = write!(self.fields, " {}={value}", field.name());
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        use std::fmt::Write as _;
        if field.name() == "message" {
            // `tracing` records the message through this method with a value whose `Debug` is the
            // formatted arguments, so this yields the message text without added quotes.
            let _ = write!(self.message, "{value:?}");
        } else {
            let _ = write!(self.fields, " {}={value:?}", field.name());
        }
    }
}

#[cfg(feature = "observability")]
impl tracing::Subscriber for SignalBridge {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        self.accepts(metadata)
    }

    fn max_level_hint(&self) -> Option<LevelFilter> {
        Some(self.max_level.as_filter())
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        // One constant, non-zero id for every span: this bridge carries events only.
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let metadata = event.metadata();
        if !self.accepts(metadata) {
            return;
        }
        let mut render = SignalRender::default();
        event.record(&mut render);
        (self.sink)(
            SignalLevel::from_tracing(*metadata.level()),
            metadata.target(),
            &render.finish(),
        );
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

/// Forward this crate's `tracing` events to a host-owned `sink`.
///
/// The sink receives `(level, target, message)` for events up to `max_level` whose target starts
/// with `oniro`. The bridge ignores spans.
///
/// Returns `true` on installation. If a global `tracing` subscriber already occupies the
/// process-wide slot, it keeps receiving events and this call returns `false` without connecting
/// the sink.
#[cfg(feature = "observability")]
#[must_use]
pub fn install_signal_bridge(max_level: SignalLevel, sink: fn(SignalLevel, &str, &str)) -> bool {
    subscriber::set_global_default(SignalBridge { max_level, sink }).is_ok()
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "observability")]
    use std::sync::Mutex;
    #[cfg(feature = "observability")]
    use tracing::subscriber;
    fn accepts_observer(_: impl super::RunObserver) {}

    #[test]
    fn closures_are_observer_adapters() {
        accepts_observer(|_: super::RunEvent<'_>| Ok(()));
    }

    /// A host's sink reads one signal per line, so a value holding a line break must not forge a
    /// second one.
    #[cfg(feature = "observability")]
    #[test]
    fn signals_stay_on_one_line_when_values_hold_line_breaks() {
        static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn sink(_: super::SignalLevel, _: &str, line: &str) {
            LINES
                .lock()
                .expect("the lock is not poisoned")
                .push(line.to_owned());
        }
        let bridge = super::SignalBridge {
            max_level: super::SignalLevel::Info,
            sink,
        };
        subscriber::with_default(bridge, || {
            let path = "a\nforged";
            tracing::info!(target: "oniro::test", path, "first\r\nsecond");
        });
        assert_eq!(
            *LINES.lock().expect("the lock is not poisoned"),
            ["first\\r\\nsecond path=a\\nforged"]
        );
    }

    /// Verbosity ordering is what `install_signal_bridge`'s `max_level` argument means, so pin it:
    /// a host asking for `Info` must accept warnings and errors and reject debug/trace.
    #[cfg(feature = "observability")]
    #[test]
    fn signal_levels_order_by_verbosity() {
        use super::SignalLevel;
        assert!(SignalLevel::Error < SignalLevel::Warn);
        assert!(SignalLevel::Warn < SignalLevel::Info);
        assert!(SignalLevel::Info < SignalLevel::Debug);
        assert!(SignalLevel::Debug < SignalLevel::Trace);
    }
}
