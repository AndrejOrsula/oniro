//! Hidden shared console reporter for browser action-smoothness events.
//!
//! Browser frontends opt in by constructing this reporter. It retains only the pooled
//! per-dimension aggregate and emits each accepted interval as a standalone JSON string.

use serde::Serialize;

use crate::toolkit::smoothness;
use crate::toolkit::smoothness::{
    Aggregate, MAX_DECISIONS, MAX_LANES, MAX_SCALARS, MAX_TOTAL_SCALARS,
};
use crate::{MetricEvent, registry};
use std::fmt;
use std::fmt::{Debug, Formatter};

const PROTOCOL: &str = "oniro.action-smoothness";
const SCHEMA_VERSION: u32 = 1;
const MAX_DIMENSIONS: usize = 65_536;
const MAX_EXACT_COUNT: u64 = 1 << 53;

/// Backend tier included in every browser smoothness record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BrowserMeasurementTier {
    Cpu,
    Gpu,
}

/// Identity shared by all interval and terminal records for one browser session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrowserMeasurementIdentity {
    run_id: String,
    family: String,
    env: String,
    seed: String,
    tier: BrowserMeasurementTier,
}

impl BrowserMeasurementIdentity {
    pub fn try_new(
        run_id: u64,
        family: impl Into<String>,
        env: impl Into<String>,
        seed: u64,
        tier: BrowserMeasurementTier,
    ) -> crate::Result<Self> {
        let identity = Self {
            run_id: run_id.to_string(),
            family: family.into(),
            env: env.into(),
            seed: seed.to_string(),
            tier,
        };
        if registry::find_algo(&identity.family).is_none_or(|algo| algo.name() != identity.family) {
            return Err(invalid("family must be a canonical selector"));
        }
        if identity.env.is_empty()
            || identity.env.len() > 256
            || identity.env.chars().any(char::is_control)
        {
            return Err(invalid(
                "env must be nonempty and contain no control characters",
            ));
        }
        Ok(identity)
    }
}

/// Terminal browser session outcome. Pause has no terminal representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BrowserMeasurementStatus {
    Completed,
    Stopped,
    Failed,
    Reset,
    Restarted,
}

#[derive(Serialize)]
struct Record<'a, T> {
    protocol: &'static str,
    schema_version: u32,
    kind: &'static str,
    run_id: &'a str,
    family: &'a str,
    env: &'a str,
    seed: &'a str,
    tier: BrowserMeasurementTier,
    event: Option<T>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<BrowserMeasurementStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    intervals: Option<u64>,
}

/// Bounded reporter. The event count is exact up to f64's integer range, and no interval history
/// or action samples are retained.
pub struct BrowserSmoothnessReporter {
    identity: BrowserMeasurementIdentity,
    aggregate: Option<Aggregate>,
    intervals: u64,
    last_step: Option<u64>,
    terminal: bool,
}

impl Debug for BrowserSmoothnessReporter {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BrowserSmoothnessReporter")
            .field("identity", &self.identity)
            .field("has_aggregate", &self.aggregate.is_some())
            .field("intervals", &self.intervals)
            .field("last_step", &self.last_step)
            .field("terminal", &self.terminal)
            .finish()
    }
}

impl BrowserSmoothnessReporter {
    #[must_use]
    pub const fn new(identity: BrowserMeasurementIdentity) -> Self {
        Self {
            identity,
            aggregate: None,
            intervals: 0,
            last_step: None,
            terminal: false,
        }
    }

    /// Accept and serialize one completed interval. A malformed event leaves all accepted state
    /// unchanged, so a later failure summary still describes the completed intervals.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "public API called by the browser crates; borrowing would break their callers"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "The event dimension is finite, integral, and bounded by MAX_DIMENSIONS before conversion to usize."
    )]
    pub fn record_interval(&mut self, event: MetricEvent) -> crate::Result<String> {
        if self.terminal {
            return Err(invalid("reporter is already finalized"));
        }
        let intervals = self
            .intervals
            .checked_add(1)
            .filter(|count| *count <= MAX_EXACT_COUNT)
            .ok_or_else(|| invalid("interval count exceeds the exact f64 integer range"))?;
        let mut aggregate = if let Some(current) = &self.aggregate {
            current.clone()
        } else {
            let dimensions = event
                .values()
                .get("dimensions")
                .copied()
                .filter(|value| {
                    value.is_finite()
                        && value.fract() == 0.0
                        && *value >= 1.0
                        && *value <= MAX_DIMENSIONS as f64
                })
                .ok_or_else(|| invalid("event has an invalid dimension count"))?
                as usize;
            Aggregate::new(dimensions)
        };
        aggregate.add_event(&event)?;
        let line = Self::serialize(Record {
            protocol: PROTOCOL,
            schema_version: SCHEMA_VERSION,
            kind: "interval",
            run_id: &self.identity.run_id,
            family: &self.identity.family,
            env: &self.identity.env,
            seed: &self.identity.seed,
            tier: self.identity.tier,
            event: Some(&event),
            status: None,
            intervals: None,
        })?;
        self.aggregate = Some(aggregate);
        self.intervals = intervals;
        self.last_step = Some(event.step());
        Ok(line)
    }

    /// Finalize exactly once and serialize the pooled summary. Unfinished collector state is not
    /// part of this reporter and therefore cannot be accidentally flushed here.
    pub fn finish(&mut self, status: BrowserMeasurementStatus) -> crate::Result<String> {
        if self.terminal {
            return Err(invalid("reporter is already finalized"));
        }
        let event = match (&self.aggregate, self.last_step) {
            (Some(aggregate), Some(step)) => {
                Some(aggregate.values(MetricEvent::new(step, "train", smoothness::EVENT))?)
            }
            (None, None) => None,
            _ => return Err(invalid("reporter aggregate is inconsistent")),
        };
        let line = Self::serialize(Record {
            protocol: PROTOCOL,
            schema_version: SCHEMA_VERSION,
            kind: "summary",
            run_id: &self.identity.run_id,
            family: &self.identity.family,
            env: &self.identity.env,
            seed: &self.identity.seed,
            tier: self.identity.tier,
            event,
            status: Some(status),
            intervals: Some(self.intervals),
        })?;
        self.terminal = true;
        Ok(line)
    }

    fn serialize<T: Serialize>(record: T) -> crate::Result<String> {
        serde_json::to_string(&record).map_err(|error| {
            crate::OniroError::Component(format!("browser smoothness JSON: {error}"))
        })
    }
}

#[must_use]
fn invalid(message: &str) -> crate::OniroError {
    crate::OniroError::InvalidConfig(format!("browser smoothness reporter: {message}"))
}

/// Allocation sizes of the browser smoothness collector's retained action windows.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SmoothnessWindowMemory {
    /// Combined size of all retained action windows in bytes.
    pub aggregate_bytes: u64,
    /// Size of the largest individual lane window in bytes.
    pub largest_lane_allocation_bytes: u64,
}

/// Exact preflight size of the opted-in collector's retained action windows.
///
/// The bounded per-lane collector eagerly allocates one `f32` for each of
/// `lanes × action_dimensions × 256` decisions. The validation matches the collector's 65,536
/// scalar per-lane and 1,048,576 scalar total limits.
#[doc(hidden)]
pub fn smoothness_window_memory_bytes(
    lanes: usize,
    action_dimensions: usize,
) -> crate::Result<SmoothnessWindowMemory> {
    let lanes = u64::try_from(lanes).map_err(|_| invalid("lane count exceeds u64"))?;
    let dimensions =
        u64::try_from(action_dimensions).map_err(|_| invalid("dimension count exceeds u64"))?;
    if lanes == 0 || lanes > MAX_LANES as u64 || dimensions == 0 {
        return Err(invalid("expected 1..=1024 lanes and nonzero dimensions"));
    }
    let lane_scalars = dimensions
        .checked_mul(MAX_DECISIONS as u64)
        .filter(|&count| count <= MAX_SCALARS as u64)
        .ok_or_else(|| invalid("lane window exceeds 65536 scalars"))?;
    let all_scalars = lane_scalars
        .checked_mul(lanes)
        .filter(|&count| count <= MAX_TOTAL_SCALARS as u64)
        .ok_or_else(|| invalid("all lane windows exceed 1048576 scalars"))?;
    let bytes = all_scalars
        .checked_mul(u64::try_from(size_of::<f32>()).unwrap_or(4))
        .ok_or_else(|| invalid("collector byte count overflows"))?;
    let largest = lane_scalars
        .checked_mul(4)
        .ok_or_else(|| invalid("largest lane allocation overflows"))?;
    Ok(SmoothnessWindowMemory {
        aggregate_bytes: bytes,
        largest_lane_allocation_bytes: largest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toolkit::smoothness::ActionMeasurements;

    #[must_use]
    fn identity() -> BrowserMeasurementIdentity {
        BrowserMeasurementIdentity::try_new(
            12,
            "ppo",
            "Pendulum-v1",
            42,
            BrowserMeasurementTier::Cpu,
        )
        .expect("test fixture operation succeeds")
    }

    #[must_use]
    fn event(step: u64, samples: usize, metric: f64) -> MetricEvent {
        let samples = samples as u64;
        let first = samples.saturating_sub(1);
        let third = samples.saturating_sub(3);
        let mut event = MetricEvent::new(step, "train", "action.smoothness")
            .with_value("version", 1.0)
            .with_value("dimensions", 1.0)
            .with_value("window_decisions", 256.0)
            .with_value("windows", 1.0)
            .with_value("decisions", samples as f64)
            .with_value("spectral_decisions", samples as f64)
            .with_value("first_differences", first as f64)
            .with_value("third_differences", third as f64)
            .with_value("saturation_decisions", samples as f64)
            .with_value("dimension.0.spectral_sm", metric)
            .with_value("dimension.0.saturation_fraction", metric)
            .with_value("spectral_sm", metric)
            .with_value("saturation_fraction", metric);
        if first > 0 {
            event = event
                .with_value("dimension.0.mean_abs_first_difference", metric)
                .with_value("mean_abs_first_difference", metric);
        }
        if third > 0 {
            event = event
                .with_value("dimension.0.mean_abs_third_difference", metric)
                .with_value("mean_abs_third_difference", metric);
        }
        event
    }

    #[must_use]
    fn field(line: &str, path: &[&str]) -> f64 {
        let value: serde_json::Value =
            serde_json::from_str(line).expect("test fixture operation succeeds");
        path.iter()
            .fold(&value, |value, key| &value[*key])
            .as_f64()
            .unwrap_or_else(|| panic!("missing numeric path {path:?} in {value}"))
    }

    #[test]
    fn pooled_metrics_use_each_metric_denominator() {
        let mut reporter = BrowserSmoothnessReporter::new(identity());
        reporter
            .record_interval(event(4, 2, 0.0))
            .expect("record_interval succeeds");
        reporter
            .record_interval(event(8, 4, 1.0))
            .expect("record_interval succeeds");
        let summary = reporter
            .finish(BrowserMeasurementStatus::Completed)
            .expect("finish succeeds");
        assert_eq!(
            field(&summary, &["event", "values", "spectral_sm"]),
            2.0 / 3.0
        );
        assert_eq!(
            field(&summary, &["event", "values", "mean_abs_first_difference"]),
            0.75
        );
        assert_eq!(
            field(&summary, &["event", "values", "mean_abs_third_difference"]),
            1.0
        );
        assert_eq!(
            field(&summary, &["event", "values", "saturation_fraction"]),
            2.0 / 3.0
        );
        assert_eq!(field(&summary, &["event", "step"]), 8.0);
        assert_eq!(field(&summary, &["intervals"]), 2.0);
        reporter
            .finish(BrowserMeasurementStatus::Stopped)
            .expect_err("finish is refused");
        reporter
            .record_interval(event(9, 4, 1.0))
            .expect_err("record_interval is refused");
    }

    #[test]
    fn zero_interval_summary_has_null_event() {
        let mut reporter = BrowserSmoothnessReporter::new(identity());
        let summary = reporter
            .finish(BrowserMeasurementStatus::Failed)
            .expect("finish succeeds");
        let value: serde_json::Value = serde_json::from_str(&summary).expect("from_str succeeds");
        assert!(value["event"].is_null());
        assert_eq!(value["intervals"], 0);
        assert_eq!(value["status"], "failed");
    }

    #[test]
    fn identity_accepts_registered_canonical_families_only() {
        BrowserMeasurementIdentity::try_new(
            12,
            "sac_continuous",
            "Pendulum-v1",
            42,
            BrowserMeasurementTier::Cpu,
        )
        .expect_err("BrowserMeasurementIdentity::try_new is refused");
        BrowserMeasurementIdentity::try_new(
            12,
            "sac",
            "Pendulum-v1",
            42,
            BrowserMeasurementTier::Cpu,
        )
        .expect("BrowserMeasurementIdentity::try_new succeeds");
    }

    #[test]
    fn malformed_event_does_not_damage_completed_state() {
        let mut reporter = BrowserSmoothnessReporter::new(identity());
        reporter
            .record_interval(event(2, 4, 0.25))
            .expect("record_interval succeeds");
        let malformed = event(3, 4, f64::NAN);
        reporter
            .record_interval(malformed)
            .expect_err("record_interval is refused");
        let unknown_non_finite = event(3, 4, 0.5).with_value("unknown", f64::INFINITY);
        reporter
            .record_interval(unknown_non_finite)
            .expect_err("record_interval is refused");
        let oversized_dimensions =
            event(3, 4, 0.5).with_value("dimensions", (1_u64 << 32) as f64 + 1.0);
        reporter
            .record_interval(oversized_dimensions)
            .expect_err("record_interval is refused");
        let summary = reporter
            .finish(BrowserMeasurementStatus::Failed)
            .expect("finish succeeds");
        assert_eq!(field(&summary, &["event", "values", "spectral_sm"]), 0.25);
        assert_eq!(field(&summary, &["intervals"]), 1.0);
    }

    #[test]
    fn finite_but_impossible_window_counts_are_refused_atomically() {
        let mut reporter = BrowserSmoothnessReporter::new(identity());
        reporter
            .record_interval(event(2, 4, 0.25))
            .expect("record_interval succeeds");

        let impossible_differences = event(3, 4, 0.5)
            .with_value("windows", 1.0)
            .with_value("decisions", 1.0)
            .with_value("spectral_decisions", 1.0)
            .with_value("first_differences", 1.0)
            .with_value("third_differences", 1.0)
            .with_value("saturation_decisions", 1.0);
        reporter
            .record_interval(impossible_differences)
            .expect_err("record_interval is refused");

        let overlong_window = event(4, 4, 0.5)
            .with_value("decisions", 257.0)
            .with_value("spectral_decisions", 257.0)
            .with_value("first_differences", 256.0)
            .with_value("third_differences", 254.0)
            .with_value("saturation_decisions", 257.0);
        reporter
            .record_interval(overlong_window)
            .expect_err("record_interval is refused");

        let summary = reporter
            .finish(BrowserMeasurementStatus::Failed)
            .expect("finish succeeds");
        assert_eq!(field(&summary, &["intervals"]), 1.0);
        assert_eq!(field(&summary, &["event", "values", "decisions"]), 4.0);
    }

    #[test]
    fn count_overflow_refuses_interval_without_changing_accepted_summary() {
        let mut reporter = BrowserSmoothnessReporter::new(identity());
        let windows = MAX_EXACT_COUNT / 256;
        let full_range = event(2, 4, 0.25)
            .with_value("windows", windows as f64)
            .with_value("decisions", MAX_EXACT_COUNT as f64)
            .with_value("spectral_decisions", MAX_EXACT_COUNT as f64)
            .with_value("first_differences", (MAX_EXACT_COUNT - windows) as f64)
            .with_value("third_differences", (MAX_EXACT_COUNT - 3 * windows) as f64)
            .with_value("saturation_decisions", MAX_EXACT_COUNT as f64);
        reporter
            .record_interval(full_range.clone())
            .expect("record_interval succeeds");
        reporter
            .record_interval(full_range)
            .expect_err("record_interval is refused");
        let summary = reporter
            .finish(BrowserMeasurementStatus::Failed)
            .expect("finish succeeds");
        assert_eq!(field(&summary, &["intervals"]), 1.0);
        assert_eq!(
            field(&summary, &["event", "values", "decisions"]),
            MAX_EXACT_COUNT as f64
        );
    }

    #[test]
    fn accepts_native_collector_windows_at_each_boundary_length() {
        let mut reporter = BrowserSmoothnessReporter::new(identity());
        for (interval, length) in [1, 2, 3, 256].into_iter().enumerate() {
            let mut measurements =
                ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
            for index in 0..length {
                let action = index as f32 / length as f32;
                measurements
                    .record(0, &[action], index + 1 == length)
                    .expect("record succeeds");
            }
            reporter
                .record_interval(
                    measurements
                        .finish(interval as u64)
                        .expect("finish succeeds"),
                )
                .expect("record_interval succeeds");
        }
        let summary = reporter
            .finish(BrowserMeasurementStatus::Completed)
            .expect("finish succeeds");
        let value: serde_json::Value = serde_json::from_str(&summary).expect("from_str succeeds");
        assert_eq!(value["intervals"], 4);
        assert_eq!(value["event"]["values"]["windows"], 4.0);
        assert_eq!(value["event"]["values"]["decisions"], 262.0);
        assert_eq!(value["event"]["values"]["spectral_decisions"], 261.0);
        assert_eq!(value["event"]["values"]["first_differences"], 258.0);
        assert_eq!(value["event"]["values"]["third_differences"], 253.0);
    }

    #[test]
    fn interval_json_has_protocol_identity_and_original_event() {
        let mut reporter = BrowserSmoothnessReporter::new(identity());
        let line = reporter
            .record_interval(event(7, 4, 0.5))
            .expect("record_interval succeeds");
        let value: serde_json::Value = serde_json::from_str(&line).expect("from_str succeeds");
        assert_eq!(value["protocol"], PROTOCOL);
        assert_eq!(value["schema_version"], SCHEMA_VERSION);
        assert_eq!(value["kind"], "interval");
        assert_eq!(value["run_id"], "12");
        assert_eq!(value["seed"], "42");
        assert_eq!(value["tier"], "cpu");
        assert_eq!(value["event"]["step"], 7);
    }

    #[test]
    fn identity_requires_decimal_ids_and_canonical_family() {
        BrowserMeasurementIdentity::try_new(
            1,
            "ppo_continuous",
            "Pendulum",
            1,
            BrowserMeasurementTier::Gpu,
        )
        .expect_err("BrowserMeasurementIdentity::try_new is refused");
    }

    #[test]
    fn window_memory_matches_collector_bounds_and_refuses_oversized_shapes() {
        assert_eq!(
            smoothness_window_memory_bytes(4, 1).expect("smoothness_window_memory_bytes succeeds"),
            SmoothnessWindowMemory {
                aggregate_bytes: 4 * 256 * 4,
                largest_lane_allocation_bytes: 256 * 4
            }
        );
        assert_eq!(
            smoothness_window_memory_bytes(16, 3).expect("smoothness_window_memory_bytes succeeds"),
            SmoothnessWindowMemory {
                aggregate_bytes: 16 * 3 * 256 * 4,
                largest_lane_allocation_bytes: 3 * 256 * 4
            }
        );
        assert_eq!(
            smoothness_window_memory_bytes(1_024, 1)
                .expect("smoothness_window_memory_bytes succeeds"),
            SmoothnessWindowMemory {
                aggregate_bytes: 1_024 * 256 * 4,
                largest_lane_allocation_bytes: 256 * 4
            }
        );
        smoothness_window_memory_bytes(1, 257)
            .expect_err("smoothness_window_memory_bytes is refused");
        assert_eq!(
            smoothness_window_memory_bytes(1_024, 4)
                .expect("smoothness_window_memory_bytes succeeds"),
            SmoothnessWindowMemory {
                aggregate_bytes: 1_048_576 * 4,
                largest_lane_allocation_bytes: 4 * 256 * 4
            }
        );
        smoothness_window_memory_bytes(1_024, 5)
            .expect_err("smoothness_window_memory_bytes is refused");
        smoothness_window_memory_bytes(0, 1)
            .expect_err("smoothness_window_memory_bytes is refused");
    }
}
