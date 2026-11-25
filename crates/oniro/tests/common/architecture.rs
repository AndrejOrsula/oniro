//! Shared result checks for integration and unit tests.
//!
//! x86-64 results must match exactly. On aarch64, single-step results may differ by up to
//! [`AARCH64_SINGLE_STEP_ULPS`] ULPs; repeated runs must match, stay finite, and keep their length.
//! Do not update saved values from aarch64.
#![allow(dead_code, reason = "each target uses the subset it needs")]

use std::fmt::Debug;
/// Whether results must match saved values bit for bit on this target.
pub const EXACT_GOLDENS: bool = !cfg!(target_arch = "aarch64");

/// Maximum allowed difference for aarch64 single-step outputs, in f32 ULPs.
pub const AARCH64_SINGLE_STEP_ULPS: u64 = 8;

/// Distance in representable `f32` steps; `None` if either value is not finite.
#[must_use]
pub fn f32_ulps(a: f32, b: f32) -> Option<u64> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let key = |x: f32| -> i64 {
        let bits = i64::from(x.to_bits().cast_signed());
        if bits < 0 {
            i64::from(i32::MIN) - bits
        } else {
            bits
        }
    };
    Some((key(a) - key(b)).unsigned_abs())
}

/// Whether a single-step result matches its expected value.
#[must_use]
pub fn single_step_matches(actual: f32, expected: f32) -> bool {
    if EXACT_GOLDENS {
        actual.to_bits() == expected.to_bits()
    } else {
        f32_ulps(actual, expected).is_some_and(|ulps| ulps <= AARCH64_SINGLE_STEP_ULPS)
    }
}

/// Run a multi-step training test. On x86-64, run it once. On aarch64, run it twice and require
/// identical results. Rust's `Debug` format preserves finite `f32` bits; the trace and JSONL checks
/// also require finite values.
#[must_use]
pub fn repeatable<T: Debug>(context: &str, run: impl Fn() -> T) -> T {
    let first = run();
    if !EXACT_GOLDENS {
        let again = run();
        assert_eq!(
            format!("{first:?}"),
            format!("{again:?}"),
            "{context}: two runs on this architecture must be bit-identical"
        );
    }
    first
}

/// Actual and saved values for one named training trace.
pub struct TraceComparison<'a> {
    /// Name used in assertion diagnostics.
    pub label: &'a str,
    /// Values produced by this run.
    pub actual: &'a [f32],
    /// Saved reference values.
    pub expected: &'a [f32],
}

impl<'a> TraceComparison<'a> {
    /// Compare the named trace with its saved values.
    #[must_use]
    pub const fn new(label: &'a str, actual: &'a [f32], expected: &'a [f32]) -> Self {
        Self {
            label,
            actual,
            expected,
        }
    }
}

/// On aarch64, require each trace to keep its expected length and contain only finite values.
pub fn assert_traces_well_formed(context: &str, traces: &[TraceComparison<'_>]) {
    for TraceComparison {
        label,
        actual,
        expected,
    } in traces
    {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{context}: {label} must keep the expected length on this architecture"
        );
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "{context}: {label} must stay finite: {actual:?}"
        );
    }
}
