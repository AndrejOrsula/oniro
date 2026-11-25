//! Helpers that compare integration test results with saved values.

// Each integration test binary uses a different subset of the shared reporter helpers.
#![allow(
    dead_code,
    reason = "Each integration test binary uses a different subset of the shared reporter helpers."
)]

use std::fmt::Write as _;

use super::architecture::TraceComparison;
use super::{EXACT, architecture};
use std::{env, thread};

/// Distance between two finite `f32` values, measured in representable steps. This distinguishes
/// a small rounding difference from a larger change in the training result.
#[must_use]
fn ulp_distance(a: f32, b: f32) -> Option<i64> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    // Map sign-magnitude float ordering onto monotonic integers so the subtraction stays meaningful
    // across zero.
    let key = |x: f32| -> i64 {
        let bits = i64::from(x.to_bits().cast_signed());
        if bits < 0 {
            i64::from(i32::MIN) - bits
        } else {
            bits
        }
    };
    Some((key(a) - key(b)).abs())
}

/// First index where traces differ. A length mismatch also counts.
#[must_use]
fn first_divergence(actual: &[f32], expected: &[f32]) -> Option<usize> {
    if actual.len() != expected.len() {
        return Some(actual.len().min(expected.len()));
    }
    actual
        .iter()
        .zip(expected)
        .position(|(actual_value, expected_value)| actual_value != expected_value)
}

#[must_use]
fn describe(label: &str, actual: &[f32], expected: &[f32], out: &mut String) -> bool {
    let Some(index) = first_divergence(actual, expected) else {
        let _ = writeln!(out, "  {label:<26} OK ({} values)", actual.len());
        return true;
    };
    if actual.len() == expected.len() {
        let (actual_value, expected_value) = (actual[index], expected[index]);
        let ulps = ulp_distance(actual_value, expected_value)
            .map_or_else(|| "n/a (non-finite)".to_string(), |u| u.to_string());
        let _ = writeln!(
            out,
            "  {label:<26} DIVERGES at index {index} of {}: actual {actual_value:?} expected {expected_value:?} \
             (abs diff {:e}, {ulps} ULP)",
            actual.len(),
            (f64::from(actual_value) - f64::from(expected_value)).abs()
        );
    } else {
        let _ = writeln!(
            out,
            "  {label:<26} LENGTH MISMATCH actual={} expected={}",
            actual.len(),
            expected.len()
        );
    }
    let _ = writeln!(out, "      actual = {actual:?}");
    let _ = writeln!(out, "      expected = {expected:?}");
    false
}

/// Compare all traces before the test's own assertions. Return silently when they match; otherwise
/// report every trace that differs.
pub fn assert_traces_match(context: &str, seed: u64, traces: &[TraceComparison<'_>]) {
    if !EXACT {
        architecture::assert_traces_well_formed(context, traces);
        return;
    }
    let mut report = String::new();
    let mut all_ok = true;
    for TraceComparison {
        label,
        actual,
        expected,
    } in traces
    {
        all_ok &= describe(label, actual, expected, &mut report);
    }
    if all_ok {
        return;
    }
    let threads = env::var("RUST_TEST_THREADS").unwrap_or_else(|_| "unset".to_string());
    let parallelism = thread::available_parallelism()
        .map_or_else(|_| "unknown".to_string(), |n| n.get().to_string());
    panic!(
        "Training results differ in {context}\n\
         seed = {seed}, RUST_TEST_THREADS = {threads}, available_parallelism = {parallelism}\n\
         Traces that differ:\n\
         {report}\n\
         Run this test alone to rule out interference from other tests.\n\
         Matching losses with changed returns points to evaluation or planning; a first-loss change points to initialization."
    );
}

/// `f64` version of [`ulp_distance`] for metrics in the CLI JSONL result.
#[must_use]
fn ulp_distance_f64(a: f64, b: f64) -> Option<i128> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let key = |x: f64| -> i128 {
        let bits = i128::from(x.to_bits().cast_signed());
        if bits < 0 {
            i128::from(i64::MIN) - bits
        } else {
            bits
        }
    };
    Some((key(a) - key(b)).abs())
}

/// Compare the CLI JSONL result line by line. Its metrics use serialized `f64`, so parsing them
/// as `f32` would hide small differences. Report the first differing line and, for metrics events,
/// each `values` field's absolute difference and ULP distance.
pub fn assert_jsonl_matches(context: &str, seed: u64, label: &str, actual: &str, expected: &str) {
    if !EXACT {
        assert_jsonl_well_formed(context, label, actual, expected);
        return;
    }
    if actual == expected {
        return;
    }
    let actual_lines: Vec<&str> = actual.lines().collect();
    let expected_lines: Vec<&str> = expected.lines().collect();
    let mut report = String::new();
    if actual_lines.len() != expected_lines.len() {
        let _ = writeln!(
            report,
            "  {label:<26} LINE-COUNT MISMATCH actual={} expected={}",
            actual_lines.len(),
            expected_lines.len()
        );
    }
    let divergent = actual_lines
        .iter()
        .zip(&expected_lines)
        .position(|(actual_value, expected_value)| actual_value != expected_value)
        .unwrap_or_else(|| actual_lines.len().min(expected_lines.len()));
    let _ = writeln!(
        report,
        "  {label:<26} first differing line: index {divergent} of {}",
        expected_lines.len()
    );
    let (actual_line, expected_line) = (
        actual_lines.get(divergent).copied().unwrap_or("<absent>"),
        expected_lines.get(divergent).copied().unwrap_or("<absent>"),
    );
    let _ = writeln!(report, "      actual = {actual_line}");
    let _ = writeln!(report, "      expected = {expected_line}");
    if let (Ok(event_a), Ok(expected_event)) = (
        serde_json::from_str::<serde_json::Value>(actual_line),
        serde_json::from_str::<serde_json::Value>(expected_line),
    ) && let (Some(actual_values), Some(expected_values)) = (
        event_a["values"].as_object(),
        expected_event["values"].as_object(),
    ) {
        for (key, expected_value) in expected_values {
            let (Some(actual_value), Some(expected_number)) = (
                actual_values.get(key).and_then(serde_json::Value::as_f64),
                expected_value.as_f64(),
            ) else {
                let _ = writeln!(report, "      values.{key}: not numeric on both sides");
                continue;
            };
            if (actual_value - expected_number) == 0.0 {
                let _ = writeln!(report, "      values.{key}: identical");
            } else {
                let ulps = ulp_distance_f64(actual_value, expected_number)
                    .map_or_else(|| "n/a (non-finite)".to_string(), |u| u.to_string());
                let _ = writeln!(
                    report,
                    "      values.{key}: actual {actual_value:?} expected {expected_number:?} (abs diff {:e}, {ulps} \
                         f64-ULP)",
                    (actual_value - expected_number).abs()
                );
            }
        }
    }
    let threads = env::var("RUST_TEST_THREADS").unwrap_or_else(|_| "unset".to_string());
    let parallelism = thread::available_parallelism()
        .map_or_else(|_| "unknown".to_string(), |n| n.get().to_string());
    panic!(
        "CLI metrics differ in {context}\n\
         seed = {seed}, RUST_TEST_THREADS = {threads}, available_parallelism = {parallelism}\n\
         First differing line:\n\
         {report}\n\
         Run this test alone to rule out interference from other tests."
    );
}

/// On aarch64, require the same event count, fields, and `values` keys as the saved result. Numeric
/// values must be finite.
fn assert_jsonl_well_formed(context: &str, label: &str, actual: &str, expected: &str) {
    let actual_lines: Vec<&str> = actual.lines().collect();
    let expected_lines: Vec<&str> = expected.lines().collect();
    assert_eq!(
        actual_lines.len(),
        expected_lines.len(),
        "{context}: {label} line count"
    );
    let line_pairs = actual_lines.iter().zip(&expected_lines).enumerate();
    for (index, (line_a, expected_line)) in line_pairs {
        let event_a: serde_json::Value = serde_json::from_str(line_a).expect("actual JSONL line");
        let expected_event: serde_json::Value =
            serde_json::from_str(expected_line).expect("expected JSONL line");
        let (Some(object_a), Some(expected_object)) =
            (event_a.as_object(), expected_event.as_object())
        else {
            panic!("{context}: {label} line {index} is not a JSON object");
        };
        for (key, expected_value) in expected_object {
            if key == "values" {
                continue;
            }
            assert_eq!(
                object_a.get(key),
                Some(expected_value),
                "{context}: {label} line {index} field {key}"
            );
        }
        let keys = |event: &serde_json::Value| -> Vec<String> {
            event["values"]
                .as_object()
                .map(|values| values.keys().cloned().collect())
                .unwrap_or_default()
        };
        assert_eq!(
            keys(&event_a),
            keys(&expected_event),
            "{context}: {label} line {index} value keys"
        );
        if let Some(values) = event_a["values"].as_object() {
            for (key, value) in values {
                if let Some(number) = value.as_f64() {
                    assert!(
                        number.is_finite(),
                        "{context}: {label} line {index} {key} must stay finite"
                    );
                }
            }
        }
    }
}
