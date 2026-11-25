//! Shared helpers for comparing CPU training results with saved values.
//!
//! The reporter checks every trace before failing, then shows the first differing index, values,
//! absolute difference, and ULP distance. It runs before existing assertions and leaves their
//! success and failure behavior unchanged.
//!
//! On aarch64, [`architecture`] requires repeatable runs, finite values, and matching lengths. This
//! file is imported by test targets with `mod common`; it is not a separate test target.
#![allow(
    dead_code,
    reason = "Each integration test binary uses a different subset of the shared saved result helpers."
)]

pub mod architecture;
mod report;
#[expect(
    unused_imports,
    reason = "Each test binary uses only the reporter helpers it needs."
)]
pub use report::{assert_jsonl_matches, assert_traces_match};

/// Whether results must match saved values bit for bit on this target.
pub const EXACT: bool = architecture::EXACT_GOLDENS;

pub use architecture::repeatable;

/// Compare a training result exactly where required. On aarch64, repeatability and trace checks
/// validate it instead.
pub fn assert_golden_eq(actual: &[f32], golden: &[f32], message: &str) {
    if EXACT {
        assert_eq!(actual, golden, "{message}");
    }
}
