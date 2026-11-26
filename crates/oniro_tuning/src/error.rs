//! The tuner's error type.

use std::{io, result};
use thiserror::Error;

/// Every way a tuning invocation can fail.
///
/// A failed trial is recorded as failed or pruned, and the study continues. These variants cover
/// admission, study management, base scoring, and trial execution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TuneError {
    /// The search-space overlay could not be parsed or names keys Oniro does not accept.
    #[error("invalid space overlay: {0}")]
    Space(String),

    /// A trial configuration could not be materialized from the base config and sampled values.
    #[error("could not materialize the trial config: {0}")]
    Config(String),

    /// Oniro refused or failed a training or evaluation operation.
    #[error("oniro operation failed: {0}")]
    Oniro(String),

    /// A segmented or multi-fidelity trial could not be planned or run.
    #[error("invalid trial segmentation: {0}")]
    Segment(String),

    /// An operation exceeded its wall-clock budget.
    #[error("oniro operation timed out: {0}")]
    Timeout(String),

    /// A scheduler stopped the run at a rung; the study records the trial as pruned.
    #[error("pruned: {0}")]
    Pruned(String),

    /// The invocation was cancelled; in-flight trials are recorded as failed.
    #[error("cancelled: {0}")]
    Cancelled(String),

    /// An explicit quantity ceiling was crossed: bytes, trials, seeds, episodes, workers or time.
    #[error("resource cap exceeded: {0}")]
    ResourceCap(String),

    /// The seed protocol, scheduler and trial shape disagree.
    #[error("tuning protocol conflict: {0}")]
    Protocol(String),

    /// A worker process broke the worker protocol or failed outside Oniro.
    #[error("tuning worker failed: {0}")]
    Worker(String),

    /// A persisted invocation (`tuning.toml`, `report.json`) is missing, malformed or mismatched.
    #[error("invalid tuning invocation: {0}")]
    Invocation(String),

    /// A study operation in atune failed.
    #[error(transparent)]
    Atune(#[from] atune::Error),

    /// A filesystem operation failed.
    #[error(transparent)]
    Io(#[from] io::Error),
}

impl From<oniro::OniroError> for TuneError {
    fn from(error: oniro::OniroError) -> Self {
        Self::Oniro(error.to_string())
    }
}

/// The crate's [`Result`](std::result::Result) alias.
pub type Result<T> = result::Result<T, TuneError>;
