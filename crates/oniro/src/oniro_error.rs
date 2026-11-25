use serde::{Deserialize, Serialize};
use std::{io, result};
use thiserror::Error;
use toml::{de, ser};

/// Errors returned by Oniro operations. This non-exhaustive enum may gain variants; downstream
/// matches must handle unknown variants.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum OniroError {
    /// The supplied run configuration is invalid or cannot be used for the requested operation.
    #[error("invalid run config: {0}")]
    InvalidConfig(String),
    /// Another run currently owns the process-wide runtime required by this operation.
    #[error("oniro runtime is busy")]
    Busy,
    /// A saved artifact is malformed or incompatible with the requested runtime or policy.
    #[error("artifact compatibility error: {0}")]
    ArtifactCompatibility(String),
    /// The requested policy family cannot be represented by the supported export format.
    #[error("policy export unavailable for {family}: {reason}")]
    PolicyNotExportable {
        /// Algorithm family whose policy could not be exported.
        family: String,
        /// Why that family cannot use the supported export format.
        reason: String,
    },
    /// An operation failed during the reported trainer phase. The underlying error is in `error`
    /// and its message ends this variant's Display, so [`std::error::Error::source`] returns
    /// `None` rather than reporting it twice.
    #[error("{phase:?} phase failed: {error}")]
    Phase {
        /// Trainer stage in which the operation failed.
        phase: TrainerPhase,
        /// Underlying error.
        error: Box<Self>,
    },
    /// A component used by the runtime failed or returned data that could not be processed.
    #[error("component error: {0}")]
    Component(String),
    /// Produced only when an [`crate::IterationHook`] returns this variant; it carries the
    /// zero-based iteration. Other hook errors pass through unchanged.
    #[error("training interrupted by the caller at iteration {0}")]
    Interrupted(u64),
    /// A backend adapter failed while translating or executing a backend operation.
    #[error("backend adapter error: {0}")]
    BackendAdapter(String),
    /// Replay data failed validation or could not be read or used for training.
    #[error("replay error: {0}")]
    Replay(String),
    /// JSON serialization or deserialization failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// A filesystem operation failed.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// TOML input could not be decoded.
    #[error("TOML decode error: {0}")]
    TomlDecode(#[from] de::Error),
    /// A value could not be encoded as TOML.
    #[error("TOML encode error: {0}")]
    TomlEncode(#[from] ser::Error),
}

impl OniroError {
    /// Returns the trainer stage attached to a phase error, or `None` for other failures.
    #[must_use]
    pub const fn phase(&self) -> Option<TrainerPhase> {
        match self {
            Self::Phase { phase, .. } => Some(*phase),
            _ => None,
        }
    }

    /// Attach the active trainer phase without erasing a more precise phase assigned deeper in the
    /// call stack. Phase boundaries use this while propagating operational errors; ingress,
    /// admission, and configuration failures remain their original variants.
    pub(crate) fn at_phase(self, phase: TrainerPhase) -> Self {
        match self {
            Self::Phase { .. } | Self::InvalidConfig(_) | Self::Busy | Self::Interrupted(_) => self,
            error => Self::Phase {
                phase,
                error: Box::new(error),
            },
        }
    }
}

/// Operational trainer stages attached to [`OniroError::Phase`].
///
/// Only work that has entered one of these stages is classified. Configuration, resource
/// admission, runtime ownership, initialization, caller interruption, and observer failures retain
/// their original error variants. Nested boundaries preserve the first, most precise phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum TrainerPhase {
    /// Environment stepping and transition/episode collection.
    Collect,
    /// Dreamer replay validation and world-model optimization.
    UpdateWorldModel,
    /// Policy, actor, critic, value, entropy, or model-predictive-planner optimization.
    UpdateActorValuePlanner,
    /// Greedy or policy-mean evaluation, including evaluation checkpoint loading.
    Evaluate,
    /// End-of-run checkpoint serialization and persistence after metrics finalization.
    Checkpoint,
}

/// Result type used by Oniro operations that can fail with an [`OniroError`].
pub type Result<T> = result::Result<T, OniroError>;

#[cfg(test)]
mod tests {
    use super::{OniroError, TrainerPhase};
    use std::error::Error as _;

    /// A phase error reports its inner error once: in Display, not again through `source()`.
    #[test]
    fn a_phase_error_reports_its_inner_error_once() {
        let error =
            OniroError::Component("lane failed".to_string()).at_phase(TrainerPhase::Collect);
        assert_eq!(
            error.to_string(),
            "Collect phase failed: component error: lane failed"
        );
        assert!(error.source().is_none(), "{error:?}");
        assert!(matches!(
            &error,
            OniroError::Phase { phase: TrainerPhase::Collect, error: inner }
                if matches!(&**inner, OniroError::Component(message) if message == "lane failed")
        ));
    }
}
