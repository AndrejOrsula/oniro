//! The CPU display-pool contract: validation of the `StepTrainer::display_step` rows and the
//! per-frame catch-up cadence under the display budget.

use std::fmt;

use super::{DISPLAY_BUDGET_MS, MAX_DISPLAY_STEPS_PER_FRAME};

/// Why a display request ends the run instead of rendering: the stepper's typed
/// `StepTrainer::display_step` error, or rows that do not match the requested lanes. `oniro`'s
/// steppers validate their own observations; the row checks hold the public trait's other
/// implementors to the same contract.
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub(super) enum DisplayContractError {
    Step(String),
    RowCount { expected: usize, actual: usize },
    EmptyObservation,
    NonFiniteObservation,
}

impl fmt::Display for DisplayContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Step(message) => write!(f, "display failed: {message}"),
            Self::RowCount { expected, actual } => write!(
                f,
                "display failed: expected {expected} observation rows, received {actual}"
            ),
            Self::EmptyObservation => {
                f.write_str("display failed: an environment returned an empty observation")
            }
            Self::NonFiniteObservation => {
                f.write_str("display failed: an environment returned a non-finite observation")
            }
        }
    }
}

pub(super) fn validate_display_rows(
    rows: &[Vec<f32>],
    expected_rows: usize,
) -> Result<(), DisplayContractError> {
    if rows.len() != expected_rows {
        return Err(DisplayContractError::RowCount {
            expected: expected_rows,
            actual: rows.len(),
        });
    }
    if rows.iter().any(Vec::is_empty) {
        return Err(DisplayContractError::EmptyObservation);
    }
    if rows.iter().flatten().any(|value| !value.is_finite()) {
        return Err(DisplayContractError::NonFiniteObservation);
    }
    Ok(())
}

#[must_use]
pub(super) fn requested_display_steps(has_observation: bool, computed_steps: usize) -> usize {
    if has_observation {
        computed_steps
    } else {
        computed_steps.max(1)
    }
}

/// Advance `trainer`'s display fleet one step at a time, at most `requested_steps` (capped per
/// frame) and until the frame budget runs out, then copy the last validated rows into `latest`,
/// reusing its row buffers. A failed or invalid step returns its error and leaves `latest` as it
/// was; zero requested steps leave it untouched.
pub(super) fn advance_display_with_budget(
    trainer: &mut dyn oniro::StepTrainer,
    requested_steps: usize,
    expected_rows: usize,
    latest: &mut Vec<Vec<f32>>,
    mut elapsed_ms: impl FnMut() -> f32,
) -> Result<(), DisplayContractError> {
    let steps = requested_steps.min(MAX_DISPLAY_STEPS_PER_FRAME);
    for index in 0..steps {
        let observations = trainer
            .display_step(expected_rows, 1)
            .map_err(|error| DisplayContractError::Step(error.to_string()))?;
        validate_display_rows(observations, expected_rows)?;
        // The first requested step always runs, even if it alone exceeds the budget.
        if index + 1 == steps || elapsed_ms() >= DISPLAY_BUDGET_MS {
            observations.clone_into(latest);
            break;
        }
    }
    Ok(())
}
