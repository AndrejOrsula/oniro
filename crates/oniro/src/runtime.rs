//! Process-wide ownership of the native training runtime.
//!
//! Burn's backend and device state is process-global, so native operations cannot overlap. The
//! atomic lease admits one operation; a concurrent caller gets [`crate::OniroError::Busy`].

mod context;
#[cfg(feature = "gymnasium")]
mod leased_step_trainer;
mod runtime_lease;

// `run.rs` and family entry points use `RunOutcome` only with `gymnasium`. Keep the re-export
// uniform and silence the minimal-core build rather than splitting the import.
#[cfg_attr(
    not(feature = "gymnasium"),
    expect(
        unused_imports,
        reason = "these imports are used only with the `gymnasium` feature"
    )
)]
pub(crate) use context::{RunOutcome, RuntimeContext};
#[cfg(feature = "gymnasium")]
pub(crate) use leased_step_trainer::LeasedStepTrainer;
pub(crate) use runtime_lease::RuntimeLease;
