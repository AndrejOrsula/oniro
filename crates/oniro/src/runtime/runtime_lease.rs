//! The single process-wide runtime admission lease.

use std::sync::atomic::{AtomicBool, Ordering};

static RUNTIME_LEASED: AtomicBool = AtomicBool::new(false);

/// A process-wide, non-blocking runtime ownership token.
///
/// The token has no poisoning state and its drop path is a single atomic store, so an early return
/// or unwind releases ownership without waiting for another caller or retaining a lock.
#[must_use = "a runtime lease must be held for the whole operation"]
pub(crate) struct RuntimeLease;

impl RuntimeLease {
    pub(crate) fn try_acquire() -> crate::Result<Self> {
        // This compare-exchange is the ONE run-admission decision in the crate, so it is also
        // the one place runtime queue pressure can be reported from. Every host reaches it —
        // the CLI and Python through `run_training`/`evaluate_run`, the CPU browser through
        // `build_step_trainer`'s runtime context, the GPU browser through the
        // `try_acquire_runtime_lease` hatch it holds across restarts — which is why the signal
        // lives here instead of at any caller. The messages carry no fields: what a host needs is
        // the admission verdict, and a lease has no identity to name.
        //
        // The minimal core has no `tracing` dependency. These logs require `observability`; the
        // `gymnasium` modules call `tracing` directly.
        if RUNTIME_LEASED
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            #[cfg(feature = "observability")]
            tracing::debug!(target: "oniro::runtime", "run admission granted");
            Ok(Self)
        } else {
            #[cfg(feature = "observability")]
            tracing::warn!(
                target: "oniro::runtime",
                "run admission refused: the process-wide runtime is already leased"
            );
            Err(crate::OniroError::Busy)
        }
    }
}

impl Drop for RuntimeLease {
    fn drop(&mut self) {
        RUNTIME_LEASED.store(false, Ordering::Release);
        #[cfg(feature = "observability")]
        tracing::debug!(target: "oniro::runtime", "run admission released");
    }
}
