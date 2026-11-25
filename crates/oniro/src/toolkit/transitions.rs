//! Environment-transition counts of the managed run in progress on this thread.
//!
//! Collections count here, below the run layer, so shared toolkit code and trainers need not reach
//! up into `crate::run`. The run's observer boundary ([`install`] / [`clear`]) owns the lifetime:
//! counting is a no-op outside a managed run, and the observer drains the per-progress count into
//! each progress event's `transitions` value ([`take_since_progress`]).

use std::cell::Cell;
use std::mem;

thread_local! {
    /// Transition counts of the run in progress on this thread; `None` outside one. They live
    /// beside the run's observer hub rather than in it because the hub is taken while adapters run
    /// caller code: a collection stepped re-entrantly from an adapter still counts toward the run.
    static TRANSITIONS: Cell<Option<TransitionCounts>> = const { Cell::new(None) };
}

/// Environment transitions the trainer's collection consumed ([`count`]).
#[derive(Debug, Clone, Copy, Default)]
struct TransitionCounts {
    /// Since the previous progress event.
    since_progress: u64,
    /// In this run.
    total: u64,
}

/// Start counting for a run installed on this thread, from zero.
pub(crate) fn install() {
    TRANSITIONS.set(Some(TransitionCounts::default()));
}

/// Stop counting: the run on this thread ended or unwound.
pub(crate) fn clear() {
    TRANSITIONS.set(None);
}

/// Count `count` environment transitions a CPU trainer's collection just stepped: the next
/// progress event carries the total since the previous one as `transitions`. Evaluation episodes
/// are not counted; outside a managed run this is a no-op.
///
/// A count arriving while an adapter holds the observer hub (a collection stepped from caller code
/// inside an observation) is kept too, and rides on the next progress event.
pub(crate) fn count(count: usize) {
    if let Some(mut counts) = TRANSITIONS.get() {
        let count = count as u64;
        counts.since_progress = counts.since_progress.saturating_add(count);
        counts.total = counts.total.saturating_add(count);
        TRANSITIONS.set(Some(counts));
    }
}

/// The transitions counted since the previous progress event, resetting that count.
#[must_use]
pub(crate) fn take_since_progress() -> u64 {
    TRANSITIONS.get().map_or(0, |mut counts| {
        let since_progress = mem::take(&mut counts.since_progress);
        TRANSITIONS.set(Some(counts));
        since_progress
    })
}

/// Every environment transition [`count`] counted in this run; 0 outside a managed run.
#[must_use]
pub(crate) fn total() -> u64 {
    TRANSITIONS.get().map_or(0, |counts| counts.total)
}
