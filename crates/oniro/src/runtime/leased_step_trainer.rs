//! Step-trainer wrapper that owns its runtime context for its full lifetime.

use super::RuntimeContext;
#[cfg(feature = "gymnasium")]
use crate::driver::{StepTrainer, StepUpdate};

/// Keeps the browser operation's [`RuntimeContext`] alive while delegating the public step-trainer
/// seam to its concrete trainer. The wrapper is needed because the builder returns a trait object
/// whose lifetime is owned by the browser/front-end caller.
///
/// The held value is the CONTEXT, not a bare [`crate::runtime::RuntimeLease`]: a browser stepper is one operation
/// whose scope is the life of the returned trait object, which is exactly what a context owns. The
/// context adopts the runtime lease, so run exclusivity — and the `Busy` refusal a second caller
/// sees — is unchanged.
#[cfg(feature = "gymnasium")]
pub(crate) struct LeasedStepTrainer {
    inner: Box<dyn StepTrainer>,
    _context: RuntimeContext,
}

#[cfg(feature = "gymnasium")]
impl LeasedStepTrainer {
    #[must_use]
    pub(crate) fn wrap(
        inner: Box<dyn StepTrainer>,
        context: RuntimeContext,
    ) -> Box<dyn StepTrainer> {
        Box::new(Self {
            inner,
            _context: context,
        })
    }
}

#[cfg(feature = "gymnasium")]
impl StepTrainer for LeasedStepTrainer {
    fn step(&mut self) -> crate::Result<Option<StepUpdate>> {
        self.inner.step()
    }

    fn updates(&self) -> usize {
        self.inner.updates()
    }

    fn target(&self) -> usize {
        self.inner.target()
    }

    fn finished(&self) -> bool {
        self.inner.finished()
    }

    fn take_smoothness_event(&mut self) -> Option<crate::MetricEvent> {
        self.inner.take_smoothness_event()
    }

    fn mean_returns(&self) -> &[f32] {
        self.inner.mean_returns()
    }

    fn episode_returns(&self) -> &[f32] {
        self.inner.episode_returns()
    }

    fn watch_episode_returns(&self) -> &[f32] {
        self.inner.watch_episode_returns()
    }

    fn observation(&self) -> &[f32] {
        self.inner.observation()
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        self.inner.display_step(m, steps)
    }
}
