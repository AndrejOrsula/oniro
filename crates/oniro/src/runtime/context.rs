//! Private context and typed outcome shared by managed and direct family entry points.
//!
//! Each operation holds the process-wide [`super::RuntimeLease`]. Training carries its `[run]`
//! seed; evaluation uses the family config's seed, verified against managed artifacts. The
//! context binds the resolved tier and carries cancellation and observer sinks to the thread-local
//! training transport. Direct family entry points create their own context because they bypass
//! root orchestration.
//!
//! [`RunOutcome`] represents completion, cancellation, or typed failure internally; public
//! helpers continue to return [`crate::Result`].

#[cfg(feature = "gymnasium")]
use crate::toolkit::backend;
/// Private per-operation runtime context for root orchestration.
///
/// Construction acquires the runtime lease — never a second guard — so a second concurrent
/// operation is refused with [`crate::OniroError::Busy`].
pub(crate) struct RuntimeContext {
    /// The adopted process-wide lease; held for the whole operation.
    _lease: super::RuntimeLease,
    /// The run's authoritative seed. Bound at construction for training; `None` for evaluation,
    /// whose seed is read from the family config (the verified archive on the managed path).
    seed: Option<u64>,
    /// The concrete compute tier, bound once resolved (run plan or verified run identity).
    resolved_tier: Option<crate::Tier>,
    /// The caller's cancellation seam ([`crate::IterationHook`]); drained into the observer
    /// transport by orchestration.
    cancellation: Option<crate::IterationHook>,
    /// The caller-owned external observer sink; drained alongside `cancellation`.
    observer: Option<Box<dyn crate::RunObserver>>,
}

/// The caller-owned sinks drained from a runtime context into the observer transport.
#[cfg_attr(
    all(not(feature = "gymnasium"), not(test)),
    expect(
        dead_code,
        reason = "Only the `gymnasium` feature consumes these observer transport fields."
    )
)]
pub(crate) struct CancellationAndObserver {
    pub(crate) cancellation: Option<crate::IterationHook>,
    pub(crate) observer: Option<Box<dyn crate::RunObserver>>,
}

impl RuntimeContext {
    /// Context for one training run: adopts the runtime lease and takes ownership of the run
    /// seed plus the caller's cancellation/observer sinks.
    pub(crate) fn for_training(
        config: &crate::RunConfig,
        cancellation: Option<crate::IterationHook>,
        observer: Option<Box<dyn crate::RunObserver>>,
    ) -> crate::Result<Self> {
        Ok(Self {
            _lease: super::RuntimeLease::try_acquire()?,
            seed: Some(config.run.seed),
            resolved_tier: None,
            cancellation,
            observer,
        })
    }

    /// Context for one direct family-boundary training operation: adopts the runtime lease
    /// exactly like [`Self::for_training`] and owns the family config's authoritative seed. A
    /// direct library entry point carries no cancellation hook and no external observer — the
    /// ambient tick transport stays uninstalled for it, so every tick remains a no-op exactly as
    /// before (root orchestration is what feeds the transport).
    pub(crate) fn for_family_training(seed: u64) -> crate::Result<Self> {
        Ok(Self {
            _lease: super::RuntimeLease::try_acquire()?,
            seed: Some(seed),
            resolved_tier: None,
            cancellation: None,
            observer: None,
        })
    }

    /// Context for one evaluation: adopts the runtime lease. The evaluated run's seed and tier
    /// come from its verified artifacts, so nothing else is known at entry.
    pub(crate) fn for_evaluation() -> crate::Result<Self> {
        Ok(Self {
            _lease: super::RuntimeLease::try_acquire()?,
            seed: None,
            resolved_tier: None,
            cancellation: None,
            observer: None,
        })
    }

    /// Run one direct family training entry under a [`Self::for_family_training`] context held
    /// for the whole call, its terminal result classified through [`RunOutcome`] losslessly.
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(dead_code, reason = "only the `gymnasium` feature uses this item")
    )]
    pub(crate) fn admit_family_training<T>(
        seed: u64,
        train: impl FnOnce() -> crate::Result<T>,
    ) -> crate::Result<T> {
        let _context = Self::for_family_training(seed)?;
        RunOutcome::from_result(train()).into_result()
    }

    /// Run one direct evaluation entry under a [`Self::for_evaluation`] context held for the whole
    /// call; a failure is attributed to the evaluate phase before [`RunOutcome`] classifies it.
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(dead_code, reason = "only the `gymnasium` feature uses this item")
    )]
    pub(crate) fn admit_evaluation<T>(
        evaluate: impl FnOnce() -> crate::Result<T>,
    ) -> crate::Result<T> {
        let _context = Self::for_evaluation()?;
        RunOutcome::from_result(
            evaluate().map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate)),
        )
        .into_result()
    }

    /// The run's authoritative seed (`Some` for every training context by construction).
    #[cfg_attr(
        all(not(feature = "gymnasium"), not(test)),
        expect(
            dead_code,
            reason = "only the `gymnasium` feature and tests use this item"
        )
    )]
    #[must_use]
    pub(crate) const fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Record the concrete compute tier once orchestration has resolved it.
    #[cfg_attr(
        all(not(feature = "gymnasium"), not(test)),
        expect(
            dead_code,
            reason = "only the `gymnasium` feature and tests use this item"
        )
    )]
    pub(crate) const fn bind_resolved_tier(&mut self, tier: crate::Tier) {
        self.resolved_tier = Some(tier);
    }

    /// The concrete compute tier this operation resolved to, once bound.
    #[cfg_attr(
        all(not(feature = "gymnasium"), not(test)),
        expect(
            dead_code,
            reason = "only the `gymnasium` feature and tests use this item"
        )
    )]
    #[must_use]
    pub(crate) const fn resolved_tier(&self) -> Option<crate::Tier> {
        self.resolved_tier
    }

    /// The compute backend compiled into this binary (the identity the tier advisory compares
    /// against).
    #[cfg(feature = "gymnasium")]
    #[expect(
        clippy::unused_self,
        reason = "Keep backend identity alongside the context's related admission accessors."
    )]
    #[must_use]
    pub(crate) const fn compiled_backend(&self) -> &'static str {
        backend::compiled_backend()
    }

    /// Hand the caller's cancellation hook and external observer to the observer transport.
    /// Yields each at most once; later calls return a record with both fields `None`.
    #[cfg_attr(
        all(not(feature = "gymnasium"), not(test)),
        expect(
            dead_code,
            reason = "only the `gymnasium` feature and tests use this item"
        )
    )]
    pub(crate) fn take_cancellation_and_observer(&mut self) -> CancellationAndObserver {
        CancellationAndObserver {
            cancellation: self.cancellation.take(),
            observer: self.observer.take(),
        }
    }
}

/// Shared typed terminal outcome of a root runtime operation.
///
/// Exactly three terminal states: the domain result, caller cancellation, or a typed failure.
/// [`Self::from_result`]/[`Self::into_result`] round-trip losslessly over the public
/// [`crate::Result`] surface — [`crate::OniroError::Interrupted`] is the one cancellation marker
/// (a hook that aborts with its own error type keeps it, verbatim, as a failure), so adopting the
/// outcome internally changes no public error value or message.
#[derive(Debug)]
pub(crate) enum RunOutcome<T> {
    /// The operation ran to completion and produced its domain result.
    Completed(T),
    /// The caller's cancellation seam asked to stop at this 0-based iteration/round boundary.
    Cancelled { iteration: u64 },
    /// The operation failed with a typed error.
    Failed(crate::OniroError),
}

impl<T> RunOutcome<T> {
    /// Classify a root operation's result into the shared terminal outcome.
    pub(crate) fn from_result(result: crate::Result<T>) -> Self {
        match result {
            Ok(value) => Self::Completed(value),
            Err(crate::OniroError::Interrupted(iteration)) => Self::Cancelled { iteration },
            Err(error) => Self::Failed(error),
        }
    }

    /// Map back onto the frozen public `Result` surface, byte-identically.
    pub(crate) fn into_result(self) -> crate::Result<T> {
        match self {
            Self::Completed(value) => Ok(value),
            Self::Cancelled { iteration } => Err(crate::OniroError::Interrupted(iteration)),
            Self::Failed(error) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{RunOutcome, RuntimeContext};
    use crate::test_serial::{SerialGuard, SerialLock};
    use std::thread;
    use std::time::Duration;

    /// Serializes this module's lease-holding tests against every other lib test that touches the
    /// process-wide runtime lease. Training tests all hold [`crate::test_rng_guard`] (the lease is
    /// held for the whole training run, which draws from the process-global RNG), so taking the
    /// same guard here keeps those long lease windows from overlapping these tests. A module-local
    /// serial lock additionally serializes these tests among themselves on `--no-default-features`
    /// builds, where `test_rng_guard` does not exist.
    struct LeaseTestGuard {
        _local: SerialGuard,
        #[cfg(feature = "gymnasium")]
        _cross: SerialGuard,
    }

    #[must_use]
    fn lease_test_guard() -> LeaseTestGuard {
        static LOCAL: SerialLock = SerialLock::new();
        LeaseTestGuard {
            _local: LOCAL.lock(),
            #[cfg(feature = "gymnasium")]
            _cross: crate::test_rng_guard(),
        }
    }

    /// Acquire a training context, tolerating a transient hold by a lib test that fails fast on a
    /// claimed lease without taking `test_rng_guard` (their windows are microseconds).
    #[must_use]
    fn training_context_eventually(config: &crate::RunConfig) -> RuntimeContext {
        for _ in 0..2000 {
            match RuntimeContext::for_training(config, None, None) {
                Ok(context) => return context,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            }
        }
        panic!("the runtime lease stayed foreign-held for two seconds");
    }

    #[test]
    fn run_outcome_distinguishes_completion_cancellation_and_failure() {
        let completed = RunOutcome::from_result(Ok(7_u32));
        assert!(matches!(completed, RunOutcome::Completed(7)));
        assert_eq!(completed.into_result().expect("into_result succeeds"), 7);

        let cancelled = RunOutcome::<u32>::from_result(Err(crate::OniroError::Interrupted(3)));
        assert!(
            matches!(cancelled, RunOutcome::Cancelled { iteration: 3 }),
            "the caller-interrupt error is CANCELLATION, not failure"
        );
        let restored = cancelled
            .into_result()
            .expect_err("cancellation is not success");
        assert!(matches!(restored, crate::OniroError::Interrupted(3)));
        assert_eq!(
            restored.to_string(),
            "training interrupted by the caller at iteration 3",
            "mapping through the outcome must not reword the public error"
        );

        // A hook's own (non-Interrupted) error is passed through VERBATIM as a failure — the
        // public contract says a caller with its own error type keeps it.
        let failed =
            RunOutcome::<u32>::from_result(Err(crate::OniroError::Component("boom".to_string())));
        assert!(matches!(failed, RunOutcome::Failed(_)));
        assert_eq!(
            failed
                .into_result()
                .expect_err("failure is not success")
                .to_string(),
            "component error: boom"
        );
    }

    /// The context adopts the process-wide lease: holding a context makes the public lease seam
    /// refuse with the exact same `Busy` error, and holding the public lease refuses context
    /// construction — one guard, not two.
    #[test]
    fn the_context_adopts_the_p0_lease_in_both_directions() {
        let _guard = lease_test_guard();
        let config = crate::RunConfig::default();

        let context = training_context_eventually(&config);
        let err = crate::try_acquire_runtime_lease()
            .map(|_| ())
            .expect_err("the public runtime-lease seam must see the context's hold");
        assert!(matches!(err, crate::OniroError::Busy));
        assert_eq!(
            err.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(
            matches!(
                RuntimeContext::for_evaluation(),
                Err(crate::OniroError::Busy)
            ),
            "a second concurrent context must be refused, not isolated"
        );
        drop(context);

        // Reverse direction: the same single guard blocks context construction.
        let lease = loop {
            match crate::try_acquire_runtime_lease() {
                Ok(lease) => break lease,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("lease acquisition must only fail Busy, got: {other}"),
            }
        };
        assert!(matches!(
            RuntimeContext::for_training(&config, None, None),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            RuntimeContext::for_evaluation(),
            Err(crate::OniroError::Busy)
        ));
        drop(lease);

        let released = training_context_eventually(&config);
        drop(released);
    }

    #[test]
    fn training_contexts_carry_the_run_seed_and_tier_binds_once_known() {
        let _guard = lease_test_guard();
        let mut config = crate::RunConfig::default();
        config.run.seed = 20_260_816;

        let mut context = training_context_eventually(&config);
        assert_eq!(context.seed(), Some(20_260_816));
        assert_eq!(
            context.resolved_tier(),
            None,
            "the concrete tier is unknown until the run plan resolves"
        );
        context.bind_resolved_tier(crate::Tier::Cpu);
        assert_eq!(context.resolved_tier(), Some(crate::Tier::Cpu));
        drop(context);

        let evaluation = RuntimeContext::for_evaluation()
            .expect("the lease was released, so evaluation must acquire");
        assert_eq!(
            evaluation.seed(),
            None,
            "evaluation context owns no seed; the family config owns the evaluation seed"
        );
    }

    #[test]
    fn the_context_hands_cancellation_and_observer_to_exactly_one_taker() {
        let _guard = lease_test_guard();
        let config = crate::RunConfig::default();
        let hook: crate::IterationHook = Box::new(|_iteration| Ok(()));
        let observer = |_event: crate::RunEvent<'_>| crate::Result::Ok(());

        let mut context =
            match RuntimeContext::for_training(&config, Some(hook), Some(Box::new(observer))) {
                Ok(context) => context,
                Err(crate::OniroError::Busy) => {
                    // Retry after transient foreign holds, keeping the moved-in sinks simple:
                    // reconstruct them.
                    thread::sleep(Duration::from_millis(50));
                    RuntimeContext::for_training(
                        &config,
                        Some(Box::new(|_iteration| Ok(()))),
                        Some(Box::new(|_event: crate::RunEvent<'_>| Ok(()))),
                    )
                    .expect("the transient hold has passed")
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            };

        let sinks = context.take_cancellation_and_observer();
        let cancellation = sinks
            .cancellation
            .expect("the training context owned the hook");
        cancellation(0).expect("the hook is callable after the handoff");
        assert!(
            sinks.observer.is_some(),
            "the training context owned the observer"
        );

        let again = context.take_cancellation_and_observer();
        assert!(
            again.cancellation.is_none() && again.observer.is_none(),
            "the sinks are handed over exactly once"
        );
    }
}
