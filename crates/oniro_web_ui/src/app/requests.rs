//! Run requests between a click (or the URL autostart) and the backend: the queued start or policy
//! load, the one-shot autostart, and the notice of a rejected autostart.
//!
//! Building a trainer can block the single wasm thread for a long time (Dreamer bootstraps a policy
//! curriculum), so no request reaches the backend in the frame that queued it. That frame paints the
//! "preparing…" status and asks for a repaint; the end of its `App::ui` call stamps the request
//! with the frame number, and the first later frame hands it to the backend before the pump.
//! Comparing frame numbers rather than counting `App::ui` calls keeps a second egui pass of the
//! queuing frame from dispatching early.

use crate::{Autostart, PolicyMode, RunOptions, RunSpec};

/// A request and the frame whose paint showed it as pending (`None` until that frame ends).
#[derive(Clone, Debug)]
pub(super) struct Queued<T> {
    pub(super) request: T,
    painted_in: Option<u64>,
}

impl<T> Queued<T> {
    const fn new(request: T) -> Self {
        Self {
            request,
            painted_in: None,
        }
    }

    /// Whether a frame after the one that painted this request has begun.
    #[must_use]
    fn ready(&self, frame: u64) -> bool {
        self.painted_in.is_some_and(|painted| frame > painted)
    }

    fn stamp(&mut self, frame: u64) {
        self.painted_in.get_or_insert(frame);
    }
}

/// A queued start or URL autostart paired with its run options.
#[derive(Clone, Debug)]
pub(super) struct RunRequest<T> {
    pub(super) request: T,
    pub(super) options: RunOptions,
}

/// A queued policy load.
#[derive(Clone, Debug)]
pub(super) struct PolicyRequest {
    pub(super) url: String,
    pub(super) mode: PolicyMode,
    pub(super) spec: RunSpec,
    pub(super) options: RunOptions,
}

/// What an accepted autostart asks for once its controls are applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum AutostartLaunch {
    /// Press Train with the applied controls.
    Train,
    /// Load this policy, then watch it or warm-start training from it.
    Policy { url: String, mode: PolicyMode },
}

/// Take a queued request once a frame after the one that painted it has begun.
fn take_ready<T>(slot: &mut Option<Queued<T>>, frame: u64) -> Option<T> {
    slot.take_if(|queued| queued.ready(frame))
        .map(|queued| queued.request)
}

/// The app's run-request state.
#[derive(Debug, Default)]
pub(super) struct RunRequests {
    /// Exact spec captured when Train/Restart was clicked; editable controls cannot mutate it.
    pub(super) start: Option<Queued<RunRequest<RunSpec>>>,
    /// Deferred policy load request. Kept separate because loading can outlive one frame.
    pub(super) policy: Option<Queued<PolicyRequest>>,
    /// Captured spec remains available to the status line while an async load is in flight.
    pub(super) active_policy_spec: Option<RunSpec>,
    /// A URL-driven autostart request (from `?…&go=1`), applied once on the first frame. `None` after
    /// it fires (or when the page was opened without an autostart query).
    pub(super) autostart: Option<RunRequest<Autostart>>,
    /// Set when an autostart query cannot be applied exactly. A rejected link never falls back to
    /// the current selection, so an unattended launch cannot silently train another cell. Cleared
    /// by a manual Train/Reset.
    pub(super) notice: Option<String>,
}

impl RunRequests {
    pub(super) fn queue_start(&mut self, spec: RunSpec, options: RunOptions) {
        self.start = Some(Queued::new(RunRequest {
            request: spec,
            options,
        }));
    }

    pub(super) fn queue_policy(&mut self, request: PolicyRequest) {
        self.policy = Some(Queued::new(request));
    }

    /// Whether a start or policy load is queued and not yet handed to the backend.
    #[must_use]
    pub(super) const fn is_queued(&self) -> bool {
        self.start.is_some() || self.policy.is_some()
    }

    /// Drop both queued requests (Reset and Cancel).
    pub(super) fn clear_queued(&mut self) {
        self.start = None;
        self.policy = None;
    }

    /// Mark every request queued so far as painted by `frame`, which is ending.
    pub(super) fn stamp(&mut self, frame: u64) {
        if let Some(start) = &mut self.start {
            start.stamp(frame);
        }
        if let Some(policy) = &mut self.policy {
            policy.stamp(frame);
        }
    }

    /// The queued start, once a frame after the one that painted it has begun.
    pub(super) fn take_ready_start(&mut self, frame: u64) -> Option<RunRequest<RunSpec>> {
        take_ready(&mut self.start, frame)
    }

    /// The queued policy load, once a frame after the one that painted it has begun.
    pub(super) fn take_ready_policy(&mut self, frame: u64) -> Option<PolicyRequest> {
        take_ready(&mut self.policy, frame)
    }

    /// The spec of the queued start or policy load, for the "preparing…" status.
    #[must_use]
    pub(super) fn queued_spec(&self) -> Option<RunSpec> {
        self.start
            .as_ref()
            .map(|start| start.request.request.clone())
            .or_else(|| {
                self.policy
                    .as_ref()
                    .map(|policy| policy.request.spec.clone())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[must_use]
    fn spec() -> RunSpec {
        RunSpec {
            algo: "ppo".into(),
            env: "cartpole".into(),
            seed: 0,
            iterations: 1,
            num_envs: 1,
            shown_lanes: 1,
            measure: false,
        }
    }

    /// A request is never dispatched in the frame that queued it, even when egui runs that frame's
    /// UI twice, and is dispatched by the first later frame.
    #[test]
    fn a_request_waits_for_a_frame_after_the_one_that_painted_it() {
        let mut requests = RunRequests::default();
        requests.queue_start(spec(), RunOptions::default());
        // Not painted yet: never ready, whatever the frame number.
        assert!(requests.take_ready_start(u64::MAX).is_none());
        requests.stamp(7);
        // A second pass of frame 7 restamps nothing and dispatches nothing.
        requests.stamp(7);
        assert!(requests.take_ready_start(7).is_none());
        requests.stamp(8);
        assert!(requests.take_ready_start(8).is_some());
        assert!(requests.start.is_none());
    }

    #[test]
    fn policy_requests_follow_the_same_deferral_and_clear_with_reset() {
        let mut requests = RunRequests::default();
        requests.queue_policy(PolicyRequest {
            url: "/policies/ppo.policy.json".into(),
            mode: PolicyMode::Watch,
            spec: spec(),
            options: RunOptions::default(),
        });
        assert!(requests.is_queued());
        assert_eq!(requests.queued_spec(), Some(spec()));
        requests.stamp(0);
        assert!(requests.take_ready_policy(0).is_none());
        requests.clear_queued();
        assert!(!requests.is_queued());
        assert!(requests.take_ready_policy(1).is_none());
    }
}
