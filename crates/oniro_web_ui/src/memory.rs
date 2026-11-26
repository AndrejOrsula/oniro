//! Shared whole-session memory accounting for both browser backends.
//!
//! A [`SessionMemoryInput`] separates allocations retained for the run from mutually exclusive
//! transient phases. The estimated live peak is `retained + max(transient phases)`, then a checked
//! safety reserve is added before admission. This module owns that arithmetic and the meaning of
//! every bucket; backend-specific code only derives component sizes from the exact config it will
//! launch.

use std::fmt;

/// Default headroom above the structurally estimated live peak.
pub const DEFAULT_SAFETY_RESERVE_PERCENT: u8 = 25;

/// Aggregate bytes in one accounting bucket and its largest individual allocation.
///
/// Aggregate bytes drive the whole-session budget. `largest_allocation_bytes` independently drives
/// wasm layout or WebGPU buffer limits; it must never exceed `bytes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryComponent {
    /// Aggregate size of every allocation in this bucket, in bytes.
    pub bytes: u64,
    /// Size in bytes of the single largest allocation in this bucket; at most `bytes`.
    pub largest_allocation_bytes: u64,
}

impl MemoryComponent {
    /// The bucket of a component that allocates nothing, such as a phase a configuration skips.
    pub const ZERO: Self = Self {
        bytes: 0,
        largest_allocation_bytes: 0,
    };

    /// Builds a component from an aggregate byte count and its largest single allocation.
    ///
    /// Does not validate that `largest_allocation_bytes <= bytes`; [`Self::sum`] rejects
    /// inconsistent components.
    #[must_use]
    pub const fn new(bytes: u64, largest_allocation_bytes: u64) -> Self {
        Self {
            bytes,
            largest_allocation_bytes,
        }
    }

    /// One allocation containing `elements` values of `element_bytes` each.
    ///
    /// # Errors
    ///
    /// Returns [`SessionMemoryError::Overflow`] when the byte product exceeds `u64`.
    pub fn try_buffer(
        part: &'static str,
        elements: u64,
        element_bytes: u64,
    ) -> Result<Self, SessionMemoryError> {
        let bytes = elements
            .checked_mul(element_bytes)
            .ok_or(SessionMemoryError::Overflow(part))?;
        Ok(Self::new(bytes, bytes))
    }

    /// `count` equal-sized allocations. Useful for model blocks and per-episode vectors.
    ///
    /// # Errors
    ///
    /// Returns [`SessionMemoryError::Overflow`] when either byte product exceeds `u64`.
    pub fn try_repeated_buffer(
        part: &'static str,
        count: u64,
        elements_per_buffer: u64,
        element_bytes: u64,
    ) -> Result<Self, SessionMemoryError> {
        let one = elements_per_buffer
            .checked_mul(element_bytes)
            .ok_or(SessionMemoryError::Overflow(part))?;
        let bytes = count
            .checked_mul(one)
            .ok_or(SessionMemoryError::Overflow(part))?;
        Ok(Self::new(bytes, one))
    }

    /// Sum co-live components while retaining the largest individual allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SessionMemoryError::InvalidComponent`] for an inconsistent component or
    /// [`SessionMemoryError::Overflow`] when the aggregate exceeds `u64`.
    pub fn sum(part: &'static str, components: &[Self]) -> Result<Self, SessionMemoryError> {
        let mut bytes = 0_u64;
        let mut largest = 0_u64;
        for component in components {
            validate_component(part, *component)?;
            bytes = bytes
                .checked_add(component.bytes)
                .ok_or(SessionMemoryError::Overflow(part))?;
            largest = largest.max(component.largest_allocation_bytes);
        }
        Ok(Self::new(bytes, largest))
    }
}

/// Byte buckets for a browser run.
///
/// Retained buckets coexist for the run's lifetime. Every transient bucket is the complete
/// additional working set of that phase, including inputs the phase keeps live. The phases do not
/// execute concurrently, so admission takes their maximum rather than summing them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionMemoryInput {
    /// Retained: replay storage held for the whole run.
    pub replay: MemoryComponent,
    /// Retained: model storage held for the whole run.
    pub model: MemoryComponent,
    /// Retained: per-lane state held for the whole run.
    pub lanes: MemoryComponent,
    /// Retained: planner tables held for the whole run.
    pub planner_tables: MemoryComponent,
    /// Retained: UI state, including any opted-in measurement windows.
    pub ui: MemoryComponent,
    /// Transient: full additional working set of the experience-collection phase.
    pub collection: MemoryComponent,
    /// Transient: full additional working set of the gradient-update phase.
    pub update: MemoryComponent,
    /// Transient: full additional working set of one planning call.
    pub planner: MemoryComponent,
    /// Transient: full additional working set of the evaluation phase.
    pub evaluation: MemoryComponent,
    /// Transient: full additional working set of the rendering phase.
    pub rendering: MemoryComponent,
}

/// Admission limits applied to a [`SessionMemoryInput`] estimate.
///
/// A valid value has nonzero byte limits and a reserve of at most 100 percent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionMemoryLimits {
    /// Whole-session budget in bytes that the required total must not exceed.
    pub budget_bytes: u64,
    /// Largest permitted single allocation, in bytes.
    pub max_single_allocation_bytes: u64,
    /// Safety headroom added above the estimated live peak, as a percentage (0 to 100).
    pub safety_reserve_percent: u8,
}

impl SessionMemoryLimits {
    /// Limits with the given byte budget and single-allocation cap, using
    /// [`DEFAULT_SAFETY_RESERVE_PERCENT`] as the reserve.
    #[must_use]
    pub const fn new(budget_bytes: u64, max_single_allocation_bytes: u64) -> Self {
        Self {
            budget_bytes,
            max_single_allocation_bytes,
            safety_reserve_percent: DEFAULT_SAFETY_RESERVE_PERCENT,
        }
    }
}

/// Whole-session admission result. All bytes are `u64` on native and wasm32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SessionMemoryEstimate {
    /// Retained replay bytes.
    pub replay_bytes: u64,
    /// Retained model bytes.
    pub model_bytes: u64,
    /// Retained per-lane state bytes.
    pub lane_bytes: u64,
    /// Retained planner lookup-table bytes.
    pub planner_table_bytes: u64,
    /// Retained UI buffer bytes.
    pub ui_bytes: u64,
    /// Sum of all retained buckets, in bytes.
    pub retained_bytes: u64,
    /// Working set of the collection phase, in bytes.
    pub collection_transient_bytes: u64,
    /// Working set of the update phase, in bytes.
    pub update_transient_bytes: u64,
    /// Working set of the planning phase, in bytes.
    pub planner_transient_bytes: u64,
    /// Working set of the evaluation phase, in bytes.
    pub evaluation_transient_bytes: u64,
    /// Working set of the rendering phase, in bytes.
    pub rendering_transient_bytes: u64,
    /// Maximum over the mutually exclusive transient phases, in bytes.
    pub transient_peak_bytes: u64,
    /// Estimated live peak in bytes: `retained_bytes + transient_peak_bytes`.
    pub estimated_peak_bytes: u64,
    /// Safety reserve in bytes: the configured percentage of the live peak, rounded up.
    pub reserve_bytes: u64,
    /// Total bytes needed for admission: the estimated live peak plus the reserve.
    pub required_bytes: u64,
    /// Largest single allocation, in bytes, across all buckets.
    pub largest_allocation_bytes: u64,
}

/// Reasons a session memory estimate or admission check can fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
#[non_exhaustive]
pub enum SessionMemoryError {
    /// The limits are unusable: a zero budget or allocation limit, or a reserve above 100%.
    InvalidLimits,
    /// A component reports a largest allocation bigger than its aggregate bytes.
    InvalidComponent {
        /// Name of the offending component.
        component: &'static str,
        /// Aggregate bytes the component reported.
        bytes: u64,
        /// Largest-allocation bytes the component reported, which exceeds `bytes`.
        largest_allocation: u64,
    },
    /// A byte or element computation exceeded `u64` while estimating the named part.
    Overflow(&'static str),
    /// A single allocation is larger than the single-allocation limit.
    AllocationOverLimit {
        /// Name of the component holding the oversized allocation.
        component: &'static str,
        /// Size in bytes of that component's largest allocation.
        required: u64,
        /// Single-allocation limit in bytes that `required` exceeds.
        limit: u64,
    },
    /// The estimated live peak plus reserve is larger than the session budget.
    OverBudget {
        /// Estimated live peak, in bytes.
        estimated_peak: u64,
        /// Safety reserve added above the peak, in bytes.
        reserve: u64,
        /// Total bytes required (peak plus reserve), which exceeds `budget`.
        required: u64,
        /// Session budget in bytes.
        budget: u64,
    },
}

impl fmt::Display for SessionMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits => f.write_str(
                "memory preflight needs nonzero budget/allocation limits and a reserve at most 100%",
            ),
            Self::InvalidComponent {
                component,
                bytes,
                largest_allocation,
            } => write!(
                f,
                "memory preflight {component} has {bytes} aggregate bytes but reports a larger \
                 {largest_allocation}-byte allocation"
            ),
            Self::Overflow(part) => {
                write!(f, "memory preflight overflows while estimating {part}")
            }
            Self::AllocationOverLimit {
                component,
                required,
                limit,
            } => write!(
                f,
                "memory preflight {component} has a largest allocation of {required} bytes, above \
                 the {limit}-byte single-allocation limit"
            ),
            Self::OverBudget {
                estimated_peak,
                reserve,
                required,
                budget,
            } => write!(
                f,
                "memory preflight estimates a {estimated_peak}-byte live peak plus a {reserve}-byte \
                 safety reserve ({required} bytes required), above the {budget}-byte budget"
            ),
        }
    }
}

const fn validate_component(
    name: &'static str,
    component: MemoryComponent,
) -> Result<(), SessionMemoryError> {
    if component.largest_allocation_bytes > component.bytes {
        Err(SessionMemoryError::InvalidComponent {
            component: name,
            bytes: component.bytes,
            largest_allocation: component.largest_allocation_bytes,
        })
    } else {
        Ok(())
    }
}

/// Checked sum for backend-specific shape derivation.
///
/// # Errors
///
/// Returns [`SessionMemoryError::Overflow`] when the sum exceeds `u64`.
pub fn checked_sum(part: &'static str, values: &[u64]) -> Result<u64, SessionMemoryError> {
    values.iter().try_fold(0_u64, |total, value| {
        total
            .checked_add(*value)
            .ok_or(SessionMemoryError::Overflow(part))
    })
}

/// Checked product for backend-specific shape derivation.
///
/// # Errors
///
/// Returns [`SessionMemoryError::Overflow`] when the product exceeds `u64`.
pub fn checked_product(part: &'static str, values: &[u64]) -> Result<u64, SessionMemoryError> {
    values.iter().try_fold(1_u64, |total, value| {
        total
            .checked_mul(*value)
            .ok_or(SessionMemoryError::Overflow(part))
    })
}

/// A component whose storage is entirely 32-bit values.
///
/// # Errors
///
/// Returns [`SessionMemoryError::Overflow`] when either byte count exceeds `u64`.
pub fn f32_component(
    part: &'static str,
    aggregate_elements: u64,
    largest_elements: u64,
) -> Result<MemoryComponent, SessionMemoryError> {
    let bytes = checked_product(part, &[aggregate_elements, 4])?;
    let largest = checked_product(part, &[largest_elements, 4])?;
    Ok(MemoryComponent::new(bytes, largest))
}

/// Worst-case duplicate observation ownership created by same-step lane conversion.
///
/// Every emitted sweep row owns both the transition observation and the next-forward observation.
/// On an ongoing lane those values are equal but distinct `Vec<f32>` allocations; on an ended lane
/// the final and reset observations are distinct values with the same two-allocation shape. This
/// component prices the second allocation explicitly instead of hiding it in a generic row width.
///
/// # Errors
///
/// Returns [`SessionMemoryError::Overflow`] when the row, element, or byte count exceeds `u64`.
pub fn same_step_observation_clone_component(
    lanes: u64,
    rollout_depth: u64,
    observation_width: u64,
) -> Result<MemoryComponent, SessionMemoryError> {
    let rows = checked_product("same-step observation rows", &[lanes, rollout_depth])?;
    let aggregate = checked_product("same-step observation clones", &[rows, observation_width])?;
    f32_component(
        "same-step observation clones",
        aggregate,
        observation_width.min(aggregate),
    )
}

/// Complete shape of one continuous TD-MPC2 MPPI planning call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MppiMemoryShape {
    /// Number of parallel environment lanes planned for in one call.
    pub lanes: u64,
    /// Planning horizon in steps.
    pub horizon: u64,
    /// Continuous action dimensionality.
    pub action_dim: u64,
    /// Latent state width, in elements.
    pub latent: u64,
    /// Hidden width of the model layers, in elements.
    pub hidden: u64,
    /// Number of Q-function heads in the ensemble.
    pub num_q: u64,
    /// MPPI sampled action sequences per lane.
    pub samples: u64,
    /// Extra candidate sequences per lane drawn from the policy prior.
    pub policy_samples: u64,
    /// Number of top-scoring elite candidates per lane used to refit the mean and std.
    pub elites: u64,
}

/// Size the complete co-live MPPI working set used by CPU and resident continuous TD-MPC2.
///
/// Includes retained mean/std, policy-prior candidates, all action sequences, expanded latent and
/// model activations, score/survival columns, Q outputs, and elite gather/refit tensors.
///
/// # Errors
///
/// Returns [`SessionMemoryError::Overflow`] when any derived shape or byte count exceeds `u64`.
pub fn mppi_planner_component(
    shape: MppiMemoryShape,
) -> Result<MemoryComponent, SessionMemoryError> {
    let candidates = shape
        .samples
        .checked_add(shape.policy_samples)
        .ok_or(SessionMemoryError::Overflow("MPPI candidate count"))?;
    let rows = checked_product("MPPI candidate rows", &[shape.lanes, candidates])?;
    let mean_std = checked_product(
        "MPPI mean/std",
        &[2, shape.lanes, shape.horizon, shape.action_dim],
    )?;
    let policy_actions = checked_product(
        "MPPI policy actions",
        &[
            shape.lanes,
            shape.horizon,
            shape.policy_samples,
            shape.action_dim,
        ],
    )?;
    let candidate_actions = checked_product(
        "MPPI candidate actions",
        &[shape.lanes, shape.horizon, candidates, shape.action_dim],
    )?;
    let latent_work = checked_product(
        "MPPI latent work",
        &[
            rows,
            checked_sum(
                "MPPI row width",
                &[
                    shape
                        .latent
                        .checked_mul(3)
                        .ok_or(SessionMemoryError::Overflow("MPPI latent work"))?,
                    shape
                        .hidden
                        .checked_mul(2)
                        .ok_or(SessionMemoryError::Overflow("MPPI hidden work"))?,
                    shape.action_dim,
                    shape.num_q,
                    8,
                ],
            )?,
        ],
    )?;
    let elite_work = checked_product(
        "MPPI elite work",
        &[
            shape.lanes,
            shape.elites,
            shape
                .action_dim
                .checked_mul(4)
                .ok_or(SessionMemoryError::Overflow("MPPI elite width"))?,
        ],
    )?;
    let aggregate = checked_sum(
        "MPPI planner",
        &[
            mean_std,
            policy_actions,
            candidate_actions,
            latent_work,
            elite_work,
        ],
    )?;
    let largest = [
        mean_std,
        policy_actions,
        candidate_actions / shape.horizon.max(1),
        latent_work,
        elite_work,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    f32_component("MPPI planner", aggregate, largest)
}

fn reserve_bytes(peak: u64, percent: u8) -> Result<u64, SessionMemoryError> {
    let percent = u64::from(percent);
    let whole = (peak / 100)
        .checked_mul(percent)
        .ok_or(SessionMemoryError::Overflow("safety reserve"))?;
    let remainder = (peak % 100)
        .checked_mul(percent)
        .ok_or(SessionMemoryError::Overflow("safety reserve"))?
        .div_ceil(100);
    whole
        .checked_add(remainder)
        .ok_or(SessionMemoryError::Overflow("safety reserve"))
}

/// Compute and enforce the shared whole-session browser-memory contract.
///
/// # Errors
///
/// Returns [`SessionMemoryError`] for invalid limits or components, arithmetic overflow, a single
/// allocation above its limit, or a required peak above the session budget.
pub fn preflight_session(
    input: SessionMemoryInput,
    limits: SessionMemoryLimits,
) -> Result<SessionMemoryEstimate, SessionMemoryError> {
    if limits.budget_bytes == 0
        || limits.max_single_allocation_bytes == 0
        || limits.safety_reserve_percent > 100
    {
        return Err(SessionMemoryError::InvalidLimits);
    }

    let components = [
        ("replay", input.replay),
        ("model", input.model),
        ("lanes", input.lanes),
        ("planner tables", input.planner_tables),
        ("UI state", input.ui),
        ("collection transient", input.collection),
        ("update transient", input.update),
        ("planner transient", input.planner),
        ("evaluation transient", input.evaluation),
        ("rendering transient", input.rendering),
    ];
    let mut largest_allocation_bytes = 0_u64;
    for (name, component) in components {
        validate_component(name, component)?;
        if component.largest_allocation_bytes > limits.max_single_allocation_bytes {
            return Err(SessionMemoryError::AllocationOverLimit {
                component: name,
                required: component.largest_allocation_bytes,
                limit: limits.max_single_allocation_bytes,
            });
        }
        largest_allocation_bytes = largest_allocation_bytes.max(component.largest_allocation_bytes);
    }

    let retained_bytes = checked_sum(
        "retained session state",
        &[
            input.replay.bytes,
            input.model.bytes,
            input.lanes.bytes,
            input.planner_tables.bytes,
            input.ui.bytes,
        ],
    )?;
    let transient_peak_bytes = [
        input.collection.bytes,
        input.update.bytes,
        input.planner.bytes,
        input.evaluation.bytes,
        input.rendering.bytes,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let estimated_peak_bytes = retained_bytes
        .checked_add(transient_peak_bytes)
        .ok_or(SessionMemoryError::Overflow("live peak"))?;
    let reserve_bytes = reserve_bytes(estimated_peak_bytes, limits.safety_reserve_percent)?;
    let required_bytes = estimated_peak_bytes
        .checked_add(reserve_bytes)
        .ok_or(SessionMemoryError::Overflow("peak plus safety reserve"))?;
    if required_bytes > limits.budget_bytes {
        return Err(SessionMemoryError::OverBudget {
            estimated_peak: estimated_peak_bytes,
            reserve: reserve_bytes,
            required: required_bytes,
            budget: limits.budget_bytes,
        });
    }

    Ok(SessionMemoryEstimate {
        replay_bytes: input.replay.bytes,
        model_bytes: input.model.bytes,
        lane_bytes: input.lanes.bytes,
        planner_table_bytes: input.planner_tables.bytes,
        ui_bytes: input.ui.bytes,
        retained_bytes,
        collection_transient_bytes: input.collection.bytes,
        update_transient_bytes: input.update.bytes,
        planner_transient_bytes: input.planner.bytes,
        evaluation_transient_bytes: input.evaluation.bytes,
        rendering_transient_bytes: input.rendering.bytes,
        transient_peak_bytes,
        estimated_peak_bytes,
        reserve_bytes,
        required_bytes,
        largest_allocation_bytes,
    })
}

/// Add an opted-in collector's retained window allocations to the existing UI-state bucket before
/// applying the unchanged whole-session limits.
///
/// Disabled callers keep using [`preflight_session`] directly, preserving their estimates byte for
/// byte.
///
/// # Errors
///
/// Returns the same capacity and overflow errors as [`preflight_session`].
pub fn preflight_session_with_measurement(
    mut input: SessionMemoryInput,
    limits: SessionMemoryLimits,
    measurement: MemoryComponent,
) -> Result<SessionMemoryEstimate, SessionMemoryError> {
    input.ui = MemoryComponent::sum("UI and measurement state", &[input.ui, measurement])?;
    preflight_session(input, limits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[must_use]
    fn component(bytes: u64) -> MemoryComponent {
        MemoryComponent::new(bytes, bytes)
    }

    #[test]
    fn same_step_clone_prices_one_observation_allocation_per_swept_row() {
        let component = same_step_observation_clone_component(8, 16, 4)
            .expect("same_step_observation_clone_component succeeds");
        assert_eq!(component.bytes, 8 * 16 * 4 * 4);
        assert_eq!(component.largest_allocation_bytes, 4 * 4);
        assert!(matches!(
            same_step_observation_clone_component(u64::MAX, 2, 4),
            Err(SessionMemoryError::Overflow("same-step observation rows"))
        ));
    }

    #[test]
    fn retained_and_largest_transient_phase_define_peak_then_reserve() {
        let input = SessionMemoryInput {
            replay: component(10),
            model: component(20),
            lanes: component(30),
            planner_tables: component(15),
            ui: component(25),
            collection: component(20),
            update: component(50),
            planner: component(40),
            evaluation: component(30),
            rendering: component(10),
        };
        let estimate = preflight_session(input, SessionMemoryLimits::new(1_000, 100))
            .expect("the fixture fits");
        assert_eq!(estimate.retained_bytes, 100);
        assert_eq!(estimate.transient_peak_bytes, 50);
        assert_eq!(estimate.estimated_peak_bytes, 150);
        assert_eq!(estimate.reserve_bytes, 38);
        assert_eq!(estimate.required_bytes, 188);
    }

    #[test]
    fn mutually_exclusive_transients_are_not_summed() {
        let input = SessionMemoryInput {
            collection: component(40),
            update: component(40),
            planner: component(40),
            evaluation: component(40),
            rendering: component(40),
            ..SessionMemoryInput::default()
        };
        let estimate = preflight_session(input, SessionMemoryLimits::new(50, 40))
            .expect("40-byte peak plus 25% reserve exactly fits");
        assert_eq!(estimate.required_bytes, 50);
    }

    #[test]
    fn reserve_and_transient_allocations_are_enforced() {
        let over_budget = SessionMemoryInput {
            model: component(80),
            ..SessionMemoryInput::default()
        };
        assert!(matches!(
            preflight_session(over_budget, SessionMemoryLimits::new(99, 100)),
            Err(SessionMemoryError::OverBudget {
                estimated_peak: 80,
                reserve: 20,
                required: 100,
                budget: 99,
            })
        ));

        let over_allocation = SessionMemoryInput {
            evaluation: component(51),
            ..SessionMemoryInput::default()
        };
        assert!(matches!(
            preflight_session(over_allocation, SessionMemoryLimits::new(1_000, 50)),
            Err(SessionMemoryError::AllocationOverLimit {
                component: "evaluation transient",
                required: 51,
                limit: 50,
            })
        ));
    }

    #[test]
    fn all_arithmetic_and_component_invariants_fail_closed() {
        let invalid = SessionMemoryInput {
            replay: MemoryComponent::new(1, 2),
            ..SessionMemoryInput::default()
        };
        assert!(matches!(
            preflight_session(invalid, SessionMemoryLimits::new(100, 100)),
            Err(SessionMemoryError::InvalidComponent { .. })
        ));

        let overflow = SessionMemoryInput {
            replay: component(u64::MAX),
            model: component(1),
            ..SessionMemoryInput::default()
        };
        assert!(matches!(
            preflight_session(overflow, SessionMemoryLimits::new(u64::MAX, u64::MAX)),
            Err(SessionMemoryError::Overflow("retained session state"))
        ));
    }

    #[test]
    fn measurement_charge_is_additive_and_disabled_estimates_stay_identical() {
        let input = SessionMemoryInput {
            ui: component(80),
            collection: component(20),
            ..SessionMemoryInput::default()
        };
        let limits = SessionMemoryLimits::new(1_000, 500);
        let disabled = preflight_session(input, limits).expect("preflight_session succeeds");
        assert_eq!(
            disabled,
            preflight_session_with_measurement(input, limits, MemoryComponent::ZERO)
                .expect("preflight_session_with_measurement succeeds")
        );

        let enabled = preflight_session_with_measurement(input, limits, component(100))
            .expect("preflight_session_with_measurement succeeds");
        assert_eq!(enabled.ui_bytes, 180);
        assert_eq!(enabled.retained_bytes, disabled.retained_bytes + 100);
        assert_eq!(enabled.required_bytes, disabled.required_bytes + 125);
    }

    #[test]
    fn measurement_charge_enforces_budget_allocation_and_overflow_limits() {
        let input = SessionMemoryInput::default();
        assert!(matches!(
            preflight_session_with_measurement(
                input,
                SessionMemoryLimits::new(124, 100),
                component(100),
            ),
            Err(SessionMemoryError::OverBudget { required: 125, .. })
        ));
        assert!(matches!(
            preflight_session_with_measurement(
                input,
                SessionMemoryLimits::new(1_000, 99),
                component(100),
            ),
            Err(SessionMemoryError::AllocationOverLimit {
                component: "UI state",
                required: 100,
                limit: 99,
            })
        ));
        assert!(matches!(
            preflight_session_with_measurement(
                SessionMemoryInput {
                    ui: component(u64::MAX),
                    ..SessionMemoryInput::default()
                },
                SessionMemoryLimits::new(u64::MAX, u64::MAX),
                component(1),
            ),
            Err(SessionMemoryError::Overflow("UI and measurement state"))
        ));
    }
}
