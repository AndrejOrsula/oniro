/// Checked enumerated-planner memory estimate for detached browser admission.
///
/// This deliberately unstable, hidden host-support type exposes the exact table and live-runtime
/// byte counts used by TD-MPC2's own construction validator. Browser frontends must not reproduce
/// the exponential planner formula or its target-dependent pointer widths locally.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BrowserPlanBudget {
    pub sequences: usize,
    pub table_bytes: u64,
    pub runtime_bytes: u64,
    pub peak_bytes: u64,
}

/// Checked resident planned-evaluation host profile for detached browser admission.
///
/// This hidden support type exposes the exact reward/`first` transfer and allocation estimate used
/// by both resident TD-MPC2 validators. The browser wraps its own tighter whole-session budget
/// around `estimated_peak_bytes`; it does not reproduce the column-ownership arithmetic.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BrowserPlannedEvalHostBudget {
    pub device_to_host_transfers: u64,
    pub mapped_column_allocations: u64,
    pub decoded_column_allocations: u64,
    pub live_column_buffers: u64,
    pub column_payload_bytes: u64,
    pub column_descriptor_bytes: u64,
    pub return_capacity_bytes: u64,
    pub estimated_peak_bytes: u64,
    pub reserve_bytes: u64,
    pub required_bytes: u64,
    pub largest_allocation_bytes: u64,
}

/// Return the same enumerated-planner admission decision used before TD-MPC2 construction.
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-memory-support`).
#[doc(hidden)]
pub fn browser_plan_budget(
    n_actions: usize,
    horizon: usize,
    num_envs: usize,
    latent: usize,
    hidden: usize,
    num_q: usize,
) -> Result<BrowserPlanBudget, String> {
    super::plan_budget(n_actions, horizon, num_envs, latent, hidden, num_q).map(|budget| {
        BrowserPlanBudget {
            sequences: budget.sequences,
            table_bytes: budget.table_bytes,
            runtime_bytes: budget.runtime_bytes,
            peak_bytes: budget.peak_bytes,
        }
    })
}

/// Return the same planned-evaluation host admission decision used before resident construction.
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-memory-support`).
#[doc(hidden)]
pub fn browser_planned_eval_host_budget(
    num_envs: usize,
    steps: usize,
) -> Result<BrowserPlannedEvalHostBudget, String> {
    super::planned_eval_host_budget(num_envs, steps).map(|budget| BrowserPlannedEvalHostBudget {
        device_to_host_transfers: budget.device_to_host_transfers,
        mapped_column_allocations: budget.mapped_column_allocations,
        decoded_column_allocations: budget.decoded_column_allocations,
        live_column_buffers: budget.live_column_buffers,
        column_payload_bytes: budget.column_payload_bytes,
        column_descriptor_bytes: budget.column_descriptor_bytes,
        return_capacity_bytes: budget.return_capacity_bytes,
        estimated_peak_bytes: budget.estimated_peak_bytes,
        reserve_bytes: budget.reserve_bytes,
        required_bytes: budget.required_bytes,
        largest_allocation_bytes: budget.largest_allocation_bytes,
    })
}
