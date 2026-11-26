//! Whole-session memory admission for the resident browser backend.
//!
//! The backend constructs one owned [`ResidentLaunch`] before admission. This module derives every
//! config-dependent shape from that value, and the same value is then moved into the trainer. That
//! prevents the preflight from drifting away from launch-time defaults or overrides.

use super::{ResidentDispatch, ResidentLaunch};
use oniro::ppo::PpoConfig;
use oniro::sac_continuous::SacConfig;
use oniro::wedge::{ResidentConfig, TdMpc2ResidentConfig, TdMpc2ResidentContinuousConfig};
use oniro::{browser_measurement, tdmpc2};
use oniro_web_ui::memory::{
    MemoryComponent, MppiMemoryShape, SessionMemoryError, SessionMemoryEstimate,
    SessionMemoryInput, SessionMemoryLimits,
};
use oniro_web_ui::{Curve, MAX_SHOWN_LANES, RunSpec, memory};
use std::fmt;
use std::fmt::{Display, Formatter};

/// Policy ceiling for the complete resident browser session. Adapter limits expose per-buffer
/// bounds, not physical device memory, so this remains an explicit host policy.
pub(super) const DEFAULT_ADAPTER_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidentPlanner {
    None,
    Enumerated {
        horizon: usize,
        latent: usize,
        num_q: usize,
    },
    Mppi {
        horizon: usize,
        latent: usize,
        num_q: usize,
        samples: usize,
        policy_samples: usize,
        elites: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResidentCost {
    lanes: u64,
    rollout_depth: u64,
    replay_capacity: u64,
    hidden: u64,
    latent: u64,
    feature: u64,
    model_factor: u64,
    update_rows: u64,
    activation_factor: u64,
    planner: ResidentPlanner,
    eval_lanes: u64,
    eval_steps: u64,
    planned_eval_host_columns: bool,
    curve_capacity: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub(super) enum MemoryPreflightError {
    InvalidDimensions,
    Overflow(&'static str),
    Planner(String),
    PlannedEvaluation(String),
    Ledger(SessionMemoryError),
}

impl From<SessionMemoryError> for MemoryPreflightError {
    fn from(error: SessionMemoryError) -> Self {
        Self::Ledger(error)
    }
}

impl Display for MemoryPreflightError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => f.write_str("observation/action dimensions must be nonzero"),
            Self::Overflow(part) => {
                write!(f, "memory preflight overflows while calculating {part}")
            }
            Self::Planner(error) => write!(f, "memory preflight planner refusal: {error}"),
            Self::PlannedEvaluation(error) => {
                write!(f, "memory preflight planned-evaluation refusal: {error}")
            }
            Self::Ledger(error) => error.fmt(f),
        }
    }
}

fn wide(part: &'static str, value: usize) -> Result<u64, MemoryPreflightError> {
    u64::try_from(value).map_err(|_| MemoryPreflightError::Overflow(part))
}

fn floored_replay_capacity(
    part: &'static str,
    capacity: usize,
    lanes: usize,
) -> Result<u64, MemoryPreflightError> {
    if lanes == 0 {
        return Err(MemoryPreflightError::InvalidDimensions);
    }
    let capacity = wide(part, capacity)?;
    let lanes = wide(part, lanes)?;
    capacity
        .checked_div(lanes)
        .and_then(|rows| rows.checked_mul(lanes))
        .ok_or(MemoryPreflightError::Overflow(part))
}

/// The resident REINFORCE CartPole launch's memory terms.
fn reinforce_cost(config: &ResidentConfig) -> Result<ResidentCost, MemoryPreflightError> {
    let lanes = wide("REINFORCE lanes", config.num_envs)?;
    let rollout_depth = wide("REINFORCE rollout", config.rollout_steps)?;
    Ok(ResidentCost {
        lanes,
        rollout_depth,
        replay_capacity: 0,
        hidden: wide("REINFORCE hidden", config.hidden)?,
        latent: 0,
        feature: 0,
        model_factor: 8,
        update_rows: memory::checked_product("REINFORCE update rows", &[lanes, rollout_depth])?,
        activation_factor: 8,
        planner: ResidentPlanner::None,
        eval_lanes: 0,
        eval_steps: 0,
        planned_eval_host_columns: false,
        curve_capacity: wide("REINFORCE curve", config.iterations)?,
    })
}

fn ppo_cost(
    config: &PpoConfig,
    lanes: usize,
    model_factor: u64,
) -> Result<ResidentCost, MemoryPreflightError> {
    let lanes = wide("PPO lanes", lanes)?;
    let rollout_depth = wide("PPO rollout", config.rollout_steps)?;
    Ok(ResidentCost {
        lanes,
        rollout_depth,
        replay_capacity: 0,
        hidden: wide("PPO hidden", config.hidden)?,
        latent: 0,
        feature: 0,
        model_factor,
        update_rows: memory::checked_product("PPO update rows", &[lanes, rollout_depth])?,
        activation_factor: 16,
        planner: ResidentPlanner::None,
        eval_lanes: 0,
        eval_steps: 0,
        planned_eval_host_columns: false,
        curve_capacity: wide("PPO curve", config.iterations)?,
    })
}

fn sac_cost(
    config: &SacConfig,
    lanes: usize,
    model_factor: u64,
) -> Result<ResidentCost, MemoryPreflightError> {
    let lanes_u64 = wide("SAC lanes", lanes)?;
    Ok(ResidentCost {
        lanes: lanes_u64,
        rollout_depth: 1,
        replay_capacity: floored_replay_capacity("SAC replay", config.replay_cap, lanes)?,
        hidden: wide("SAC hidden", config.hidden)?,
        latent: 0,
        feature: 0,
        model_factor,
        update_rows: wide("SAC batch", config.batch_size)?,
        activation_factor: 24,
        planner: ResidentPlanner::None,
        eval_lanes: lanes_u64.min(256),
        eval_steps: wide("SAC evaluation", config.eval_max_steps)?,
        planned_eval_host_columns: false,
        curve_capacity: wide("SAC curve", config.iterations)?,
    })
}

fn tdmpc2_discrete_cost(
    config: &TdMpc2ResidentConfig,
) -> Result<ResidentCost, MemoryPreflightError> {
    let lanes = wide("TD-MPC2 lanes", config.num_envs)?;
    let update_width = wide("TD-MPC2 train horizon", config.train_horizon)?
        .checked_add(1)
        .ok_or(MemoryPreflightError::Overflow("TD-MPC2 train horizon"))?;
    Ok(ResidentCost {
        lanes,
        rollout_depth: wide("TD-MPC2 rollout", config.rollout_steps)?,
        replay_capacity: floored_replay_capacity(
            "TD-MPC2 replay",
            config.replay_cap,
            config.num_envs,
        )?,
        hidden: wide("TD-MPC2 hidden", config.hidden)?,
        latent: wide("TD-MPC2 latent", config.latent)?,
        feature: 0,
        model_factor: 64,
        update_rows: memory::checked_product(
            "TD-MPC2 update rows",
            &[wide("TD-MPC2 batch", config.batch_size)?, update_width],
        )?,
        activation_factor: 32,
        planner: ResidentPlanner::Enumerated {
            horizon: config.plan_horizon,
            latent: config.latent,
            num_q: config.num_q,
        },
        eval_lanes: lanes.min(256),
        eval_steps: wide("TD-MPC2 evaluation", config.eval_steps)?,
        planned_eval_host_columns: true,
        curve_capacity: wide("TD-MPC2 curve", config.iterations)?,
    })
}

fn tdmpc2_continuous_cost(
    config: &TdMpc2ResidentContinuousConfig,
) -> Result<ResidentCost, MemoryPreflightError> {
    let lanes = wide("continuous TD-MPC2 lanes", config.num_envs)?;
    let update_width = wide("continuous TD-MPC2 train horizon", config.train_horizon)?
        .checked_add(1)
        .ok_or(MemoryPreflightError::Overflow(
            "continuous TD-MPC2 train horizon",
        ))?;
    Ok(ResidentCost {
        lanes,
        rollout_depth: wide("continuous TD-MPC2 rollout", config.rollout_steps)?,
        replay_capacity: floored_replay_capacity(
            "continuous TD-MPC2 replay",
            config.replay_cap,
            config.num_envs,
        )?,
        hidden: wide("continuous TD-MPC2 hidden", config.hidden)?,
        latent: wide("continuous TD-MPC2 latent", config.latent)?,
        feature: 0,
        model_factor: 72,
        update_rows: memory::checked_product(
            "continuous TD-MPC2 update rows",
            &[
                wide("continuous TD-MPC2 batch", config.batch_size)?,
                update_width,
            ],
        )?,
        activation_factor: 36,
        planner: ResidentPlanner::Mppi {
            horizon: config.plan_horizon,
            latent: config.latent,
            num_q: config.num_q,
            samples: config.plan_samples,
            policy_samples: config.plan_pi_samples,
            elites: config.plan_elites,
        },
        eval_lanes: lanes.min(256),
        eval_steps: wide("continuous TD-MPC2 evaluation", config.eval_steps)?,
        planned_eval_host_columns: true,
        curve_capacity: wide("continuous TD-MPC2 curve", config.iterations)?,
    })
}

fn resident_cost(launch: &ResidentLaunch) -> Result<ResidentCost, MemoryPreflightError> {
    match launch {
        ResidentLaunch::ReinforceCartpole(config) => reinforce_cost(config),
        ResidentLaunch::PpoCartpole { config, lanes } => ppo_cost(config, *lanes, 10),
        ResidentLaunch::PpoPendulum { config, lanes } => ppo_cost(config, *lanes, 12),
        ResidentLaunch::DqnCartpole(config) => {
            let lanes = wide("DQN lanes", config.num_envs)?;
            Ok(ResidentCost {
                lanes,
                rollout_depth: wide("DQN collection", config.collect_steps)?,
                replay_capacity: wide("DQN replay", config.replay_cap)?,
                hidden: wide("DQN hidden", config.hidden)?,
                latent: 0,
                feature: 0,
                model_factor: 8,
                update_rows: wide("DQN batch", config.batch_size)?,
                activation_factor: 12,
                planner: ResidentPlanner::None,
                eval_lanes: wide("DQN evaluation lanes", config.eval_num_envs)?,
                eval_steps: wide("DQN evaluation", config.eval_steps)?,
                planned_eval_host_columns: false,
                curve_capacity: wide("DQN curve", config.iterations)?,
            })
        }
        ResidentLaunch::SacCartpole { config, lanes } => sac_cost(config, *lanes, 18),
        ResidentLaunch::SacPendulum { config, lanes }
        | ResidentLaunch::SacMountainCarContinuous { config, lanes } => {
            sac_cost(config, *lanes, 20)
        }
        ResidentLaunch::TdMpc2Cartpole(config) => tdmpc2_discrete_cost(config),
        ResidentLaunch::TdMpc2Pendulum(config)
        | ResidentLaunch::TdMpc2MountainCarContinuous(config) => tdmpc2_continuous_cost(config),
        ResidentLaunch::DreamerCartpole(config) => {
            let lanes = wide("Dreamer lanes", config.num_envs)?;
            let latent = memory::checked_product(
                "Dreamer categorical latent",
                &[
                    wide("Dreamer groups", config.rssm.groups)?,
                    wide("Dreamer classes", config.rssm.classes)?,
                ],
            )?;
            let wm_rows = memory::checked_product(
                "Dreamer world-model rows",
                &[
                    wide("Dreamer batch", config.batch_size)?,
                    wide("Dreamer window", config.window)?
                        .checked_add(1)
                        .ok_or(MemoryPreflightError::Overflow("Dreamer window"))?,
                ],
            )?;
            let imagination_rows = memory::checked_product(
                "Dreamer imagination rows",
                &[
                    wide("Dreamer batch", config.batch_size)?,
                    wide("Dreamer imagination", config.dreamer.imag_horizon)?
                        .checked_add(1)
                        .ok_or(MemoryPreflightError::Overflow("Dreamer imagination"))?,
                ],
            )?;
            Ok(ResidentCost {
                lanes,
                rollout_depth: wide("Dreamer rollout", config.rollout_steps)?,
                replay_capacity: floored_replay_capacity(
                    "Dreamer replay",
                    config.replay_cap,
                    config.num_envs,
                )?,
                hidden: wide("Dreamer hidden", config.rssm.hidden)?,
                latent,
                feature: wide("Dreamer feature", config.rssm.feature)?,
                model_factor: 96,
                update_rows: wm_rows.max(imagination_rows),
                activation_factor: 48,
                planner: ResidentPlanner::None,
                eval_lanes: lanes.min(256),
                eval_steps: wide("Dreamer evaluation", config.eval_steps)?,
                planned_eval_host_columns: false,
                curve_capacity: wide("Dreamer curve", config.iterations)?,
            })
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EnvironmentDimensions {
    pub(super) observation: usize,
    pub(super) action: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AdapterLimits {
    pub(super) max_buffer_size: u64,
    pub(super) max_storage_buffer_binding_size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RetainedCurveCapacities {
    pub(super) session: usize,
    pub(super) backend: usize,
}

/// Estimate the retained device/host state and each mutually exclusive transient phase from the
/// exact owned config that will be moved into the trainer. No model, replay, or resident env exists
/// yet. Every byte intermediate is `u64`, including on wasm32.
#[cfg(test)]
pub(super) fn memory_preflight(
    launch: &ResidentLaunch,
    dimensions: EnvironmentDimensions,
    supplied_budget: Option<u64>,
    adapter_limits: AdapterLimits,
    retained_curve_capacities: RetainedCurveCapacities,
) -> Result<SessionMemoryEstimate, MemoryPreflightError> {
    memory_preflight_with_smoothness(
        launch,
        dimensions,
        supplied_budget,
        adapter_limits,
        retained_curve_capacities,
        None,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "one checked ledger sums every resident allocation, each with its own overflow label"
)]
pub(super) fn memory_preflight_with_smoothness(
    launch: &ResidentLaunch,
    dimensions: EnvironmentDimensions,
    supplied_budget: Option<u64>,
    adapter_limits: AdapterLimits,
    retained_curve_capacities: RetainedCurveCapacities,
    measurement_action_width: Option<usize>,
) -> Result<SessionMemoryEstimate, MemoryPreflightError> {
    let cost = resident_cost(launch)?;
    if dimensions.observation == 0 || dimensions.action == 0 || cost.lanes == 0 {
        return Err(MemoryPreflightError::InvalidDimensions);
    }
    let action_dim_usize = dimensions.action;
    let obs_dim = wide("observation dimension", dimensions.observation)?;
    let action_dim = wide("action dimension", dimensions.action)?;

    let sample_width = obs_dim
        .checked_mul(2)
        .and_then(|value| value.checked_add(action_dim))
        .and_then(|value| value.checked_add(3))
        .ok_or(MemoryPreflightError::Overflow("replay width"))?;
    let replay_elements =
        memory::checked_product("resident replay", &[cost.replay_capacity, sample_width])?;
    let replay_largest = memory::checked_product(
        "resident replay buffer",
        &[cost.replay_capacity, obs_dim.max(action_dim).max(1)],
    )?;
    let replay = memory::f32_component(
        "resident replay",
        replay_elements,
        replay_largest.min(replay_elements),
    )?;

    let lane_state_width = memory::checked_sum(
        "resident lane state width",
        &[obs_dim, action_dim, cost.hidden, cost.latent, 16],
    )?;
    let lane_elements =
        memory::checked_product("resident lane state", &[cost.lanes, lane_state_width])?;
    let lane_largest = memory::checked_product(
        "resident lane buffer",
        &[
            cost.lanes,
            obs_dim
                .max(action_dim)
                .max(cost.hidden)
                .max(cost.latent)
                .max(1),
        ],
    )?;
    let lanes = memory::f32_component("resident lane state", lane_elements, lane_largest)?;

    let lane_width = obs_dim
        .checked_mul(2)
        .and_then(|value| value.checked_add(action_dim))
        .and_then(|value| value.checked_add(cost.hidden.checked_mul(2)?))
        .and_then(|value| value.checked_add(cost.latent))
        .and_then(|value| value.checked_add(8))
        .ok_or(MemoryPreflightError::Overflow("collection width"))?;
    let collection_rows = memory::checked_product(
        "resident collection rows",
        &[cost.lanes, cost.rollout_depth],
    )?;
    let collection_elements = memory::checked_product(
        "resident collection transient",
        &[collection_rows, lane_width],
    )?;
    let collection_largest = memory::checked_product(
        "resident collection buffer",
        &[
            collection_rows,
            obs_dim
                .max(action_dim)
                .max(cost.hidden)
                .max(cost.latent)
                .max(1),
        ],
    )?;
    let collection = memory::f32_component(
        "resident collection transient",
        collection_elements,
        collection_largest,
    )?;

    let model_width = memory::checked_sum(
        "resident model width",
        &[obs_dim, action_dim, cost.hidden, cost.latent, cost.feature],
    )?;
    let parameter_elements = memory::checked_product(
        "resident model parameters",
        &[model_width, cost.hidden, cost.model_factor],
    )?;
    let matrix_elements =
        memory::checked_product("resident largest model matrix", &[model_width, cost.hidden])?;
    let model = memory::f32_component(
        "resident model state",
        parameter_elements
            .checked_mul(3)
            .ok_or(SessionMemoryError::Overflow("resident model state"))?,
        matrix_elements,
    )?;

    let update_width = memory::checked_sum(
        "resident update row width",
        &[
            obs_dim
                .checked_mul(2)
                .ok_or(SessionMemoryError::Overflow("resident update observations"))?,
            action_dim,
            cost.hidden
                .checked_mul(cost.activation_factor)
                .ok_or(SessionMemoryError::Overflow("resident update activations"))?,
            cost.latent
                .checked_mul(4)
                .ok_or(SessionMemoryError::Overflow(
                    "resident update latent activations",
                ))?,
            cost.feature
                .checked_mul(4)
                .ok_or(SessionMemoryError::Overflow(
                    "resident update feature activations",
                ))?,
            16,
        ],
    )?;
    let update_elements = memory::checked_product(
        "resident update activations",
        &[cost.update_rows, update_width],
    )?;
    let update_largest = memory::checked_product(
        "resident update buffer",
        &[
            cost.update_rows,
            obs_dim
                .max(action_dim)
                .max(cost.hidden)
                .max(cost.latent)
                .max(cost.feature)
                .max(1),
        ],
    )?;
    let update = MemoryComponent::sum(
        "resident update transient",
        &[
            memory::f32_component(
                "resident update activations",
                update_elements,
                update_largest,
            )?,
            memory::f32_component(
                "resident model gradients",
                parameter_elements,
                matrix_elements,
            )?,
        ],
    )?;

    let (planner_tables, planner_runtime) = match cost.planner {
        ResidentPlanner::None => (MemoryComponent::ZERO, MemoryComponent::ZERO),
        ResidentPlanner::Enumerated {
            horizon,
            latent,
            num_q,
        } => {
            let budget = tdmpc2::browser_plan_budget(
                action_dim_usize,
                horizon,
                usize::try_from(cost.lanes)
                    .map_err(|_| MemoryPreflightError::Overflow("planner lanes"))?,
                latent,
                usize::try_from(cost.hidden)
                    .map_err(|_| MemoryPreflightError::Overflow("planner hidden"))?,
                num_q,
            )
            .map_err(MemoryPreflightError::Planner)?;
            (
                MemoryComponent::new(budget.table_bytes, budget.table_bytes),
                MemoryComponent::new(budget.runtime_bytes, budget.runtime_bytes),
            )
        }
        ResidentPlanner::Mppi {
            horizon,
            latent,
            num_q,
            samples,
            policy_samples,
            elites,
        } => (
            MemoryComponent::ZERO,
            memory::mppi_planner_component(MppiMemoryShape {
                lanes: cost.lanes,
                horizon: wide("MPPI horizon", horizon)?,
                action_dim,
                latent: wide("MPPI latent", latent)?,
                hidden: cost.hidden,
                num_q: wide("MPPI Q ensemble", num_q)?,
                samples: wide("MPPI samples", samples)?,
                policy_samples: wide("MPPI policy samples", policy_samples)?,
                elites: wide("MPPI elites", elites)?,
            })?,
        ),
    };
    let planner = MemoryComponent::sum(
        "resident planning transient",
        &[collection, planner_runtime],
    )?;

    let evaluation_accumulation = if cost.planned_eval_host_columns {
        let lanes = usize::try_from(cost.eval_lanes)
            .map_err(|_| MemoryPreflightError::Overflow("planned-evaluation lanes"))?;
        let steps = usize::try_from(cost.eval_steps)
            .map_err(|_| MemoryPreflightError::Overflow("planned-evaluation steps"))?;
        let host = tdmpc2::browser_planned_eval_host_budget(lanes, steps)
            .map_err(MemoryPreflightError::PlannedEvaluation)?;
        MemoryComponent::new(host.estimated_peak_bytes, host.largest_allocation_bytes)
    } else {
        let evaluation_rows = memory::checked_product(
            "resident evaluation rows",
            &[cost.eval_lanes, cost.eval_steps],
        )?;
        let evaluation_width = memory::checked_sum(
            "resident evaluation row width",
            &[obs_dim, action_dim, cost.hidden, cost.latent, 4],
        )?;
        memory::f32_component(
            "resident evaluation accumulation",
            memory::checked_product(
                "resident evaluation accumulation",
                &[evaluation_rows, evaluation_width],
            )?,
            evaluation_rows,
        )?
    };
    let evaluation = MemoryComponent::sum(
        "resident evaluation transient",
        &[evaluation_accumulation, planner_runtime],
    )?;

    // Session and GpuBackend both retain the curve. Session owns a flat snapshot while tick builds
    // the nested UI mirror, so both copies, the mirror's chart summaries and the Vec headers are
    // included.
    let snapshot_lanes = cost.lanes.min(wide("snapshot lanes", MAX_SHOWN_LANES)?);
    let snapshot_elements =
        memory::checked_product("resident UI snapshot", &[snapshot_lanes, obs_dim])?;
    let session_curve_capacity =
        wide("retained session curve", retained_curve_capacities.session)?.max(cost.curve_capacity);
    let backend_curve_capacity =
        wide("retained backend curve", retained_curve_capacities.backend)?.max(cost.curve_capacity);
    let curve_storage = MemoryComponent::sum(
        "resident UI curves",
        &[
            MemoryComponent::try_buffer("resident session UI curve", session_curve_capacity, 4)?,
            MemoryComponent::try_buffer("resident backend UI curve", backend_curve_capacity, 4)?,
            MemoryComponent::new(Curve::SUMMARY_BYTES, Curve::SUMMARY_BYTES),
        ],
    )?;
    let snapshot_storage =
        MemoryComponent::try_repeated_buffer("resident UI snapshots", 2, snapshot_elements, 4)?;
    let vector_headers = MemoryComponent::try_buffer(
        "resident UI vector headers",
        snapshot_lanes
            .checked_add(2)
            .ok_or(SessionMemoryError::Overflow("resident UI vector headers"))?,
        u64::try_from(size_of::<Vec<f32>>())
            .map_err(|_| MemoryPreflightError::Overflow("resident UI vector headers"))?,
    )?;
    let ui = MemoryComponent::sum(
        "resident UI state",
        &[curve_storage, snapshot_storage, vector_headers],
    )?;

    // The page draws every snapshot lane: this tier has no viewer lane count (the shared app's
    // `shown_lanes` control is hidden here), so rendering is charged for all of them.
    let render_elements = memory::checked_sum(
        "resident rendering",
        &[
            cost.curve_capacity
                .checked_mul(2)
                .ok_or(SessionMemoryError::Overflow("resident rendering"))?,
            memory::checked_product("resident lane rendering", &[snapshot_lanes, obs_dim, 2])?,
        ],
    )?;
    let rendering = memory::f32_component("resident rendering", render_elements, render_elements)?;

    let per_buffer_limit = adapter_limits
        .max_buffer_size
        .min(adapter_limits.max_storage_buffer_binding_size);
    let mut input = SessionMemoryInput {
        replay,
        model,
        lanes,
        planner_tables,
        ui,
        collection,
        update,
        planner,
        evaluation,
        rendering,
    };
    let measurement = if let Some(measurement_action_width) = measurement_action_width {
        if measurement_action_width == 0 {
            return Err(MemoryPreflightError::InvalidDimensions);
        }
        let measurement_action_dim = wide("smoothness action dimension", measurement_action_width)?;
        let window = browser_measurement::smoothness_window_memory_bytes(
            usize::try_from(cost.lanes)
                .map_err(|_| MemoryPreflightError::Overflow("smoothness lanes"))?,
            measurement_action_width,
        )
        .map_err(|_| MemoryPreflightError::InvalidDimensions)?;
        let mut retained = vec![MemoryComponent::new(
            window.aggregate_bytes,
            window.largest_lane_allocation_bytes,
        )];
        if matches!(
            launch,
            ResidentLaunch::SacCartpole { .. }
                | ResidentLaunch::SacPendulum { .. }
                | ResidentLaunch::SacMountainCarContinuous { .. }
        ) {
            let pending = memory::checked_product(
                "smoothness SAC pending rows",
                &[
                    63,
                    cost.lanes,
                    measurement_action_dim
                        .checked_add(1)
                        .ok_or(MemoryPreflightError::Overflow("smoothness SAC row width"))?,
                    4,
                ],
            )?;
            retained.push(MemoryComponent::new(pending, pending));
        }
        if matches!(
            launch,
            ResidentLaunch::TdMpc2Pendulum(_) | ResidentLaunch::TdMpc2MountainCarContinuous(_)
        ) {
            let cloned_rows = memory::checked_product(
                "smoothness continuous TD-MPC2 host actions",
                &[cost.rollout_depth, cost.lanes, action_dim, 4],
            )?;
            retained.push(MemoryComponent::new(cloned_rows, cloned_rows));
        }
        let retained = MemoryComponent::sum("resident smoothness retained", &retained)?;

        // PPO and REINFORCE already read their executed action rows and boundary flags for the
        // update. Other resident taps add a stack, flat, and row-copy action readback. SAC's
        // collection queue drains 64 rows at its evaluation cadence; source rows remain priced
        // by the collection bucket above.
        let training_reads_actions = matches!(
            launch,
            ResidentLaunch::ReinforceCartpole(_)
                | ResidentLaunch::PpoCartpole { .. }
                | ResidentLaunch::PpoPendulum { .. }
        );
        let drain = if matches!(
            launch,
            ResidentLaunch::SacCartpole { .. }
                | ResidentLaunch::SacPendulum { .. }
                | ResidentLaunch::SacMountainCarContinuous { .. }
        ) {
            64
        } else {
            cost.rollout_depth
        };
        let tdmpc_continuous = matches!(
            launch,
            ResidentLaunch::TdMpc2Pendulum(_) | ResidentLaunch::TdMpc2MountainCarContinuous(_)
        );
        let action_rows = memory::checked_product(
            "smoothness action rows",
            &[drain, cost.lanes, measurement_action_dim],
        )?;
        let action_bytes = action_rows
            .checked_mul(4)
            .ok_or(MemoryPreflightError::Overflow("smoothness action readback"))?;
        let mut readback_parts = Vec::new();
        if !training_reads_actions && !tdmpc_continuous {
            // These families stack the measured action handles, export the flat tensor, then
            // materialize per-step rows. Continuous TD-MPC2 already owns host action rows during
            // collection and measures those clones; charging another 3A would count copies it
            // does not make.
            readback_parts.push(MemoryComponent::new(
                action_bytes
                    .checked_mul(3)
                    .ok_or(MemoryPreflightError::Overflow("smoothness action copies"))?,
                action_bytes,
            ));
        }
        if !training_reads_actions {
            // The continuous TD-MPC2 measurement reads only first flags; its host action clones
            // above are already priced as retained collection rows.
            let flags =
                memory::checked_product("smoothness boundary flags", &[drain, cost.lanes, 4])?;
            let lane_flags = memory::checked_product("smoothness lane flags", &[cost.lanes, 4])?;
            let flag_copies = flags
                .checked_mul(2)
                .ok_or(MemoryPreflightError::Overflow("smoothness flag copies"))?;
            readback_parts.push(MemoryComponent::new(flag_copies, lane_flags));
        }
        let readback = MemoryComponent::sum("resident smoothness readback", &readback_parts)?;
        input.collection = MemoryComponent::sum(
            "resident collection and smoothness readback",
            &[input.collection, readback],
        )?;
        (retained, input)
    } else {
        (MemoryComponent::ZERO, input)
    };
    memory::preflight_session_with_measurement(
        measurement.1,
        SessionMemoryLimits::new(
            supplied_budget.unwrap_or(DEFAULT_ADAPTER_BUDGET_BYTES),
            per_buffer_limit.min(isize::MAX as u64),
        ),
        measurement.0,
    )
    .map_err(MemoryPreflightError::from)
}

pub(super) struct PreparedLaunch {
    pub(super) family: &'static str,
    pub(super) cell: oniro::ResidentBrowserCell,
    pub(super) measurement_action_width: usize,
    pub(super) launch: ResidentLaunch,
}

pub(super) fn prepare_launch(spec: &RunSpec) -> Result<PreparedLaunch, String> {
    let (entry, cell) = super::roster_cell(&spec.algo, &spec.env).ok_or_else(|| {
        oniro::resident_browser_combination_error(&spec.algo, &spec.env).unwrap_or_else(|| {
            format!(
                "resident browser dispatch is missing for algorithm {:?} with environment {:?}",
                spec.algo, spec.env
            )
        })
    })?;
    let dispatch = ResidentDispatch::resolve(entry.family, &spec.env)?;
    let measurement_action_width = match cell.action_kind {
        oniro::ActionKind::Discrete => 1,
        oniro::ActionKind::Continuous => cell.action_dim,
    };
    Ok(PreparedLaunch {
        family: entry.family,
        cell,
        measurement_action_width,
        launch: dispatch.launch(spec)?,
    })
}

#[must_use]
pub(super) fn preflight_error(
    spec: &RunSpec,
    prepared: &PreparedLaunch,
    ready: &oniro::WebGpuReady,
    budget: Option<u64>,
    retained_curve_capacities: RetainedCurveCapacities,
    smoothness: bool,
) -> Option<String> {
    match memory_preflight_with_smoothness(
        &prepared.launch,
        EnvironmentDimensions {
            observation: prepared.cell.obs_dim,
            action: prepared.cell.action_dim,
        },
        budget,
        AdapterLimits {
            max_buffer_size: ready.max_buffer_size,
            max_storage_buffer_binding_size: ready.max_storage_buffer_binding_size,
        },
        retained_curve_capacities,
        smoothness.then_some(prepared.measurement_action_width),
    ) {
        Ok(estimate) => {
            log::info!(
                target: "oniro_web_gpu::backend",
                "memory preflight admitted: algo={} env={} replay_bytes={} model_bytes={} \
                 lane_bytes={} planner_table_bytes={} ui_bytes={} retained_bytes={} \
                 collection_transient_bytes={} update_transient_bytes={} \
                 planner_transient_bytes={} evaluation_transient_bytes={} \
                 rendering_transient_bytes={} transient_peak_bytes={} estimated_peak_bytes={} \
                 reserve_bytes={} required_bytes={} largest_allocation_bytes={} budget_bytes={} \
                 per_buffer_limit_bytes={}",
                spec.algo,
                spec.env,
                estimate.replay_bytes,
                estimate.model_bytes,
                estimate.lane_bytes,
                estimate.planner_table_bytes,
                estimate.ui_bytes,
                estimate.retained_bytes,
                estimate.collection_transient_bytes,
                estimate.update_transient_bytes,
                estimate.planner_transient_bytes,
                estimate.evaluation_transient_bytes,
                estimate.rendering_transient_bytes,
                estimate.transient_peak_bytes,
                estimate.estimated_peak_bytes,
                estimate.reserve_bytes,
                estimate.required_bytes,
                estimate.largest_allocation_bytes,
                budget.unwrap_or(DEFAULT_ADAPTER_BUDGET_BYTES),
                ready
                    .max_buffer_size
                    .min(ready.max_storage_buffer_binding_size)
                    .min(isize::MAX as u64),
            );
            None
        }
        Err(error) => Some(format!("{}: {error}", spec.algo)),
    }
}
