//! Whole-session CPU-tier memory preflight: a pure cost model of one browser stepper's retained
//! state and largest transient phase, priced through the shared `oniro_web_ui::memory` ledger
//! before `oniro::build_step_trainer` constructs anything.

use oniro_web_ui::memory::{
    MemoryComponent, MppiMemoryShape, SessionMemoryError, SessionMemoryEstimate,
    SessionMemoryInput, SessionMemoryLimits,
};
use oniro_web_ui::{Curve, MAX_SHOWN_LANES, memory};
use std::fmt;

use oniro::{browser_measurement, tdmpc2};

/// Policy budget for one CPU-tier browser session's retained state, largest transient phase, and
/// the shared 25% safety reserve.
///
/// **What is knowable from inside wasm and what is not.** wasm32 indexes its linear memory with a
/// 32-bit offset, so a module can never address more than 65,536 pages × 64 KiB = 4 GiB, and Rust's
/// allocator additionally refuses any single layout above `isize::MAX`
/// ([`MAX_SINGLE_ALLOCATION_BYTES`]). Both are exact properties of the TARGET. What is NOT knowable
/// is the browser's own ceiling on this page, or how much of it the tab has already committed: there
/// is no query for either, and `WebAssembly.Memory.prototype.grow`
/// (`core::arch::wasm32::memory_grow`) reports failure only AFTER the attempt. This backend
/// therefore does not fabricate a device query — the GPU page's adapter limits are real, this
/// number is not one.
///
/// **Derivation of 512 MiB.** One eighth of the 4 GiB wasm32 address-space ceiling. Admission now
/// prices replay, model/optimizer state, active lanes, enumerated-planner tables, UI state, and the
/// largest of collection/update/planning/evaluation/rendering transients, then adds 25%. The rest
/// of the address space remains for the wasm runtime, eframe/glow, browser-owned state, and memory
/// already committed by the page. This is a policy ceiling, not a browser-capacity query.
pub(super) const WASM_MEMORY_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

/// Hard ceiling on ONE allocation: Rust's global allocator rejects any `Layout` above `isize::MAX`,
/// so a single buffer larger than this cannot exist on this target whatever the browser permits
/// (wasm32: 2 GiB − 1). A property of the target rather than a policy, which is why it is applied
/// per component — the same position the GPU tier applies the adapter's per-buffer limit.
const MAX_SINGLE_ALLOCATION_BYTES: u64 = isize::MAX as u64;

#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub(super) enum MemoryPreflightError {
    UnsupportedCell {
        algo: String,
        kind: oniro::ActionKind,
    },
    UnknownEnvironment(String),
    InvalidDimensions,
    Overflow(&'static str),
    Planner(String),
    Ledger(SessionMemoryError),
}

impl fmt::Display for MemoryPreflightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedCell { algo, kind } => write!(
                f,
                "memory preflight has no cost model for browser cell {algo:?} × {kind:?}"
            ),
            Self::UnknownEnvironment(env) => {
                write!(f, "memory preflight cannot size unknown environment {env:?}")
            }
            Self::InvalidDimensions => f.write_str(
                "memory preflight needs a nonzero observation and action width for this environment",
            ),
            Self::Overflow(part) => {
                write!(f, "memory preflight overflows while estimating {part}")
            }
            Self::Planner(detail) => write!(f, "memory preflight planner refusal: {detail}"),
            Self::Ledger(error) => error.fmt(f),
        }
    }
}

impl From<SessionMemoryError> for MemoryPreflightError {
    fn from(error: SessionMemoryError) -> Self {
        Self::Ledger(error)
    }
}

#[derive(Clone, Copy)]
enum PlannerShape {
    None,
    Enumerated {
        horizon: usize,
        latent: usize,
        num_q: usize,
    },
    Mppi {
        horizon: u64,
        latent: u64,
        num_q: u64,
        samples: u64,
        policy_samples: u64,
        elites: u64,
    },
}

/// The allocation shape of one CPU browser stepper.
///
/// Every field is read from the [`oniro::RunConfig`] the picker just built, never from a table this
/// backend maintains: the browser writes `[run]`, `[train]` and its preset overrides, every other
/// family field keeps the library default each stepper really constructs at, and a changed default
/// or preset cannot leave this preflight stale. `lanes` and `rollout_depth` encode what each `step_trainer` MEASURABLY does:
/// the four TD-MPC2 and Dreamer steppers build a single environment, and `build_step_trainer`
/// refuses a wider `[run] num_envs` for them (`AlgoInfo::browser_cpu_max_num_envs`).
struct CostModel {
    /// MLP/RSSM hidden width, from the section the family actually reads.
    hidden: u64,
    /// Parameter-block multiplier: how many `(obs + action + hidden) × hidden` blocks the family's
    /// nets, EMA/target copies and Adam moments occupy. Same scale the GPU tier's model term uses.
    model_factor: u64,
    /// Environment lanes the stepper really builds.
    lanes: u64,
    /// Transitions the per-iteration rollout scratch holds per lane.
    rollout_depth: u64,
    /// Transitions the PERSISTENT sample store holds before the first iteration.
    replay_floor: u64,
    /// Transitions the PERSISTENT sample store gains per iteration. Nonzero ONLY for the four
    /// episodic `Vec<EpisodeData>` replays (`tdmpc2` × 2 kinds, `dreamer` × 2 kinds), which have no
    /// eviction path at all, so their footprint is linear in `[run] steps`.
    replay_growth: u64,
    /// `Some(max episode steps)` for a replay made from many episode-local vectors. `None` for one
    /// eagerly allocated transition ring.
    replay_episode_span: Option<u64>,
    /// Maximum training rows participating in one gradient phase.
    update_rows: u64,
    /// Hidden-width activation columns conservatively live during that phase.
    activation_factor: u64,
    /// Extra latent/state width not represented by `hidden`.
    latent: u64,
    planner: PlannerShape,
    eval_lanes: u64,
    eval_steps: u64,
}

/// `usize -> u64`, lossless on every target this crate builds for (wasm32 and 64-bit hosts).
#[must_use]
const fn wide(value: usize) -> u64 {
    value as u64
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep the exhaustive allocation contract together for auditability."
)]
fn cost_model(
    config: &oniro::RunConfig,
    kind: oniro::ActionKind,
) -> Result<CostModel, MemoryPreflightError> {
    // TD-MPC2 and Dreamer take their episode cap from `[train]`, not from their own sections.
    let episode = wide(config.train.max_episode_steps);
    let episodes = |count: usize, what: &'static str| {
        memory::checked_product(what, &[wide(count), episode]).map_err(MemoryPreflightError::from)
    };
    let unsupported = || MemoryPreflightError::UnsupportedCell {
        algo: config.train.algo.clone(),
        kind,
    };
    Ok(match (config.train.algo.as_str(), kind) {
        // On-policy: `ReinforceAlgo::step_trainer` mirrors the managed run's setup for
        // `[run] num_envs`. One lane rolls the whole `episodes_per_update` batch; N lanes hold
        // the kept episodes (at most `ceil(batch / N)` per lane) plus each lane's in-progress
        // episode. The batch is dropped every iteration, so there is no persistent replay.
        ("reinforce", oniro::ActionKind::Discrete) => CostModel {
            hidden: wide(config.train.hidden),
            model_factor: 8,
            lanes: wide(config.run.num_envs),
            rollout_depth: if config.run.num_envs <= 1 {
                episodes(config.train.episodes_per_update, "reinforce rollout depth")?
            } else {
                episodes(
                    config
                        .train
                        .episodes_per_update
                        .div_ceil(config.run.num_envs)
                        .saturating_add(1),
                    "reinforce rollout depth",
                )?
            },
            replay_floor: 0,
            replay_growth: 0,
            replay_episode_span: Some(episode),
            update_rows: episodes(config.train.episodes_per_update, "reinforce update rows")?,
            activation_factor: 8,
            latent: 0,
            planner: PlannerShape::None,
            eval_lanes: 1,
            // The browser stepper exposes its collection return and performs no separate eval.
            eval_steps: 0,
        },
        // On-policy, genuinely vectorized: one `Rollout` of `rollout_steps × num_envs`, freed each
        // iteration.
        ("ppo", oniro::ActionKind::Discrete) => CostModel {
            hidden: wide(config.ppo.hidden),
            model_factor: 10,
            lanes: wide(config.run.num_envs),
            rollout_depth: wide(config.ppo.rollout_steps),
            replay_floor: 0,
            replay_growth: 0,
            replay_episode_span: None,
            update_rows: memory::checked_product(
                "ppo update rows",
                &[wide(config.run.num_envs), wide(config.ppo.rollout_steps)],
            )?,
            activation_factor: 12,
            latent: 0,
            planner: PlannerShape::None,
            eval_lanes: 1,
            eval_steps: memory::checked_product(
                "ppo evaluation",
                &[
                    wide(config.ppo.eval_episodes),
                    wide(config.ppo.eval_max_steps),
                ],
            )?,
        },
        // Off-policy with a BOUNDED ring: `TransitionReplay` is allocated eagerly at
        // `replay_cap` transitions and evicts, so its footprint does not grow with the run.
        ("sac", oniro::ActionKind::Continuous) => CostModel {
            hidden: wide(config.sac.hidden),
            model_factor: 20,
            lanes: wide(config.run.num_envs),
            rollout_depth: 1,
            replay_floor: wide(config.sac.replay_cap),
            replay_growth: 0,
            replay_episode_span: None,
            update_rows: wide(config.sac.batch_size),
            activation_factor: 20,
            latent: 0,
            planner: PlannerShape::None,
            eval_lanes: 1,
            eval_steps: memory::checked_product(
                "sac evaluation",
                &[
                    wide(config.sac.eval_episodes),
                    wide(config.sac.eval_max_steps),
                ],
            )?,
        },
        // Episodic, UNBOUNDED, single-env.
        ("tdmpc2", oniro::ActionKind::Discrete) => CostModel {
            hidden: wide(config.tdmpc2.hidden),
            model_factor: 64,
            lanes: 1,
            rollout_depth: episode,
            replay_floor: episodes(config.tdmpc2.prefill_episodes, "tdmpc2 prefill")?,
            replay_growth: episodes(config.tdmpc2.episodes_per_round, "tdmpc2 replay growth")?,
            replay_episode_span: Some(episode),
            update_rows: memory::checked_product(
                "tdmpc2 update rows",
                &[
                    wide(config.tdmpc2.batch_size),
                    wide(config.tdmpc2.train_horizon).checked_add(1).ok_or(
                        MemoryPreflightError::Ledger(SessionMemoryError::Overflow(
                            "tdmpc2 train horizon",
                        )),
                    )?,
                ],
            )?,
            activation_factor: 32,
            latent: wide(config.tdmpc2.latent),
            planner: PlannerShape::Enumerated {
                horizon: config.tdmpc2.horizon,
                latent: config.tdmpc2.latent,
                num_q: config.tdmpc2.num_q,
            },
            eval_lanes: 1,
            eval_steps: episodes(config.tdmpc2.eval_episodes, "tdmpc2 evaluation")?,
        },
        ("tdmpc2", oniro::ActionKind::Continuous) => CostModel {
            hidden: wide(config.tdmpc2_continuous.hidden),
            model_factor: 72,
            lanes: 1,
            rollout_depth: episode,
            replay_floor: episodes(
                config.tdmpc2_continuous.prefill_episodes,
                "tdmpc2 continuous prefill",
            )?,
            replay_growth: episodes(
                config.tdmpc2_continuous.episodes_per_round,
                "tdmpc2 continuous replay growth",
            )?,
            replay_episode_span: Some(episode),
            update_rows: wide(config.tdmpc2_continuous.batch_size),
            activation_factor: 36,
            latent: wide(config.tdmpc2_continuous.latent),
            planner: PlannerShape::Mppi {
                horizon: wide(config.tdmpc2_continuous.horizon),
                latent: wide(config.tdmpc2_continuous.latent),
                num_q: wide(config.tdmpc2_continuous.num_q),
                samples: wide(config.tdmpc2_continuous.plan_samples),
                policy_samples: wide(config.tdmpc2_continuous.plan_pi_samples),
                elites: wide(config.tdmpc2_continuous.plan_elites),
            },
            eval_lanes: 1,
            eval_steps: episodes(
                config.tdmpc2_continuous.eval_episodes,
                "tdmpc2 continuous evaluation",
            )?,
        },
        // Both Dreamer faces seed replay from the curriculum budget
        // (`snapshot_count × episodes_per_snapshot`, at least one round's worth) and then grow by
        // `[dreamer] episodes_per_round` every iteration, also without eviction. The one
        // `saturating_mul` here is fail-closed on purpose: saturating can only INFLATE the episode
        // count, and `episodes` then refuses the inflated product as an overflow.
        ("dreamer", _) => CostModel {
            hidden: wide(config.world_model.rssm.hidden),
            model_factor: 96,
            lanes: 1,
            rollout_depth: episode,
            replay_floor: episodes(
                config
                    .world_model
                    .snapshot_count
                    .saturating_mul(config.world_model.episodes_per_snapshot)
                    .max(config.dreamer.episodes_per_round),
                "dreamer prefill",
            )?,
            replay_growth: episodes(config.dreamer.episodes_per_round, "dreamer replay growth")?,
            replay_episode_span: Some(episode),
            update_rows: memory::checked_product(
                "dreamer update rows",
                &[
                    wide(config.world_model.batch_size.max(config.dreamer.imag_batch)),
                    wide(
                        config.world_model.window.max(
                            config
                                .dreamer
                                .imag_horizon
                                .checked_add(config.dreamer.imag_root_prefix)
                                .ok_or(MemoryPreflightError::Overflow(
                                    "dreamer imagination horizon",
                                ))?,
                        ),
                    ),
                ],
            )?,
            activation_factor: 48,
            latent: memory::checked_product(
                "dreamer categorical latent",
                &[
                    wide(config.world_model.rssm.groups),
                    wide(config.world_model.rssm.classes),
                ],
            )?,
            planner: PlannerShape::None,
            eval_lanes: 1,
            eval_steps: episodes(config.dreamer.eval_episodes_real, "dreamer evaluation")?,
        },
        _ => return Err(unsupported()),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EnvironmentDimensions {
    pub(super) observation: usize,
    pub(super) action: usize,
}

/// Estimate one run's retained state and largest transient phase, then refuse it if any component
/// cannot be allocated or the safety-reserved peak is over budget. Pure arithmetic — no
/// environment, model, or replay is constructed, which is the point.
///
/// `RunConfig::validate` checks `[run]`, `[train]`, and the algo/env/pixel combination, so
/// `run.steps` and `train.max_episode_steps` are in range. It does not check each algorithm's
/// `[section]` knobs; `oniro::build_step_trainer` checks those later. The estimate uses `checked_*`
/// arithmetic, so an out-of-range knob can cause a refusal but cannot understate the budget.
pub(super) fn memory_preflight(
    config: &oniro::RunConfig,
    kind: oniro::ActionKind,
    dimensions: EnvironmentDimensions,
    shown_lanes: usize,
    supplied_budget: Option<u64>,
) -> Result<SessionMemoryEstimate, MemoryPreflightError> {
    memory_preflight_with_smoothness(
        config,
        kind,
        dimensions,
        shown_lanes,
        supplied_budget,
        false,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep smoothness-aware retained and transient ledger calculation together."
)]
pub(super) fn memory_preflight_with_smoothness(
    config: &oniro::RunConfig,
    kind: oniro::ActionKind,
    dimensions: EnvironmentDimensions,
    shown_lanes: usize,
    supplied_budget: Option<u64>,
    smoothness: bool,
) -> Result<SessionMemoryEstimate, MemoryPreflightError> {
    let model = cost_model(config, kind)?;
    if dimensions.observation == 0 || dimensions.action == 0 {
        return Err(MemoryPreflightError::InvalidDimensions);
    }
    let action_dim_usize = dimensions.action;
    let (obs_dim, action_dim) = (wide(dimensions.observation), wide(dimensions.action));
    let display_lanes = wide(shown_lanes.min(MAX_SHOWN_LANES));

    // REPLAY: `2·obs + action + 3` f32 per stored transition — observation, next observation, the
    // action (one-hot on a discrete env, so `action_dim` wide either way), reward, done, and the
    // episode-boundary flag. The same width the GPU tier models, so the pages agree.
    let sample_width = obs_dim
        .checked_mul(2)
        .and_then(|value| value.checked_add(action_dim))
        .and_then(|value| value.checked_add(3))
        .ok_or(MemoryPreflightError::Overflow("replay width"))?;
    let replay_transitions = model
        .replay_growth
        .checked_mul(config.run.steps)
        .and_then(|grown| grown.checked_add(model.replay_floor))
        .ok_or(MemoryPreflightError::Overflow("replay transitions"))?;
    let replay_elements = memory::checked_product("replay", &[replay_transitions, sample_width])?;
    let replay_largest_transitions = model.replay_episode_span.unwrap_or(replay_transitions);
    let replay_largest = memory::checked_product(
        "replay largest allocation",
        &[replay_largest_transitions, obs_dim.max(action_dim).max(1)],
    )?;
    let replay = memory::f32_component(
        "replay",
        replay_elements,
        replay_largest.min(replay_elements),
    )?;

    // LANE SCRATCH: base per-iteration rollout state plus the same-step observation DUPLICATE as a
    // separate named component. `SweepRow` always owns both `step_observation` and
    // `next_observation`; ongoing lanes clone equal values and ended lanes own final + reset values.
    // The decoupled display pool retains, per shown lane, the stepper's observation row, the page's
    // copy of it and recurrent state (Dreamer really keeps a `[1, hidden]` GRU state per display
    // lane).
    let lane_width = obs_dim
        .checked_add(action_dim)
        .and_then(|value| {
            model
                .hidden
                .checked_mul(2)
                .and_then(|states| value.checked_add(states))
        })
        .ok_or(MemoryPreflightError::Overflow("lane scratch width"))?;
    let rollout_elements = memory::checked_product(
        "collection transient",
        &[model.lanes, model.rollout_depth, lane_width],
    )?;
    let lane_step_clone =
        memory::same_step_observation_clone_component(model.lanes, model.rollout_depth, obs_dim)?;
    let collection = MemoryComponent::sum(
        "collection transient",
        &[
            memory::f32_component("collection transient", rollout_elements, rollout_elements)?,
            lane_step_clone,
        ],
    )?;
    let lane_state_width = memory::checked_sum(
        "lane state width",
        &[obs_dim, action_dim, model.hidden, model.latent, 4],
    )?;
    let training_lanes =
        memory::checked_product("training lane state", &[model.lanes, lane_state_width])?;
    let display_width =
        memory::checked_sum("display lane width", &[obs_dim, obs_dim, model.hidden])?;
    let display_elements =
        memory::checked_product("display pool", &[display_lanes, display_width])?;
    let lanes = memory::f32_component(
        "lane state",
        memory::checked_sum("lane state", &[training_lanes, display_elements])?,
        training_lanes.max(display_elements),
    )?;

    // MODEL: `(obs + action + hidden) × hidden` parameter blocks, `model_factor` of them, times
    // three for parameters + gradients + optimizer moments. Identical algebra to the GPU tier's.
    let model_width = obs_dim
        .checked_add(action_dim)
        .and_then(|value| value.checked_add(model.hidden))
        .ok_or(MemoryPreflightError::Overflow("model width"))?;
    let parameter_elements = memory::checked_product(
        "model parameters",
        &[model_width, model.hidden, model.model_factor],
    )?;
    let matrix_elements =
        memory::checked_product("largest model matrix", &[model_width, model.hidden])?;
    // Parameters plus Adam's two persistent moment sets. Target/EMA nets are already represented by
    // the per-family block factor.
    let model_state = memory::f32_component(
        "model state",
        parameter_elements
            .checked_mul(3)
            .ok_or(SessionMemoryError::Overflow("model state"))?,
        matrix_elements,
    )?;

    // One complete autodiff update: sampled rows, forward/backward activations, and one gradient
    // value per model parameter. The retained optimizer moments stay in `model_state`.
    let update_width = memory::checked_sum(
        "update row width",
        &[
            obs_dim
                .checked_mul(2)
                .ok_or(SessionMemoryError::Overflow("update observation width"))?,
            action_dim,
            model
                .hidden
                .checked_mul(model.activation_factor)
                .ok_or(SessionMemoryError::Overflow("update hidden activations"))?,
            model
                .latent
                .checked_mul(4)
                .ok_or(SessionMemoryError::Overflow("update latent activations"))?,
            16,
        ],
    )?;
    let activation_elements =
        memory::checked_product("update activations", &[model.update_rows, update_width])?;
    let update = MemoryComponent::sum(
        "update transient",
        &[
            memory::f32_component(
                "update activations",
                activation_elements,
                activation_elements,
            )?,
            memory::f32_component("model gradients", parameter_elements, matrix_elements)?,
        ],
    )?;

    let (planner_tables, planner_runtime) = match model.planner {
        PlannerShape::None => (MemoryComponent::ZERO, MemoryComponent::ZERO),
        PlannerShape::Mppi {
            horizon,
            latent,
            num_q,
            samples,
            policy_samples,
            elites,
        } => (
            MemoryComponent::ZERO,
            memory::mppi_planner_component(MppiMemoryShape {
                lanes: model.lanes,
                horizon,
                action_dim,
                latent,
                hidden: model.hidden,
                num_q,
                samples,
                policy_samples,
                elites,
            })?,
        ),
        PlannerShape::Enumerated {
            horizon,
            latent,
            num_q,
        } => {
            let budget = tdmpc2::browser_plan_budget(
                action_dim_usize,
                horizon,
                usize::try_from(model.lanes)
                    .map_err(|_| MemoryPreflightError::Overflow("planner lanes"))?,
                latent,
                usize::try_from(model.hidden)
                    .map_err(|_| MemoryPreflightError::Overflow("planner hidden width"))?,
                num_q,
            )
            .map_err(MemoryPreflightError::Planner)?;
            (
                MemoryComponent::new(budget.table_bytes, budget.table_bytes),
                MemoryComponent::new(budget.runtime_bytes, budget.runtime_bytes),
            )
        }
    };
    // Planning happens while the current collection buffer is live.
    let planner = MemoryComponent::sum("planner transient", &[collection, planner_runtime])?;

    // CPU evaluation is sequential, but it still accumulates per-step rewards/return bookkeeping.
    let evaluation_elements = memory::checked_product(
        "evaluation accumulation",
        &[
            model.eval_lanes,
            model.eval_steps,
            memory::checked_sum(
                "evaluation row width",
                &[obs_dim, action_dim, model.hidden, 4],
            )?,
        ],
    )?;
    let evaluation = memory::f32_component(
        "evaluation accumulation",
        evaluation_elements,
        evaluation_elements,
    )?;

    // Curve storage and its bounded chart summaries survive for the run. The chart rebuilds its
    // `Vec<Pos2>` projection per frame, at most one point per curve point.
    let curve = MemoryComponent::sum(
        "UI curve",
        &[
            memory::f32_component("UI curve", config.run.steps, config.run.steps)?,
            MemoryComponent::new(Curve::SUMMARY_BYTES, Curve::SUMMARY_BYTES),
        ],
    )?;
    let measurement = if smoothness {
        let collector_dimensions = if kind == oniro::ActionKind::Discrete {
            1
        } else {
            action_dim_usize
        };
        let window = browser_measurement::smoothness_window_memory_bytes(
            usize::try_from(model.lanes)
                .map_err(|_| MemoryPreflightError::Overflow("smoothness lanes"))?,
            collector_dimensions,
        )
        .map_err(|_| MemoryPreflightError::InvalidDimensions)?;
        MemoryComponent::new(window.aggregate_bytes, window.largest_lane_allocation_bytes)
    } else {
        MemoryComponent::ZERO
    };
    let render_elements = memory::checked_product("UI plot projection", &[config.run.steps, 2])?;
    let rendering = memory::f32_component("UI plot projection", render_elements, render_elements)?;

    let budget = supplied_budget.unwrap_or(WASM_MEMORY_BUDGET_BYTES);
    let input = SessionMemoryInput {
        replay,
        model: model_state,
        lanes,
        planner_tables,
        ui: curve,
        collection,
        update,
        planner,
        evaluation,
        rendering,
    };
    let limits = SessionMemoryLimits::new(budget, MAX_SINGLE_ALLOCATION_BYTES);
    if smoothness {
        memory::preflight_session_with_measurement(input, limits, measurement)
    } else {
        memory::preflight_session(input, limits)
    }
    .map_err(MemoryPreflightError::from)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EnvironmentShape {
    pub(super) kind: oniro::ActionKind,
    pub(super) dimensions: EnvironmentDimensions,
}

/// The registry owns state widths for each environment; this backend keeps no env table.
#[must_use]
pub(super) fn env_dimensions(env: &str) -> Option<EnvironmentShape> {
    let info = oniro::list_envs()
        .into_iter()
        .find(|candidate| candidate.name == env)?;
    Some(EnvironmentShape {
        kind: info.action_kind,
        dimensions: EnvironmentDimensions {
            observation: info.obs_dim,
            action: info.action_dim,
        },
    })
}
