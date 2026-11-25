#[cfg(feature = "wedge")]
use crate::space::ActionSpec;
#[cfg(feature = "wedge")]
use crate::tdmpc2;
use crate::validation::ResolvedRunPlan;
use crate::{RunConfig, run_metadata, validation};

#[cfg(feature = "wedge")]
const MAX_RESIDENT_ITERATIONS: usize = 1_000_000;
#[cfg(feature = "wedge")]
pub(super) const MAX_RESIDENT_NUM_ENVS: usize = 1_024;
#[cfg(feature = "wedge")]
const MAX_RESIDENT_ROLLOUT_STEPS: usize = 2_048;
const MAX_RESIDENT_EVAL_STEPS: usize = 100_000;
#[cfg(feature = "wedge")]
const MAX_RESIDENT_REPLAY_CAPACITY: usize = 1_000_000;
pub(crate) const MAX_RESIDENT_EVAL_EPISODES: usize = 256;
/// Lanes a resident greedy evaluation steps at once (fewer when the run has fewer environments).
#[cfg(feature = "wedge")]
pub(crate) const RESIDENT_EVAL_LANES: usize = 256;

#[must_use]
pub(super) fn resident_invalid(field: &str, message: &str) -> crate::OniroError {
    crate::OniroError::InvalidConfig(format!("{field} {message}"))
}

#[must_use]
fn resident_field(family: &str, field: &str) -> String {
    format!("resident.{family}.{field}")
}

/// Round a replay capacity down to a lane multiple, keeping at least one slot per lane.
///
/// This preserves the resident mappers' established floor semantics while refusing invalid lane
/// counts and arithmetic overflow before a capacity reaches an allocation.
#[cfg(feature = "wedge")]
pub(crate) fn lane_rounded_capacity(capacity: usize, lanes: usize) -> crate::Result<usize> {
    if lanes == 0 {
        return Err(resident_invalid("resident.num_envs", "must be at least 1"));
    }
    (capacity / lanes)
        .max(1)
        .checked_mul(lanes)
        .ok_or_else(|| resident_invalid("resident.replay_cap", "lane-rounded capacity overflows"))
}

/// Validate the allocation-driving part of a resident training config.
///
/// This is deliberately independent of Burn/CubeCL and of the resident environment traits. It is
/// used by every resident implementation before it asks for a device, seeds the backend, creates
/// a model, or constructs an environment/replay ring.
#[cfg(feature = "wedge")]
pub(crate) fn validate_resident_schedule(
    family: &str,
    iterations: usize,
    num_envs: usize,
    rollout_steps: usize,
) -> crate::Result<()> {
    validation::check_usize(
        &resident_field(family, "iterations"),
        iterations,
        1,
        MAX_RESIDENT_ITERATIONS,
    )?;
    validation::check_usize(
        &resident_field(family, "num_envs"),
        num_envs,
        1,
        MAX_RESIDENT_NUM_ENVS,
    )?;
    validation::check_usize(
        &resident_field(family, "rollout_steps"),
        rollout_steps,
        1,
        MAX_RESIDENT_ROLLOUT_STEPS,
    )?;

    let per_iteration = rollout_steps.checked_mul(num_envs).ok_or_else(|| {
        resident_invalid(
            &resident_field(family, "rollout_steps"),
            "× num_envs overflows resident capacity",
        )
    })?;
    iterations.checked_mul(per_iteration).ok_or_else(|| {
        resident_invalid(
            &resident_field(family, "iterations"),
            "× rollout_steps × num_envs overflows resident work",
        )
    })?;
    Ok(())
}

pub(crate) fn validate_resident_eval_steps(family: &str, eval_steps: usize) -> crate::Result<()> {
    validation::check_usize(
        &resident_field(family, "eval_steps"),
        eval_steps,
        1,
        MAX_RESIDENT_EVAL_STEPS,
    )
}

pub(super) fn resident_managed_eval_steps(
    config: &RunConfig,
    episodes: usize,
) -> crate::Result<usize> {
    validation::check_usize("episodes", episodes, 1, MAX_RESIDENT_EVAL_EPISODES)?;
    let eval_steps = run_metadata::evaluation_step_limit(config)?;
    validate_resident_eval_steps(&config.train.algo, eval_steps)?;
    Ok(eval_steps)
}

/// Adapt an expert/raw resident evaluator's deterministic lane-major stream to the managed
/// [`crate::evaluate_run`] contract. Raw resident evaluators intentionally report every completed
/// episode in their fixed-horizon vector rollout (plus a full-window fallback for a lane that never
/// resets), so they commonly produce more values than the caller requested. Managed orchestration
/// selects a stable prefix and never invents a missing return.
///
/// A measured stream's per-episode smoothness records follow the same rule. The tap closes
/// episodes exactly where the lane-major return construction does, so its closed-episode count must
/// equal the raw return count and its records are the lane-major prefix of that stream; the count
/// is checked, the records are truncated to the same prefix, and the count event is consumed here.
#[cfg(feature = "wedge")]
pub(super) fn exact_resident_eval_returns(
    family: &str,
    episodes: usize,
    mut returns: Vec<f32>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    if returns.len() < episodes {
        return Err(crate::OniroError::Component(format!(
            "resident {family} evaluation requested {episodes} episodes but produced only {}",
            returns.len()
        )));
    }
    if let Some(events) = measurement_events {
        select_resident_episode_records(family, episodes, returns.len(), events)?;
    }
    returns.truncate(episodes);
    Ok(returns)
}

/// Verify a resident evaluation's per-episode records against its `produced` raw returns and keep
/// the first `episodes`. A stream with neither a count nor records (a cell without per-episode
/// accounting) passes through untouched.
#[cfg(feature = "wedge")]
fn select_resident_episode_records(
    family: &str,
    episodes: usize,
    produced: usize,
    events: &mut Vec<crate::MetricEvent>,
) -> crate::Result<()> {
    use crate::toolkit::smoothness::{EPISODE_COUNT_EVENT, EPISODE_EVENT};
    let counts: Vec<Option<f64>> = events
        .iter()
        .filter(|event| event.name() == EPISODE_COUNT_EVENT)
        .map(|event| event.values().get("count").copied())
        .collect();
    let records = events
        .iter()
        .filter(|event| event.name() == EPISODE_EVENT)
        .count();
    if counts.is_empty() && records == 0 {
        return Ok(());
    }
    if counts != [Some(produced as f64)] || records != produced.min(MAX_RESIDENT_EVAL_EPISODES) {
        return Err(crate::OniroError::Component(format!(
            "resident {family} evaluation measured episode count {counts:?} with {records} \
             episode records for {produced} returns"
        )));
    }
    let mut kept = 0usize;
    events.retain(|event| match event.name() {
        EPISODE_COUNT_EVENT => false,
        EPISODE_EVENT => {
            kept += 1;
            kept <= episodes
        }
        _ => true,
    });
    Ok(())
}

/// Check that a configured replay capacity lies in `1..=MAX_RESIDENT_REPLAY_CAPACITY`, before any
/// rounding to a lane multiple.
#[cfg(feature = "wedge")]
pub(crate) fn validate_resident_replay_capacity(
    family: &str,
    replay_cap: usize,
) -> crate::Result<()> {
    validation::check_usize(
        &resident_field(family, "replay_cap"),
        replay_cap,
        1,
        MAX_RESIDENT_REPLAY_CAPACITY,
    )
}

/// Validate a resident replay configuration before the implementation floors its capacity to a
/// lane multiple.
///
/// The returned value is the exact capacity the resident ring will allocate. A strict check
/// is used by DQN, whose push path has an explicit multiple-of-lanes invariant; the other residents
/// retain floor-to-lanes behavior but must prove that the floored ring can hold a
/// complete batch.
#[cfg(feature = "wedge")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplayCapacityPolicy {
    RequireLaneMultiple,
    FloorToLaneMultiple,
}

#[cfg(feature = "wedge")]
pub(crate) fn validate_resident_replay(
    family: &str,
    replay_cap: usize,
    num_envs: usize,
    batch_size: usize,
    capacity_policy: ReplayCapacityPolicy,
) -> crate::Result<usize> {
    validate_resident_replay_capacity(family, replay_cap)?;
    validation::check_usize(&resident_field(family, "batch_size"), batch_size, 1, 2_048)?;
    validation::check_usize(
        &resident_field(family, "num_envs"),
        num_envs,
        1,
        MAX_RESIDENT_NUM_ENVS,
    )?;
    if capacity_policy == ReplayCapacityPolicy::RequireLaneMultiple
        && !replay_cap.is_multiple_of(num_envs)
    {
        return Err(resident_invalid(
            &resident_field(family, "replay_cap"),
            "must be a multiple of num_envs",
        ));
    }
    let capacity = lane_rounded_capacity(replay_cap, num_envs)?;
    if capacity < batch_size {
        return Err(resident_invalid(
            &resident_field(family, "replay_cap"),
            "floor-to-num_envs capacity is smaller than batch_size",
        ));
    }
    Ok(capacity)
}

/// Ensure an update-enabled resident model-based replay can supply one complete training window
/// per lane: `window_field` (`train_horizon` for TD-MPC2, `window` for Dreamer) names the sampled
/// window length `window`, which spans `window + 1` ring rows. `capacity` is the actual ring
/// capacity after the established floor-to-lanes rule. A smaller ring never yields a window, so the
/// model would silently never train.
#[cfg(feature = "wedge")]
pub(crate) fn validate_resident_window_capacity(
    family: &str,
    capacity: usize,
    num_envs: usize,
    window_field: &str,
    window: usize,
    required: bool,
) -> crate::Result<()> {
    if !required {
        return Ok(());
    }
    let rows = checked_resident_sum(family, &format!("{window_field} + 1"), window, 1)?;
    let minimum = checked_resident_product(family, "num_envs × training_window", num_envs, rows)?;
    if capacity < minimum {
        return Err(resident_invalid(
            &resident_field(family, "replay_cap"),
            &format!(
                "effective capacity must hold at least {window_field} + 1 transitions per lane"
            ),
        ));
    }
    Ok(())
}

#[cfg(feature = "wedge")]
pub(crate) fn validate_resident_update_count(
    family: &str,
    field: &str,
    updates: usize,
    max: usize,
    required: bool,
) -> crate::Result<()> {
    validation::check_usize(&resident_field(family, field), updates, 0, max)?;
    if required && updates == 0 {
        return Err(resident_invalid(
            &resident_field(family, field),
            "must be greater than zero for an updating run",
        ));
    }
    Ok(())
}

#[cfg(feature = "wedge")]
pub(crate) fn validate_resident_discrete_shape(
    family: &str,
    obs_dim: usize,
    hidden: usize,
    n_actions: usize,
) -> crate::Result<()> {
    ActionSpec::discrete(obs_dim, hidden, n_actions)
        .map(|_| ())
        .map_err(|err| {
            crate::OniroError::InvalidConfig(format!("resident.{family} action/model shape: {err}"))
        })
}

#[cfg(feature = "wedge")]
pub(crate) fn validate_resident_continuous_shape(
    family: &str,
    obs_dim: usize,
    hidden: usize,
    act_dim: usize,
    action_low: &[f32],
    action_high: &[f32],
) -> crate::Result<()> {
    ActionSpec::continuous(obs_dim, hidden, act_dim, action_low, action_high)
        .map(|_| ())
        .map_err(|err| {
            crate::OniroError::InvalidConfig(format!("resident.{family} action/model shape: {err}"))
        })
}

#[cfg(feature = "wedge")]
pub(crate) fn checked_resident_product(
    family: &str,
    field: &str,
    lhs: usize,
    rhs: usize,
) -> crate::Result<usize> {
    lhs.checked_mul(rhs).ok_or_else(|| {
        resident_invalid(
            &resident_field(family, field),
            "dimension product overflows",
        )
    })
}

#[cfg(feature = "wedge")]
pub(crate) fn checked_resident_sum(
    family: &str,
    field: &str,
    lhs: usize,
    rhs: usize,
) -> crate::Result<usize> {
    lhs.checked_add(rhs)
        .ok_or_else(|| resident_invalid(&resident_field(family, field), "dimension sum overflows"))
}

/// Apply both enumerated-planner budgets — the per-plan candidate WORK bound and the plan-table
/// ALLOCATION bound — and return the admitted candidate count.
///
/// The decision itself is `crate::tdmpc2::plan_budget`, shared verbatim with the CPU face, so the
/// two tiers cannot drift on which configurations they accept or on the numbers they report; this
/// wrapper only re-dresses the refusal in the resident field vocabulary.
#[cfg(feature = "wedge")]
pub(crate) fn validate_resident_plan_budget(
    family: &str,
    n_actions: usize,
    horizon: usize,
    num_envs: usize,
    latent: usize,
    hidden: usize,
    num_q: usize,
) -> crate::Result<usize> {
    tdmpc2::plan_budget(n_actions, horizon, num_envs, latent, hidden, num_q)
        .map(|budget| budget.sequences)
        .map_err(|detail| resident_invalid(&resident_field(family, "plan_horizon"), &detail))
}

pub(crate) fn validate_root_resident_config(
    config: &RunConfig,
    episodes: Option<usize>,
) -> crate::Result<()> {
    ResolvedRunPlan::resolve(config)?;
    if let Some(episodes) = episodes {
        resident_managed_eval_steps(config, episodes)?;
    }
    // The resident mappers use this product for their default DQN/replay capacities. Keep the
    // check here so a root call never reaches a mapper with an unchecked capacity expression.
    config
        .run
        .num_envs
        .checked_mul(128)
        .ok_or_else(|| resident_invalid("run.num_envs", "× resident replay width overflows"))?;
    Ok(())
}
