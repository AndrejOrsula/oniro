//! Bounded measurements of one lane's contiguous executed-action window.
//!
//! This module defines the version 1 metrics; its `collect` submodule defines their wire keys
//! (`field:eval-action-smoothness` in `docs/api_policy.md`). Coordinates come from
//! `ActionSpace::measurement_values` and `measurement_bounds`. No RNG or device work.

mod collect;
mod events;
mod trace;
mod window;

pub(crate) use collect::{
    ActionMeasurements, Aggregate, EPISODE_COUNT_EVENT, EPISODE_EVENT, EVENT,
};
#[cfg(all(test, feature = "wedge"))]
pub(crate) use events::EpisodeRecord;
pub(crate) use events::{merge_interval_events, split_evaluation_events};
pub(crate) use window::{MAX_DECISIONS, MAX_LANES, MAX_SCALARS, MAX_TOTAL_SCALARS};
