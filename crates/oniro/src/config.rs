//! TOML configuration sections and schedule types aggregated by [`crate::RunConfig`].
//!
//! This module is available without `gymnasium`, so no-default-feature builds can still parse and
//! validate configs. Public types are re-exported at the crate root; algorithm schemas are defined
//! beside their trainers through `registry::Algo::config_schema`.

/// Run-level configuration and its `[run]` and `[train]` sections.
mod run_config;
mod run_section;
/// Schedule families for scheduled hyper-parameters (`[ppo] lr_*`/`entropy_*`, `[sac] lr_*`).
mod schedule;
mod schedule_span;
mod tier;
mod train_section;

/// `[dqn]` — GPU-resident DQN hyper-parameters (the family's only tier).
mod dqn;
/// `[dreamer]` — Dreamer agent hyper-parameters + stabilization toggles.
mod dreamer;
/// `[ppo]` — PPO (discrete + continuous) hyper-parameters.
mod ppo;
/// `[q_learning]` — managed Taxi tabular Q-learning exploration schedule.
mod q_learning;
/// `[reinforce_continuous]` — continuous REINFORCE hyper-parameters.
mod reinforce_continuous;
/// `[sac]` — SAC (discrete + continuous) hyper-parameters.
mod sac;
/// `[smoothing]` — cross-family policy-smoothness controls (measurement opt-in).
mod smoothing;
/// `[tdmpc2]` — discrete TD-MPC2 hyper-parameters.
mod tdmpc2;
/// `[tdmpc2_continuous]` — continuous (MPPI) TD-MPC2 hyper-parameters.
mod tdmpc2_continuous;
/// `[world_model]` (+ nested `[world_model.rssm]`) — Dreamer's world-model internals.
mod world_model;

pub(crate) use dqn::DQN_REPLAY_PER_LANE;
pub use dqn::DqnSection;
pub use dreamer::DreamerSection;
pub use ppo::PpoSection;
pub(crate) use q_learning::MAX_EPISODE_STEPS as Q_LEARNING_MAX_EPISODE_STEPS;
pub use q_learning::QLearningSection;
pub use reinforce_continuous::ReinforceContinuousSection;
pub use sac::SacSection;
pub use schedule::{ScheduleFamily, ScheduleShape};
pub use smoothing::SmoothingSection;
pub use tdmpc2::TdMpc2Section;
pub use tdmpc2_continuous::TdMpc2ContinuousSection;
pub use world_model::{RssmSection, WorldModelSection};

pub use run_config::RunConfig;
pub use run_section::RunSection;
#[cfg(feature = "gymnasium")]
pub(crate) use schedule_span::SchedulePoint;
pub use schedule_span::ScheduleSpan;
pub use tier::Tier;
pub use train_section::TrainSection;
