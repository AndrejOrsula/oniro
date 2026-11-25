//! Discrete PPO public and crate-facing paths. Implementations live beside their owners.

mod collection;
pub(crate) mod learner;
mod ppo_config;
mod ppo_step_trainer;
mod registry;
mod trainer;

pub use ppo_config::{PpoConfig, PpoOutcome};
pub(crate) use registry::{PpoAlgo, ppo_config};
use trainer::Rollout;
pub(crate) use trainer::{Ppo, PpoRunOptions, eval_ppo_generic, ppo_run, run_ppo_generic};
pub use trainer::{eval_ppo, run_ppo, train_ppo};

// Shared by resident trainers when the `wedge` feature is enabled.
#[cfg(feature = "wedge")]
pub(crate) use learner::minibatch_size;

#[cfg(test)]
mod tests;
