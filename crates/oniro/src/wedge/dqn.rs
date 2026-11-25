//! DQN resident family facade.

mod dqn_config;
pub(super) mod learner;
mod trainer;

pub use dqn_config::DqnConfig;
pub use trainer::{
    run_dqn_resident, train_dqn_resident, train_dqn_resident_browser,
    train_dqn_resident_browser_admitted,
};
pub(crate) use trainer::{run_dqn_resident_admitted, run_dqn_resident_admitted_on};
