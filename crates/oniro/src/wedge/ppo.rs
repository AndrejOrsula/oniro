//! Resident PPO adapter facade; implementations and their tests live in `trainer`.

mod continuous;
mod discrete;
mod trainer;

pub use trainer::{
    eval_ppo_resident, eval_ppo_resident_continuous, run_ppo_resident, run_ppo_resident_continuous,
    train_ppo_resident, train_ppo_resident_browser, train_ppo_resident_browser_admitted,
    train_ppo_resident_continuous, train_ppo_resident_continuous_browser,
    train_ppo_resident_continuous_browser_admitted,
};

pub(crate) use trainer::{
    eval_ppo_resident_admitted, eval_ppo_resident_admitted_on,
    eval_ppo_resident_continuous_admitted, run_ppo_resident_admitted, run_ppo_resident_admitted_on,
    run_ppo_resident_continuous_admitted,
};
