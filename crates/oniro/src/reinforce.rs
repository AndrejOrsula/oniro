//! Model-free REINFORCE training.

mod collection;
mod learner;
mod managed;
mod registry;
mod reinforce_step_trainer;
mod trainer;

pub(crate) use collection::collect_policy_snapshots_admitted;
pub use collection::{PolicySnapshot, collect_policy_snapshots};
pub(crate) use managed::{ReinforceRun, run_reinforce_gen_from};
pub use managed::{eval_reinforce, run_reinforce};
pub(crate) use registry::ReinforceAlgo;
pub use trainer::{ReinforceConfig, ReinforceOutcome, train_reinforce, train_reinforce_vectorized};
pub(crate) use trainer::{
    ReinforceGen, ReinforceHyper, ReinforceRunOptions, ReinforceVectorizedOptions,
    reinforce_run_gen, reinforce_run_vectorized_gen,
};
