//! Discrete TD-MPC2 learns [latent dynamics, reward and continuation](crate::tdmpc2::LatentModel)
//! and a [per-action Q ensemble](crate::tdmpc2::QEnsemble) for discrete control.
//!
//! Unlike the continuous algorithm's MPPI planner, this variant enumerates action sequences,
//! scores survival-weighted discounted rewards plus terminal value, and executes the best
//! sequence's first action. Enumeration makes greedy evaluation deterministic. Batched GPU
//! planning transfers only the chosen action index to the host.
//!
//! Training uses random-action prefill, ε-greedy planner collection, and replay. It fits latent
//! consistency, reward, continuation, and EMA-target TD losses over `train_horizon` steps, masking
//! padded boundary steps. Training starts from scratch; the default horizon is 1.
//!
//! Rolled-step losses have equal weight. The paper weights step `t` by `rho^t` with `rho = 0.5`,
//! so this trainer's weight at step `t` is `2^t` times the paper's. At horizon 1, the methods
//! coincide. The GPU-resident trainer uses the same weighting.
//!
//! `grad_clip`, `lr_decay`, and `length_weighted_replay` are opt-in.
//!
//! Flex initialization uses process-global RNG state; serialize runs for bit-reproducibility.
//! Discrete and continuous variants ([`crate::tdmpc2_continuous`]) use different Q heads, planners,
//! exploration, and policy priors.

mod browser_memory;
mod collection;
/// Model, planning, and checkpoint code shared by CPU and GPU-resident trainers.
pub(crate) mod model;
mod population;
mod registry;
mod td_mpc2;
mod td_mpc2_config;
mod trainer;

#[cfg(feature = "wedge")]
pub(crate) use model::enumerated_plan_batch;
pub(crate) use model::{plan_budget, planned_eval_host_budget};
pub(crate) use registry::Tdmpc2Algo;
use td_mpc2::TdMpc2;
pub(crate) use td_mpc2::sum_td_mse;
pub use td_mpc2_config::TdMpc2Config;
pub use trainer::{TdMpc2Outcome, eval_tdmpc2, run_tdmpc2, train_tdmpc2, train_tdmpc2_vectorized};

pub(crate) use crate::toolkit::nets::ensemble_min;
pub use crate::toolkit::nets::{LatentModel, PixelShape, QEnsemble};
pub use browser_memory::{
    BrowserPlanBudget, BrowserPlannedEvalHostBudget, browser_plan_budget,
    browser_planned_eval_host_budget,
};
pub use model::TdMpc2Nets;

#[cfg(test)]
mod stepper_tests;

#[cfg(test)]
mod window_tests;

#[cfg(test)]
mod tests;
