//! Continuous TD-MPC2 is the Hansen et al. algorithm for
//! [`crate::env::ContinuousEnv`]s such as Pendulum.
//!
//! It shares the discrete agent's action-conditioned latent model ([`crate::tdmpc2::LatentModel`]),
//! while [`crate::tdmpc2_continuous::QSAEnsemble`] predicts `Q(z, a)` and
//! [`crate::tdmpc2_continuous::TanhGaussianPolicy`] maps latent state to bounded actions. The
//! policy has its own optimizer and maximizes the minimum ensemble Q. Its entropy bonus uses mean
//! `log_std` as a proxy, not the exact tanh-Gaussian entropy with a log-det correction.
//!
//! MPPI samples Gaussian action sequences, mixes policy-prior rollouts, scores discounted
//! survival-weighted rewards plus terminal value at the policy's mean action, then refits the
//! Gaussian to softmax-weighted elites. Plans start at the action-box midpoint. The refitted
//! first-step Gaussian supplies collection samples, and greedy evaluation uses its
//! mean. TD targets use the policy's mean next action. Planning uses host RNG, so evaluation is
//! deterministic for a fixed seed but is not RNG-free. The trainer enforces `max_episode_steps`
//! for environments such as Pendulum that do not terminate.
//!
//! The `explore_std` floor prevents near-greedy collection when MPPI variance reaches
//! `plan_min_std`. Gradient clipping is opt-in for discrete TD-MPC2.
//!
//! Discrete and continuous trainers use separate Q heads, planners, exploration, and policy
//! optimizers. Flex initialization uses process-global RNG state; serialize runs for
//! bit-reproducibility.

mod collection;
mod td_mpc2_continuous;
mod td_mpc2_continuous_config;
mod trainer;

use td_mpc2_continuous::TdMpc2Continuous;
pub use td_mpc2_continuous_config::TdMpc2ContinuousConfig;
pub(crate) use td_mpc2_continuous_config::tdmpc2_continuous_config;
pub use trainer::{
    TdMpc2ContinuousOutcome, eval_tdmpc2_continuous, run_tdmpc2_continuous,
    train_tdmpc2_continuous, train_tdmpc2_continuous_vectorized,
};
pub(crate) use trainer::{
    eval_tdmpc2_continuous_admitted, run_tdmpc2_continuous_from, tdmpc2_continuous_step_trainer,
};

pub use crate::tdmpc2::model::ContinuousNets;
#[cfg(feature = "wedge")]
pub(crate) use crate::tdmpc2::model::{policy_mean_squashed, squash_action};
pub use crate::toolkit::nets::{GaussianParameters, QSAEnsemble, TanhGaussianPolicy};

#[cfg(test)]
mod tests;
