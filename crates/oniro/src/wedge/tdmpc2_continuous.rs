//! GPU-resident continuous TD-MPC2, a hybrid port of CPU continuous TD-MPC2
//! ([`crate::tdmpc2_continuous`]) and the analogue of [`crate::wedge::tdmpc2`] for Pendulum and
//! MountainCarContinuous.
//!
//! It reuses [`crate::toolkit::nets::ContinuousNets`],
//! [`crate::toolkit::nets::TanhGaussianPolicy`] and [`ensemble_min`].
//!
//! [`planner::plan_batch_resident_on`] runs MPPI sampling and weighted mean/variance refits
//! on-device. Browser elite selection is also on-device; native `topk_with_indices` sorts on the
//! host. The final first-step mean/std is read to the host and the executed action is sampled
//! there. Obs, latent `z`, world model and Q ensemble otherwise stay resident through collection
//! and gradient updates in [`super::ContinuousDeviceRing`] windows. The resident path builds
//! autoreset masks on-device from `terminated`/`first`; continuous step caps use
//! [`super::step_truncated`], keeping `terminated` truncation-free so only real termination zeros
//! the TD bootstrap.
//!
//! The CPU learning rule is retained: MPPI, coefficients, ensemble-min TD target at the policy
//! mean, SAC-style prior loss with `log_std` entropy proxy, `grad_clip Some(1.0)` and
//! `explore_std 0.3`. [`training::tdmpc2_resident_continuous_body`] uses gymnasium's
//! `ResidentContinuousEnv` for Pendulum (`OBS_DIM = 3`, box ±2) and MountainCarContinuous
//! (`OBS_DIM = 2`, box ±1). Native and browser adapters share it; native execution uses
//! [`run_tdmpc2_resident_continuous_admitted`] with cubecl `block_on`. The greedy rollout is
//! [`planner::greedy_plan_returns_on`]. Elite selection branches because burn-wgpu has no GPU sort
//! and native `topk_with_indices` is measurably not bit-neutral with the browser device selector
//! ([`planner::select_elites`]).
//!
//! [`ensemble_min`]: crate::toolkit::nets::ensemble_min

mod training;
use training::{ContinuousOptim, ERRORS, PolicyOptim};
pub use training::{
    TdMpc2ResidentContinuousConfig, eval_tdmpc2_resident_continuous,
    run_tdmpc2_resident_continuous, train_tdmpc2_resident_continuous,
    train_tdmpc2_resident_continuous_browser, train_tdmpc2_resident_continuous_browser_admitted,
};
pub(crate) use training::{
    eval_tdmpc2_resident_continuous_admitted, run_tdmpc2_resident_continuous_admitted,
};
#[cfg(test)]
use training::{validate_resident_config, validate_resident_eval_config};

/// The resident env's action-box affine (`mid`, `half`) as `[1, act_dim]` device tensors, broadcast
/// over the batch in [`squash_action`]. From the env's per-dimension `[action_low, action_high]`
/// bounds (e.g. `mid = 0`, `half = 2` for Pendulum's `[-2, 2]`; `half = 1` for
/// MountainCarContinuous's `[-1, 1]`) — the resident analogue of the CPU agent deriving
/// `mid`/`half` from the env's runtime bounds.
///
/// [`squash_action`]: crate::tdmpc2_continuous::squash_action
mod planner;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod wedge_tests;
