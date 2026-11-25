//! Continuous-action Dreamer (DreamerV3) — the model-based agent for [`crate::env::ContinuousEnv`]s
//! (Pendulum, MountainCarContinuous). It is the CONTINUOUS sibling of the discrete
//! `super::Dreamer`: the RSSM world model + its training pipeline (`wm_update` →
//! `try_sample_window_batch` → `run_sequence`) are REUSED VERBATIM — they are already
//! action-space-agnostic, treating the action purely as an `act_dim`-wide float vector
//! fed to the GRU (set `RssmConfig.n_actions = act_dim`; the replay stores the raw
//! executed action instead of a one-hot). Only the ACTOR and the imagined-rollout
//! objective differ:
//!
//! - the actor is a bounded-mean `GaussianPolicy` (`state -> (mean_raw, log_std)`),
//!   the SAME head the continuous REINFORCE/PPO seam uses — the executed action is
//!   `clip(mid + half·tanh(mean_raw) + std·ε, low, high)` and the density trained on
//!   is the UNCLIPPED Gaussian's (the standard continuous choice, no tanh change of
//!   variables — matches `crate::space::Continuous`);
//! - both imagination modes sample the same Gaussian and feed the same clipped action to the model,
//!   but they are intentionally different objectives. `pathwise = false` selects
//!   `behaviour_losses_continuous`: the discrete-style λ-return/critic/advantage scaffold with a
//!   score-function actor gradient and detached latent dynamics. `pathwise = true` selects
//!   `behaviour_losses_continuous_pathwise`: the actor gradient follows the reparameterised action
//!   through the imagined dynamics and maximises an on-tape λ-return. They are not numerical twins;
//!   `tests::pathwise_imagination_executes_the_collection_action_distribution` pins only their
//!   deliberately shared executed-action distribution.
//!
//! Determinism: the backend init RNG is process-global (seed once, run serially); the
//! explicit `StdRng` threads collection + world-model sampling; imagination ε is drawn
//! on-device from the seeded backend.

#[cfg(test)]
use super::DreamerConfig;
#[cfg(test)]
use super::DreamerStepper;

mod behaviour;
mod collection;
mod continuous_step_face;
mod dreamer_continuous;
mod entry;

use self::dreamer_continuous::{empty_episode, symlog_obs};

#[cfg(feature = "wedge")]
pub(crate) use behaviour::behaviour_losses_continuous;
#[cfg(test)]
pub(crate) use continuous_step_face::ContinuousStepFace;
pub(crate) use continuous_step_face::dreamer_continuous_step_trainer;
use dreamer_continuous::DreamerContinuous;
pub(crate) use entry::{
    dreamer_continuous_config, eval_dreamer_continuous_admitted, run_dreamer_continuous,
};
#[cfg(test)]
pub(crate) use entry::{eval_dreamer_continuous, train_dreamer_continuous};

#[cfg(test)]
mod diagnostics;

#[cfg(test)]
mod tests;
