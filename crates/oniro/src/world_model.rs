//! DreamerV3 recurrent state-space control for [`crate::env::DiscreteEnv`]s.
//!
//! [`crate::world_model::train_dreamer`] initializes from a REINFORCE snapshot. Each round
//! collects fresh episodes, updates the model, then trains actor and critic on imagined λ-returns.
//! Policy gradients use imagined returns only, so sparse terminations can leave control unlearned.
//! [`crate::world_model::train_world_model_cartpole`] reports open-loop prediction MSE, which does
//! not measure control quality. The EMA target critic is enabled by default; value bins, return
//! scaling, entropy decay, and imagination-root settings are opt-in.
//!
//! Flex initialization uses process-global RNG state. Serialize runs for reproducibility; exact
//! results are platform and build specific.

mod agent;
mod behaviour;
mod diagnostic;
mod entry;
/// Per-family learner state: world model, actor, critic + EMA target, their three optimisers, value
/// codec, and update schedule, generic over the actor so both CPU faces share one implementation.
pub(crate) mod learner;
mod registry;
mod step_trainer;

/// Continuous-action DreamerV3, sharing the RSSM model and training helpers.
pub(crate) mod continuous;

/// The channel-first image shape behind `WorldModelConfig.rssm.pixel`.
pub use crate::toolkit::nets::PixelShape;
pub(crate) use agent::Dreamer;
pub use agent::{DreamerConfig, DreamerOutcome, RunStability, run_stability};
/// The imagination-root draw protocol, re-exported for the root fixture only: production
/// code reaches it exclusively through [`sample_start_states`], which is the point (one draw
/// order, named once).
#[cfg(test)]
pub(crate) use behaviour::sample_root_indices;
pub(crate) use behaviour::{
    AcRoundStop, BehaviourReads, PackedBehaviourReads, RoundMetric, behaviour_losses,
    behaviour_step_values, critic_pred, critic_step_loss, finish_behaviour,
    non_finite_behaviour_result, return_spread, sample_start_states, sync_columns,
    take_forced_member_stop, validate_imagined_returns, weighted,
};
#[cfg(all(test, feature = "wedge"))]
pub(crate) use behaviour::{BehaviourObjective, with_forced_non_finite_objective};
#[cfg(test)]
pub(crate) use behaviour::{ForcedMemberStop, with_forced_member_stop};
#[cfg(feature = "wedge")]
pub(crate) use behaviour::{behaviour_losses_async, non_finite_imagined_return_error};
pub(crate) use diagnostic::wm_update;
pub use diagnostic::{WorldModelConfig, WorldModelOutcome, train_world_model_cartpole};
#[cfg(test)]
pub(crate) use entry::dreamer_run;
pub use entry::{eval_dreamer, run_dreamer, train_dreamer, train_dreamer_vectorized};
pub(crate) use entry::{load_world_model_checkpoint, run_dreamer_from};
/// The Dreamer learner's knob record and artefact list. `DreamerHyper` is re-exported at crate
/// level for GPU-resident Dreamer trainers, which call the shared imagination losses.
pub(crate) use learner::{DreamerHyper, LEARNER_ARTEFACTS, WorldModelOptimizer};
pub(crate) use registry::{DreamerAlgo, dreamer_config};
pub(crate) use step_trainer::{DiscreteStepFace, DreamerStepFace, DreamerStepper};

#[cfg(test)]
use rand::SeedableRng;
#[cfg(test)]
use rand::rngs::StdRng;

#[cfg(test)]
use crate::algo_env::discrete_make_env;
#[cfg(test)]
use crate::registry::Algo;
#[cfg(test)]
use crate::toolkit::backend::device;
#[cfg(test)]
use crate::toolkit::replay::EpisodeData;
#[cfg(test)]
use crate::toolkit::rssm::RssmConfig;

#[cfg(test)]
mod tests;
