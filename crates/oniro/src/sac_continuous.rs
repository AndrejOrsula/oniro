//! Continuous SAC is the canonical off-policy maximum-entropy actor-critic for
//! [`crate::env::ContinuousEnv`]s such as Pendulum and MountainCarContinuous.
//!
//! A tanh-squashed Gaussian actor and twin Q(s,a) critics learn from replay with an automatically
//! tuned entropy temperature. This is the off-policy counterpart to continuous PPO
//! ([`crate::ppo_continuous`]).
//!
//! The actor samples normalized actions `u = tanh(μ + σ·ε)` in `[-1, 1]^act_dim`, then maps
//! them to environment bounds with `a = mid + half·u`. SAC's log probability includes the tanh
//! change-of-variables correction, computed stably as
//! `log(1-tanh²(x)) = 2·(ln2 - x - softplus(-2x))`; it excludes the affine rescaling, so adds
//! no environment-action Jacobian. Unlike REINFORCE and PPO, SAC needs this correction for its
//! normalized-coordinate density. The target uses the minimum of twin Q values and Polyak
//! averaging (`τ`). A host scalar `log_alpha` is updated toward target entropy `-act_dim` outside
//! the network graph. Random-action warmup fills replay before updates.
//!
//! Uses Burn's Flex backend, or Wgpu with `gpu`; Flex is deterministic for fixed
//! `(seed, num_envs)`.
mod checkpoint_adapter;
mod collection;
mod learner;
mod sac_config;
mod sac_continuous_step_trainer;
mod trainer;

pub(crate) use checkpoint_adapter::{
    CHECKPOINT_ARTEFACTS, SAC_STATE_SCHEMA_VERSION, SacScalars, load_scalars,
    require_artefacts_prefixed,
};
#[cfg(feature = "wedge")]
pub(crate) use checkpoint_adapter::{require_artefacts, save_scalars_to};
pub(crate) use learner::{SacHyper, SacLearner};
pub use sac_config::SacConfig;
pub(crate) use sac_config::sac_config;
pub(crate) use sac_continuous_step_trainer::{
    sac_continuous_step_trainer, sac_continuous_step_trainer_with_policy,
};
pub(crate) use trainer::{Sac, SacRunOptions, eval_sac_generic, run_sac_generic, sac_run};
pub use trainer::{SacOutcome, eval_sac_continuous, run_sac_continuous, train_sac_continuous};
