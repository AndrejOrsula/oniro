//! The TD-MPC2 **model layer**: the family's learned parameters, everything that has to know
//! their internal structure, and the enumerated / MPPI forward surface that searches them.
//!
//! What lives here, and why the boundary sits exactly here: **a caller must never have to name
//! [`TdMpc2Nets`], `ContinuousNets`, [`QEnsemble`], [`crate::toolkit::nets::QSAEnsemble`], an
//! `Option` slot, a `.valid()` snapshot, a `GradientsParams`, an optimiser record, or a checkpoint
//! artefact name.** Every operation that needs one of those is a method here. In particular
//! `GradientsParams::from_grads` literally takes `&nets`, and `Optimizer::step` CONSUMES the module
//! and hands it back — so a boundary that left the parameter step outside would have to pass the
//! whole net bundle out and back at every update, which is a strictly WIDER interface than the one
//! it replaced.
//!
//! What deliberately does NOT live here: the OBJECTIVE. The consistency / reward / continuation /
//! TD terms and the policy-prior loss are the algorithm, duplicated with the GPU-resident tier's
//! own on-device update. The trainers keep them and express them as calls onto this module's forward
//! surface rather than as reach-throughs into `nets.model` / `nets.q`.
//!
//! Two concrete parameter sets rather than one generic one. Dreamer's learner is generic over the
//! actor because both of its faces run the same schedule; TD-MPC2's two faces do not. Measured: the
//! discrete face's critic is `Q(z) -> [n_actions]` and the continuous face's is
//! `Q(z, a) -> scalar` (different arity on `forward_all`), the discrete face has no policy prior
//! and therefore no second optimiser, and the two planners are enumerated-and-RNG-free versus
//! MPPI-and-RNG-driven. Sharing them needs a NEW trait over the two ensembles, which the acceptance
//! bar disallows for its own sake and which both module headers already refuse by name
//! ("a unifying seam would have to abstract all four axes at once — over-abstraction, not reuse").
//! What genuinely IS shared is shared, as generic free functions bounded by burn's OWN module
//! bounds and with NO trait of this module's own: `enumerated_plan_batch`,
//! [`crate::toolkit::nets::ensemble_min`], and
//! the two checkpoint engines `save_common` / `resume_common`, which are private to this module.
//!
//! `QEnsemble` is shared with discrete SAC, the action-space seam, and the resident SAC trainer, so
//! its neutral owner is `crate::toolkit::nets`. This module consumes that type without owning or
//! re-exporting its implementation.

mod latent;
mod planner;

pub(crate) use latent::{
    TdMpc2ContinuousModel, TdMpc2ContinuousModelSpec, TdMpc2Model, TdMpc2ModelSpec, UpdateHealth,
};
#[cfg(test)]
pub(crate) use planner::MAX_PLANNED_EVAL_HOST_BYTES;
#[cfg(feature = "wedge")]
pub(crate) use planner::{enumerated_plan_batch, policy_mean_squashed, squash_action};
pub(crate) use planner::{plan_budget, planned_eval_host_budget};
// The two `#[derive(Module)]` parameter aggregates live in `crate::toolkit::nets` beside their
// parts, so the GPU-resident tier names them without importing this CPU trainer module; the family
// paths `crate::tdmpc2::TdMpc2Nets` and `crate::tdmpc2_continuous::ContinuousNets` re-export them.
pub use crate::toolkit::nets::{ContinuousNets, TdMpc2Nets};
