//! GPU-resident SAC for discrete CartPole and continuous Pendulum, MountainCarContinuous and
//! PointMass. It collects into device replay and uses the shared [`crate::sac`] and
//! [`crate::sac_continuous`] update cores.
//!
//! Each action kind has one async body: [`discrete::sac_resident_body`] uses validated metadata
//! through [`super::exec::ResidentDiscreteExt`], while
//! [`continuous::sac_resident_continuous_body`] uses gymnasium's `ResidentContinuousEnv`
//! (Pendulum: `OBS_DIM = 3`, box ±2; MountainCarContinuous: `OBS_DIM = 2`, box ±1). Native
//! adapters [`run_sac_resident_admitted_on`] and
//! [`run_sac_resident_continuous_admitted`] use cubecl `block_on`; browser adapters attach UI hooks
//! to the same bodies. Discrete dispatch uses [`super::exec`].

mod discrete;
use discrete::{
    ERRORS, arm_sac_measurement, load_critic_state, save_critic_state,
    validate_sac_continuous_config, validate_sac_continuous_eval_config,
};
pub use discrete::{
    eval_sac_resident, run_sac_resident, train_sac_resident, train_sac_resident_browser,
    train_sac_resident_browser_admitted,
};
pub(crate) use discrete::{
    eval_sac_resident_admitted, eval_sac_resident_admitted_on, run_sac_resident_admitted,
    run_sac_resident_admitted_on,
};
#[cfg(test)]
use discrete::{validate_sac_discrete_config, validate_sac_discrete_eval_config};

// Continuous SAC samples within the env's action box: midpoint `(low+high)/2`, half-width
// `(high-low)/2`, through `toolkit::objectives::sac_c_sample`.
mod continuous;
pub use continuous::{
    eval_sac_resident_continuous, run_sac_resident_continuous, train_sac_resident_continuous,
    train_sac_resident_continuous_browser, train_sac_resident_continuous_browser_admitted,
};
pub(crate) use continuous::{
    eval_sac_resident_continuous_admitted, run_sac_resident_continuous_admitted,
};
#[cfg(test)]
mod tests;
