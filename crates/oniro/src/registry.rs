//! Registry of algorithms supported by managed training and evaluation, behind `gymnasium`.
//!
//! Each [`Algo`] is implemented beside its trainer, listed in one static table, and declares
//! [`Caps`] for supported observation, action-space, and tier combinations. Generic dispatch and
//! [`validate_algo`] use those capabilities; families choose their action space and resolved tier
//! internally. Environments are listed in [`ENVS`].
//!
//! [`ENVS`]: crate::environment_metadata::ENVS

mod catalog;
mod view;

#[cfg(all(test, feature = "wedge"))]
pub(crate) use catalog::algo_names;
pub(crate) use catalog::{
    Algo, BrowserCaps, CONTINUOUS, Caps, DISCRETE, EnvKind, Normalizes, PopulationHosting,
    TrainOutcome, all_config_schemas, env_spec, find_algo, resolve_tier, resolved_cell,
    validate_algo, validate_compiled_tier,
};
#[cfg(all(test, feature = "wedge"))]
pub(crate) use view::runnable_at;
pub use view::{
    ActionConfigMapping, ActionKind, AlgoInfo, BrowserPage, EnvInfo, ResidentBrowserCell,
    ResidentBrowserEntry, browser_recipe, browser_run_config, can_run,
    cpu_browser_combination_error, list_algos, list_envs, resident_browser_combination_error,
    resident_browser_entries, resident_browser_phase_timing_supported,
    resident_browser_selector_error,
};
