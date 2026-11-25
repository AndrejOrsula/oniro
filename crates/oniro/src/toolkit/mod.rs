//! Shared environment adapters, networks, world models, distributions, returns and replay.
//!
//! Observation and action dimensions come from the environment. The velocity baseline
//! in `rssm::baseline_curves` assumes CartPole's position, velocity, angle and angular velocity.

pub mod backend;
pub mod checkpoint;
pub mod distributions;
pub mod env;
pub(crate) mod health;
pub mod lanes;
pub mod nets;
pub(crate) mod objectives;
pub mod obs_layout;
pub(crate) mod progress;
pub mod replay;
pub mod returns;
pub mod ring_window;
pub mod rssm;
pub(crate) mod smoothness;
pub(crate) mod transitions;

#[cfg(test)]
pub use checkpoint::save_module;
pub(crate) use checkpoint::save_module_to;
pub use checkpoint::{load_module, load_module_from_bytes};
pub use env::env_error;
