//! Discrete Dreamer agent facade. Implementations live in focused child modules.

mod collection;
mod dreamer;
mod dreamer_config;

pub(crate) use dreamer::Dreamer;
pub use dreamer::{DreamerOutcome, RunStability, run_stability};
pub use dreamer_config::DreamerConfig;

#[cfg(test)]
mod tests;
