//! Managed run lifecycle behind the `gymnasium` feature.
//!
//! `artifacts` owns the concrete checkpoint set, `observer` installs the run's observer adapters
//! into the thread-local hub, `training` owns managed training dispatch, and `evaluation` owns
//! verified evaluation and policy-export inputs. The hub and the seams trainers tick live below
//! this layer, in [`crate::toolkit::progress`], so no trainer depends upward on `run`.

mod artifacts;
mod evaluation;
mod observer;
mod training;

pub(crate) use crate::toolkit::progress::stream_events;
#[cfg(test)]
use crate::toolkit::progress::{checkpoint_after_events, iteration_tick, round_tick};
#[cfg(test)]
use artifacts::RunArtifacts;
pub(crate) use evaluation::{evaluate_impl, policy_export_inputs};
#[cfg(test)]
use observer::install_observer;
pub(crate) use training::run_training_impl;

#[cfg(test)]
mod tests {
    mod lifecycle;
    mod population;
}
