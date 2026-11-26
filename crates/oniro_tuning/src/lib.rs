//! Tune Oniro configs with atune by mapping dotted [`oniro::RunConfig`] keys to distributions.
//! Trials use the managed trainer and score evaluations, checkpoint metrics or evaluation curves.
//!
//! By default, TPE samples configs. Trials use the interquartile mean of greedy returns on three
//! paired seeds. The tuner reranks the best five on five separate test seeds and scores the base
//! config on those seeds ([`TuneSpec`]). Optional best and last score targets rank passing trials
//! first. A study can stop after the first passing trial. Final checks score the recommendation
//! on explicit seeds by training from scratch or evaluating a saved checkpoint.
//!
//! Sequential studies run in-process. Parallel studies use isolated `oniro-tune worker` processes.
//! [`Invocation`] saves inputs, journal, runs, logs and report for resume.
//! [`population::AtunePopulation`] exposes the deployed member's PBT/PB2 schedule.
//!
//! ```no_run
//! use oniro_tuning::{Invocation, RunOptions, TuneSpec};
//! # fn main() -> oniro_tuning::Result<()> {
//! let space = r#"
//!     [space]
//!     "train.algo"        = "choice(ppo)"
//!     "ppo.learning_rate" = "loguniform(1e-5, 1e-2)"
//!     "ppo.epochs"        = "int(1, 20)"
//! "#;
//! let spec = TuneSpec { trials: 16, ..TuneSpec::default() };
//! let invocation = Invocation::try_new("tuning/ppo".as_ref(), spec, space, None)?;
//! let report = invocation.run(&RunOptions::default())?;
//! println!("{}", report.render());
//! # Ok(())
//! # }
//! ```

pub mod config;
pub mod error;
mod objective;
pub mod plan;
pub mod population;
pub mod report;
pub mod runtime;
pub mod space;
mod spec;
mod tuner;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod test_serial;

pub use config::{BaseConfig, oniro_seed};
pub use error::{Result, TuneError};
pub use objective::FIDELITY_KEY;
pub use report::{Build, TuneReport};
pub use runtime::{
    CURVE_KEY, Cancellation, MAX_CURVE_WINDOW, ObjectiveSource, bind_worker_to_parent,
    compiled_backend, kill_live_workers, serve_worker,
};
pub use space::{OverlaySpace, parse_overlay};
pub use tuner::{
    AggregateKind, GateSpec, HeldOutKind, Invocation, MAX_GPU_EVAL_EPISODES, PairingKind,
    RunOptions, SPEC_VERSION, SamplerKind, SchedulerKind, TuneSpec,
};
