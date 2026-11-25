//! Continuous PPO for [`crate::env::ContinuousEnv`]s such as Pendulum and MountainCarContinuous.
//!
//! It uses the bounded-mean Gaussian actor [`crate::reinforce_continuous::GaussianPolicy`] and
//! the shared clipped-surrogate, GAE and value-baseline objectives.
//!
//! Actions are Gaussian samples clipped to the environment bounds; PPO uses the unclipped sample's
//! density for its surrogate ratio, without a tanh correction. A fixed `(seed, num_envs)` gives
//! deterministic runs.

use crate::ppo::{
    PpoConfig, PpoOutcome, PpoRunOptions, eval_ppo_generic, ppo_run, run_ppo_generic,
};
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::space::Continuous;
use crate::toolkit::env::ContinuousEnv;
use crate::{FamilyRun, validation};
use std::path::Path;

/// Train continuous PPO on any [`ContinuousEnv`] (collecting from `num_envs` envs in parallel) and
/// return the learning curve.
///
/// Deterministic for a fixed `(seed, num_envs)`. Thin wrapper over the shared generic PPO trainer
/// (`crate::ppo::ppo_run`) with `S = Continuous`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if an environment,
/// the learner or a training step fails.
pub fn train_ppo_continuous<E, F>(
    config: &PpoConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<PpoOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // Acquire the runtime lease and seed context before environment work.
    RuntimeContext::admit_family_training(config.seed, || {
        Ok(ppo_run::<Continuous, E, F>(config, make_env, None, None, num_envs)?.0)
    })
}

/// Train continuous PPO (optionally warm-starting from `resume`) and save the full training state.
///
/// Returns the per-iteration metric events, the checkpoint filenames and the final greedy-eval
/// return.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if an environment, a
/// training step, the greedy evaluation or a checkpoint write fails.
pub fn run_ppo_continuous<E, F>(
    config: &PpoConfig,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context owns this run and enforces the process-wide lease.
    RuntimeContext::admit_family_training(config.seed, || {
        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        let write_directory = WriteDirectory::open(ckpt_dir, "PPO checkpoint")?;
        run_ppo_generic::<Continuous, E, F>(
            PpoRunOptions {
                config,
                lane_source: None,
                ckpt_dir: &write_directory,
                resume,
                num_envs,
                event_metric: "ppo_continuous.update",
                measure: false,
            },
            make_env,
        )
    })
}

/// Load a continuous PPO checkpoint (`policy.safetensors`) and run `episodes` GREEDY (policy-mean)
/// real-env episodes, returning the per-episode returns.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `episodes` fails validation, and an error if an environment
/// or an evaluation episode fails, or if the checkpoint in `ckpt_dir` cannot be loaded or does not
/// match `config`.
pub fn eval_ppo_continuous<E, F>(
    config: &PpoConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: ContinuousEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) handles the runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_ppo_generic::<Continuous, E, F>(config, make_env, ckpt_dir, episodes, None)
    })
}

// ---- Continuous PPO trainer functions above are dispatched from the `ppo` FAMILY's single
// `impl Algo` (in `crate::ppo`): the Continuous+Cpu arm calls `run_ppo_continuous` /
// `eval_ppo_continuous` with the shared `crate::ppo::ppo_config` mapper.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::RuntimeContext;
    use crate::toolkit::env::Pendulum;
    use std::cell::Cell;
    use std::thread;
    use std::time::Duration;

    /// Continuous PPO direct-entry tests verify that a held context refuses each entry point.
    /// `crate::ppo::tests::ppo_direct_entries_enter_through_the_runtime_context` — every direct
    /// continuous-PPO entry point enters through the private [`crate::runtime::RuntimeContext`],
    /// It adopts one process-wide lease, so a held context refuses each entry with the same
    /// `Busy` error before any environment work.
    #[test]
    fn continuous_direct_entries_enter_through_the_runtime_context() {
        let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
        let config = PpoConfig::default();
        let context = loop {
            match RuntimeContext::for_family_training(config.seed) {
                Ok(context) => break context,
                Err(crate::OniroError::Busy) => {
                    // Tolerate a transient hold by a fail-fast lib test that does not take
                    // `test_rng_guard` (see `crate::runtime::context::tests`).
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            }
        };

        let constructed = Cell::new(0usize);
        let make_env = |seed: u64| {
            constructed.set(constructed.get() + 1);
            Pendulum::try_new(seed)
        };

        let busy = train_ppo_continuous(&config, &make_env, 2)
            .expect_err("a held context must refuse a second direct run");
        assert!(matches!(busy, crate::OniroError::Busy));
        assert_eq!(
            busy.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(matches!(
            run_ppo_continuous(&config, &make_env, Path::new("no-such-ckpt-dir"), None, 2),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            eval_ppo_continuous(&config, &make_env, Path::new("no-such-ckpt-dir"), 1),
            Err(crate::OniroError::Busy)
        ));
        assert_eq!(constructed.get(), 0, "Busy must precede env construction");
        drop(context);
    }
}
