//! Continuous-action REINFORCE is a model-free baseline for continuous control, including
//! Pendulum.
//!
//! It uses the shared REINFORCE trainer with
//! [`crate::space::ActionSpace`], plus a continuous Gaussian policy and family wrappers. The
//! policy predicts a bounded mean and state-dependent `log_std` clamped to `[-2, 2]`. Training
//! uses discounted returns-to-go, per-batch return normalization as its only baseline, and an
//! optional entropy bonus; there is no learned value function or reward scaling.
//!
//! Actions are Gaussian samples clipped to the environment bounds. The policy gradient uses the
//! density of the original, unclipped sample, without a tanh change-of-variables correction.
//! The higher `log_std` floor than SAC's `[-5, 2]` keeps this policy's own sampling exploration
//! from collapsing. Return normalization is scale-invariant, so this baseline does not need
//! reward scaling for the value-target reason that motivates it in TD-MPC2.
//!
//! This provides a model-free reference for continuous TD-MPC2. Flex initialization uses a
//! process-global RNG, so serialize runs for bit-reproducibility.

use crate::reinforce::{ReinforceRunOptions, ReinforceVectorizedOptions};
use crate::toolkit::backend::device;
use crate::toolkit::env::ContinuousEnv;
use crate::{FamilyRun, MetricEvent};
use std::path::Path;

use crate::reinforce::{ReinforceGen, ReinforceHyper, ReinforceRun};
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::space::{Continuous, ContinuousHostMeta};
use crate::toolkit::lanes::LaneSource;
/// Compatibility path for the shared continuous REINFORCE/PPO policy head.
pub use crate::toolkit::nets::{GaussianParameters, GaussianPolicy};
use crate::toolkit::smoothness::ActionMeasurements;
use crate::{RunConfig, reinforce, validation};

/// Continuous REINFORCE hyperparameters. The default hidden width matches TD-MPC2.
#[derive(Clone, Debug)]
pub struct ReinforceContinuousConfig {
    /// Seed for policy initialization, training environments, and evaluation seed derivation.
    pub seed: u64,
    /// Hidden units in the Gaussian policy (8–1,024).
    pub hidden: usize,
    /// Optimizer learning rate (0.00001–1).
    pub learning_rate: f64,
    /// Discount on future rewards (0–0.999).
    pub gamma: f32,
    /// Weight on Gaussian differential entropy (0–0.1). Higher values encourage exploration.
    pub entropy_coef: f32,
    /// Episodes collected per policy update (1–256).
    pub episodes_per_update: usize,
    /// Number of policy updates (1–1,000,000).
    pub iterations: usize,
    /// Step limit per episode (1–100,000). Pendulum needs this limit to end an episode.
    pub max_episode_steps: usize,
    /// Evaluate the greedy policy after every update whose one-based index is a multiple of this
    /// value, and after the last one (1–100).
    pub eval_every: usize,
    /// Episodes per greedy evaluation (1–100).
    pub eval_episodes: usize,
}

impl Default for ReinforceContinuousConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            hidden: 128,
            learning_rate: 1e-3,
            gamma: 0.99,
            entropy_coef: 0.0,
            episodes_per_update: 10,
            iterations: 200,
            max_episode_steps: 200,
            eval_every: 10,
            eval_episodes: 5,
        }
    }
}

impl ReinforceContinuousConfig {
    /// Check parsed TOML and library inputs before training. Empty batches cannot train the
    /// policy, and evaluating zero episodes gives no mean return. The discount limit keeps
    /// the bound on returns, proportional to `1/(1-γ)`, finite.
    pub(crate) fn validate(&self) -> crate::Result<()> {
        validation::check_usize(
            "reinforce_continuous.iterations",
            self.iterations,
            1,
            1_000_000,
        )?;
        validation::check_usize(
            "reinforce_continuous.episodes_per_update",
            self.episodes_per_update,
            1,
            256,
        )?;
        validation::check_usize(
            "reinforce_continuous.max_episode_steps",
            self.max_episode_steps,
            1,
            100_000,
        )?;
        validation::check_usize("reinforce_continuous.hidden", self.hidden, 8, 1_024)?;
        validation::check_f64(
            "reinforce_continuous.learning_rate",
            self.learning_rate,
            1.0e-5,
            1.0,
        )?;
        validation::check_f32("reinforce_continuous.gamma", self.gamma, 0.0, 0.999)?;
        validation::check_f32(
            "reinforce_continuous.entropy_coef",
            self.entropy_coef,
            0.0,
            0.1,
        )?;
        validation::check_usize("reinforce_continuous.eval_every", self.eval_every, 1, 100)?;
        validation::check_usize(
            "reinforce_continuous.eval_episodes",
            self.eval_episodes,
            1,
            100,
        )?;
        Ok(())
    }

    /// Shared settings for continuous REINFORCE training and checkpoint evaluation.
    #[must_use]
    pub(crate) const fn hyper(&self) -> ReinforceHyper {
        ReinforceHyper {
            hidden: self.hidden,
            gamma: self.gamma,
            learning_rate: self.learning_rate,
            max_episode_steps: self.max_episode_steps,
            entropy_coef: self.entropy_coef,
        }
    }
}

/// Per-eval / per-update traces from a continuous REINFORCE run.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ReinforceContinuousOutcome {
    /// Greedy (policy-mean) real-env return at each evaluation point.
    pub real_returns: Vec<f32>,
    /// Mean collection return per update (RAW reward; the on-policy curve).
    pub mean_returns: Vec<f32>,
    /// Policy-gradient loss per update.
    pub losses: Vec<f32>,
}

/// Train continuous REINFORCE on any [`ContinuousEnv`] and return the learning
/// curve. Deterministic for a fixed seed (run serially — the Flex init RNG is
/// process-global).
///
/// Errors with `InvalidConfig` on a degenerate config — `iterations`, `episodes_per_update`,
/// `max_episode_steps` below 1, `hidden` below 8, `gamma` outside `[0, 1)` — checked BEFORE
/// the first env is built, so a zeroed knob is reported rather than dying inside the backend.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if an environment, the learner
/// or a training step fails.
pub fn train_reinforce_continuous<E, F>(
    config: &ReinforceContinuousConfig,
    make_env: &F,
) -> crate::Result<ReinforceContinuousOutcome>
where
    E: ContinuousEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // The private runtime context guards every direct entry of this family — a second run is
    // refused with `Busy`, and it owns the family seed at this boundary; the terminal result maps
    // through the shared typed outcome losslessly. See [`crate::reinforce::train_reinforce`] for
    // the full rationale.
    RuntimeContext::admit_family_training(config.seed, || {
        config.validate()?;
        let eval_seed = validation::wrapping_seed(config.seed, 7)?;
        // Single-env continuous REINFORCE on the unified generic trainer. Entropy bonus +
        // periodic greedy eval (mean, from `seed + 7`).
        let (_agent, mean_returns, losses, real_returns) =
            reinforce::reinforce_run_gen::<Continuous, E, F>(
                make_env,
                ReinforceRunOptions {
                    hyper: &config.hyper(),
                    seed: config.seed,
                    episodes_per_update: config.episodes_per_update,
                    iterations: config.iterations,
                    eval_every: config.eval_every,
                    eval_episodes: config.eval_episodes,
                    eval_seed,
                    resume: None,
                },
            )?;
        Ok(ReinforceContinuousOutcome {
            real_returns,
            mean_returns,
            losses,
        })
    })
}

/// Train continuous REINFORCE with one batched policy evaluation across `num_envs` environments.
///
/// Uses the same learning rule as [`train_reinforce_continuous`]. A fixed `(seed, num_envs)` is
/// deterministic; environments use seeds `seed + 1 + i`.
///
/// Rejects a degenerate config exactly as [`train_reinforce_continuous`] does.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if an environment,
/// the learner or a training step fails.
pub fn train_reinforce_continuous_vectorized<E, F>(
    config: &ReinforceContinuousConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<ReinforceContinuousOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context handles the lease — see [`train_reinforce_continuous`].
    RuntimeContext::admit_family_training(config.seed, || {
        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        let eval_seed = validation::wrapping_seed(config.seed, 7)?;
        // The vector collector completes each sweep before checking the episode count; see
        // `ReinforceGen::collect_episodes_vectorized` and `tests/reinforce_golden.rs`.
        let (_agent, mean_returns, losses, real_returns, _norm) =
            reinforce::reinforce_run_vectorized_gen::<Continuous, E, F>(
                make_env,
                ReinforceVectorizedOptions {
                    run: ReinforceRunOptions {
                        hyper: &config.hyper(),
                        seed: config.seed,
                        episodes_per_update: config.episodes_per_update,
                        iterations: config.iterations,
                        eval_every: config.eval_every,
                        eval_episodes: config.eval_episodes,
                        eval_seed,
                        resume: None,
                    },
                    num_envs,
                    lane_source: None,
                },
            )?;
        Ok(ReinforceContinuousOutcome {
            real_returns,
            mean_returns,
            losses,
        })
    })
}

/// Train continuous REINFORCE (optionally warm-starting from `resume`) and save the full training
/// state.
///
/// Returns the per-iteration [`MetricEvent`]s (loss + collection return), the checkpoint filenames,
/// and the final greedy-eval return. The portable name-keyed `policy.safetensors` is the inference
/// artefact [`eval_reinforce_continuous`] reloads; the id-preserving `policy_state.bpk` +
/// `policy_optim.bpk` are the full-state resume artefacts (REINFORCE has no replay / target /
/// round).
///
/// Rejects a degenerate config exactly as [`train_reinforce_continuous`] does — this is the CLI
/// `run` path, so the check fires before the first env is built and before anything is written
/// under `ckpt_dir`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if an environment, a
/// training step, the greedy evaluation or a checkpoint write fails.
pub fn run_reinforce_continuous<E, F>(
    config: &ReinforceContinuousConfig,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context handles the lease — see [`train_reinforce_continuous`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validation::validate_num_envs(num_envs)?;
    config.validate()?;
    let write_directory = WriteDirectory::open(ckpt_dir, "REINFORCE checkpoint")?;
    RunOutcome::from_result(run_reinforce_continuous_from(
        config,
        make_env,
        None,
        &write_directory,
        resume,
        num_envs,
        false,
    ))
    .into_result()
}

/// [`run_reinforce_continuous`] with an explicit lane source — the CLI/registry path's
/// gymnasium-vector construction (which additionally carries the `[train] normalize_*` wrappers).
/// `None` is the public entry point's native construction, unchanged.
pub(crate) fn run_reinforce_continuous_from<E, F>(
    config: &ReinforceContinuousConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, Continuous>>,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
    num_envs: usize,
    measure: bool,
) -> crate::Result<FamilyRun>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    validation::validate_num_envs(num_envs)?;
    config.validate()?;
    reinforce::run_reinforce_gen_from(
        &ReinforceRun {
            hyper: config.hyper(),
            seed: config.seed,
            episodes_per_update: config.episodes_per_update,
            iterations: config.iterations,
            eval_every: config.eval_every,
            eval_episodes: config.eval_episodes,
            eval_seed: validation::wrapping_seed(config.seed, 7)?,
            tag: "reinforce_continuous.update",
            final_from_eval: true,
        },
        make_env,
        lane_source,
        ckpt_dir,
        resume,
        num_envs,
        measure,
    )
}

/// Load a continuous REINFORCE policy checkpoint (`policy.safetensors`) and run `episodes` GREEDY
/// (policy-mean) real-env episodes, returning the per-episode returns.
///
/// `config` must match the checkpoint's shape (`load_module` errors otherwise). Inference only;
/// greedy is deterministic (the mean draws no RNG).
///
/// The WHOLE config is validated (as in [`train_reinforce_continuous`]), not just the shape knobs
/// inference reads: one contract for the type, and a config that could not have trained could not
/// have produced the checkpoint being loaded either.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `episodes` fails validation, and an error if an environment
/// or an evaluation episode fails, or if the checkpoint in `ckpt_dir` cannot be loaded or does not
/// match `config`.
pub fn eval_reinforce_continuous<E, F>(
    config: &ReinforceContinuousConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: ContinuousEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // An evaluation context (no owned seed — the caller's config carries it into the
    // family boundary) handles the runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_reinforce_continuous_admitted(config, make_env, ckpt_dir, episodes, None)
    })
}

pub(crate) fn eval_reinforce_continuous_admitted<E, F>(
    config: &ReinforceContinuousConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<Vec<f32>>
where
    E: ContinuousEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    validation::validate_episode_count(episodes)?;
    config.validate()?;
    let eval_seed = validation::wrapping_seed(config.seed, 7)?;
    let device = device();
    let env = make_env(config.seed)?;
    let (obs_dim, act_dim) = (env.obs_dim(), env.act_dim());
    let (low, high) = (env.action_low(), env.action_high());
    // The env's own box, captured only when a sink asks for evaluation measurement.
    let bounds: Vec<(f32, f32)> = if measurement_events.is_some() {
        low.iter().copied().zip(high.iter().copied()).collect()
    } else {
        Vec::new()
    };
    let mut agent = ReinforceGen::<Continuous>::try_new(
        &config.hyper(),
        obs_dim,
        ContinuousHostMeta::new(act_dim, low, high),
        &device,
    )?;
    agent
        .learner
        .load_policy(&ckpt_dir.join("policy.safetensors"))?;
    // When `measurement_events` is `Some`, measures every greedy evaluation action as one
    // sequential lane.
    let mut measurements = ActionMeasurements::for_evaluation(
        measurement_events.as_deref().map(Vec::as_slice),
        episodes,
        || Ok(Some(bounds)),
    )?;
    let returns = agent.evaluate_episodes(make_env, eval_seed, episodes, measurements.as_mut())?;
    ActionMeasurements::finish_evaluation(measurements, measurement_events)?;
    Ok(returns)
}

// ---- Config mapper (co-located with the trainer). The `reinforce` FAMILY's `impl Algo` (in
// `crate::reinforce`) dispatches the Continuous+Cpu arm onto `run_reinforce_continuous` via this mapper.

/// Map the `[run]`/`[train]`/`[reinforce_continuous]` sections onto continuous
/// REINFORCE's typed config (`run.steps` iterations; `gamma`/`max_episode_steps` from
/// `[train]`; the rest from `[reinforce_continuous]`). Shared by training and
/// evaluation so the reconstructed policy shape matches the checkpoint.
#[must_use]
pub(crate) const fn reinforce_continuous_config(config: &RunConfig) -> ReinforceContinuousConfig {
    let r = &config.reinforce_continuous;
    ReinforceContinuousConfig {
        seed: config.run.seed,
        iterations: config.run.steps as usize,
        gamma: config.train.gamma,
        max_episode_steps: config.train.max_episode_steps,
        hidden: r.hidden,
        learning_rate: r.learning_rate,
        entropy_coef: r.entropy_coef,
        episodes_per_update: r.episodes_per_update,
        eval_every: r.eval_every,
        eval_episodes: r.eval_episodes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The saved byte-exact traces in `reinforce_golden` compare single-env and vectorized
    // sampling through `ReinforceGen<S>`.

    /// The continuous half of
    /// `crate::reinforce::tests::reinforce_direct_entries_enter_through_the_runtime_context` — every
    /// direct continuous-REINFORCE entry point enters through the private
    /// [`crate::runtime::RuntimeContext`], which adopts the runtime lease (one guard), so a held
    /// family context refuses all four with the exact same `Busy` before any env work. (The
    /// reverse direction — a held public lease refusing `train_reinforce_continuous` — is pinned
    /// by `tests/runtime_lease.rs`.)
    #[test]
    fn continuous_direct_entries_enter_through_the_runtime_context() {
        let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
        let config = ReinforceContinuousConfig::default();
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

        let busy = train_reinforce_continuous(&config, &make_env)
            .expect_err("a held context must refuse a second direct run");
        assert!(matches!(busy, crate::OniroError::Busy));
        assert_eq!(
            busy.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(matches!(
            train_reinforce_continuous_vectorized(&config, &make_env, 2),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            run_reinforce_continuous(&config, &make_env, Path::new("no-such-ckpt-dir"), None, 1),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            eval_reinforce_continuous(&config, &make_env, Path::new("no-such-ckpt-dir"), 1),
            Err(crate::OniroError::Busy)
        ));
        assert_eq!(constructed.get(), 0, "Busy must precede env construction");
        drop(context);
    }

    /// A zeroed knob on the CONTINUOUS REINFORCE path must be REPORTED, not detonate the backend —
    /// the sibling of `crate::reinforce::tests::degenerate_train_config_is_rejected_instead_of_panicking`
    /// for the arm that a `ReinforceConfig` never reaches. `[train] algo = "reinforce", env = "pendulum",
    /// max_episode_steps = 0` (and `[reinforce_continuous] episodes_per_update = 0`) must fail
    /// validation before any run directory is claimed. All FOUR entry points are covered, and the
    /// three that take paths are handed a non-existent one on purpose: the validation must fire
    /// before any filesystem or env work.
    #[test]
    fn degenerate_continuous_config_is_rejected_instead_of_panicking() {
        let _guard = crate::test_rng_guard(); // the reference run below touches the global init RNG
        let make_env = |seed: u64| Pendulum::try_new(seed);
        let base = ReinforceContinuousConfig {
            seed: 0,
            hidden: 8,
            iterations: 1,
            episodes_per_update: 1,
            max_episode_steps: 5,
            eval_every: 1,
            eval_episodes: 1,
            ..ReinforceContinuousConfig::default()
        };
        // Sanity: the base config trains, so the rejections below are about the zeroed field only.
        train_reinforce_continuous(&base, &make_env).expect("the base config must train");

        for (field, config) in [
            (
                "episodes_per_update",
                ReinforceContinuousConfig {
                    episodes_per_update: 0,
                    ..base.clone()
                },
            ),
            (
                "max_episode_steps",
                ReinforceContinuousConfig {
                    max_episode_steps: 0,
                    ..base.clone()
                },
            ),
            (
                "hidden",
                ReinforceContinuousConfig {
                    hidden: 0,
                    ..base.clone()
                },
            ),
            (
                "iterations",
                ReinforceContinuousConfig {
                    iterations: 0,
                    ..base.clone()
                },
            ),
            (
                "gamma",
                ReinforceContinuousConfig {
                    gamma: 1.5,
                    ..base.clone()
                },
            ),
            (
                "eval_episodes",
                ReinforceContinuousConfig {
                    eval_episodes: 0,
                    ..base
                },
            ),
        ] {
            let err = train_reinforce_continuous(&config, &make_env)
                .expect_err("a zeroed trainer knob must be rejected, not trained on");
            assert!(
                err.to_string().contains(field),
                "the error must name the offending field {field}, got: {err}"
            );
        }

        // The other three entry points share the contract (the CLI `run`/`eval` paths go through
        // `run_reinforce_continuous` / `eval_reinforce_continuous`, never `train_*`).
        let zeroed = ReinforceContinuousConfig {
            max_episode_steps: 0,
            ..base
        };
        let unwritable = Path::new("no-such-checkpoint-dir");
        for (entry, err) in [
            (
                "train_reinforce_continuous_vectorized",
                train_reinforce_continuous_vectorized(&zeroed, &make_env, 2).err(),
            ),
            (
                "run_reinforce_continuous",
                run_reinforce_continuous(&zeroed, &make_env, unwritable, None, 1).err(),
            ),
            (
                "eval_reinforce_continuous",
                eval_reinforce_continuous(&zeroed, &make_env, unwritable, 1).err(),
            ),
        ] {
            let err = err.unwrap_or_else(|| panic!("{entry} must reject a zeroed knob"));
            assert!(
                err.to_string().contains("max_episode_steps"),
                "{entry} must name the offending field, got: {err}"
            );
        }
    }

    // ---- `reinforce_continuous_config` section-mapping guards. ----

    use crate::ReinforceContinuousSection;
    use crate::runtime::RuntimeContext;
    use crate::toolkit::env::Pendulum;
    use std::cell::Cell;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn reinforce_continuous_config_maps_the_section() {
        let mut rc = RunConfig::default();
        rc.run.seed = 7;
        rc.run.steps = 9;
        rc.train.gamma = 0.5;
        rc.train.max_episode_steps = 123;
        rc.reinforce_continuous = ReinforceContinuousSection {
            hidden: 64,
            learning_rate: 2e-3,
            entropy_coef: 0.05,
            episodes_per_update: 7,
            eval_every: 4,
            eval_episodes: 3,
        };
        let c = reinforce_continuous_config(&rc);
        assert_eq!(c.seed, 7); // from [run]
        assert_eq!(c.iterations, 9); // from run.steps
        assert_eq!(c.gamma, 0.5); // from [train]
        assert_eq!(c.max_episode_steps, 123); // from [train]
        assert_eq!(c.hidden, 64);
        assert_eq!(c.learning_rate, 2e-3);
        assert_eq!(c.entropy_coef, 0.05);
        assert_eq!(c.episodes_per_update, 7);
        assert_eq!(c.eval_every, 4);
        assert_eq!(c.eval_episodes, 3);
    }

    // Drift guard: an omitted `[reinforce_continuous]` section must reproduce
    // `ReinforceContinuousConfig::default()` (minus the run/[train]-derived fields).
    #[test]
    fn default_reinforce_continuous_section_matches_defaults() {
        let c = reinforce_continuous_config(&RunConfig::default());
        let def = ReinforceContinuousConfig::default();
        assert_eq!(c.hidden, def.hidden);
        assert_eq!(c.learning_rate, def.learning_rate);
        assert_eq!(c.entropy_coef, def.entropy_coef);
        assert_eq!(c.episodes_per_update, def.episodes_per_update);
        assert_eq!(c.eval_every, def.eval_every);
        assert_eq!(c.eval_episodes, def.eval_episodes);
    }
}
