//! REINFORCE managed run, evaluation, and checkpoint adapters.

use crate::FamilyRun;
use std::path::Path;

use crate::MetricEvent;
use crate::space::{ActionSpace, Discrete};
use crate::toolkit::backend;
use crate::toolkit::env::{DiscreteEnv, EvalNormalizedEnv};
use crate::toolkit::lanes::LaneSource;
use crate::toolkit::smoothness::ActionMeasurements;

use super::trainer::{
    self, ReinforceConfig, ReinforceGen, ReinforceHyper, ReinforceRunOptions,
    ReinforceVectorizedOptions,
};
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::space::EnvFor;
use crate::toolkit::{checkpoint, progress, smoothness};
use crate::validation;
/// Train REINFORCE and save the trained policy to `<ckpt_dir>/policy.safetensors`.
///
/// Returns the per-iteration [`MetricEvent`]s, the checkpoint filenames, and the final mean return
/// (for the run orchestrator's metadata).
///
/// Rejects a degenerate config exactly as [`super::train_reinforce`] does — this is the CLI `run` path, so
/// the check fires before the first env is built and before anything is written under `ckpt_dir`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if an environment, a
/// training step, the greedy evaluation or a checkpoint write fails.
pub fn run_reinforce<E, F>(
    config: &ReinforceConfig,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context holds the process-wide runtime lease — see
    // [`crate::reinforce::train_reinforce`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validation::validate_num_envs(num_envs)?;
    config.validate()?;
    let write_directory = WriteDirectory::open(ckpt_dir, "REINFORCE checkpoint")?;
    RunOutcome::from_result(run_reinforce_from(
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

/// [`run_reinforce`] with an explicit lane source — the CLI/registry path's gymnasium-vector
/// construction (which additionally carries the `[train] normalize_*` wrappers). `None` is the
/// public entry point's native construction, unchanged.
pub(crate) fn run_reinforce_from<E, F>(
    config: &ReinforceConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, Discrete>>,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
    num_envs: usize,
    measure: bool,
) -> crate::Result<FamilyRun>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    validation::validate_num_envs(num_envs)?;
    // A zeroed `[train]` knob would collect an EMPTY batch and panic inside the backend's `.mean()`,
    // so the typed config is checked before the first env is even built (this is the CLI `run` path).
    config.validate()?;
    run_reinforce_gen_from(
        &ReinforceRun {
            hyper: config.hyper(),
            seed: config.seed,
            episodes_per_update: config.episodes_per_update,
            iterations: config.iterations,
            // No periodic eval — discrete REINFORCE's curve is its collection returns.
            eval_every: 0,
            eval_episodes: 0,
            eval_seed: config.seed,
            tag: "reinforce.update",
            final_from_eval: false,
        },
        make_env,
        lane_source,
        ckpt_dir,
        resume,
        num_envs,
        measure,
    )
}

/// The per-face knobs of [`run_reinforce_gen_from`] beyond the shared hyper-parameters.
pub(crate) struct ReinforceRun {
    pub(crate) hyper: ReinforceHyper,
    pub(crate) seed: u64,
    pub(crate) episodes_per_update: usize,
    pub(crate) iterations: usize,
    pub(crate) eval_every: usize,
    pub(crate) eval_episodes: usize,
    pub(crate) eval_seed: u64,
    /// The `metrics.jsonl` tag of the per-update events.
    pub(crate) tag: &'static str,
    /// `final_metric` is the last periodic eval return when set, else the last collection return.
    pub(crate) final_from_eval: bool,
}

/// One REINFORCE run on the unified generic trainer, dispatched by `num_envs`: reset-per-update
/// vectorized (N>1) or the single-env loop. `resume` warm-restarts policy weights + Adam moments
/// (`load_reinforce_resume`, same `dir/checkpoints/…` layout the save below writes). The caller has
/// validated `num_envs` and its typed config.
pub(crate) fn run_reinforce_gen_from<S, E, F>(
    run: &ReinforceRun,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, S>>,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
    num_envs: usize,
    measure: bool,
) -> crate::Result<FamilyRun>
where
    S: ActionSpace,
    E: EnvFor<S> + 'static,
    EvalNormalizedEnv<E>: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    let mut measured = Vec::new();
    let measurement_events = measure.then_some(&mut measured);
    let (agent, mean_returns, losses, real_returns, norm_state) = if num_envs > 1 {
        trainer::reinforce_run_vectorized_gen_measured::<S, E, F>(
            make_env,
            ReinforceVectorizedOptions {
                run: ReinforceRunOptions {
                    hyper: &run.hyper,
                    seed: run.seed,
                    episodes_per_update: run.episodes_per_update,
                    iterations: run.iterations,
                    eval_every: run.eval_every,
                    eval_episodes: run.eval_episodes,
                    eval_seed: run.eval_seed,
                    resume,
                },
                num_envs,
                lane_source,
            },
            measurement_events,
        )?
    } else {
        trainer::reinforce_run_gen_measured::<S, E, F>(
            make_env,
            ReinforceRunOptions {
                hyper: &run.hyper,
                seed: run.seed,
                episodes_per_update: run.episodes_per_update,
                iterations: run.iterations,
                eval_every: run.eval_every,
                eval_episodes: run.eval_episodes,
                eval_seed: run.eval_seed,
                resume,
            },
            measurement_events,
        )
        .map(|(agent, mean_returns, losses, real_returns)| {
            // The single-env path has no lane set, hence no statistics to persist — and the
            // registry refuses `[train] normalize_*` for a REINFORCE run at `num_envs == 1`
            // precisely because there is none.
            (agent, mean_returns, losses, real_returns, None)
        })?
    };

    let events: Vec<MetricEvent> = losses
        .iter()
        .zip(&mean_returns)
        .enumerate()
        .map(|(i, (loss, ret))| {
            MetricEvent::new(i as u64, "train", run.tag)
                .with_value("loss", f64::from(*loss))
                .with_value("return", f64::from(*ret))
        })
        .collect();
    let events = smoothness::merge_interval_events(events, measured);
    // Portable `policy.safetensors` + id-preserving `policy_state` + optimiser `policy_optim` (the
    // full state a resume restores). The shared boundary finalizes the authoritative events before
    // any fallible write, then preserves the existing file order.
    let checkpoints = progress::checkpoint_after_events(&events, || {
        let mut checkpoints = agent.learner.save_checkpoint(ckpt_dir)?;
        if let Some(state) = &norm_state {
            checkpoint::save_norm_state_to(ckpt_dir, state)?;
            checkpoints.push(checkpoint::NORM_STATE_FILE.to_string());
        }
        Ok(checkpoints)
    })?;

    let curve = if run.final_from_eval {
        &real_returns
    } else {
        &mean_returns
    };
    let final_metric = f64::from(curve.last().copied().unwrap_or(0.0));
    Ok(FamilyRun {
        events,
        checkpoints,
        final_metric,
    })
}

/// Load a REINFORCE policy checkpoint (`policy_path`, written by [`run_reinforce`]) and run
/// `episodes` GREEDY real-env episodes, returning the per-episode returns.
///
/// The policy is reconstructed from `config` (obs/action dims from the env built by `make_env`,
/// `hidden` from the config) and its weights are loaded by name — so the config MUST match the one
/// that produced the checkpoint. Inference only: no training, no optimiser state, no RNG draw
/// (greedy is argmax).
///
/// The WHOLE config is validated (as in [`super::train_reinforce`]), not just the shape knobs inference
/// reads: one contract for the type, and a config that could not have trained could not have
/// produced the checkpoint being loaded either.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `episodes` fails validation, and an error if an environment
/// or an evaluation episode fails, or if the policy at `policy_path` cannot be loaded or does not
/// match `config`.
pub fn eval_reinforce<E, F>(
    config: &ReinforceConfig,
    make_env: &F,
    policy_path: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // an evaluation context (no owned seed — the caller's config carries it into the family
    // boundary, as root's archived-config evaluation does) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_reinforce_admitted(config, make_env, policy_path, episodes, None)
    })
}

pub(crate) fn eval_reinforce_admitted<E, F>(
    config: &ReinforceConfig,
    make_env: &F,
    policy_path: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<Vec<f32>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    validation::validate_episode_count(episodes)?;
    config.validate()?;
    let device = backend::device();
    let env = make_env(config.seed)?;
    let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
    // The random init is irrelevant — `load_policy` overwrites every weight (and errors if the
    // checkpoint doesn't cover them), so no `seed` call is needed. `n_actions` is the discrete
    // `HostMeta` (cf. `collect_policy_snapshots`).
    let mut agent =
        ReinforceGen::<Discrete>::try_new(&config.hyper(), obs_dim, n_actions, &device)?;
    agent.learner.load_policy(policy_path)?;
    // Single persistent env reset per episode — the discrete eval convention. Greedy: no RNG, no
    // training.
    // a `Some` sink measures every greedy evaluation action as one sequential lane.
    let mut measurements = ActionMeasurements::for_evaluation(
        measurement_events.as_deref().map(Vec::as_slice),
        episodes,
        || Ok(None),
    )?;
    let returns = agent.evaluate_episodes_shared_env(
        make_env,
        config.seed,
        episodes,
        measurements.as_mut(),
    )?;
    ActionMeasurements::finish_evaluation(measurements, measurement_events)?;
    Ok(returns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reinforce;
    use crate::runtime::RuntimeContext;
    use crate::toolkit::env::CartPole;
    use std::cell::Cell;
    use std::thread;
    use std::time::Duration;

    #[must_use]
    fn family_context_eventually(seed: u64) -> RuntimeContext {
        for _ in 0..2000 {
            match RuntimeContext::for_family_training(seed) {
                Ok(context) => return context,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            }
        }
        panic!("the runtime lease stayed foreign-held for two seconds");
    }

    /// Every direct discrete-REINFORCE entry point enters through the private
    /// [`crate::runtime::RuntimeContext`], which adopts the process-wide lease — one
    /// guard, not two. Holding a family context therefore refuses every direct entry with the
    /// exact same `Busy` before any env or backend work (the counted factory proves it), the
    /// public lease seam sees the same hold, and the family training context owns the family
    /// config's seed. `collect_policy_snapshots` keeps its documented exception: invalid caller
    /// input is rejected BEFORE admission, so it stays deterministic while another run owns the
    /// process.
    #[test]
    fn reinforce_direct_entries_enter_through_the_runtime_context() {
        let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
        let config = ReinforceConfig {
            seed: 41,
            ..ReinforceConfig::default()
        };
        let context = family_context_eventually(config.seed);
        assert_eq!(
            context.seed(),
            Some(41),
            "the family training context owns the family config's seed"
        );

        let constructed = Cell::new(0usize);
        let make_env = |seed: u64| {
            constructed.set(constructed.get() + 1);
            CartPole::try_new(seed)
        };

        let busy = reinforce::train_reinforce(&config, &make_env)
            .expect_err("a held context must refuse a second direct run");
        assert!(matches!(busy, crate::OniroError::Busy));
        assert_eq!(
            busy.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(matches!(
            reinforce::train_reinforce_vectorized(&config, &make_env, 2),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            run_reinforce(&config, &make_env, Path::new("no-such-ckpt-dir"), None, 1),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            eval_reinforce(&config, &make_env, Path::new("no-such-policy"), 1),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            reinforce::collect_policy_snapshots(&config, 1, &make_env),
            Err(crate::OniroError::Busy)
        ));
        assert!(
            matches!(
                reinforce::collect_policy_snapshots(&config, 0, &make_env),
                Err(crate::OniroError::InvalidConfig(_))
            ),
            "invalid snapshot input must stay deterministic while another run owns the process"
        );
        assert!(
            matches!(
                crate::try_acquire_runtime_lease().map(|_| ()),
                Err(crate::OniroError::Busy)
            ),
            "the public runtime-lease seam must see the family context's hold — one guard, not two"
        );
        assert_eq!(constructed.get(), 0, "Busy must precede env construction");
        drop(context);

        // Reverse direction: the public lease blocks the family boundary through the same guard.
        let lease = loop {
            match crate::try_acquire_runtime_lease() {
                Ok(lease) => break lease,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("lease acquisition must only fail Busy, got: {other}"),
            }
        };
        assert!(matches!(
            reinforce::train_reinforce(&config, &make_env),
            Err(crate::OniroError::Busy)
        ));
        drop(lease);
    }

    /// Zero lanes and zero evaluation episodes are refused before any environment is built.
    #[test]
    fn direct_reinforce_ingress_rejects_zero_lanes_and_eval_episodes_first() {
        let _guard = crate::test_rng_guard();
        let built = Cell::new(false);
        let make_env = |_: u64| {
            built.set(true);
            Err(crate::OniroError::Component("env must not be built".into()))
        };
        let config = ReinforceConfig {
            iterations: 1,
            episodes_per_update: 1,
            max_episode_steps: 1,
            hidden: 8,
            ..ReinforceConfig::default()
        };

        let error = reinforce::train_reinforce_vectorized::<CartPole, _>(&config, &make_env, 0)
            .expect_err("zero lanes must be rejected before env construction");
        assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
        assert!(
            !built.get(),
            "the zero-lane rejection must precede env construction"
        );

        let error = eval_reinforce::<CartPole, _>(&config, &make_env, Path::new("missing"), 0)
            .expect_err("zero eval episodes must be rejected before env construction");
        assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
        assert!(
            !built.get(),
            "the zero-episode rejection must precede env construction"
        );
    }
}
