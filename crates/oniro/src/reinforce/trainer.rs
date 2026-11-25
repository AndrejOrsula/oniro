//! REINFORCE configuration, generic learner driver, and direct training APIs.

use rand::SeedableRng;
use rand::rngs::StdRng;

use std::path::Path;

use crate::MetricEvent;
use crate::space::{ActionSpace, Discrete};
use crate::toolkit::backend::{self, Device};
use crate::toolkit::env::{DiscreteEnv, EvalNormalizedEnv};
use crate::toolkit::lanes::{LaneSource, Lanes, NormState};
use crate::toolkit::smoothness::ActionMeasurements;

use super::learner;
pub(crate) use super::learner::ReinforceHyper;
use super::learner::ReinforceLearner;
use crate::runtime::RuntimeContext;
use crate::space::EnvFor;
use crate::toolkit::{checkpoint, progress};
use crate::validation;

/// Shared knobs for a single-environment REINFORCE run.
#[derive(Clone, Copy)]
pub(crate) struct ReinforceRunOptions<'a> {
    pub(crate) hyper: &'a ReinforceHyper,
    pub(crate) seed: u64,
    pub(crate) episodes_per_update: usize,
    pub(crate) iterations: usize,
    pub(crate) eval_every: usize,
    pub(crate) eval_episodes: usize,
    pub(crate) eval_seed: u64,
    pub(crate) resume: Option<&'a Path>,
}

/// Shared run knobs plus lane construction for a vectorized REINFORCE run.
pub(crate) struct ReinforceVectorizedOptions<'a, S: ActionSpace> {
    pub(crate) run: ReinforceRunOptions<'a>,
    pub(crate) num_envs: usize,
    pub(crate) lane_source: Option<&'a LaneSource<'a, S>>,
}

impl<S: ActionSpace> Copy for ReinforceVectorizedOptions<'_, S> {}

impl<S: ActionSpace> Clone for ReinforceVectorizedOptions<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Hyper-parameters for [`super::train_reinforce`]. Defaults are tuned so a CartPole-scale
/// return reliably climbs within the iteration budget.
#[derive(Clone, Debug)]
pub struct ReinforceConfig {
    /// Seed for policy initialization, action sampling, and environment creation.
    pub seed: u64,
    /// Number of policy updates to perform.
    pub iterations: usize,
    /// Number of complete episodes collected before each policy update.
    pub episodes_per_update: usize,
    /// Maximum number of steps collected in one episode before it is ended by the trainer.
    pub max_episode_steps: usize,
    /// Width of the policy network's hidden layer.
    pub hidden: usize,
    /// Learning rate used by the policy optimizer.
    pub learning_rate: f64,
    /// Discount factor used to compute returns-to-go.
    pub gamma: f32,
}

impl Default for ReinforceConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            iterations: 120,
            episodes_per_update: 10,
            max_episode_steps: 500,
            hidden: 64,
            learning_rate: 1e-2,
            gamma: 0.99,
        }
    }
}

impl ReinforceConfig {
    /// Reject the degenerate values BEFORE any tensor work, so a zeroed `[train]` field is REPORTED
    /// as a config error instead of dying deep inside the backend. Nothing upstream catches these:
    /// `[train]`/`[run]` are plain serde with no bounds and `RunConfig::validate` does not inspect
    /// the trainer knobs. `episodes_per_update == 0` (nothing is collected) and
    /// `max_episode_steps == 0` (every episode is empty) both reach `ReinforceLearner::update` with
    /// a ZERO-row batch, whose `.mean()` over an empty tensor is undefined; `iterations == 0`
    /// trains nothing and would underflow [`super::collect_policy_snapshots`]'s spacing
    /// arithmetic; `hidden == 0` builds a degenerate policy net (validation requires at least 8).
    /// Every REINFORCE entry point that takes a [`ReinforceConfig`] calls this first — the same
    /// contract as `PpoConfig::validate` and the SAC and continuous TD-MPC2 configs.
    ///
    /// `ReinforceConfig` also validates `gamma` in `[0, 1)`, matching `[train] gamma` validation in
    /// `RunConfig::validate`. This covers library callers who build [`ReinforceConfig`] directly.
    /// Outside that interval a discounted return has no finite
    /// bound — `crate::toolkit::returns::lambda_returns` derives its magnitude cap as a multiple of
    /// `1/(1-γ)`, which is infinite at γ = 1 and NEGATIVE above it — so a mis-typed discount must
    /// be REPORTED rather than silently produce divergent returns.
    pub(crate) fn validate(&self) -> crate::Result<()> {
        validation::check_usize("reinforce.iterations", self.iterations, 1, 1_000_000)?;
        validation::check_usize(
            "reinforce.episodes_per_update",
            self.episodes_per_update,
            1,
            1_000,
        )?;
        validation::check_usize(
            "reinforce.max_episode_steps",
            self.max_episode_steps,
            1,
            100_000,
        )?;
        validation::check_usize("reinforce.hidden", self.hidden, 8, 512)?;
        validation::check_f64(
            "reinforce.learning_rate",
            self.learning_rate,
            1.0e-5,
            1.0e-2,
        )?;
        validation::check_f32("reinforce.gamma", self.gamma, 0.0, 0.999)?;
        Ok(())
    }

    /// The discrete family's ONE mapping onto the trainer's immutable knob record. Every discrete
    /// REINFORCE entry point — the two public trainers, the CLI `run`/`eval` paths, the browser
    /// stepper, and the snapshot curriculum — goes through here instead of re-spelling the same
    /// five fields at its own call site. Discrete REINFORCE carries no entropy bonus, encoded here
    /// as `0.0`.
    #[must_use]
    pub(crate) const fn hyper(&self) -> ReinforceHyper {
        ReinforceHyper {
            hidden: self.hidden,
            gamma: self.gamma,
            learning_rate: self.learning_rate,
            max_episode_steps: self.max_episode_steps,
            entropy_coef: 0.0,
        }
    }
}

/// Per-iteration training trace.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ReinforceOutcome {
    /// Mean episode return for each iteration (the learning curve).
    pub mean_returns: Vec<f32>,
    /// Policy-gradient loss for each iteration.
    pub losses: Vec<f32>,
}

/// Train REINFORCE on any [`crate::env::DiscreteEnv`] (built per seed by `make_env`) and return
/// the learning curve.
///
/// A fixed [`ReinforceConfig::seed`] seeds weight initialization, action sampling, and environment
/// resets. Burn's Flex initialization RNG is process-global, so concurrent trainings can interleave;
/// run them serially when bit-identical curves are required.
///
/// Invalid settings are rejected before the first environment is built: `iterations`,
/// `episodes_per_update`, and `max_episode_steps` must be positive, `hidden` at least 8, and
/// `gamma` in `[0, 1)`. Zero iterations is an error, not an empty curve.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if an environment, the learner
/// or a training step fails.
pub fn train_reinforce<E, F>(
    config: &ReinforceConfig,
    make_env: &F,
) -> crate::Result<ReinforceOutcome>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // A direct entry runs under the family's runtime context: the process-wide lease, refused
    // with `Busy` before any environment or backend work, and the family seed. It installs no
    // observer, so its progress ticks are no-ops.
    RuntimeContext::admit_family_training(config.seed, || {
        config.validate()?;
        // Single-env discrete REINFORCE uses the generic trainer without entropy bonus or periodic
        // evaluation.
        let (_agent, mean_returns, losses, _real) = reinforce_run_gen::<Discrete, E, F>(
            make_env,
            ReinforceRunOptions {
                hyper: &config.hyper(),
                seed: config.seed,
                episodes_per_update: config.episodes_per_update,
                iterations: config.iterations,
                eval_every: 0,
                eval_episodes: 0,
                eval_seed: config.seed,
                resume: None,
            },
        )?;
        Ok(ReinforceOutcome {
            mean_returns,
            losses,
        })
    })
}

/// Train REINFORCE collecting from `num_envs` environments IN PARALLEL via the vectorized
/// collection.
///
/// Each step runs one batched policy forward pass for all envs (one host↔device transfer for N
/// observations instead of N). Same learning rule as [`super::train_reinforce`]; parallel
/// collection changes the sample order, so the curve differs, but a fixed `(seed, num_envs)`
/// reproduces exactly. The N envs are seeded `config.seed + 1 + i`, apart from the action stream at
/// `config.seed`.
///
/// Rejects a degenerate config exactly as [`super::train_reinforce`] does.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if an environment,
/// the learner or a training step fails.
pub fn train_reinforce_vectorized<E, F>(
    config: &ReinforceConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<ReinforceOutcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context as in [`crate::reinforce::train_reinforce`].
    RuntimeContext::admit_family_training(config.seed, || {
        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        // Discrete vector REINFORCE collects complete episodes under one policy per update,
        // matching the reset-per-update schedule used by the generic vector driver.
        let (_agent, mean_returns, losses, _real_returns, _norm) =
            reinforce_run_vectorized_gen::<Discrete, E, F>(
                make_env,
                ReinforceVectorizedOptions {
                    run: ReinforceRunOptions {
                        hyper: &config.hyper(),
                        seed: config.seed,
                        episodes_per_update: config.episodes_per_update,
                        iterations: config.iterations,
                        eval_every: 0,
                        eval_episodes: 0,
                        eval_seed: config.seed,
                        resume: None,
                    },
                    num_envs,
                    lane_source: None,
                },
            )?;
        Ok(ReinforceOutcome {
            mean_returns,
            losses,
        })
    })
}

// --- Generic REINFORCE trainer ---------------------------------------------
//
// One trainer, generic over the action space `S`, for the SINGLE-ENV path. Actor-only (a bare
// [`ActionSpace::Head`] policy — REINFORCE has no value baseline): the loss is the shared
// [`crate::space::reinforce_loss`] over Monte-Carlo returns-to-go. Discrete and continuous are the
// SAME loop; the space supplies the head, the sampling ([`ActionSpace::sample_row`]), the greedy
// eval action, and the minibatch tensor. Every episode resets one persistent env. The vectorized
// paths remain separate because they collect N lanes at once: the lane pool persists across
// updates, but every lane resets and collects complete episodes for each update.

/// One collected episode for the generic trainer.
pub(super) struct EpisodeGen<S: ActionSpace> {
    pub(super) obs: Vec<f32>,       // [len * obs_dim]
    pub(super) act: Vec<S::Stored>, // [len * stored_width]
    pub(super) rewards: Vec<f32>,   // [len]
}

// Manual (not derived — that would spuriously require `S: Default`; the fields are all `Vec`).
impl<S: ActionSpace> Default for EpisodeGen<S> {
    fn default() -> Self {
        Self {
            obs: Vec::new(),
            act: Vec::new(),
            rewards: Vec::new(),
        }
    }
}

/// The unified REINFORCE trainer (actor-only), generic over the action space `S`.
///
/// This type owns the collector's episode cap and drives a [`ReinforceLearner`] for every policy
/// read and every parameter update. The learner field is crate-visible because the continuous
/// family member ([`crate::reinforce_continuous`]) persists and warm-loads the same learner state.
pub(crate) struct ReinforceGen<S: ActionSpace> {
    pub(crate) learner: ReinforceLearner<S>,
    /// The COLLECTOR's per-episode step cap — a boundary the env never reports, applied by the two
    /// collectors and by both evaluators. Not a learner knob (see [`ReinforceHyper`]).
    pub(super) max_episode_steps: usize,
}

impl<S: ActionSpace> ReinforceGen<S> {
    #[cfg(test)]
    pub(crate) fn new(
        hyper: &ReinforceHyper,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> Self {
        Self::try_new(hyper, obs_dim, meta, device)
            .expect("REINFORCE action metadata must be preflighted before construction")
    }

    pub(crate) fn try_new(
        hyper: &ReinforceHyper,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> crate::Result<Self> {
        Ok(Self {
            learner: ReinforceLearner::try_new(hyper, obs_dim, meta, device)?,
            max_episode_steps: hyper.max_episode_steps,
        })
    }

    /// Per-episode greedy (argmax-logit / clipped-mean) returns over `episodes` fresh envs seeded
    /// `seed + e`. Draws no RNG.
    pub(crate) fn evaluate_episodes<E, F>(
        &self,
        make_env: &F,
        seed: u64,
        episodes: usize,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<Vec<f32>>
    where
        E: EnvFor<S>,
        F: Fn(u64) -> crate::Result<E>,
    {
        validation::validate_episode_count(episodes)?;
        let mut returns = Vec::with_capacity(episodes);
        for e in 0..episodes {
            let episode_seed = validation::wrapping_seed(seed, e)?;
            let mut env = make_env(episode_seed)?;
            returns.push(self.evaluate_one_episode(&mut env, measurements.as_deref_mut())?);
        }
        Ok(returns)
    }

    /// Per-episode greedy returns over ONE env built at `seed`, reset between episodes (a single
    /// persistent env whose RNG advances across resets, NOT a fresh env per episode). Discrete
    /// `oniro eval` uses it; distinct from [`Self::evaluate_episodes`] (fresh env per episode,
    /// `seed + e`) which the continuous curve/eval uses. Greedy → draws no RNG.
    pub(crate) fn evaluate_episodes_shared_env<E, F>(
        &self,
        make_env: &F,
        seed: u64,
        episodes: usize,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<Vec<f32>>
    where
        E: EnvFor<S>,
        F: Fn(u64) -> crate::Result<E>,
    {
        validation::validate_episode_count(episodes)?;
        let mut env = make_env(seed)?;
        let mut returns = Vec::with_capacity(episodes);
        for _ in 0..episodes {
            returns.push(self.evaluate_one_episode(&mut env, measurements.as_deref_mut())?);
        }
        Ok(returns)
    }

    /// One greedy episode on `env` (reset first), capped at `max_episode_steps`; returns the
    /// summed reward. Shared by both evaluation conventions, which differ only in env lifecycle.
    fn evaluate_one_episode<E: EnvFor<S>>(
        &self,
        env: &mut E,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<f32> {
        let mut obs = env.reset()?;
        let mut total = 0.0f32;
        for _ in 0..self.max_episode_steps {
            let (params, width) = self.learner.params(&obs)?;
            let action = S::greedy(self.learner.cfg(), &params[0..width]);
            let step = env.step(&action)?;
            validation::validate_observation_width(
                &step.observation,
                S::obs_dim(self.learner.cfg()),
                format_args!("REINFORCE evaluation step"),
            )?;
            if let Some(measurements) = measurements.as_deref_mut() {
                measurements.record_executed(
                    0,
                    &S::measurement_values(&action)?,
                    step.terminated || step.truncated,
                )?;
            }
            total += step.reward;
            obs = step.observation;
            if step.terminated || step.truncated {
                break;
            }
        }
        if let Some(measurements) = measurements {
            measurements.end_episode(0)?;
        }
        Ok(total)
    }

    /// Mean greedy return — the training curve's eval point.
    fn evaluate<E, F>(&self, make_env: &F, seed: u64, episodes: usize) -> crate::Result<f32>
    where
        E: EnvFor<S>,
        F: Fn(u64) -> crate::Result<E>,
    {
        validation::validate_episode_count(episodes)?;
        let returns = self.evaluate_episodes(make_env, seed, episodes, None)?;
        Ok(returns.iter().sum::<f32>() / episodes as f32)
    }
}

/// Single-env generic REINFORCE run: `episodes_per_update` episodes per iteration on ONE persistent
/// env, then an update, for `iterations`. Returns `(agent, mean_returns, losses, real_returns)`. Greedy
/// eval runs every `eval_every` iterations (0 = never, for the discrete curve) from `eval_seed`.
#[expect(
    clippy::type_complexity,
    reason = "Returns the agent and its collection/evaluation curves."
)]
pub(crate) fn reinforce_run_gen<S, E, F>(
    make_env: &F,
    options: ReinforceRunOptions<'_>,
) -> crate::Result<(ReinforceGen<S>, Vec<f32>, Vec<f32>, Vec<f32>)>
where
    S: ActionSpace,
    E: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    reinforce_run_gen_measured(make_env, options, None)
}

/// Single-env REINFORCE driver. When measurement is enabled, it emits one `action.smoothness`
/// event per collection action, indexed by iteration. `None` allocates no measurement state and
/// preserves the byte-exact path.
#[expect(
    clippy::type_complexity,
    reason = "Returns the agent and its collection/evaluation curves."
)]
pub(crate) fn reinforce_run_gen_measured<S, E, F>(
    make_env: &F,
    options: ReinforceRunOptions<'_>,
    mut measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<(ReinforceGen<S>, Vec<f32>, Vec<f32>, Vec<f32>)>
where
    S: ActionSpace,
    E: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    let ReinforceRunOptions {
        hyper,
        seed,
        episodes_per_update,
        iterations,
        eval_every,
        eval_episodes,
        eval_seed,
        resume,
    } = options;
    let device = backend::device();
    // The env is seeded `seed + 1`: `seed` itself seeds the action RNG below, and a classic-control
    // env seeds its own reset RNG with `StdRng::seed_from_u64` too, so one seed would replay one
    // stream for both.
    let mut env = make_env(validation::wrapping_seed(seed, 1)?)?;
    let obs_dim = env.obs_dim();
    let meta = env.space_meta();
    // Seed the process-global init RNG BEFORE constructing the policy (weight init draws from it).
    device.seed(seed);
    let mut agent = ReinforceGen::<S>::try_new(hyper, obs_dim, meta, &device)?;
    let mut rng = StdRng::seed_from_u64(seed);
    learner::load_reinforce_resume(&mut agent.learner, resume)?;
    let measurement_bounds = if measurement_events.is_some() {
        S::measurement_bounds(agent.learner.cfg())
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?
    } else {
        None
    };

    let mut mean_returns = Vec::with_capacity(iterations);
    let mut losses = Vec::with_capacity(iterations);
    let mut real_returns = Vec::new();
    for iter in 0..iterations {
        let mut measurements = measurement_events
            .as_ref()
            .map(|_| ActionMeasurements::try_new(1, measurement_bounds.as_deref()))
            .transpose()
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        let mut episodes = Vec::with_capacity(episodes_per_update);
        let mut batch_return = 0.0f32;
        for _ in 0..episodes_per_update {
            let (ep, ret) = agent
                .collect_episode(&mut env, &mut rng, measurements.as_mut())
                .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
            batch_return += ret;
            episodes.push(ep);
        }
        if let (Some(measurements), Some(events)) = (measurements, measurement_events.as_mut()) {
            events.push(
                measurements
                    .finish(iter as u64)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?,
            );
        }
        mean_returns.push(batch_return / episodes_per_update as f32);
        let loss = agent
            .learner
            .update(&episodes)
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
        losses.push(loss);
        // Kept alongside the push so the tick below can report THIS iteration's eval without
        // re-deriving which iterations evaluated (as `round_loop::run_rounds` does for rounds).
        let mut evaluated = None;
        if eval_every > 0 && ((iter + 1) % eval_every == 0 || iter + 1 == iterations) {
            let mean_return = agent
                .evaluate(make_env, eval_seed, eval_episodes)
                .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            evaluated = Some(mean_return);
            real_returns.push(mean_return);
        }
        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe partial
        // curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and how a run
        // killed mid-training still leaves the iterations it finished. No-op when nobody observes.
        progress::iteration_tick(iter as u64, loss, evaluated)?;
    }
    Ok((agent, mean_returns, losses, real_returns))
}

/// Vectorized generic REINFORCE run with RESET-PER-UPDATE semantics (the continuous convention):
/// build `num_envs` lanes (`seed + 1 + i`) and, per iteration, reset all N + collect exactly
/// `episodes_per_update` complete episodes in parallel via
/// [`ReinforceGen::collect_episodes_vectorized`], then update. Greedy eval every `eval_every`
/// iterations from `eval_seed`.
#[expect(
    clippy::type_complexity,
    reason = "Returns the agent, curves, and lane norm state."
)]
pub(crate) fn reinforce_run_vectorized_gen<S, E, F>(
    make_env: &F,
    options: ReinforceVectorizedOptions<'_, S>,
) -> crate::Result<(
    ReinforceGen<S>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Option<NormState>,
)>
where
    S: ActionSpace,
    E: EnvFor<S> + 'static,
    EvalNormalizedEnv<E>: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    reinforce_run_vectorized_gen_measured(make_env, options, None)
}

/// Reset-per-update vectorized REINFORCE driver, optionally measuring every executed collection
/// action when the caller passes a measurement sink; managed runs pass one when measurement is on.
#[expect(
    clippy::type_complexity,
    reason = "Returns the agent, curves, and lane norm state."
)]
#[expect(
    clippy::too_many_lines,
    reason = "Keeps vector lane setup, training, evaluation, and norm-state return in one lifecycle."
)]
pub(crate) fn reinforce_run_vectorized_gen_measured<S, E, F>(
    make_env: &F,
    options: ReinforceVectorizedOptions<'_, S>,
    mut measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<(
    ReinforceGen<S>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Option<NormState>,
)>
where
    S: ActionSpace,
    // `'static` is what the erased lane substrate needs (`Lanes` boxes its backend); every caller
    // env — the registry's `EnvSelected`, the public entry points' owned envs, the test stubs —
    // already satisfies it, since the seam has never allowed a borrowing env.
    E: EnvFor<S> + 'static,
    // The periodic eval wraps its envs in the FROZEN normalization transform (identity when the
    // run does not normalize); at a GENERIC `S` the blanket `EnvFor` impls cannot be applied for
    // the caller, so the bound is spelled here (see `crate::ppo::ppo_run`).
    EvalNormalizedEnv<E>: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    let ReinforceVectorizedOptions {
        run:
            ReinforceRunOptions {
                hyper,
                seed,
                episodes_per_update,
                iterations,
                eval_every,
                eval_episodes,
                eval_seed,
                resume,
            },
        num_envs,
        lane_source,
    } = options;
    validation::validate_num_envs(num_envs)?;
    let device = backend::device();
    let probe = make_env(validation::wrapping_seed(seed, 1)?)?;
    let obs_dim = probe.obs_dim();
    let meta = probe.space_meta();
    device.seed(seed);
    let mut agent = ReinforceGen::<S>::try_new(hyper, obs_dim, meta, &device)?;
    let mut rng = StdRng::seed_from_u64(seed);
    learner::load_reinforce_resume(&mut agent.learner, resume)?;
    // N lanes seeded `seed + 1 + i` (lane 0 at `seed` would replay the action RNG's stream, as in
    // the single-env driver) held ACROSS iterations (each collect resets all N, so the envs' RNGs
    // continue where the last one left off). The generic entry points accept ANY caller env, which only the native backend can hold;
    // the CLI/registry path passes a gym-backed `LaneSource` (with the normalization knobs) via
    // `Algo::train` — these generic entry points stay native, and are already pinned bit-identical
    // to that backend by `tests/lanes_conformance.rs`.
    let seeds: Vec<u64> = (0..num_envs)
        .map(|i| validation::wrapping_seed(seed, 1 + i))
        .collect::<crate::Result<_>>()?;
    let mut lanes = if let Some(source) = lane_source {
        (source.builder)(&seeds)?
    } else {
        let collect_envs: Vec<E> = seeds
            .iter()
            .map(|seed| make_env(*seed))
            .collect::<crate::Result<_>>()?;
        Lanes::<S>::native(collect_envs, None)?
    };
    // construct -> set_norm_state -> (the per-iteration reset) — the statistics are installed
    // before the first observation is drawn; a normalizing run whose checkpoint carries none
    // refuses rather than restarting them.
    if lanes.norm_state().is_some()
        && let Some(dir) = resume
    {
        lanes.set_norm_state(checkpoint::load_norm_state(&dir.join("checkpoints"))?)?;
    }
    let normalize_epsilon = lane_source.map_or(1e-8, |source| source.epsilon);
    let measurement_bounds = if measurement_events.is_some() {
        S::measurement_bounds(agent.learner.cfg())
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?
    } else {
        None
    };
    let new_measurements = || {
        ActionMeasurements::try_new(num_envs, measurement_bounds.as_deref())
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))
    };
    let mut measurements = measurement_events
        .as_ref()
        .map(|_| new_measurements())
        .transpose()?;

    let mut mean_returns = Vec::with_capacity(iterations);
    let mut losses = Vec::with_capacity(iterations);
    let mut real_returns = Vec::new();
    for iter in 0..iterations {
        let (episodes, mean_ret) = agent
            .collect_episodes_vectorized(
                &mut lanes,
                episodes_per_update,
                &mut rng,
                measurements.as_mut(),
            )
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        if let (Some(measurements), Some(events)) =
            (measurements.take(), measurement_events.as_mut())
        {
            events.push(
                measurements
                    .finish(iter as u64)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?,
            );
        }
        if measurement_events.is_some() && iter + 1 < iterations {
            measurements = Some(new_measurements()?);
        }
        mean_returns.push(mean_ret);
        let loss = agent
            .learner
            .update(&episodes)
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
        losses.push(loss);
        let mut evaluated = None;
        if eval_every > 0 && ((iter + 1) % eval_every == 0 || iter + 1 == iterations) {
            // The LIVE statistics, frozen at this eval point — identity when the run carries
            // no observation layer, so this is one code path, not two.
            let eval_stats = lanes.norm_state().and_then(|state| state.obs);
            let mean_return = agent
                .evaluate(
                    &|seed: u64| {
                        EvalNormalizedEnv::try_new(
                            make_env(seed)?,
                            eval_stats.as_ref(),
                            normalize_epsilon,
                            obs_dim,
                        )
                    },
                    eval_seed,
                    eval_episodes,
                )
                .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            evaluated = Some(mean_return);
            real_returns.push(mean_return);
        }
        // Per-iteration seam, as in the single-env path above.
        progress::iteration_tick(iter as u64, loss, evaluated)?;
    }
    let norm_state = lanes.norm_state();
    Ok((agent, mean_returns, losses, real_returns, norm_state))
}

#[cfg(test)]
mod tests;
