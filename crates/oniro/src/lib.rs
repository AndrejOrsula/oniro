//! # Oniro: Rust reinforcement learning
//!
//! Oniro trains and evaluates reinforcement-learning agents. Internally, algorithms share
//! `toolkit` and `registry` lists supported combinations. Front ends use `StepTrainer` and
//! [`RunObserver`].
//!
//! ## Managed runs
//!
//! [`run_training`], [`run_training_resume`], [`run_training_interruptible`], and
//! [`run_training_with_observer`] manage training from a [`RunConfig`]. [`evaluate_run`] and
//! [`evaluate_run_with_seed`] evaluate saved checkpoints. `config_schemas`, `list_algos`,
//! `list_envs`, and `can_run` describe available settings and trainers.
//!
//! Managed calls own the run files, metadata, observers and evaluation identity. Family
//! `train_*`, `run_*`, `eval_*` (including `wedge`) and `realtime::train_realtime_sac`
//! have different guarantees. See `docs/api_policy.md`.

use std::path::Path;

#[cfg(feature = "gymnasium")]
mod driver;
mod environment_metadata;
/// Export actor weights for browser inference. Requires `gymnasium` (default).
#[cfg(feature = "gymnasium")]
pub mod policy_export;
#[cfg(feature = "gymnasium")]
pub use policy_export::{LoadedPolicy, PolicyProvenance, PolicyShape};

#[cfg(feature = "gymnasium")]
mod q_learning;

/// Shared, hidden JSON reporter for opt-in CPU and resident browser smoothness output.
#[cfg(feature = "gymnasium")]
#[doc(hidden)]
pub mod browser_measurement;

mod oniro_error;
mod runtime;
pub use oniro_error::{OniroError, Result, TrainerPhase};

/// Shared model-based RL components: networks, RSSM, distributions, returns, replay, and curricula.
#[cfg(feature = "gymnasium")]
mod toolkit;
mod validation;

/// Environment adapters.
///
/// Implement [`env::DiscreteEnv`] to train any discrete-action / vector-observation environment via
/// the generic `train_reinforce` / `train_dreamer` entry points, or [`env::ContinuousEnv`] for
/// continuous-action control. Wrappers for six gymnasium classic-control envs are provided
/// ([`env::CartPole`], [`env::MountainCar`], [`env::Acrobot`] discrete; [`env::Pendulum`],
/// [`env::MountainCarContinuous`], [`env::PointMass`] continuous), and [`env::PixelCartPole`]
/// observes CartPole as stacked image frames.
#[cfg(feature = "gymnasium")]
pub mod env {
    pub use crate::toolkit::env::{
        Acrobot, CartPole, ContinuousEnv, DiscreteEnv, EnvStep, MountainCar, MountainCarContinuous,
        Pendulum, PixelCartPole, PointMass,
    };
}

/// REINFORCE with a categorical policy for [`env::DiscreteEnv`]s such as CartPole.
///
/// Requires the default `gymnasium` feature.
#[cfg(feature = "gymnasium")]
pub mod reinforce;

/// GPU-resident trainers collect from Gymnasium environments in parallel on the device.
#[cfg(feature = "wedge")]
pub mod wedge;

/// Async WebGPU lifecycle.
///
/// `try_init_webgpu` requests and registers one fallible browser device for resident training
/// (feature `wedge`). [`probe_webgpu`] only reports adapter capability and never creates a device,
/// for CPU-only hosts; feature `webgpu-probe` compiles it alone, without Burn's Wgpu backend.
#[cfg(feature = "webgpu-probe")]
pub mod webgpu;
#[cfg(feature = "webgpu-probe")]
pub use webgpu::{WebGpuCapability, probe as probe_webgpu};
#[cfg(feature = "wedge")]
pub use webgpu::{WebGpuInitError, WebGpuReady, try_init as try_init_webgpu};

/// Native GPU teardown: [`release_gpu_devices`] joins the wgpu device runners this process
/// started, so a host can release the device before it exits.
#[cfg(all(feature = "gpu", not(target_family = "wasm")))]
mod gpu_teardown;
#[cfg(all(feature = "gpu", not(target_family = "wasm")))]
pub use gpu_teardown::release_gpu_devices;

/// Build a [`StepTrainer`] from a [`RunConfig`] for one training step per browser frame.
/// Uses the CLI's algorithm registry and requires `gymnasium` (default).
#[cfg(feature = "gymnasium")]
mod web;
#[cfg(feature = "gymnasium")]
pub use driver::{AuxScalar, StepTrainer, StepUpdate};
/// Supported environment/algorithm pairs, browser defaults, and reasons a pair is unavailable.
/// Managed runs and the CLI validate choices here. Both browser backends use them to build their
/// menus and check selections. Python returns this data as JSON. Requires `gymnasium` (default).
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:registry-views`).
#[cfg(feature = "gymnasium")]
pub use registry::{
    ActionConfigMapping, ActionKind, AlgoInfo, EnvInfo, ResidentBrowserCell, ResidentBrowserEntry,
    can_run, cpu_browser_combination_error, list_algos, list_envs,
    resident_browser_combination_error, resident_browser_entries,
    resident_browser_phase_timing_supported, resident_browser_selector_error,
};
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-recipes`).
#[cfg(feature = "gymnasium")]
#[doc(hidden)]
pub use registry::{BrowserPage, browser_recipe, browser_run_config};
/// The compute backend compiled into this build, `"cpu"` or `"gpu"`. A `"cpu"` run is
/// bit-deterministic for a fixed seed; a `"gpu"` run's parallel reductions are not
/// bit-reproducible, and values from the two are not bit-comparable, so consumers comparing runs
/// key them by it. Behind the default `gymnasium` feature, alongside the backend it names.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:compiled-backend`).
#[cfg(feature = "gymnasium")]
pub use toolkit::backend::compiled_backend;
#[cfg(feature = "gymnasium")]
pub use web::build_step_trainer;
#[cfg(feature = "gymnasium")]
pub use web::{build_policy_watcher, build_step_trainer_with_policy};
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-recipes`).
#[cfg(all(feature = "gymnasium", feature = "wedge"))]
#[doc(hidden)]
pub use wedge_algo::{ResidentBrowserConfig, resident_browser_config};

/// One config section's JSON Schema, as [`config_schemas`] lists it.
#[cfg(feature = "gymnasium")]
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ConfigSchema {
    /// The section's TOML table name, such as `"train"` or `"ppo"`.
    pub name: &'static str,
    /// The section's JSON Schema.
    pub schema: serde_json::Value,
}

/// JSON Schemas keyed by TOML section name.
///
/// Schemas describe field types, defaults, bounds, and UI steps. Algorithms with multiple
/// sections have one entry per section. Shared sections are included, and results are sorted by
/// name for deterministic output.
///
/// Python builds Pydantic models from these schemas; the CLI and web UI use separate config
/// surfaces.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:config_schemas`).
#[cfg(feature = "gymnasium")]
#[must_use]
pub fn config_schemas() -> Vec<ConfigSchema> {
    // The cross-cutting `[run]`/`[smoothing]`/`[train]` sections fit no single `Algo` (every family
    // reads them), so they are prepended here as a second channel beside the registry's per-algo
    // flat-map, then the whole list is re-sorted to keep the pinned consumer contract: one deterministic
    // alphabetical-by-name list (`tests/config_schema.rs`).
    let mut schemas = vec![
        ("run", RunSection::json_schema()),
        ("smoothing", SmoothingSection::json_schema()),
        ("train", TrainSection::json_schema()),
    ];
    schemas.extend(registry::all_config_schemas());
    schemas.sort_by_key(|(name, _)| *name);
    schemas
        .into_iter()
        .map(|(name, schema)| ConfigSchema { name, schema })
        .collect()
}

/// Model-based path: a DreamerV3-style RSSM world model + actor-critic that learns CartPole control
/// purely in imagination.
///
/// Compiled with the default `gymnasium` feature.
#[cfg(feature = "gymnasium")]
pub mod world_model;

#[cfg(feature = "gymnasium")]
mod round_loop;

/// Discrete TD-MPC2 plans with learned latent dynamics and an ensemble of Q-functions.
///
/// It shares `toolkit` with Dreamer and `round_loop` with continuous TD-MPC2. Requires `gymnasium` (default).
#[cfg(feature = "gymnasium")]
pub mod tdmpc2;

/// Continuous TD-MPC2 for [`env::ContinuousEnv`]s such as Pendulum.
///
/// MPPI plans Gaussian action sequences with a learned tanh-Gaussian policy prior and a Q(z, a)
/// ensemble. It shares the discrete trainer's latent model and requires the default `gymnasium`
/// feature.
#[cfg(feature = "gymnasium")]
pub mod tdmpc2_continuous;

/// REINFORCE with a Gaussian policy for [`env::ContinuousEnv`]s such as Pendulum.
///
/// It provides a model-free comparison for [`tdmpc2_continuous`] and requires the default
/// `gymnasium` feature.
#[cfg(feature = "gymnasium")]
pub mod reinforce_continuous;

/// PPO (discrete): the on-policy actor-critic, a clipped-surrogate policy over GAE-λ advantages
/// with a learned value baseline.
///
/// It serves [`env::DiscreteEnv`]s (CartPole) as the step-based, actor-critic upgrade of the
/// episode-based REINFORCE ([`reinforce`]). Default `gymnasium` feature.
#[cfg(feature = "gymnasium")]
pub mod ppo;

/// PPO (continuous): the Gaussian-policy sibling of [`ppo`] for [`env::ContinuousEnv`]s (Pendulum,
/// MountainCarContinuous).
///
/// It keeps the same clipped surrogate + GAE + value baseline, reusing [`reinforce_continuous`]'s
/// bounded-mean Gaussian actor. Default `gymnasium` feature.
#[cfg(feature = "gymnasium")]
pub mod ppo_continuous;

#[cfg(feature = "gymnasium")]
mod action_spec;
/// Discrete and continuous trainers share losses through [`space::ActionSpace`]. Tests compare
/// the shared PPO loss with per-space reference implementations byte for byte. Requires
/// `gymnasium` (default).
#[cfg(feature = "gymnasium")]
mod space;

/// SAC (continuous): the canonical off-policy maximum-entropy actor-critic for
/// [`env::ContinuousEnv`]s (Pendulum).
///
/// It is a tanh-squashed Gaussian actor + twin Q(s,a) with a Polyak target + auto-tuned entropy
/// temperature, off-policy from a replay. Reuses the continuous TD-MPC2 Q-ensemble + tanh-Gaussian
/// blocks. Default `gymnasium` feature.
#[cfg(feature = "gymnasium")]
pub mod sac_continuous;

/// SAC (discrete): the discrete-action variant of [`sac_continuous`] for [`env::DiscreteEnv`]s
/// (CartPole).
///
/// It uses a categorical actor + twin Q(s) with an EXACT action expectation (no sampling in the
/// loss), sharing the SAC config + replay. Default `gymnasium` feature.
#[cfg(feature = "gymnasium")]
pub mod sac;

/// Real-time async online-learning: a DECOUPLED actor/learner split of discrete [`crate::sac`].
///
/// The actor runs a fixed-cadence control loop (a robot at N Hz) that never blocks on the learner's
/// gradient step, and the learner publishes fresh weights the actor swaps in at a tick boundary
/// ([`realtime::train_realtime_sac`]). Std-only channels (no shared lock on the hot path); a real
/// robot drops in via [`env::DiscreteEnv`]. Default `gymnasium` feature.
#[cfg(feature = "gymnasium")]
pub mod realtime;

/// Hidden re-exports of internal pure-host hot-path functions for the Criterion benchmarks
/// (`benches/hot_paths.rs`), behind the `bench` feature so they never widen the normal public API
/// (the `toolkit` module they live in is private). The `bench` feature pulls `gymnasium`.
///
/// API policy: `unstable` hidden hatch — named consumer, owner, and removal condition in
/// `docs/api_policy.md` (`hatch:bench_support`).
#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench_support {
    pub use crate::toolkit::replay::TransitionReplay;
    pub use crate::toolkit::returns::{
        AdvantageEstimates, Boundary, discounted_returns_to_go, gae, lambda_returns,
    };
}

/// Hidden re-exports of the internal `toolkit::lanes` substrate for the cross-backend
/// conformance oracle (`tests/lanes_conformance.rs`), which must drive BOTH lane backends over the
/// same envs and compare them against a per-lane reference loop — and an integration test sees
/// only the public API. Same escape hatch, and the same rationale, as `bench_support`: the items stay
/// crate-internal in every other sense (the `toolkit` / `algo_env` modules they live in are
/// private), and none of this is part of oniro's supported surface.
///
/// API policy: `unstable` hidden hatch — named consumer, owner, and removal condition in
/// `docs/api_policy.md` (`hatch:lanes_support`).
#[cfg(feature = "gymnasium")]
#[doc(hidden)]
pub mod lanes_support {
    pub use crate::algo_env::{
        ContinuousGymEnvs, DiscreteGymEnvs, continuous_lanes, discrete_lanes,
    };
    pub use crate::space::{
        ActionSpace, Continuous, ContinuousLossMeta, Discrete, EnvFor, HostPolicyParameters,
        PolicyStats, SampledAction,
    };
    pub use crate::toolkit::lanes::{Lanes, NORM_STATE_VERSION, NormLayers, NormState, SweepRow};
}

/// Environment selectors used by the registry.
#[cfg(feature = "gymnasium")]
mod algo_env;
mod observability;
#[cfg(feature = "gymnasium")]
mod registry;
mod resources;
/// Managed runs write `config.toml`, `metrics.jsonl` and a safetensors checkpoint. Without
/// `gymnasium`, [`run_training`] validates the config and returns an error.
#[cfg(feature = "gymnasium")]
mod run;
mod run_metadata;
mod run_model;
pub use observability::{ConfigUpdate, MetricEvent, RunEvent, RunObserver, TracingObserver};
#[doc(hidden)]
pub use observability::{
    MAX_POPULATION_MEMBERS, MemberExploit, MemberReport, PopulationController,
};
/// Let the host connect `tracing` to its console or log. Requires `observability`.
#[cfg(feature = "observability")]
pub use observability::{SignalLevel, install_signal_bridge};
pub use resources::{ResourceEstimate, estimate_resources};
pub use run_metadata::RunMeta;
pub use run_model::{EpisodeActionSmoothness, EvalReport, FamilyRun, RunResult};
/// GPU-resident algorithm registry entries. Registered with `gymnasium` so validation can name
/// them even when `wedge` is disabled.
#[cfg(feature = "gymnasium")]
mod wedge_algo;

/// Acquire exclusive access to the native runtime for this process.
///
/// Keep the returned guard alive for the entire operation. The detached `oniro_web_gpu`
/// workspace uses this lease alongside managed runs. Root workspace builds omit that caller.
///
/// API policy: `unstable` (`hatch:runtime-lease` in `docs/api_policy.md`).
#[doc(hidden)]
#[must_use = "hold the runtime lease for the complete operation"]
pub fn try_acquire_runtime_lease() -> Result<impl Drop> {
    runtime::RuntimeLease::try_acquire()
}

/// Architecture policy fixture shared by integration tests in `tests/common`.
#[cfg(test)]
#[path = "../tests/common/architecture.rs"]
pub(crate) mod golden_architecture;

#[cfg(test)]
mod test_serial;

/// Serializes library tests that share Burn's process-global seed RNG or acquire the runtime
/// lease. Hold it in tests that seed or construct a model, train, or reach runtime admission.
/// Each test binary needs its own guard.
#[cfg(all(test, feature = "gymnasium"))]
#[must_use]
pub(crate) fn test_rng_guard() -> test_serial::SerialGuard {
    static GUARD: test_serial::SerialLock = test_serial::SerialLock::new();
    GUARD.lock()
}

/// Run configuration and per-algorithm TOML sections, available without the default
/// `gymnasium` feature.
mod config;
#[cfg(feature = "gymnasium")]
pub(crate) use config::SchedulePoint;
pub use config::{
    DqnSection, DreamerSection, PpoSection, QLearningSection, ReinforceContinuousSection,
    RssmSection, RunConfig, RunSection, SacSection, ScheduleFamily, ScheduleShape, ScheduleSpan,
    SmoothingSection, TdMpc2ContinuousSection, TdMpc2Section, Tier, TrainSection,
    WorldModelSection,
};

/// Callback invoked after each completed training iteration or round.
///
/// `Ok(())` continues; an error aborts at that boundary. New integrations that need structured
/// metrics as well as cancellation should implement [`RunObserver`] and use
/// [`run_training_with_observer`].
///
/// Managed CPU and resident-GPU trainers call this after each completed unit. Environment
/// construction, model-based prefill, and checkpoint writes are not interruptible; cancellation
/// takes effect at the next boundary. Python uses the hook to poll signals without the GIL.
pub type IterationHook = Box<dyn Fn(u64) -> Result<()>>;

/// Run training from a [`RunConfig`], writing `config.toml`, `metrics.jsonl`, and a safetensors
/// checkpoint under the configured run root.
///
/// `run.steps` counts iterations or rounds; Taxi Q-learning counts transitions. A fixed seed is
/// deterministic within one CPU feature class. GPU parallel reductions are not bit-reproducible.
///
/// Claims a fresh run directory, adding `-<n>` if needed; see [`RunResult::run_dir`]. Partial
/// `metrics.jsonl` points use `"iteration"` or, for round-based CPU families, `"round"`; family
/// events replace generic points when available. CPU points include loss and any evaluated return.
/// Resident `wedge` points include an evaluated return when available, otherwise completion alone.
/// Curves survive a checkpoint-save failure; `checkpoints/meta.json` marks completion.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:run_training`).
///
/// # Errors
///
/// Returns an error if validation fails, the runtime is busy ([`OniroError::Busy`]),
/// `gymnasium` is disabled, or training or artifact writing fails.
pub fn run_training(config: &RunConfig) -> Result<RunResult> {
    config.validate()?;
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(
            unused_variables,
            reason = "these parameters are read only with the `gymnasium` feature"
        )
    )]
    let context = runtime::RuntimeContext::for_training(config, None, None)?;
    #[cfg(feature = "gymnasium")]
    {
        run::run_training_impl(config, None, context).into_result()
    }
    #[cfg(not(feature = "gymnasium"))]
    {
        Err(OniroError::Component(
            "training requires the `gymnasium` feature".to_string(),
        ))
    }
}

/// Run [`run_training`] with an optional full-state warm start and an [`IterationHook`].
///
/// The hook runs after each completed unit on CPU and resident-GPU trainers. It cannot interrupt
/// environment construction, model-based prefill, or checkpoint writes. Returning an error aborts at
/// that boundary; failed runs keep directories containing artifacts and otherwise release the
/// claim. Browser trainers use their own async loops and stop flag.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:run_training_interruptible`).
///
/// # Errors
///
/// Returns an error if validation fails, the runtime is busy ([`OniroError::Busy`]),
/// `gymnasium` is disabled, the `resume_from` checkpoint cannot be loaded, `on_iteration` aborts,
/// or training or artifact writing fails.
pub fn run_training_interruptible(
    config: &RunConfig,
    resume_from: Option<&Path>,
    on_iteration: IterationHook,
) -> Result<RunResult> {
    config.validate()?;
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(
            unused_variables,
            reason = "these parameters are read only with the `gymnasium` feature"
        )
    )]
    let context = runtime::RuntimeContext::for_training(config, Some(on_iteration), None)?;
    #[cfg(feature = "gymnasium")]
    {
        run::run_training_impl(config, resume_from, context).into_result()
    }
    #[cfg(not(feature = "gymnasium"))]
    {
        let _ = resume_from;
        Err(OniroError::Component(
            "training requires the `gymnasium` feature".to_string(),
        ))
    }
}

/// Run training with a caller-owned [`RunObserver`].
///
/// The observer receives progress events, then exactly one authoritative
/// [`RunEvent::MetricsFinalized`] event on completion. An observer error aborts at its callback
/// boundary. `resume_from` follows [`run_training_resume`]. Calls are synchronous on the training
/// thread; avoid blocking work. The observer must be `'static`; use `Rc`/`Arc` to inspect captured
/// state after return.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:run_training_with_observer`).
///
/// # Errors
///
/// Returns an error if validation fails, the runtime is busy ([`OniroError::Busy`]),
/// `gymnasium` is disabled, the checkpoint cannot be loaded, the observer fails, or training or
/// artifact writing fails.
pub fn run_training_with_observer<O>(
    config: &RunConfig,
    resume_from: Option<&Path>,
    observer: O,
) -> Result<RunResult>
where
    O: RunObserver + 'static,
{
    config.validate()?;
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(
            unused_variables,
            reason = "these parameters are read only with the `gymnasium` feature"
        )
    )]
    let context = runtime::RuntimeContext::for_training(config, None, Some(Box::new(observer)))?;
    #[cfg(feature = "gymnasium")]
    {
        run::run_training_impl(config, resume_from, context).into_result()
    }
    #[cfg(not(feature = "gymnasium"))]
    {
        let _ = resume_from;
        Err(OniroError::Component(
            "training requires the `gymnasium` feature".to_string(),
        ))
    }
}

/// Resume from `<resume_from>/checkpoints/` into a new run directory. Its `meta.json` records
/// [`RunMeta::resumed_from`].
///
/// CPU Dreamer and TD-MPC2 restore weights, targets, optimizer moments, replay, and round. Resident
/// TD-MPC2 restores model weights, target Q, and optimizer moments, but starts with empty device
/// replay. SAC restores actor, critics, target, temperature, and moments; CPU replay and its step
/// count return only if bounded `replay.json` was saved. PPO and REINFORCE restore policy and
/// optimizer state, including PPO's adapted learning rate. Taxi Q-learning restores its table and
/// counters. Normalization and population state are also restored. Missing SAC replay starts empty.
///
/// On CPU, repeated resumes from one checkpoint are deterministic but differ from uninterrupted
/// training: the training RNG is deterministically reseeded, not serialized, and the environment
/// restarts from its seed rather than restoring its RNG state. The config must match checkpoint
/// shape. Requires `gymnasium`.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:run_training_resume`).
///
/// # Errors
///
/// Returns an error if validation fails, the runtime is busy ([`OniroError::Busy`]),
/// `gymnasium` is disabled, the checkpoint cannot be loaded, or training or artifact writing fails.
pub fn run_training_resume(config: &RunConfig, resume_from: impl AsRef<Path>) -> Result<RunResult> {
    config.validate()?;
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(
            unused_variables,
            reason = "these parameters are read only with the `gymnasium` feature"
        )
    )]
    let context = runtime::RuntimeContext::for_training(config, None, None)?;
    #[cfg(feature = "gymnasium")]
    {
        run::run_training_impl(config, Some(resume_from.as_ref()), context).into_result()
    }
    #[cfg(not(feature = "gymnasium"))]
    {
        let _ = resume_from;
        Err(OniroError::Component(
            "training requires the `gymnasium` feature".to_string(),
        ))
    }
}

/// Load a [`run_training`] checkpoint and evaluate `episodes` greedy real-environment episodes.
///
/// The model uses `run_dir/config.toml` and weights from `run_dir/checkpoints/`. Evaluation is
/// deterministic. Resident-GPU evaluation accepts at most 256 episodes; CPU evaluation accepts up
/// to 100,000.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:evaluate_run`).
///
/// # Errors
///
/// Returns an error if the runtime is busy ([`OniroError::Busy`]), `gymnasium` is disabled,
/// `episodes` is out of bounds, artifact verification or loading fails, or evaluation fails.
pub fn evaluate_run(run_dir: impl AsRef<Path>, episodes: usize) -> Result<EvalReport> {
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(
            unused_variables,
            reason = "these parameters are read only with the `gymnasium` feature"
        )
    )]
    let context = runtime::RuntimeContext::for_evaluation()?;
    #[cfg(feature = "gymnasium")]
    {
        run::evaluate_impl(run_dir.as_ref(), episodes, None, context).into_result()
    }
    #[cfg(not(feature = "gymnasium"))]
    {
        let _ = (run_dir, episodes);
        Err(OniroError::Component(
            "evaluation requires the `gymnasium` feature".to_string(),
        ))
    }
}

/// Evaluate a trained checkpoint under `run_dir` using an explicit environment evaluation seed.
///
/// Artifact identity and the archived evaluation configuration are verified before the seed
/// override is applied to the in-memory evaluation config. PPO, SAC, Taxi Q-learning and the
/// resident families other than DQN reset their evaluation environments from `seed + 4242`
/// (Q-learning adds the episode index), resident DQN from `seed + 9973`, the CPU TD-MPC2, Dreamer
/// and continuous REINFORCE from `seed + 7`, and discrete REINFORCE from the seed itself; the
/// report records the supplied base seed.
///
/// # Errors
///
/// Returns an error if the runtime is busy ([`OniroError::Busy`]), `gymnasium` is disabled,
/// `episodes` is out of bounds, `run_dir` artifacts fail verification or loading, or evaluation fails.
pub fn evaluate_run_with_seed(
    run_dir: impl AsRef<Path>,
    episodes: usize,
    seed: u64,
) -> Result<EvalReport> {
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(
            unused_variables,
            reason = "these parameters are read only with the `gymnasium` feature"
        )
    )]
    let context = runtime::RuntimeContext::for_evaluation()?;
    #[cfg(feature = "gymnasium")]
    {
        run::evaluate_impl(run_dir.as_ref(), episodes, Some(seed), context).into_result()
    }
    #[cfg(not(feature = "gymnasium"))]
    {
        let _ = (run_dir, episodes, seed);
        Err(OniroError::Component(
            "evaluation requires the `gymnasium` feature".to_string(),
        ))
    }
}
