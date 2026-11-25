use crate::driver::StepTrainer;
use crate::environment_metadata::{ENVS, EnvSpec};
pub(crate) use crate::environment_metadata::{EnvKind, env_spec};
use crate::ppo::PpoAlgo;
use crate::q_learning::QLearningAlgo;
use crate::reinforce::ReinforceAlgo;
use crate::run_metadata::WriteDirectory;
use crate::sac::SacAlgo;
use crate::tdmpc2::Tdmpc2Algo;
use crate::toolkit::replay::EpisodicReplayEstimate;
use crate::wedge_algo::DqnAlgo;
use crate::world_model::DreamerAlgo;
use crate::{OniroError, Result, RunConfig, Tier};
use std::path::Path;

/// Short aliases the co-located algo blocks use in their [`Caps`] support tables.
pub(crate) const DISCRETE: EnvKind = EnvKind::Discrete;
pub(crate) const CONTINUOUS: EnvKind = EnvKind::Continuous;

/// Static capabilities of an [`Algo`] family, declared once per algo and read by [`validate_algo`]
/// so configuration constraints are data-driven rather than scattered `match algo` lists. A single
/// family (e.g. `sac`) dispatches internally on the env's action space + the resolved compute tier,
/// so its `supports` enumerates the exact (action-space, tier) combinations it implements.
pub(crate) struct Caps {
    /// Exact (action-space, compute-tier) combinations this algo supports (never `Tier::Auto` here
    /// — `Auto` is a REQUEST that [`resolve_tier`] maps onto a concrete `Cpu`/`Gpu` before lookup).
    pub supports: &'static [(EnvKind, Tier)],
    /// Exact action-space/compute-tier cells on which `[train] pixel = n` is supported. Pixel
    /// capability is not family-wide and cannot be represented by a tier alone: current pixel
    /// encoders are all discrete (`reinforce`/`dqn` on GPU; `tdmpc2`/`dreamer` on CPU), even when
    /// the same family also supports continuous state observations on that tier. Empty means no
    /// pixel encoder. [`check_combination`] validates the complete resolved cell.
    pub pixel_supports: &'static [(EnvKind, Tier)],
    /// Whether this family's CPU collection routes EVERY sample it trains on through the
    /// `Lanes` substrate — which is what host-side normalization (`[train] normalize_obs` /
    /// `normalize_reward`) attaches to. Declared per family for the same reason
    /// [`Caps::pixel_supports`] is: [`check_combination`] then refuses an unsupported request loudly
    /// instead of a trainer silently collecting un-normalized data with the flag set.
    pub normalizes: Normalizes,
    /// Exact action-space/compute-tier cells whose managed collection honours
    /// `[smoothing] measure = true`. A family's tap exists or it does not on a given
    /// tier, so like [`Caps::pixel_supports`] this is a cell list, checked against the RESOLVED
    /// tier by [`validate_algo`]. Empty means every request is refused.
    pub measures: &'static [(EnvKind, Tier)],
}

/// How much of a family's CPU collection the [`crate::toolkit::lanes::Lanes`] substrate carries,
/// and therefore whether `[train] normalize_*` can be honoured for it.
///
/// This is not a statement about effort left to do: the two `No` families step envs outside the
/// substrate BY DESIGN (see the model-based single-env
/// dispatch is byte-pinned by `tests/model_based_golden.rs`), so their un-normalized samples would
/// land in the SAME replay as the normalized ones and train the world model on two different
/// observation scales. Refusing is the correct answer, not a placeholder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Normalizes {
    /// Never — carrying the reason, which is printed in the refusal.
    No(&'static str),
    /// Only with `[run] num_envs > 1`: at `num_envs <= 1` this family collects from ONE persistent
    /// env instead of the lane pool (REINFORCE's single-env episodic loop).
    Vectorized,
    /// At every `[run] num_envs`, including 1 (PPO / SAC drive their pool through the substrate
    /// even at width 1).
    Always,
}

/// Static BROWSER-surface capabilities of an [`Algo`] family: which action spaces its CPU browser
/// `step_trainer` actually accepts, which resident (WebGPU-browser) cells exist, and the default
/// picker knobs each browser seeds. Declared once per family — co-located with the trainer exactly
/// like [`Caps`] — and surfaced through [`AlgoInfo`] / [`resident_browser_entries`] so both browser
/// backends, their URL validation, and the Python metadata read ONE typed source instead of
/// hand-maintained mirrors. The declarations are checked by
/// `tests/capability_matrix.rs`, which builds a stepper per declared kind and asserts every
/// undeclared kind is refused.
///
/// [`AlgoInfo`]: super::view::AlgoInfo
/// [`resident_browser_entries`]: super::view::resident_browser_entries
pub(crate) struct BrowserCaps {
    /// Action spaces this family's browser `step_trainer` override actually accepts — a strict
    /// SUBSET of the native [`Caps::supports`] spaces, because a merged family may ship a browser
    /// stepper for only one half (`reinforce`/`ppo` discrete-only, `sac` continuous-only). Empty =
    /// the family ships no CPU browser stepper at all (`dqn`).
    pub cpu_spaces: &'static [EnvKind],
    /// Default iteration budget the CPU browser picker seeds (0 when `cpu_spaces` is empty).
    pub cpu_default_iterations: usize,
    /// Default collection width the CPU browser picker seeds (0 when `cpu_spaces` is empty).
    pub cpu_default_num_envs: usize,
    /// Widest `[run] num_envs` this family's CPU stepper trains as the managed run of the same
    /// config does; `build_step_trainer` refuses a wider one. 1 for a single-env stepper, 0 when
    /// `cpu_spaces` is empty.
    pub cpu_max_num_envs: usize,
    /// Default iteration budget the resident (WebGPU) browser picker seeds (0 when
    /// `resident_cells` is empty).
    pub resident_default_iterations: usize,
    /// The exact resident-browser cells as `(env name, default lane count)`: every env whose async
    /// `*_browser` resident variant is parity-locked to its native trainer and offered by the GPU
    /// browser, in canonical picker order. A strict SUBSET of the family's native `(kind, Gpu)`
    /// support — a native resident combination without a proven browser variant (continuous
    /// resident Dreamer, continuous resident PPO on MountainCarContinuous) is deliberately absent.
    pub resident_cells: &'static [(&'static str, usize)],
    /// The CPU browser's recipe: `(env name, TOML overlay)` pairs layered over the picker's
    /// `[run]`/`[train]` sections, where `"*"` covers every env without its own entry and an env
    /// with neither trains the library defaults. Read through [`browser_recipe`].
    ///
    /// [`browser_recipe`]: super::view::browser_recipe
    pub cpu_recipes: &'static [(&'static str, &'static str)],
    /// The resident browser's recipe per `resident_cells` env, mapped to the family's resident
    /// config by `resident_browser_config` (`wedge`); same shape as `cpu_recipes`.
    pub resident_recipes: &'static [(&'static str, &'static str)],
}

impl BrowserCaps {
    /// No browser presence at all — the trait default, so a future family stays OUT of both
    /// browser pickers (fail closed) until it explicitly declares its browser surface.
    pub const NONE: Self = Self {
        cpu_spaces: &[],
        cpu_default_iterations: 0,
        cpu_default_num_envs: 0,
        cpu_max_num_envs: 0,
        resident_default_iterations: 0,
        resident_cells: &[],
        cpu_recipes: &[],
        resident_recipes: &[],
    };
}

/// The uniform result of training: metric events for `metrics.jsonl`, the checkpoint filenames
/// written, and the final reported metric (surfaced in `meta.json`).
pub(crate) struct TrainOutcome {
    pub events: Vec<crate::MetricEvent>,
    pub checkpoints: Vec<String>,
    pub final_metric: f64,
}

/// The record every CPU trainer's `run_*` entry point returns.
impl From<crate::FamilyRun> for TrainOutcome {
    fn from(run: crate::FamilyRun) -> Self {
        Self {
            events: run.events,
            checkpoints: run.checkpoints,
            final_metric: run.final_metric,
        }
    }
}

/// Whether a run hosts an in-run population; owned by the progress seam that
/// enforces it, re-exported here beside [`Algo::hosts_population`].
pub(crate) use crate::toolkit::progress::PopulationHosting;

/// A training algorithm the orchestrator can drive. Implementations map a [`RunConfig`] onto their
/// typed trainer config internally, so the dispatch stays algo-agnostic. Object-safe: the registry
/// holds `&'static dyn Algo`.
pub(crate) trait Algo: Sync {
    /// The `[train] algo` string this algo answers to (unique across the registry).
    fn name(&self) -> &'static str;
    /// Static capabilities (drive [`validate_algo`]).
    fn caps(&self) -> Caps;
    /// Optional task allowlist for families whose learner contract is task-specific. `None`
    /// preserves the unrestricted environment behavior of existing families.
    fn allowed_environments(&self) -> Option<&'static [&'static str]> {
        None
    }
    /// Whether the family requires exactly one collection lane. Default: unrestricted.
    fn requires_single_env(&self) -> bool {
        false
    }
    /// The algorithm's config `[section](s)` as `(toml-section-name, JSON Schema)` pairs, co-located
    /// with the `Algo` impl so each family OWNS its config surface. Aggregated by
    /// [`all_config_schemas`] (→ [`crate::config_schemas`]) into the machine-readable config surface
    /// a front-end renders + validates against. Default: none — an explicit empty claim for a
    /// future family that has not declared its section yet (every registered family currently
    /// overrides this). Multi-section families (tdmpc2, dreamer) return one pair per section.
    fn config_schema(&self) -> Vec<(&'static str, serde_json::Value)> {
        Vec::new()
    }
    /// The primary family config section consumed for one action kind. `None` means the family
    /// has no action-kind-specific section for that face; only `[run]`/`[train]` apply. Auxiliary
    /// sections such as Dreamer's `[world_model]` remain owned by [`Self::config_schema`] but are
    /// not returned here.
    fn config_section_for(&self, _kind: EnvKind) -> Option<&'static str> {
        None
    }
    /// The dotted config keys a managed run of this algorithm on a `kind` env at `tier` accepts as
    /// live updates at iteration boundaries ([`crate::RunObserver::config_updates`]): numeric,
    /// outside the resume identity, and re-read by the trainer through
    /// `toolkit::progress::take_live_update`.
    /// Default: none.
    fn live_config_keys(&self, _kind: EnvKind, _tier: Tier) -> &'static [&'static str] {
        &[]
    }
    /// Whether a managed run of this algorithm on a `kind` env at `tier` hosts an in-run
    /// population ([`crate::RunObserver::population`]). Default: no.
    fn hosts_population(&self, _kind: EnvKind, _tier: Tier) -> PopulationHosting {
        PopulationHosting::No
    }
    /// Train using the managed claim's retained checkpoint directory. Resume reads come from
    /// the already verified private snapshot; no implementation may reopen an ambient output path.
    fn train(
        &self,
        config: &RunConfig,
        write_directory: &WriteDirectory,
        resume: Option<&Path>,
    ) -> Result<TrainOutcome>;
    /// The cold-start episodic-data estimate of a run of `config` ([`crate::estimate_resources`]):
    /// the replay the family's own validation admits plus the in-progress lane buffers it
    /// excludes, after the same pre-training checks the run applies, in the run's order.
    ///
    /// `Ok(None)` means the resolved cell retains no `Vec<EpisodeData>` replay. That is the default:
    /// the on-policy families keep no replay, SAC's transition ring and the GPU-resident device
    /// rings are not episodic replay. Dreamer and TD-MPC2 override it for their CPU cells.
    fn episodic_replay_estimate(
        &self,
        _config: &RunConfig,
    ) -> Result<Option<EpisodicReplayEstimate>> {
        Ok(None)
    }
    /// Evaluate a checkpoint under `ckpt_dir`, returning per-episode greedy returns.
    ///
    /// When `measurement_events` is `Some`, the evaluation measures its executed actions; a cell
    /// with an evaluation tap pushes exactly one `action.smoothness` event covering every episode,
    /// and a cell without one pushes nothing. A tap that accounts episodes follows it with an
    /// `action.smoothness.episode_count` event (the resident prefix check consumes it) and one
    /// `action.smoothness.episode` event per returned episode, in the returns' order: the
    /// alignment `evaluate_run` checks (`toolkit::smoothness::split_evaluation_events`).
    /// `None` is the unmeasured path and must stay byte-identical.
    fn eval(
        &self,
        config: &RunConfig,
        ckpt_dir: &Path,
        episodes: usize,
        measurement_events: Option<&mut Vec<crate::MetricEvent>>,
    ) -> Result<Vec<f32>>;
    /// Hidden width the CPU/GPU backend advisory keys on for this algo (0 = a thin policy the
    /// advisory ignores). Model-based algos override with their world-model / latent width.
    fn advisory_hidden(&self, _config: &RunConfig) -> usize {
        0
    }
    /// Build a step-at-a-time trainer for browser/front-end use. Default: this algo is not yet
    /// web-enabled. Overridden per-algo (co-located in the trainer file) as they gain web support.
    fn step_trainer(&self, _config: &RunConfig) -> Result<Box<dyn StepTrainer>> {
        Err(OniroError::InvalidConfig(format!(
            "algorithm {:?} is not yet available in the browser",
            self.name()
        )))
    }
    /// Build a CPU browser trainer with a validated exported actor warm-started into its learner.
    /// Default: the family has no actor warm-start seam.
    fn step_trainer_with_policy(
        &self,
        _config: &RunConfig,
        _policy_weights: &[u8],
    ) -> Result<Box<dyn StepTrainer>> {
        Err(OniroError::InvalidConfig(format!(
            "algorithm {:?} does not support policy warm-start",
            self.name()
        )))
    }
    /// This family's browser-surface capabilities (CPU stepper action spaces, resident-browser
    /// cells, per-tier picker defaults). Default: no browser presence — override next to the
    /// `step_trainer` / resident trainers as a family gains browser support. `web_enabled` in the
    /// public [`AlgoInfo`] is DERIVED from `cpu_spaces` being non-empty, so the advertisement and
    /// the action-space restriction can never drift apart.
    ///
    /// [`AlgoInfo`]: super::view::AlgoInfo
    fn browser_caps(&self) -> BrowserCaps {
        BrowserCaps::NONE
    }
    /// Whether this family implements phase timing AND observation-export suppression for the
    /// named resident-browser environment. Default false keeps new resident cells closed until
    /// both parts of the measurement contract are implemented.
    fn resident_browser_phase_timing_supported(&self, _env: &str) -> bool {
        false
    }
}

/// Every algorithm family, sorted by name. Lookups and listings read this table, so every binary
/// that links the registry contains every family, and listings follow this order.
pub(super) static ALGOS: [&dyn Algo; 7] = [
    &DqnAlgo,
    &DreamerAlgo,
    &PpoAlgo,
    &QLearningAlgo,
    &ReinforceAlgo,
    &SacAlgo,
    &Tdmpc2Algo,
];

/// Look up the registered [`Algo`] for a `[train] algo` string.
#[must_use]
pub(crate) fn find_algo(name: &str) -> Option<&'static dyn Algo> {
    ALGOS.iter().copied().find(|algo| algo.name() == name)
}

/// Every registered algo's config `[section](s)`, each family's [`Algo::config_schema`]
/// flat-mapped and sorted by section name. Backs the public [`crate::config_schemas`].
#[must_use]
pub(crate) fn all_config_schemas() -> Vec<(&'static str, serde_json::Value)> {
    let mut schemas: Vec<(&'static str, serde_json::Value)> =
        ALGOS.iter().flat_map(|algo| algo.config_schema()).collect();
    schemas.sort_by_key(|(name, _)| *name);
    schemas
}

/// All registered algo names, sorted — for error messages.
#[must_use]
pub(crate) fn algo_names() -> Vec<&'static str> {
    ALGOS.iter().map(|algo| algo.name()).collect()
}

#[must_use]
fn unknown_algo(algo: &str) -> OniroError {
    OniroError::InvalidConfig(format!(
        "unknown train.algo {algo:?} (registered: {:?})",
        algo_names()
    ))
}

// ---- Environment table: a parallel single-row-per-env registry of static env metadata. --------

/// Check whether a Cargo feature is compiled in, so validation can reject combinations that
/// require an unavailable feature (for example, a GPU-tier run without `wedge`) before training.
#[must_use]
fn feature_compiled(feature: &str) -> bool {
    /// Capabilities and their compile-time availability. Add a row for each feature-dependent
    /// capability.
    const GATED: &[(&str, bool)] = &[("wedge", cfg!(feature = "wedge"))];
    GATED
        .iter()
        .find(|(name, _)| *name == feature)
        .is_none_or(|(_, compiled)| *compiled)
}

/// Refuse a concrete backend tier that this binary cannot dispatch.
///
/// Kept separate from static family/environment compatibility so managed evaluation can refuse an
/// already-committed backend this build cannot dispatch. The refusal is an admission
/// (`InvalidConfig`) error raised before any backend loader runs, not a trainer phase.
pub(crate) fn validate_compiled_tier(algo: &str, tier: Tier) -> Result<()> {
    if tier == Tier::Gpu && !feature_compiled("wedge") {
        return Err(OniroError::InvalidConfig(format!(
            "algo {algo:?} needs the \"wedge\" cargo feature, which this build does not include"
        )));
    }
    Ok(())
}

#[must_use]
pub(super) fn tier_compiled(tier: Tier) -> bool {
    match tier {
        Tier::Cpu => true,
        Tier::Gpu => feature_compiled("wedge"),
        Tier::Auto => false,
    }
}

/// The `(action space, concrete tier)` cell a family's `train`/`eval` dispatches on: the run's
/// already-validated `[train] env` and its requested tier resolved against the family's `caps`.
#[must_use]
pub(crate) fn resolved_cell(config: &RunConfig, caps: &Caps) -> (EnvKind, Tier) {
    let spec = env_spec(&config.train.env)
        .expect("environment was resolved during run configuration validation");
    (
        spec.kind,
        resolve_tier(config.run.tier, caps, spec, config.train.pixel),
    )
}

/// Resolve a REQUESTED tier (from `[run] tier`) to a concrete `Cpu`/`Gpu` for a given algo + env.
///
/// `Auto` prefers `Gpu` when the algo supports `(kind, Gpu)`, the `wedge` trainers are compiled,
/// the env is resident-capable for the requested observation (`pixel_render` for a pixel run, else
/// `resident_state`), AND — for a pixel run — the algo actually HAS a pixel encoder on the `Gpu`
/// `(kind, tier)` cell ([`Caps::pixel_supports`]); otherwise `Cpu` (falling back to whichever tier the algo actually
/// supports for that kind — so an algo that ONLY supports `Gpu`, e.g. `dqn`, resolves to `Gpu`
/// even without the feature, letting validation then name the missing `wedge` feature rather than
/// emit a misleading tier error). An explicit `Cpu`/`Gpu` request is honoured
/// verbatim (validation then checks it is actually supported).
#[must_use]
pub(crate) fn resolve_tier(
    requested: Tier,
    caps: &Caps,
    spec: &EnvSpec,
    pixel: Option<usize>,
) -> Tier {
    match requested {
        Tier::Cpu => Tier::Cpu,
        Tier::Gpu => Tier::Gpu,
        Tier::Auto => {
            // Pixel support is an exact kind/tier cell (see `Caps::pixel_supports`), so `Auto` must consult it:
            // `tdmpc2`/`dreamer` implement pixels ONLY on the CPU path while still supporting
            // `(kind, Gpu)` for state obs, so resolving a pixel request to `Gpu` merely because the
            // resident state trainer exists would make `check_combination` reject a run the compiled
            // CPU pixel trainer serves fine — and make `can_run` report a runnable cell as invalid,
            // flipping on the `wedge` feature flag.
            let gpu_ok = caps.supports.contains(&(spec.kind, Tier::Gpu))
                && feature_compiled("wedge")
                && if pixel.is_some() {
                    spec.pixel_render && caps.pixel_supports.contains(&(spec.kind, Tier::Gpu))
                } else {
                    spec.resident_state
                };
            let cpu_ok = caps.supports.contains(&(spec.kind, Tier::Cpu));
            if gpu_ok {
                Tier::Gpu
            } else if cpu_ok {
                Tier::Cpu
            } else {
                // No CPU support for this kind (e.g. `dqn`, `Gpu`-only): resolve `Gpu` so validation
                // surfaces the wedge / resident-state hint rather than a tier-mismatch error.
                Tier::Gpu
            }
        }
    }
}

/// All env names, sorted — for error messages.
#[must_use]
fn env_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = ENVS.iter().map(|spec| spec.name).collect();
    names.sort_unstable();
    names
}

/// Validate the algo/env/pixel triple against registered capabilities. Unknown algo or
/// env, an env-kind mismatch (e.g. a continuous algo on a discrete env), or `[train] pixel` on an
/// algo/env that does not support it all fail loudly here, before any filesystem work.
pub(crate) fn validate_algo(config: &RunConfig) -> Result<()> {
    let requested_tier = config.run.tier;
    let algo = &config.train.algo;
    let algo_impl = find_algo(algo).ok_or_else(|| unknown_algo(algo))?;
    let caps = algo_impl.caps();

    let env = &config.train.env;
    let spec = env_spec(env).ok_or_else(|| {
        OniroError::InvalidConfig(format!(
            "unknown train.env {env:?} (supported: {:?})",
            env_names()
        ))
    })?;
    if let Some(allowed) = algo_impl.allowed_environments()
        && !allowed.contains(&env.as_str())
    {
        return Err(OniroError::InvalidConfig(format!(
            "algo {algo:?} supports only environments {allowed:?}, got {env:?}"
        )));
    }

    // The KL-targeted learning rate and the learner schedules are CPU learner rules; fail closed
    // rather than let a resident run ignore them. Checked first, like the normalization check, so
    // every build names this fix.
    let cpu_only_rule = match algo.as_str() {
        "ppo" => config.ppo.cpu_only_rule(),
        "sac" => (!config.sac.lr_schedule().is_constant()).then_some("the sac.lr_* schedule"),
        _ => None,
    };
    if let Some(rule) = cpu_only_rule {
        let tier = resolve_tier(requested_tier, &caps, spec, config.train.pixel);
        if tier != Tier::Cpu {
            return Err(OniroError::InvalidConfig(format!(
                "{rule} is a CPU-tier learner rule but this run resolved to tier {tier:?} — \
                 set `[run] tier = \"cpu\"` or omit it"
            )));
        }
    }
    let normalize = config.train.normalize_obs || config.train.normalize_reward;
    check_combination(
        algo,
        env,
        &caps,
        spec,
        requested_tier,
        config.train.pixel,
        normalize,
    )?;
    // The `[run] num_envs`-dependent half of the normalization check. It lives HERE rather than in
    // `check_combination` because `can_run` — a picker over (algo × env × pixel) CELLS — has no
    // `num_envs` to answer for: how many lanes a run uses is a property of the run, not of the
    // combination.
    if normalize && caps.normalizes == Normalizes::Vectorized && config.run.num_envs <= 1 {
        return Err(OniroError::InvalidConfig(format!(
            "train.normalize_obs / train.normalize_reward need `[run] num_envs` > 1 for algo \
             {algo:?}: at num_envs = 1 this family collects from one persistent env instead of the \
             lane pool the normalization statistics live on"
        )));
    }
    if algo_impl.requires_single_env() && config.run.num_envs != 1 {
        return Err(OniroError::InvalidConfig(format!(
            "algo {algo:?} requires `[run] num_envs = 1`, got {}",
            config.run.num_envs
        )));
    }
    // Action-smoothness measurement is fail-closed on the RESOLVED cell, so an `Auto` run
    // landing on a tier without a wired tap is refused exactly like an explicit request for it.
    if config.smoothing.measure {
        let tier = resolve_tier(requested_tier, &caps, spec, config.train.pixel);
        if config.train.pixel.is_some() || !caps.measures.contains(&(spec.kind, tier)) {
            return Err(OniroError::InvalidConfig(format!(
                "smoothing.measure is not supported for algo {algo:?} on a {:?} env at tier \
                 {tier:?}{} (supported cells: {:?}, state observations only)",
                spec.kind,
                if config.train.pixel.is_some() {
                    " with pixel observations"
                } else {
                    ""
                },
                caps.measures
            )));
        }
    }
    Ok(())
}

/// Shared compatibility checks for [`validate_algo`] and [`can_run`]: environment kind,
/// resident-state vs. standard-env support, and pixel support. Keeping these checks together gives
/// both callers the same rules. `pixel` is the `[train] pixel` frame side (`None` = state).
///
/// `normalize` is `[train] normalize_obs || normalize_reward`: host-side normalization is a
/// property of the CPU collection substrate, so it constrains the RESOLVED tier, the observation
/// kind, and algorithm family (see [`Normalizes`]). It rejects unsupported combinations; the
/// wedge tier never ignores these flags.
///
/// [`can_run`]: super::view::can_run
pub(super) fn check_combination(
    algo: &str,
    env: &str,
    caps: &Caps,
    spec: &EnvSpec,
    requested_tier: Tier,
    pixel: Option<usize>,
    normalize: bool,
) -> Result<()> {
    // 1. The env's action space must be one this algo supports (across any tier).
    if !caps.supports.iter().any(|(kind, _)| *kind == spec.kind) {
        return Err(OniroError::InvalidConfig(format!(
            "algo {algo:?} does not support a {:?} env (env {env:?})",
            spec.kind
        )));
    }

    // 2. Resolve the requested tier to a concrete Cpu/Gpu, then require the (kind, tier) pair is
    //    actually implemented — e.g. rejecting `[run] tier = "cpu"` for a Gpu-only combo (dqn).
    let tier = resolve_tier(requested_tier, caps, spec, pixel);
    if !caps.supports.contains(&(spec.kind, tier)) {
        return Err(OniroError::InvalidConfig(format!(
            "algo {algo:?} does not support tier {tier:?} for a {:?} env (env {env:?})",
            spec.kind
        )));
    }

    // The flat normalization check, checked AFTER `tier` is resolved so an `Auto` run that
    // lands on the resident tier is refused with the same message an explicit `tier = "gpu"` gets.
    if normalize {
        if tier != Tier::Cpu {
            return Err(OniroError::InvalidConfig(format!(
                "train.normalize_obs / train.normalize_reward run only on the CPU tier, but this \
                 run resolved to tier {tier:?} — set `[run] tier = \"cpu\"`"
            )));
        }
        if pixel.is_some() {
            return Err(OniroError::InvalidConfig(
                "train.normalize_obs / train.normalize_reward are unavailable for pixel \
                 observations (`train.pixel`): the pixel env is an oniro composite stepped by the \
                 native lane backend, which carries no normalization layers"
                    .to_string(),
            ));
        }
        if !spec.cpu_normalization {
            return Err(OniroError::InvalidConfig(format!(
                "train.normalize_obs / train.normalize_reward are unavailable for env {env:?}: its \
                 native features use fixed scaling and have no CPU lane normalization layer"
            )));
        }
        if let Normalizes::No(why) = caps.normalizes {
            return Err(OniroError::InvalidConfig(format!(
                "train.normalize_obs / train.normalize_reward are not supported by algo {algo:?}: \
                 {why}"
            )));
        }
    }

    match tier {
        Tier::Gpu => {
            // On the NON-pixel (state) path a GPU-resident run needs a resident state env; the
            // pixel path's cell and renderer are checked below. Data-driven — no hardcoded env
            // name. The `wedge` build check comes last, after every refusal that holds on any build.
            if pixel.is_none() && !spec.resident_state {
                return Err(OniroError::InvalidConfig(if spec.pixel_render {
                    format!(
                        "algo {algo:?} is GPU-resident but {env:?} has no resident state env; its \
                         resident path is pixel-only, so set `[train] pixel`"
                    )
                } else {
                    format!(
                        "algo {algo:?} is GPU-resident but {env:?} has neither a resident state \
                         env nor a pixel renderer"
                    )
                }));
            }
        }
        Tier::Cpu => {
            // Browser availability is a separate metadata check, so native-only vector tasks can
            // train here without entering a page.
            if pixel.is_some() && !spec.cpu_pixel {
                return Err(OniroError::InvalidConfig(format!(
                    "pixel observations for env {env:?} are not available on the CPU host path"
                )));
            }
        }
        Tier::Auto => unreachable!("resolve_tier never returns Auto"),
    }

    if let Some(side) = pixel {
        if side == 0 {
            return Err(OniroError::InvalidConfig(
                "train.pixel frame side must be >= 1".to_string(),
            ));
        }
        // Pixel support is an exact action-kind/tier cell: validate the request against both parts,
        // so a continuous face cannot inherit its family's discrete pixel encoder merely because
        // both exist on the same tier. `tier` was resolved above.
        if !caps.pixel_supports.contains(&(spec.kind, tier)) {
            return Err(OniroError::InvalidConfig(
                if caps.pixel_supports.is_empty() {
                    format!("train.pixel (pixel observations) is not supported by algo {algo:?}")
                } else {
                    format!(
                        "train.pixel (pixel observations) for algo {algo:?} is only supported on \
                     tier/action-space cell(s) {:?}, not resolved cell ({:?}, {tier:?}) — choose a \
                     supported env and set `[run] tier` accordingly",
                        caps.pixel_supports, spec.kind
                    )
                },
            ));
        }
        if !spec.pixel_render {
            return Err(OniroError::InvalidConfig(format!(
                "train.pixel needs an env with a pixel renderer, but {env:?} has none"
            )));
        }
    }

    // A GPU-resident (wedge) run needs the `wedge` trainers compiled in. Checked last, so the
    // missing-feature error is given only for a combination a `wedge` build can run.
    validate_compiled_tier(algo, tier)
}
