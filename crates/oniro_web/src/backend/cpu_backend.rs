//! The CPU-tier [`PlaygroundBackend`]: drives oniro's byte-exact Flex [`oniro::StepTrainer`]s in a
//! per-frame pump. Training runs at full speed up to its per-frame wall-clock budget. A decoupled
//! greedy display pool catches up one step at a time, up to 30 steps and a separate 8 ms per-frame
//! budget; one indivisible display step can exceed that limit. The RTF slider sets the display
//! cadence. The shared [`oniro_web_ui`] trait lets CPU and GPU pages share one UI.

use super::{display, memory};
use eframe::egui;
use oniro_web_ui::{
    AlgoMeta, CuratedRun, Curve, CurveCrossing, EnvMeta, MAX_ITERATIONS, MAX_NUM_ENVS,
    MAX_SHOWN_LANES, PlaygroundBackend, PolicyMode, PretrainedPolicy, RecipeCard, RunOptions,
    RunSpec,
};
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
#[cfg(all(target_arch = "wasm32", not(test)))]
use web_sys::console;

use crate::config;
use memory::{MemoryPreflightError, WASM_MEMORY_BUDGET_BYTES};
use oniro::browser_measurement::{
    BrowserMeasurementIdentity, BrowserMeasurementStatus, BrowserMeasurementTier,
    BrowserSmoothnessReporter,
};

/// Per-frame training wall-clock budget (ms): step the trainer full-speed until this elapses, then
/// yield so the frame paints.
const TRAIN_BUDGET_MS: f32 = 8.0;
/// Per-frame wall-clock budget for catch-up in the independent CPU display pool.
pub(super) const DISPLAY_BUDGET_MS: f32 = 8.0;
/// Display-pool env-steps per second at real-time (RTF = 1×): the decoupled greedy view's cadence.
const ENV_HZ: f32 = 50.0;
pub(super) const MAX_DISPLAY_STEPS_PER_FRAME: usize = 30;

/// One exported policy in `policies/`, copied into the bundle by `index.html`.
struct ShippedPolicy {
    label: &'static str,
    algo: &'static str,
    env: &'static str,
    /// `policies/<name>.policy.json`, whose `weights` names the adjacent safetensors file.
    name: &'static str,
}

/// Policies offered as watch links; each policy manifest records its provenance.
const PRETRAINED_POLICIES: &[ShippedPolicy] = &[
    ShippedPolicy {
        label: "REINFORCE · CartPole",
        algo: "reinforce",
        env: "cartpole",
        name: "cartpole",
    },
    ShippedPolicy {
        label: "PPO · Acrobot",
        algo: "ppo",
        env: "acrobot",
        name: "acrobot",
    },
    ShippedPolicy {
        label: "SAC · Pendulum",
        algo: "sac",
        env: "pendulum",
        name: "pendulum",
    },
];

type PolicyLoadResultSlot = Rc<RefCell<Option<Result<oniro::LoadedPolicy, String>>>>;

enum PolicyLifecycle {
    Idle,
    Loading {
        result: PolicyLoadResultSlot,
        mode: PolicyMode,
        spec: RunSpec,
        options: RunOptions,
    },
    Watching {
        paused: bool,
    },
    WarmStarted,
}

/// Boundary validation for the CPU picker. `build_step_trainer` repeats the core validation, but
/// this check must happen before the browser config builder and before any state is presented as a
/// new run. `oniro::cpu_browser_combination_error` carries the family roster, the per-family
/// browser action-space restriction (`AlgoInfo::web_spaces`), and the shared structured reasons.
/// The CPU page applies only its additional environment curation here, without changing them.
/// `roster` supplies the family's widest collection.
#[must_use]
fn cpu_spec_error(spec: &RunSpec, roster: &CpuRoster) -> Option<String> {
    if let Some(error) = spec.bounds_error() {
        return Some(error);
    }
    if let Some(error) = oniro::cpu_browser_combination_error(&spec.algo, &spec.env) {
        return Some(error);
    }
    let family_max = roster
        .family(&spec.algo)
        .map_or(0, |family| family.max_num_envs);
    if spec.num_envs > family_max {
        return Some(format!(
            "envs must not exceed {family_max} for {}: its browser trainer would train a \
             different run than the managed one",
            spec.algo
        ));
    }
    if spec.env == "mountaincarcontinuous" {
        return Some("mountaincarcontinuous is not offered by the CPU browser picker".to_string());
    }
    None
}

/// One family's picker data, read from the registry.
struct CpuFamily {
    name: &'static str,
    /// Whether the CPU picker offers the family.
    offered: bool,
    default_iterations: usize,
    default_num_envs: usize,
    /// The widest collection the family's CPU stepper trains as the managed run of the same
    /// config does (registry-owned), within this page's own bound; 0 without a CPU stepper.
    max_num_envs: usize,
    /// The environments the picker offers with the family.
    envs: Vec<EnvMeta>,
}

/// The registry views the picker reads every frame. The registry is static, so the backend reads
/// it once instead of rebuilding every family's views on each repaint.
struct CpuRoster {
    families: Vec<CpuFamily>,
    /// Each environment's solved bar.
    solved: Vec<(&'static str, Option<f32>)>,
}

impl CpuRoster {
    fn new() -> Self {
        let envs = oniro::list_envs();
        let families = oniro::list_algos()
            .into_iter()
            .map(|algo| CpuFamily {
                name: algo.name,
                offered: algo.web_enabled,
                default_iterations: algo.browser_cpu_default_iterations,
                default_num_envs: algo.browser_cpu_default_num_envs,
                max_num_envs: algo.browser_cpu_max_num_envs.min(MAX_NUM_ENVS),
                // The registry helper owns native runnability, offline-only exclusions and the
                // family's narrower browser-stepper action-space contract. Keep the picker on the
                // same admission path as direct starts so a listed cell cannot fail only after
                // Train is pressed.
                envs: envs
                    .iter()
                    .filter(|env| {
                        oniro::cpu_browser_combination_error(algo.name, env.name).is_none()
                    })
                    // Keep the picker focused on distinct demos: MountainCar already represents
                    // this task with discrete actions. The continuous environment remains a
                    // core/native capability, but direct CPU browser starts are refused in
                    // `cpu_spec_error`.
                    .filter(|env| env.name != "mountaincarcontinuous")
                    .map(|env| EnvMeta {
                        name: env.name.to_string(),
                        label: env.name.to_string(),
                    })
                    .collect(),
            })
            .collect();
        let solved = envs
            .iter()
            .map(|env| (env.name, env.solved_threshold))
            .collect();
        Self { families, solved }
    }

    /// The family's picker data; `None` for an unknown family.
    fn family(&self, name: &str) -> Option<&CpuFamily> {
        self.families.iter().find(|family| family.name == name)
    }
}

/// Watch links to the shipped policies. `index.html` copies `policies/` beside the page; the URL
/// contract needs a root-relative path, so the links resolve against the page's directory
/// (`/oniro/` on Pages).
#[must_use]
fn pretrained_policy_links() -> Vec<PretrainedPolicy> {
    #[cfg(target_arch = "wasm32")]
    let base = web_sys::window()
        .and_then(|window| window.location().pathname().ok())
        .and_then(|path| path.rsplit_once('/').map(|(dir, _)| format!("{dir}/")))
        .unwrap_or_else(|| "/".into());
    #[cfg(not(target_arch = "wasm32"))]
    let base = String::from("/");
    PRETRAINED_POLICIES
        .iter()
        .map(|policy| PretrainedPolicy {
            label: policy.label.into(),
            algo: policy.algo.into(),
            env: policy.env.into(),
            manifest_url: format!("{base}policies/{}.policy.json", policy.name),
        })
        .collect()
}

pub struct CpuBackend {
    /// The browser's WebGPU probe result — informational only (the CPU tier always trains on Flex;
    /// the device is never used for compute here). Carries the adapter identity so this page can name
    /// the WebGPU device the GPU page would use, and warn when it is a software adapter.
    webgpu: Option<oniro::WebGpuCapability>,
    /// Optional result slot driven by the entrypoint's detached read-only adapter probe.
    webgpu_probe: Option<Rc<RefCell<Option<oniro::WebGpuCapability>>>>,
    trainer: Option<Box<dyn oniro::StepTrainer>>,
    /// The env the live trainer was built with (for `scene_from_obs`); `""` before the first run.
    render_env: String,
    /// The plotted score: the live trainer's [`oniro::StepTrainer::episode_returns`], the mean
    /// return of real episodes, which the shared UI compares against the env's solved bar.
    curve: Curve,
    /// The learning update each `curve` point landed on (one update can add several points).
    curve_iterations: Vec<usize>,
    /// Learning updates the live trainer has completed (the curve can have fewer points).
    iterations: usize,
    display_obs: Vec<Vec<f32>>,
    /// Actively stepping (false while paused).
    training: bool,
    done: bool,
    error: Option<String>,
    /// Fractional env-step carry for the real-time display pump.
    display_accum: f32,
    last_tick: Option<web_time::Instant>,
    /// Frames where training stopped at [`TRAIN_BUDGET_MS`] before the trainer finished. Report
    /// one total at the end of the run instead of logging every frame.
    budget_capped_frames: usize,
    /// override for [`WASM_MEMORY_BUDGET_BYTES`]. `None` in production — the shipped page
    /// always uses the documented default; the tests inject a small budget so the boundary can be
    /// crossed without asking for real gigabytes.
    memory_budget: Option<u64>,
    smoothness_reporter: Option<BrowserSmoothnessReporter>,
    /// Episode and mean returns of the live trainer a smoothness run has already checked.
    checked_returns: (usize, usize),
    next_measurement_run_id: Option<u64>,
    policy_lifecycle: PolicyLifecycle,
    policy_provenance: Option<RecipeCard>,
    /// Registry views the picker reads every frame, built once.
    roster: CpuRoster,
    /// Watch links to the shipped policies, resolved once against the page URL.
    pretrained: Vec<PretrainedPolicy>,
}

impl CpuBackend {
    pub fn new(webgpu: Option<oniro::WebGpuCapability>) -> Self {
        Self::new_with_budget(webgpu, None)
    }

    fn new_with_budget(
        webgpu: Option<oniro::WebGpuCapability>,
        memory_budget: Option<u64>,
    ) -> Self {
        Self {
            webgpu,
            webgpu_probe: None,
            trainer: None,
            render_env: String::new(),
            curve: Curve::new(),
            curve_iterations: Vec::new(),
            iterations: 0,
            display_obs: Vec::new(),
            training: false,
            done: false,
            error: None,
            display_accum: 0.0,
            last_tick: None,
            budget_capped_frames: 0,
            memory_budget,
            smoothness_reporter: None,
            checked_returns: (0, 0),
            next_measurement_run_id: Some(1),
            policy_lifecycle: PolicyLifecycle::Idle,
            policy_provenance: None,
            roster: CpuRoster::new(),
            pretrained: pretrained_policy_links(),
        }
    }

    pub(crate) fn new_with_probe(
        webgpu_probe: Rc<RefCell<Option<oniro::WebGpuCapability>>>,
    ) -> Self {
        let mut backend = Self::new(None);
        backend.webgpu_probe = Some(webgpu_probe);
        backend
    }

    /// Refuse a run whose whole estimated session peak cannot fit, BEFORE
    /// `oniro::build_step_trainer` builds an environment, a model, a replay store or a prefill.
    /// `Some(message)` refuses; `None` admits and has already reported the estimate.
    #[must_use]
    fn memory_preflight_error(
        &self,
        config: &oniro::RunConfig,
        spec: &RunSpec,
        smoothness: bool,
    ) -> Option<String> {
        let Some(env_shape) = memory::env_dimensions(&spec.env) else {
            return Some(MemoryPreflightError::UnknownEnvironment(spec.env.clone()).to_string());
        };
        let estimate = if smoothness {
            memory::memory_preflight_with_smoothness(
                config,
                env_shape.kind,
                env_shape.dimensions,
                spec.shown_lanes,
                self.memory_budget,
                true,
            )
        } else {
            memory::memory_preflight(
                config,
                env_shape.kind,
                env_shape.dimensions,
                spec.shown_lanes,
                self.memory_budget,
            )
        };
        match estimate {
            // Telemetry: one line per `start`, mirroring the GPU page's admitted-preflight signal.
            // Every field is a config-derived total, so nothing here grows with run length.
            Ok(estimate) => {
                log::info!(target: "oniro_web::backend",
                    "memory preflight admitted: algo={} env={} replay_bytes={} model_bytes={} \
                     lane_bytes={} planner_table_bytes={} ui_bytes={} retained_bytes={} \
                     transient_peak_bytes={} estimated_peak_bytes={} reserve_bytes={} \
                     required_bytes={} largest_allocation_bytes={} budget_bytes={}",
                    spec.algo,
                    spec.env,
                    estimate.replay_bytes,
                    estimate.model_bytes,
                    estimate.lane_bytes,
                    estimate.planner_table_bytes,
                    estimate.ui_bytes,
                    estimate.retained_bytes,
                    estimate.transient_peak_bytes,
                    estimate.estimated_peak_bytes,
                    estimate.reserve_bytes,
                    estimate.required_bytes,
                    estimate.largest_allocation_bytes,
                    self.memory_budget.unwrap_or(WASM_MEMORY_BUDGET_BYTES),
                );
                None
            }
            Err(error) => Some(format!("{}: {error}", spec.algo)),
        }
    }

    /// Terminalize a live CPU run after its trainer has failed. The shared UI calls `tick` every
    /// frame even after errors, so dropping the trainer here is what guarantees one failure cannot
    /// trigger repeated environment or model work through the stepper.
    fn fail_run(&mut self, error: impl fmt::Display) {
        // the ONE terminal-failure path of this backend — the per-frame stepper error and
        // the display-contract violation both arrive here — so it is also the one failure signal.
        log::warn!(target: "oniro_web::backend",
            "run failed: iterations={} budget_capped_frames={} error={error}",
            self.iterations,
            self.budget_capped_frames
        );
        self.trainer = None;
        self.finish_smoothness(BrowserMeasurementStatus::Failed);
        self.training = false;
        self.done = false;
        self.error = Some(error.to_string());
        self.display_obs.clear();
        self.display_accum = 0.0;
        self.last_tick = None;
    }

    fn finish_smoothness(&mut self, status: BrowserMeasurementStatus) {
        if let Some(record) = self.finish_smoothness_record(status) {
            emit_console_json(&record);
        }
    }

    fn finish_smoothness_record(&mut self, status: BrowserMeasurementStatus) -> Option<String> {
        let mut reporter = self.smoothness_reporter.take()?;
        match reporter.finish(status) {
            Ok(record) => Some(record),
            Err(error) => {
                log::warn!(target: "oniro_web::backend", "browser smoothness finalization failed: {error}");
                None
            }
        }
    }

    fn record_smoothness(&mut self, event: oniro::MetricEvent) -> Result<Option<String>, String> {
        let Some(reporter) = self.smoothness_reporter.as_mut() else {
            return Ok(None);
        };
        let record = reporter
            .record_interval(event)
            .map_err(|error| error.to_string())?;
        Ok(Some(record))
    }

    fn reset_for_start(&mut self) {
        self.curve.clear();
        self.curve_iterations.clear();
        self.checked_returns = (0, 0);
        self.display_obs.clear();
        self.display_accum = 0.0;
        self.last_tick = None;
        self.error = None;
        self.done = false;
        self.trainer = None;
        self.training = false;
        self.budget_capped_frames = 0;
        self.iterations = 0;
        self.render_env.clear();
        self.policy_lifecycle = PolicyLifecycle::Idle;
        self.policy_provenance = None;
    }

    fn poll_policy_load(&mut self, ctx: &egui::Context) {
        let PolicyLifecycle::Loading {
            result: slot,
            mode,
            spec,
            options,
        } = &self.policy_lifecycle
        else {
            return;
        };
        let (slot, mode, spec, options) = (slot.clone(), *mode, spec.clone(), *options);
        let result = slot.borrow_mut().take();
        let Some(result) = result else {
            ctx.request_repaint();
            return;
        };
        self.policy_lifecycle = PolicyLifecycle::Idle;
        let policy = match result {
            Ok(policy) => policy,
            Err(error) => {
                self.refuse_run(&spec, error);
                return;
            }
        };
        self.start_with_policy(&spec, options, mode, policy);
    }

    fn start_with_policy(
        &mut self,
        spec: &RunSpec,
        options: RunOptions,
        mode: PolicyMode,
        policy: oniro::LoadedPolicy,
    ) {
        if let Some(error) = cpu_spec_error(spec, &self.roster) {
            self.refuse_run(spec, error);
            return;
        }
        let mut config = match config::build_run_config(
            &spec.algo,
            &spec.env,
            spec.seed,
            spec.iterations,
            spec.num_envs,
        ) {
            Ok(config) => config,
            Err(error) => {
                self.refuse_run(spec, error);
                return;
            }
        };
        config.smoothing.measure = options.smoothness && mode == PolicyMode::WarmStart;
        if mode == PolicyMode::WarmStart
            && let Some(error) = self.memory_preflight_error(
                &config,
                spec,
                options.smoothness && mode == PolicyMode::WarmStart,
            )
        {
            self.refuse_run(spec, error);
            return;
        }
        let provenance = policy.provenance();
        let mut lines = vec![
            format!(
                "Family: {} · environment: {}",
                policy.family(),
                policy.env_id()
            ),
            format!(
                "Actor: {} inputs, {} hidden, {} outputs",
                policy.input_width(),
                policy.hidden_width(),
                policy.output_width()
            ),
        ];
        if let Some(commit) = &provenance.oniro_commit {
            lines.push(format!("Oniro commit: {commit}"));
        }
        if let Some(commit) = &provenance.gymnasium_commit {
            lines.push(format!("Gymnasium-RS commit: {commit}"));
        }
        if let Some(digest) = &provenance.report_sha256 {
            lines.push(format!("Evaluation report SHA-256: {digest}"));
        }
        let policy_card = RecipeCard {
            title: "Loaded policy provenance".into(),
            lines,
        };
        let (next_lifecycle, built) = match mode {
            PolicyMode::Watch => (
                PolicyLifecycle::Watching { paused: false },
                oniro::build_policy_watcher(&config, policy),
            ),
            PolicyMode::WarmStart => (
                PolicyLifecycle::WarmStarted,
                oniro::build_step_trainer_with_policy(&config, &policy),
            ),
        };
        match built {
            Ok(trainer) => {
                self.reset_for_start();
                self.trainer = Some(trainer);
                self.render_env.clone_from(&spec.env);
                self.training = mode == PolicyMode::WarmStart;
                self.policy_lifecycle = next_lifecycle;
                self.policy_provenance = Some(policy_card);
                if mode == PolicyMode::Watch {
                    log::info!(target: "oniro_web::backend", "policy watch started: algo={} env={}", spec.algo, spec.env);
                }
            }
            Err(error) => self.refuse_run(spec, error),
        }
    }

    fn refuse_run(&mut self, spec: &RunSpec, error: impl fmt::Display) {
        log::warn!(target: "oniro_web::backend",
            "run refused: algo={} env={} reason={error}",
            spec.algo,
            spec.env
        );
        self.error = Some(error.to_string());
    }
}

fn emit_console_json(record: &str) {
    #[cfg(all(target_arch = "wasm32", not(test)))]
    console::log_1(&wasm_bindgen::JsValue::from_str(record));
    #[cfg(all(test, target_arch = "wasm32"))]
    TEST_CONSOLE_JSON_RECORDS.with(|records| records.borrow_mut().push(record.to_string()));
    #[cfg(not(target_arch = "wasm32"))]
    let _ = record;
}

#[cfg(all(test, target_arch = "wasm32"))]
thread_local! {
    static TEST_CONSOLE_JSON_RECORDS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

impl PlaygroundBackend for CpuBackend {
    fn tier(&self) -> &'static str {
        // Training is always Flex. Capability is named only as secondary information.
        if self.webgpu.is_some() {
            "CPU · WebGPU available"
        } else {
            "CPU · WASM"
        }
    }

    fn intro(&self) -> &'static str {
        "Train an agent on your CPU."
    }

    fn recipe_card(&self, algo: &str, env: &str) -> RecipeCard {
        let recipe = oniro::browser_recipe(algo, env, oniro::BrowserPage::Cpu);
        RecipeCard::from_recipe(recipe)
    }

    fn try_these(&self) -> Vec<CuratedRun> {
        // These presets come from measured runs.
        [
            ("PPO · CartPole", "ppo", "cartpole", 300),
            ("PPO · Acrobot", "ppo", "acrobot", 300),
            ("SAC · Pendulum", "sac", "pendulum", 5000),
        ]
        .into_iter()
        .map(|(label, algo, env, iterations)| CuratedRun {
            label: label.into(),
            algo: algo.into(),
            env: env.into(),
            seed: 0,
            iterations,
        })
        .collect()
    }

    fn pretrained_policies(&self) -> Vec<PretrainedPolicy> {
        self.pretrained.clone()
    }

    fn navigate_to(&self, url: &str) {
        #[cfg(target_arch = "wasm32")]
        if let Some(window) = web_sys::window()
            && let Err(error) = window.location().set_href(url)
        {
            log::error!(target: "oniro_web::backend", "could not open curated run URL: {error:?}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = url;
    }

    fn device_label(&self) -> Option<String> {
        // The WebGPU adapter the browser exposes (unused for compute here — this page is Flex).
        // Shown so the software-vs-hardware state is visible on BOTH pages.
        self.webgpu.as_ref().map(|r| r.adapter_name.clone())
    }

    fn warning(&self) -> Option<String> {
        // Heads-up mirrored onto the CPU page: if the browser's WebGPU is a SOFTWARE adapter, the
        // WebGPU page would also run on the CPU. This page is unaffected (always Flex).
        let r = self.webgpu.as_ref()?;
        r.is_software.then(|| {
            format!(
                "⚠ The WebGPU demo would use a software adapter ({}). \
                 Enable hardware acceleration for GPU training.",
                r.adapter_name
            )
        })
    }

    fn algos(&self) -> Vec<AlgoMeta> {
        self.roster
            .families
            .iter()
            .filter(|family| family.offered)
            .map(|family| AlgoMeta {
                name: family.name.to_string(),
                label: family.name.to_string(),
            })
            .collect()
    }

    fn envs_for(&self, algo: &str) -> Vec<EnvMeta> {
        self.roster
            .family(algo)
            .map(|family| family.envs.clone())
            .unwrap_or_default()
    }

    fn default_iterations(&self, algo: &str) -> usize {
        // Registry-owned per-family default (0 for an unknown or non-CPU-browser family).
        self.roster
            .family(algo)
            .map_or(0, |family| family.default_iterations)
    }

    fn default_num_envs(&self, algo: &str) -> usize {
        // Registry-owned per-family default (0 for an unknown or non-CPU-browser family).
        self.roster
            .family(algo)
            .map_or(0, |family| family.default_num_envs)
    }

    fn max_iterations(&self) -> usize {
        MAX_ITERATIONS
    }

    fn max_num_envs(&self, algo: &str) -> usize {
        self.roster
            .family(algo)
            .map_or(0, |family| family.max_num_envs)
    }

    fn solved_threshold(&self, env: &str) -> Option<f32> {
        // Registry-owned per-env bar (shared with the GPU page — one typed source).
        self.roster
            .solved
            .iter()
            .find(|(name, _)| *name == env)
            .and_then(|(_, bar)| *bar)
    }

    fn supports_realtime_display(&self) -> bool {
        true
    }

    fn can_pause(&self) -> bool {
        true
    }

    fn supports_smoothness(&self) -> bool {
        true
    }

    fn supports_policy_loading(&self) -> bool {
        cfg!(target_arch = "wasm32")
    }

    fn start_with_options(&mut self, spec: &RunSpec, options: RunOptions) {
        // a start that replaces a live trainer IS the restart of this tier — there is no
        // separate restart entry point — so it is named before the previous trainer is dropped
        // below.
        if self.trainer.is_some() {
            log::info!(target: "oniro_web::backend",
                "run restart requested: iterations={} budget_capped_frames={}",
                self.iterations,
                self.budget_capped_frames
            );
        }
        if self.smoothness_reporter.is_some() {
            self.training = false;
            self.trainer = None;
            self.finish_smoothness(BrowserMeasurementStatus::Restarted);
        }
        self.reset_for_start();
        if let Some(error) = cpu_spec_error(spec, &self.roster) {
            self.refuse_run(spec, error);
            return;
        }
        match config::build_run_config(
            &spec.algo,
            &spec.env,
            spec.seed,
            spec.iterations,
            spec.num_envs,
        ) {
            Ok(mut config) => {
                config.smoothing.measure = options.smoothness;
                if options.smoothness && self.next_measurement_run_id.is_none() {
                    self.error = Some("browser smoothness run id space is exhausted".to_string());
                    return;
                }
                // Estimate memory after config validation, while the estimate can read the selected
                // knobs and before the trainer is constructed.
                if let Some(error) = self.memory_preflight_error(&config, spec, options.smoothness)
                {
                    self.refuse_run(spec, error);
                    return;
                }
                match oniro::build_step_trainer(&config) {
                    Ok(t) => {
                        if options.smoothness {
                            let Some(run_id) = self.next_measurement_run_id else {
                                self.error = Some(
                                    "browser smoothness run id space is exhausted".to_string(),
                                );
                                return;
                            };
                            match BrowserMeasurementIdentity::try_new(
                                run_id,
                                spec.algo.clone(),
                                spec.env.clone(),
                                spec.seed,
                                BrowserMeasurementTier::Cpu,
                            ) {
                                Ok(identity) => {
                                    self.next_measurement_run_id = run_id.checked_add(1);
                                    self.smoothness_reporter =
                                        Some(BrowserSmoothnessReporter::new(identity));
                                }
                                Err(error) => {
                                    self.error = Some(error.to_string());
                                    return;
                                }
                            }
                        }
                        // Bounded by construction: every field is a run-scoped selector or knob the
                        // picker already clamps, never a per-step or per-episode value.
                        log::info!(target: "oniro_web::backend",
                            "run started: algo={} env={} seed={} iterations={} envs={}",
                            spec.algo,
                            spec.env,
                            spec.seed,
                            spec.iterations,
                            spec.num_envs
                        );
                        self.trainer = Some(t);
                        self.render_env.clone_from(&spec.env);
                        self.training = true;
                    }
                    Err(e) => {
                        // Includes the core's `Busy` refusal, whose `oniro::runtime` counterpart the
                        // bridge delivers alongside this line — the two correlate one refusal.
                        self.refuse_run(spec, e);
                    }
                }
            }
            Err(e) => {
                self.refuse_run(spec, e);
            }
        }
    }

    fn request_policy(&mut self, url: &str, mode: PolicyMode, spec: &RunSpec, options: RunOptions) {
        self.reset();
        if mode == PolicyMode::Watch && options.smoothness {
            self.error = Some("watch mode does not support action smoothness".into());
            return;
        }
        let slot: PolicyLoadResultSlot = Rc::new(RefCell::new(None));
        self.policy_lifecycle = PolicyLifecycle::Loading {
            result: slot.clone(),
            mode,
            spec: spec.clone(),
            options,
        };
        #[cfg(target_arch = "wasm32")]
        let url = url.to_string();
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(async move {
            *slot.borrow_mut() = Some(crate::load_policy_from_url(&url).await);
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = url;
            *slot.borrow_mut() = Some(Err("policy loading requires a browser".into()));
        }
    }

    fn policy_loading(&self) -> bool {
        matches!(&self.policy_lifecycle, PolicyLifecycle::Loading { .. })
    }

    fn is_watching(&self) -> bool {
        matches!(&self.policy_lifecycle, PolicyLifecycle::Watching { .. })
            && self.trainer.is_some()
            && !self.done
    }

    fn watch_episode_returns(&self) -> &[f32] {
        self.trainer
            .as_ref()
            .map_or(&[], |trainer| trainer.watch_episode_returns())
    }

    fn loaded_policy_provenance(&self) -> Option<RecipeCard> {
        self.policy_provenance.clone()
    }

    fn tick(&mut self, ctx: &egui::Context, rtf: f32, shown_lanes: usize) {
        self.poll_policy_load(ctx);
        // The probe task writes its result once, so stop copying it after it arrives.
        if self.webgpu.is_none()
            && let Some(probe) = &self.webgpu_probe
        {
            self.webgpu.clone_from(&probe.borrow());
        }
        // The shared UI enforces this display-only limit, but keep the backend defensive because
        // `tick` is a public host seam. Concrete steppers cap their display pools at the same width;
        // validating against an uncapped request would misclassify a valid 64-row response as a
        // trainer failure and destroy an otherwise healthy run.
        let shown_lanes = shown_lanes.clamp(1, MAX_SHOWN_LANES);
        if self.policy_loading() {
            ctx.request_repaint();
            return;
        }
        if matches!(
            &self.policy_lifecycle,
            PolicyLifecycle::Watching { paused: true }
        ) {
            return;
        }
        let Some(mut trainer) = self.trainer.take() else {
            return;
        };

        // (a) TRAINING — full speed, capped per frame.
        if self.training && !self.train_frame(trainer.as_mut()) {
            return;
        }

        // (b) DISPLAY — real-time, decoupled from training's speed.
        let now = web_time::Instant::now();
        let dt = self
            .last_tick
            .map_or(0.0, |t| now.duration_since(t).as_secs_f32());
        self.last_tick = Some(now);
        let want = dt * ENV_HZ * rtf + self.display_accum;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "`as` saturates NaN and negative counts to 0, and the result is capped at the per-frame maximum"
        )]
        let steps = (want.floor() as usize).min(MAX_DISPLAY_STEPS_PER_FRAME);
        self.display_accum = want - want.floor();
        let take = display::requested_display_steps(!self.display_obs.is_empty(), steps);
        if take > 0 {
            let display_started = web_time::Instant::now();
            if let Err(error) = display::advance_display_with_budget(
                trainer.as_mut(),
                take,
                shown_lanes,
                &mut self.display_obs,
                || display_started.elapsed().as_secs_f32() * 1000.0,
            ) {
                self.fail_run(error);
                return;
            }
        }

        // Completion is terminal only after this frame's final display response is validated.
        // A display-contract failure still follows the existing Failed path and must not first
        // publish a contradictory Completed summary.
        if self.done {
            self.finish_smoothness(BrowserMeasurementStatus::Completed);
        }

        self.trainer = Some(trainer);
        ctx.request_repaint();
    }

    fn set_paused(&mut self, paused: bool) {
        match &mut self.policy_lifecycle {
            PolicyLifecycle::Watching {
                paused: watch_paused,
            } if !self.done => {
                *watch_paused = paused;
            }
            PolicyLifecycle::Idle | PolicyLifecycle::WarmStarted
                if self.trainer.is_some() && !self.done =>
            {
                self.training = !paused;
            }
            PolicyLifecycle::Loading { .. }
            | PolicyLifecycle::Watching { .. }
            | PolicyLifecycle::Idle
            | PolicyLifecycle::WarmStarted => {}
        }
    }

    fn stop(&mut self) {
        // cancellation. Reported only when there was something to cancel, so a UI that calls
        // `stop` on an idle page cannot manufacture console traffic.
        if self.trainer.is_some() && !self.done {
            log::info!(target: "oniro_web::backend",
                "run cancelled: iterations={} budget_capped_frames={}",
                self.iterations,
                self.budget_capped_frames
            );
        }
        if matches!(&self.policy_lifecycle, PolicyLifecycle::Watching { .. }) {
            self.trainer = None;
            self.display_obs.clear();
        }
        self.training = false;
        self.policy_lifecycle = PolicyLifecycle::Idle;
        self.done = true;
        self.finish_smoothness(BrowserMeasurementStatus::Stopped);
    }

    fn reset(&mut self) {
        if self.trainer.is_some() {
            log::info!(target: "oniro_web::backend",
                "run reset: iterations={} budget_capped_frames={}",
                self.iterations,
                self.budget_capped_frames
            );
        }
        self.trainer = None;
        self.finish_smoothness(BrowserMeasurementStatus::Reset);
        self.render_env.clear();
        self.curve.clear();
        self.curve_iterations.clear();
        self.checked_returns = (0, 0);
        self.display_obs.clear();
        self.display_accum = 0.0;
        self.last_tick = None;
        self.training = false;
        self.done = false;
        self.error = None;
        self.budget_capped_frames = 0;
        self.iterations = 0;
        self.policy_lifecycle = PolicyLifecycle::Idle;
        self.policy_provenance = None;
    }

    fn is_running(&self) -> bool {
        self.training && !self.done
    }

    fn is_paused(&self) -> bool {
        // A loaded run that isn't actively stepping and isn't done/errored.
        match &self.policy_lifecycle {
            PolicyLifecycle::Watching { paused } => *paused,
            PolicyLifecycle::Idle | PolicyLifecycle::WarmStarted => {
                self.trainer.is_some() && !self.training && !self.done && self.error.is_none()
            }
            PolicyLifecycle::Loading { .. } => false,
        }
    }

    fn is_done(&self) -> bool {
        self.done
    }

    fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    fn updates(&self) -> usize {
        self.trainer.as_ref().map_or(0, |t| t.updates())
    }

    fn target(&self) -> usize {
        self.trainer.as_ref().map_or(0, |t| t.target())
    }

    fn curve(&self) -> &Curve {
        &self.curve
    }

    fn first_threshold_crossing(&self, threshold: f32) -> Option<CurveCrossing> {
        let point_index = self.curve.first_at_or_above(threshold)?;
        Some(CurveCrossing {
            point_index,
            iteration: *self.curve_iterations.get(point_index)?,
        })
    }

    fn display_lanes(&self) -> &[Vec<f32>] {
        &self.display_obs
    }

    fn live_obs(&self) -> Option<&[f32]> {
        self.trainer.as_ref().map(|t| t.observation())
    }

    fn render_env(&self) -> &str {
        &self.render_env
    }
}

impl CpuBackend {
    /// Whether the returns `trainer` recorded since the last check are finite. A smoothness run
    /// checks after every step, so each check reads only the new points.
    fn new_returns_are_finite(&mut self, trainer: &dyn oniro::StepTrainer) -> bool {
        let (episode, mean) = (trainer.episode_returns(), trainer.mean_returns());
        let (checked_episode, checked_mean) = self.checked_returns;
        let fresh_are_finite = |values: &[f32], checked: usize| {
            values
                .get(checked..)
                .unwrap_or(values)
                .iter()
                .all(|value| value.is_finite())
        };
        let finite =
            fresh_are_finite(episode, checked_episode) && fresh_are_finite(mean, checked_mean);
        self.checked_returns = (episode.len(), mean.len());
        finite
    }

    fn train_frame(&mut self, trainer: &mut dyn oniro::StepTrainer) -> bool {
        let t0 = web_time::Instant::now();
        loop {
            if trainer.finished() {
                self.training = false;
                self.done = true;
                log::info!(target: "oniro_web::backend",
                    "run complete: iterations={} budget_capped_frames={} last_return={:?}",
                    self.iterations,
                    self.budget_capped_frames,
                    self.curve.values().last()
                );
                break;
            }
            match trainer.step() {
                Ok(update) => {
                    let smoothness_event = if self.smoothness_reporter.is_some() {
                        trainer.take_smoothness_event()
                    } else {
                        None
                    };
                    if self.smoothness_reporter.is_some()
                        && update.as_ref().is_some_and(|update| {
                            !update.loss.is_finite()
                                || update.aux.iter().any(|scalar| !scalar.value.is_finite())
                        })
                    {
                        self.fail_run("training telemetry returned a non-finite update metric");
                        return false;
                    }
                    if self.smoothness_reporter.is_some() && !self.new_returns_are_finite(trainer) {
                        self.fail_run("training telemetry returned a non-finite return curve");
                        return false;
                    }
                    if let Some(update) = update {
                        if !update.mean_return.is_finite() {
                            self.fail_run("training telemetry returned a non-finite mean return");
                            return false;
                        }
                        // Plot real episode returns, not the family's training metric (a
                        // partial return for PPO/SAC, the imagined return for Dreamer).
                        let returns = trainer.episode_returns();
                        let fresh = returns.get(self.curve.len()..).unwrap_or_default();
                        if fresh.iter().any(|value| !value.is_finite()) {
                            self.fail_run(
                                "training telemetry returned a non-finite episode return",
                            );
                            return false;
                        }
                        self.curve.extend_from_slice(fresh);
                        self.iterations += 1;
                        self.curve_iterations
                            .resize(self.curve.len(), self.iterations);
                        // Light progress log (browser console / benchmarking signal), every 20th.
                        if self.iterations.is_multiple_of(20) {
                            log::info!(target: "oniro_web::backend", "[oniro] iter {}", self.iterations);
                        }
                    }
                    if let Some(event) = smoothness_event {
                        match self.record_smoothness(event) {
                            Ok(Some(record)) => emit_console_json(&record),
                            Ok(None) => {}
                            Err(error) => {
                                self.fail_run(error);
                                return false;
                            }
                        }
                    }
                }
                Err(error) => {
                    self.fail_run(error);
                    return false;
                }
            }
            if t0.elapsed().as_secs_f32() * 1000.0 >= TRAIN_BUDGET_MS {
                // Counted, not logged: this fires up to once per animation frame.
                self.budget_capped_frames += 1;
                break;
            }
        }
        true
    }
}

// Unit tests run on wasm only: like `tests/determinism.rs`, the harness is `wasm-bindgen-test`
// (the crate cannot be built natively at all: eframe is taken with `default-features = false`, so
// winit has no native platform backend). Run them with
// `wasm-pack test --node crates/oniro_web --lib`, or `cargo test --target wasm32-unknown-unknown
// --lib` with `wasm-bindgen-test-runner` configured as the target runner.
#[cfg(all(test, target_arch = "wasm32"))]
mod admission_tests;
#[cfg(all(test, target_arch = "wasm32"))]
mod tests;
