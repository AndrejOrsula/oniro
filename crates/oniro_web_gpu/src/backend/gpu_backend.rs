//! The WebGPU-tier [`PlaygroundBackend`]: drives oniro's GPU-RESIDENT trainers on the browser's
//! WebGPU as one long-lived async task (`spawn_local`), NOT a per-frame pump. The task appends each
//! on-device iteration's return + an overlay snapshot to a shared [`Session`]; [`tick`] mirrors that
//! shared state into plain fields the shared UI reads, and the many-lane snapshot renders as the
//! signature "swarm" (a whole population of resident lanes learning at once). [`GpuBackend::algos`]
//! offers exactly the registry's resident-browser roster (`oniro::resident_browser_entries`): the
//! six families on their parity-locked resident cells — every discrete family on the resident
//! CartPole, plus PPO on Pendulum and SAC/TD-MPC2 on Pendulum + MountainCarContinuous (the action
//! space is inferred from the env).
//!
//! [`tick`]: PlaygroundBackend::tick

use super::{memory, session};
use eframe::egui;
use oniro_web_ui::{
    AlgoMeta, CuratedRun, Curve, CurveCrossing, EnvMeta, MAX_ITERATIONS, MAX_NUM_ENVS,
    MAX_SHOWN_LANES, PlaygroundBackend, RecipeCard, RunOptions, RunSpec,
};
use std::cell::RefCell;
#[cfg(all(test, target_arch = "wasm32"))]
use std::future::Future;
#[cfg(all(test, target_arch = "wasm32"))]
use std::pin::Pin;
use std::rc::Rc;

use memory::PreparedLaunch;
use oniro::browser_measurement::{
    BrowserMeasurementIdentity, BrowserMeasurementTier, BrowserSmoothnessReporter,
};
use oniro::ppo::PpoConfig;
use oniro::sac_continuous::SacConfig;
use oniro::wedge;
use oniro::wedge::{
    DqnConfig, DreamerResidentConfig, ResidentConfig, TdMpc2ResidentConfig,
    TdMpc2ResidentContinuousConfig,
};
#[cfg(target_arch = "wasm32")]
use session::{ActiveTask, TaskTermination};
use session::{PendingRun, Session, TerminalOutcome};

/// The registry's resident-browser roster entry for a picker/URL family, or `None` for an unknown
/// selector. This backend keeps NO roster, env, dimension, or default table of its own; everything
/// is read from `oniro::resident_browser_entries`, the same typed source the CPU page and Python
/// metadata use. Run admission reads it here; the picker reads a copy built once per backend.
#[must_use]
fn roster_entry(name: &str) -> Option<oniro::ResidentBrowserEntry> {
    oniro::resident_browser_entries()
        .into_iter()
        .find(|entry| entry.family == name)
}

/// The replay capacity a DQN entry's registry recipe fixes, read from the config its cells launch
/// with at their default iterations and width. `None` when the recipe leaves the `[dqn]` default,
/// which scales the ring with the lanes.
fn dqn_recipe_replay_cap(entry: &oniro::ResidentBrowserEntry) -> Option<usize> {
    entry.cells.iter().find_map(|cell| {
        oniro::browser_run_config(
            entry.family,
            cell.env,
            oniro::BrowserPage::Resident,
            0,
            entry.default_iterations,
            cell.default_num_envs,
        )
        .ok()?
        .dqn
        .replay_cap
    })
}

/// The offered cell for `algo` × `env`, or `None` when the combination is not an offered
/// resident-browser cell.
#[must_use]
pub(super) fn roster_cell(
    algo: &str,
    env: &str,
) -> Option<(oniro::ResidentBrowserEntry, oniro::ResidentBrowserCell)> {
    let entry = roster_entry(algo)?;
    let cell = entry.cells.iter().find(|cell| cell.env == env).cloned()?;
    Some((entry, cell))
}

#[cfg(all(test, target_arch = "wasm32"))]
type ResidentDispatcher = Rc<
    dyn Fn(
        Box<dyn FnMut(usize, f32, &[f32])>,
        Box<dyn Fn() -> bool>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<f32>, String>>>>,
>;

/// Convert the core's typed resident failure into the UI's string-valued terminal outcome while
/// preserving `Err` across the async boundary.
trait IntoTrainingResultExt {
    fn into_training_result(self) -> Result<Vec<f32>, String>;
}

impl IntoTrainingResultExt for oniro::Result<Vec<f32>> {
    fn into_training_result(self) -> Result<Vec<f32>, String> {
        self.map_err(|error| error.to_string())
    }
}

#[must_use]
fn gpu_spec_error(spec: &RunSpec) -> Option<String> {
    // The registry's shared structured reason first: unknown selector, tier-unavailable family, or
    // a combination that is not an offered resident-browser cell (the CPU boundary shares
    // the same wording per cause).
    if let Some(reason) = oniro::resident_browser_combination_error(&spec.algo, &spec.env) {
        return Some(reason);
    }
    if spec.measure && !oniro::resident_browser_phase_timing_supported(&spec.algo, &spec.env) {
        return Some(format!(
            "phase timing measurement is not supported for algorithm {:?} in environment {:?}",
            spec.algo, spec.env
        ));
    }
    spec.bounds_error()
        .or_else(|| num_envs_error(&spec.algo, spec.num_envs))
}

/// Reject a collection width the resident trainers would assert on, before any task is spawned.
/// `n` is within the shared [`RunSpec::bounds_error`] bounds, so it is at least one; this adds only
/// the family's own width rule.
#[must_use]
fn num_envs_error(algo: &str, n: usize) -> Option<String> {
    match algo {
        "dqn" => {
            // The launch uses the recipe's ring; a ring that scales with the lanes fits any width.
            let cap = dqn_recipe_replay_cap(&roster_entry(algo)?)?;
            if cap.is_multiple_of(n) {
                None
            } else {
                // Bound the search by the ring capacity, not by an attacker-controlled usize from
                // a URL (which could otherwise make this validation loop for an unbounded time).
                let upper = cap.min(n);
                let ok = (1..=upper)
                    .rev()
                    .find(|d| cap.is_multiple_of(*d))
                    .unwrap_or(1);
                Some(format!(
                    "dqn: envs must divide the resident replay capacity ({cap}); {n} lanes are invalid, try {ok}"
                ))
            }
        }
        "sac" => {
            let c = SacConfig::default();
            let floored = (c.replay_cap / n).max(1).checked_mul(n);
            match floored {
                Some(floored) if floored >= c.batch_size => None,
                Some(floored) => Some(format!(
                    "{algo}: {n} lanes floor replay capacity ({}) to {floored}, below batch size ({})",
                    c.replay_cap, c.batch_size
                )),
                None => Some(format!(
                    "{algo}: lane count {n} overflows the resident replay-capacity calculation"
                )),
            }
        }
        // The remaining families impose no width rule beyond the shared bounds.
        _ => None,
    }
}

/// The registry views the picker reads every frame. The registry is static, so the backend reads
/// it once instead of rebuilding the roster on each repaint.
struct PickerRoster {
    entries: Vec<oniro::ResidentBrowserEntry>,
    /// Each environment's solved bar.
    solved: Vec<(&'static str, Option<f32>)>,
}

impl PickerRoster {
    fn new() -> Self {
        Self {
            entries: oniro::resident_browser_entries(),
            solved: oniro::list_envs()
                .into_iter()
                .map(|env| (env.name, env.solved_threshold))
                .collect(),
        }
    }

    /// The family's roster entry; `None` for an unknown family.
    fn entry(&self, family: &str) -> Option<&oniro::ResidentBrowserEntry> {
        self.entries.iter().find(|entry| entry.family == family)
    }
}

pub struct GpuBackend {
    /// `Some` iff the browser brought up a WebGPU device. `None` → the shared app shows the
    /// tier-unavailable screen (the resident tier IS WebGPU; nothing can train).
    ready: Option<oniro::WebGpuReady>,
    /// Registry views the picker reads every frame, built once.
    roster: PickerRoster,
    session: Rc<RefCell<Session>>,
    // --- mirrors, refreshed from `session` each `tick` so the trait getters never leak a RefCell
    //     borrow across the boundary ---
    adapter_budget: Option<u64>,
    curve: Curve,
    /// The session's curve epoch when `curve` was last refreshed in full.
    curve_epoch: u64,
    display_obs: Vec<Vec<f32>>,
    running: bool,
    done: bool,
    iter: usize,
    target: usize,
    error: Option<String>,
    render_env: String,
    #[cfg(target_arch = "wasm32")]
    active_task: Option<ActiveTask>,
    #[cfg(all(test, target_arch = "wasm32"))]
    resident_dispatcher: Option<ResidentDispatcher>,
    #[cfg(all(test, target_arch = "wasm32"))]
    injected_device_error: Option<String>,
}

impl GpuBackend {
    pub fn new(ready: Option<oniro::WebGpuReady>) -> Self {
        Self::new_with_budget(ready, None)
    }

    pub fn new_with_init_result(
        result: Result<Option<oniro::WebGpuReady>, oniro::WebGpuInitError>,
    ) -> Self {
        match result {
            Ok(ready) => Self::new(ready),
            Err(error) => {
                let mut backend = Self::new(None);
                backend.session.borrow_mut().fail(error.to_string());
                backend.error = Some(error.to_string());
                backend
            }
        }
    }

    fn new_with_budget(ready: Option<oniro::WebGpuReady>, adapter_budget: Option<u64>) -> Self {
        Self {
            ready,
            roster: PickerRoster::new(),
            session: Rc::new(RefCell::new(Session::default())),
            adapter_budget,
            curve: Curve::new(),
            curve_epoch: 0,
            display_obs: Vec::new(),
            running: false,
            done: false,
            iter: 0,
            target: 0,
            error: None,
            render_env: String::new(),
            #[cfg(target_arch = "wasm32")]
            active_task: None,
            #[cfg(all(test, target_arch = "wasm32"))]
            resident_dispatcher: None,
            #[cfg(all(test, target_arch = "wasm32"))]
            injected_device_error: None,
        }
    }

    #[cfg(all(test, target_arch = "wasm32"))]
    fn with_resident_dispatcher(mut self, dispatcher: ResidentDispatcher) -> Self {
        self.resident_dispatcher = Some(dispatcher);
        self
    }

    #[must_use]
    fn device_health_error(&self) -> Option<String> {
        #[cfg(all(test, target_arch = "wasm32"))]
        if let Some(error) = &self.injected_device_error {
            return Some(error.clone());
        }
        self.ready
            .as_ref()
            .and_then(oniro::WebGpuReady::health_error)
    }

    #[cfg(all(test, target_arch = "wasm32"))]
    fn inject_device_failure(&mut self, error: &str) {
        self.injected_device_error = Some(error.to_string());
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the runtime lease, the session and the spawned trainer are acquired in one ordered sequence"
    )]
    fn launch(
        &mut self,
        spec: &RunSpec,
        options: RunOptions,
        ready: oniro::WebGpuReady,
        prepared: PreparedLaunch,
    ) {
        let PreparedLaunch {
            family,
            cell,
            measurement_action_width: _,
            launch,
        } = prepared;
        let dim = cell.obs_dim;
        // Share the core's one process-wide Burn/CubeCL admission policy. Acquire before the
        // session owner or any model/replay allocation exists; the opaque guard is moved into the
        // spawned operation and therefore lives until every resident tensor has dropped.
        let runtime_lease = match oniro::try_acquire_runtime_lease() {
            Ok(lease) => lease,
            Err(error) => {
                self.session.borrow_mut().fail(error.to_string());
                return;
            }
        };
        let generation = match self.session.borrow_mut().begin(spec.iterations) {
            Ok(generation) => generation,
            Err(error) => {
                self.session.borrow_mut().fail(error);
                return;
            }
        };
        let measurement_reporter = if options.smoothness {
            match BrowserMeasurementIdentity::try_new(
                generation,
                family,
                spec.env.clone(),
                spec.seed,
                BrowserMeasurementTier::Gpu,
            ) {
                Ok(identity) => Some(Rc::new(RefCell::new(BrowserSmoothnessReporter::new(
                    identity,
                )))),
                Err(error) => {
                    self.session
                        .borrow_mut()
                        .terminal(generation, TerminalOutcome::Failed(error.to_string()));
                    return;
                }
            }
        } else {
            None
        };
        self.session
            .borrow_mut()
            .measurement_reporter
            .clone_from(&measurement_reporter);
        wedge::set_measuring(spec.measure);
        // The one place a resident run becomes real (the owner token is allocated and a task
        // is about to be spawned). `generation` is the correlation key every later host signal for
        // this run carries; every other field is a run-scoped selector the picker already clamps,
        // so none of them grows with run length. Reported for the device's adapter identity too,
        // because a software adapter is the difference between a fast run and a stalled page.
        log::info!(target: "oniro_web_gpu::backend",
            "run launched: generation={generation} algo={} env={} family={family} seed={} \
             iterations={} lanes={} adapter={} software={}",
            spec.algo,
            spec.env,
            spec.seed,
            spec.iterations,
            spec.num_envs,
            ready.adapter_name,
            ready.is_software,
        );
        self.render_env.clone_from(&spec.env);
        let threshold = self.solved_threshold(&spec.env);
        let session = self.session.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let env = spec.env.clone();
        let lanes = spec.num_envs;
        let snapshot_lanes = lanes.min(MAX_SHOWN_LANES);
        let expected_curve_points = resident_curve_points(&launch);
        let allow_suppressed_snapshot = spec.measure;
        #[cfg(all(test, target_arch = "wasm32"))]
        let resident_dispatcher = self.resident_dispatcher.clone();
        #[cfg(target_arch = "wasm32")]
        {
            let task_session = session.clone();
            self.active_task = Some(session::spawn_guarded(session, generation, async move {
                let _runtime_lease = runtime_lease;
                let (on_iter, stop) = session::session_hooks(
                    &task_session,
                    generation,
                    dim,
                    snapshot_lanes,
                    allow_suppressed_snapshot,
                    threshold,
                );
                let measurement_callback = measurement_reporter.map(|reporter| {
                    session::admitted_measurement_callback(
                        task_session.clone(),
                        generation,
                        reporter,
                    )
                });
                #[cfg(all(test, target_arch = "wasm32"))]
                let result = if let Some(dispatcher) = resident_dispatcher {
                    dispatcher(Box::new(on_iter), Box::new(stop)).await
                } else {
                    Box::pin(run_resident(
                        launch,
                        &ready,
                        on_iter,
                        stop,
                        measurement_callback,
                    ))
                    .await
                };
                #[cfg(not(all(test, target_arch = "wasm32")))]
                let result = Box::pin(run_resident(
                    launch,
                    &ready,
                    on_iter,
                    stop,
                    measurement_callback,
                ))
                .await;
                result.and_then(|curve| {
                    if task_session.borrow().is_stopping(generation) {
                        return Ok(curve);
                    }
                    if curve.len() != expected_curve_points {
                        return Err(format!(
                            "resident trainer returned {} curve points; expected {expected_curve_points} for its evaluation cadence",
                            curve.len()
                        ));
                    }
                    if curve.iter().any(|value| !value.is_finite()) {
                        return Err("resident trainer returned a non-finite curve point".into());
                    }
                    if task_session.borrow().curve != curve {
                        return Err("resident trainer curve does not match the final browser display".into());
                    }
                    Ok(curve)
                })
            }));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _runtime_lease = runtime_lease;
            let mut guard = TerminalGuard::new(session, generation);
            let _ = (ready, family, env, launch, lanes, dim);
            guard.complete(TerminalOutcome::Succeeded);
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn terminate_active(&self, reason: TaskTermination) {
        if let Some(task) = &self.active_task {
            task.terminate(reason);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResidentDispatch {
    ReinforceCartpole,
    PpoCartpole,
    PpoPendulum,
    DqnCartpole,
    SacCartpole,
    SacPendulum,
    SacMountainCarContinuous,
    TdMpc2Cartpole,
    TdMpc2Pendulum,
    TdMpc2MountainCarContinuous,
    DreamerCartpole,
}

/// The points an evaluation curve holds after `iterations` iterations evaluated every `every`
/// iterations: one per period plus the final iteration's when it falls between periods.
#[must_use]
fn evaluation_curve_points(iterations: usize, every: usize) -> usize {
    if iterations == 0 || every == 0 {
        return 0;
    }
    let regular = (iterations - 1) / every + 1;
    regular + usize::from(!(iterations - 1).is_multiple_of(every))
}

/// The curve points `launch` records: one per iteration, or one per evaluation.
#[must_use]
fn resident_curve_points(launch: &ResidentLaunch) -> usize {
    match launch {
        ResidentLaunch::ReinforceCartpole(config) => config.iterations,
        ResidentLaunch::PpoCartpole { config, .. } | ResidentLaunch::PpoPendulum { config, .. } => {
            config.iterations
        }
        ResidentLaunch::DqnCartpole(config) => {
            evaluation_curve_points(config.iterations, config.eval_every)
        }
        ResidentLaunch::SacCartpole { config, .. }
        | ResidentLaunch::SacPendulum { config, .. }
        | ResidentLaunch::SacMountainCarContinuous { config, .. } => {
            evaluation_curve_points(config.iterations, config.eval_every)
        }
        ResidentLaunch::TdMpc2Cartpole(config) => {
            evaluation_curve_points(config.iterations, config.eval_every)
        }
        ResidentLaunch::TdMpc2Pendulum(config)
        | ResidentLaunch::TdMpc2MountainCarContinuous(config) => {
            evaluation_curve_points(config.iterations, config.eval_every)
        }
        ResidentLaunch::DreamerCartpole(config) => {
            evaluation_curve_points(config.iterations, config.eval_every)
        }
    }
}

/// Exact launch payload built once before memory admission and moved unchanged into the trainer.
/// Environment identity stays in the variant, so dispatch remains exhaustive without string
/// matching after the registry boundary.
pub(super) enum ResidentLaunch {
    ReinforceCartpole(Box<ResidentConfig>),
    PpoCartpole {
        config: Box<PpoConfig>,
        lanes: usize,
    },
    PpoPendulum {
        config: Box<PpoConfig>,
        lanes: usize,
    },
    DqnCartpole(Box<DqnConfig>),
    SacCartpole {
        config: Box<SacConfig>,
        lanes: usize,
    },
    SacPendulum {
        config: Box<SacConfig>,
        lanes: usize,
    },
    SacMountainCarContinuous {
        config: Box<SacConfig>,
        lanes: usize,
    },
    TdMpc2Cartpole(Box<TdMpc2ResidentConfig>),
    TdMpc2Pendulum(Box<TdMpc2ResidentContinuousConfig>),
    TdMpc2MountainCarContinuous(Box<TdMpc2ResidentContinuousConfig>),
    DreamerCartpole(Box<DreamerResidentConfig>),
}

impl ResidentDispatch {
    const CELLS: &'static [(Self, &'static str, &'static str)] = &[
        (Self::ReinforceCartpole, "reinforce", "cartpole"),
        (Self::PpoCartpole, "ppo", "cartpole"),
        (Self::PpoPendulum, "ppo", "pendulum"),
        (Self::DqnCartpole, "dqn", "cartpole"),
        (Self::SacCartpole, "sac", "cartpole"),
        (Self::SacPendulum, "sac", "pendulum"),
        (
            Self::SacMountainCarContinuous,
            "sac",
            "mountaincarcontinuous",
        ),
        (Self::TdMpc2Cartpole, "tdmpc2", "cartpole"),
        (Self::TdMpc2Pendulum, "tdmpc2", "pendulum"),
        (
            Self::TdMpc2MountainCarContinuous,
            "tdmpc2",
            "mountaincarcontinuous",
        ),
        (Self::DreamerCartpole, "dreamer", "cartpole"),
    ];

    pub(super) fn resolve(family: &str, env: &str) -> Result<Self, String> {
        Self::CELLS
            .iter()
            .find_map(|(dispatch, cell_family, cell_env)| {
                (*cell_family == family && *cell_env == env).then_some(*dispatch)
            })
            .ok_or_else(|| {
                oniro::resident_browser_combination_error(family, env).unwrap_or_else(|| {
                    format!(
                        "resident browser dispatch is missing for algorithm {family:?} with \
                         environment {env:?}"
                    )
                })
            })
    }

    /// The cell's launch: its registry recipe (`oniro::browser_recipe`) over the picker's seed,
    /// iterations and lanes, mapped onto the family's resident config by the mappers native
    /// resident training uses.
    pub(super) fn launch(self, spec: &RunSpec) -> Result<ResidentLaunch, String> {
        use oniro::ResidentBrowserConfig as Mapped;
        let family = Self::CELLS
            .iter()
            .find_map(|(dispatch, family, _)| (*dispatch == self).then_some(*family))
            .ok_or_else(|| format!("resident browser dispatch {self:?} has no cell"))?;
        let config = oniro::browser_run_config(
            family,
            &spec.env,
            oniro::BrowserPage::Resident,
            spec.seed,
            spec.iterations,
            spec.num_envs,
        )
        .map_err(|e| format!("config error: {e}"))?;
        let mapped = oniro::resident_browser_config(&config).map_err(|e| e.to_string())?;
        let lanes = spec.num_envs;
        Ok(match (self, mapped) {
            (Self::ReinforceCartpole, Mapped::Reinforce(config)) => {
                ResidentLaunch::ReinforceCartpole(config)
            }
            (Self::PpoCartpole, Mapped::Ppo(config)) => {
                ResidentLaunch::PpoCartpole { config, lanes }
            }
            (Self::PpoPendulum, Mapped::Ppo(config)) => {
                ResidentLaunch::PpoPendulum { config, lanes }
            }
            (Self::DqnCartpole, Mapped::Dqn(config)) => ResidentLaunch::DqnCartpole(config),
            (Self::SacCartpole, Mapped::Sac(config)) => {
                ResidentLaunch::SacCartpole { config, lanes }
            }
            (Self::SacPendulum, Mapped::Sac(config)) => {
                ResidentLaunch::SacPendulum { config, lanes }
            }
            (Self::SacMountainCarContinuous, Mapped::Sac(config)) => {
                ResidentLaunch::SacMountainCarContinuous { config, lanes }
            }
            (Self::TdMpc2Cartpole, Mapped::TdMpc2(config)) => {
                ResidentLaunch::TdMpc2Cartpole(config)
            }
            (Self::TdMpc2Pendulum, Mapped::TdMpc2Continuous(config)) => {
                ResidentLaunch::TdMpc2Pendulum(config)
            }
            (Self::TdMpc2MountainCarContinuous, Mapped::TdMpc2Continuous(config)) => {
                ResidentLaunch::TdMpc2MountainCarContinuous(config)
            }
            (Self::DreamerCartpole, Mapped::Dreamer(config)) => {
                ResidentLaunch::DreamerCartpole(config)
            }
            (dispatch, mapped) => {
                return Err(format!(
                    "resident browser dispatch {dispatch:?} received a mismatched config {mapped:?}"
                ));
            }
        })
    }
}

/// Dispatch one typed resident-browser cell to its parity-locked async trainer. Resolution from
/// registry strings happened before admission; this match is exhaustive over the private cell enum.
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::too_many_lines,
    reason = "one exhaustive match arm per resident browser cell"
)]
async fn run_resident(
    launch: ResidentLaunch,
    ready: &oniro::WebGpuReady,
    on_iter: impl FnMut(usize, f32, &[f32]),
    stop: impl Fn() -> bool,
    measurement_callback: Option<Box<dyn FnMut(oniro::MetricEvent) -> oniro::Result<()>>>,
) -> Result<Vec<f32>, String> {
    use gymnasium::envs::{WgpuResidentMountainCarContinuous, WgpuResidentPendulum};

    match launch {
        ResidentLaunch::ReinforceCartpole(config) => {
            wedge::train_reinforce_resident_browser_admitted(
                &config,
                ready,
                on_iter,
                stop,
                measurement_callback,
            )
            .await
            .into_training_result()
        }
        ResidentLaunch::PpoCartpole { config, lanes } => {
            wedge::train_ppo_resident_browser_admitted(
                &config,
                lanes,
                ready,
                on_iter,
                stop,
                measurement_callback,
            )
            .await
            .into_training_result()
        }
        ResidentLaunch::PpoPendulum { config, lanes } => {
            wedge::train_ppo_resident_continuous_browser_admitted::<WgpuResidentPendulum>(
                &config,
                lanes,
                ready,
                on_iter,
                stop,
                measurement_callback,
            )
            .await
            .into_training_result()
        }
        ResidentLaunch::DqnCartpole(config) => wedge::train_dqn_resident_browser_admitted(
            &config,
            ready,
            on_iter,
            stop,
            measurement_callback,
        )
        .await
        .into_training_result(),
        ResidentLaunch::SacCartpole { config, lanes } => {
            wedge::train_sac_resident_browser_admitted(
                &config,
                lanes,
                ready,
                on_iter,
                stop,
                measurement_callback,
            )
            .await
            .into_training_result()
        }
        ResidentLaunch::SacPendulum { config, lanes } => {
            wedge::train_sac_resident_continuous_browser_admitted::<WgpuResidentPendulum>(
                &config,
                lanes,
                ready,
                on_iter,
                stop,
                measurement_callback,
            )
            .await
            .into_training_result()
        }
        ResidentLaunch::SacMountainCarContinuous { config, lanes } => {
            wedge::train_sac_resident_continuous_browser_admitted::<
                WgpuResidentMountainCarContinuous,
            >(&config, lanes, ready, on_iter, stop, measurement_callback)
            .await
            .into_training_result()
        }
        ResidentLaunch::TdMpc2Cartpole(config) => {
            wedge::train_tdmpc2_resident_browser_admitted(
                &config,
                ready,
                on_iter,
                stop,
                measurement_callback,
            )
            .await
            .into_training_result()
        }
        ResidentLaunch::TdMpc2Pendulum(config) => {
            wedge::train_tdmpc2_resident_continuous_browser_admitted::<WgpuResidentPendulum>(
                &config,
                ready,
                on_iter,
                stop,
                measurement_callback,
            )
            .await
            .into_training_result()
        }
        ResidentLaunch::TdMpc2MountainCarContinuous(config) => {
            wedge::train_tdmpc2_resident_continuous_browser_admitted::<
                WgpuResidentMountainCarContinuous,
            >(&config, ready, on_iter, stop, measurement_callback)
            .await
            .into_training_result()
        }
        ResidentLaunch::DreamerCartpole(config) => {
            wedge::train_dreamer_resident_browser_admitted(
                &config,
                ready,
                on_iter,
                stop,
                measurement_callback,
            )
            .await
            .into_training_result()
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for GpuBackend {
    fn drop(&mut self) {
        self.terminate_active(TaskTermination::BackendDropped);
        wedge::set_measuring(false);
    }
}

impl PlaygroundBackend for GpuBackend {
    fn tier(&self) -> &'static str {
        "WebGPU ✔"
    }

    fn tier_available(&self) -> bool {
        self.ready.is_some() && self.device_health_error().is_none()
    }

    fn intro(&self) -> &'static str {
        "Train parallel environments with WebGPU."
    }

    fn recipe_card(&self, algo: &str, env: &str) -> RecipeCard {
        let recipe = oniro::browser_recipe(algo, env, oniro::BrowserPage::Resident);
        RecipeCard::from_recipe(recipe)
    }

    fn try_these(&self) -> Vec<CuratedRun> {
        // SAC CartPole learns within this budget; its registry comment has the measured returns.
        vec![CuratedRun {
            label: "SAC · CartPole".into(),
            algo: "sac".into(),
            env: "cartpole".into(),
            seed: 0,
            iterations: 800,
        }]
    }

    fn navigate_to(&self, url: &str) {
        #[cfg(target_arch = "wasm32")]
        if let Some(window) = web_sys::window()
            && let Err(error) = window.location().set_href(url)
        {
            log::error!(target: "oniro_web_gpu::backend", "could not open curated run URL: {error:?}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = url;
    }

    fn device_label(&self) -> Option<String> {
        // The actual WebGPU adapter that runs the resident compute (captured at init). Shown beside
        // the tier badge so the training device is explicit — not a mystery behind "WebGPU ✔".
        self.ready.as_ref().map(|r| r.adapter_name.clone())
    }

    fn warning(&self) -> Option<String> {
        // The load-bearing diagnostic: the browser DID expose a WebGPU adapter (so we train), but it
        // is a SOFTWARE rasterizer — so this "GPU" run actually executes on the CPU (slow, GPU idle).
        // This is the usual Linux default (SwiftShader/llvmpipe) unless hardware WebGPU is enabled.
        // Note: the demo trains on the VIEWING machine's GPU, never the server's.
        let r = self.ready.as_ref()?;
        r.is_software.then(|| {
            format!(
                "⚠ Software WebGPU adapter ({}). Training runs on your CPU. \
                 Enable hardware acceleration for GPU training.",
                r.adapter_name
            )
        })
    }

    fn algos(&self) -> Vec<AlgoMeta> {
        // The registry's resident-browser roster verbatim: every family whose async
        // browser variant is parity-locked to its native trainer and proven sync-read-free
        // (wasm-safe), sorted by family name.
        self.roster
            .entries
            .iter()
            .map(|entry| AlgoMeta {
                name: entry.family.to_string(),
                label: entry.family.to_string(),
            })
            .collect()
    }

    fn envs_for(&self, algo: &str) -> Vec<EnvMeta> {
        // The family's offered cells in canonical registry order.
        self.roster
            .entry(algo)
            .map(|entry| {
                entry
                    .cells
                    .iter()
                    .map(|cell| EnvMeta {
                        name: cell.env.to_string(),
                        label: cell.env.to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn default_iterations(&self, algo: &str) -> usize {
        // Registry-owned per-family default.
        self.roster
            .entry(algo)
            .map_or(0, |entry| entry.default_iterations)
    }

    fn default_num_envs(&self, algo: &str) -> usize {
        // Registry-owned per-cell default: the picker seeds from the family's FIRST offered cell
        // (defaults are chosen per family, before an env is picked). Large-N on-device collection
        // is the resident tier's point; the model-based cells declare smaller fleets.
        self.roster
            .entry(algo)
            .and_then(|entry| entry.cells.first().map(|cell| cell.default_num_envs))
            .unwrap_or(0)
    }

    fn max_iterations(&self) -> usize {
        MAX_ITERATIONS
    }

    fn max_num_envs(&self, _algo: &str) -> usize {
        MAX_NUM_ENVS
    }

    fn solved_threshold(&self, env: &str) -> Option<f32> {
        // Registry-owned per-env bar (shared with the CPU page — one typed source).
        self.roster
            .solved
            .iter()
            .find(|(name, _)| *name == env)
            .and_then(|(_, bar)| *bar)
    }

    fn warmup_hint(&self) -> Option<&'static str> {
        // The WebGPU resident tier's FIRST iteration is slow — a one-time cost: the browser compiles
        // and autotunes every distinct GPU kernel on first use (cubecl benchmarks kernel variants; on
        // wasm this runs on the event loop and doesn't amortize well). Model-based algos (TD-MPC2,
        // Dreamer) have the most distinct kernels, so their warmup is longest. Once past it the whole
        // loop runs device-resident at GPU pace — every trainer batches its device→host reads, so
        // there is no per-step round-trip to fall back to the CPU page for. Say so plainly, so a slow
        // start reads as "warming up", not "hung".
        Some("Compiling WebGPU kernels. The first Dreamer or TD-MPC2 update can take two minutes.")
    }

    fn supports_realtime_display(&self) -> bool {
        // The swarm is refreshed once per on-device iteration, not on a real-time cadence.
        false
    }

    fn supports_shown_lanes(&self) -> bool {
        // The overlay width is fixed by the resident trainers, which snapshot `min(num_envs, 64)`
        // lanes — this tier cannot honour a viewer-chosen lane count, so the control is hidden
        // rather than left live-but-inert.
        false
    }

    fn supports_smoothness(&self) -> bool {
        true
    }

    fn can_pause(&self) -> bool {
        // A running async task can only be cooperatively STOPPED, not paused/resumed.
        false
    }

    fn start_with_options(&mut self, spec: &RunSpec, options: RunOptions) {
        if let Some(message) = gpu_spec_error(spec) {
            self.session.borrow_mut().reject(message);
            #[cfg(target_arch = "wasm32")]
            self.terminate_active(TaskTermination::ExplicitCancellation);
            return;
        }
        let Some(ready) = self.ready.clone() else {
            self.session.borrow_mut().reject(
                "WebGPU device is unavailable; resident training was not started".to_string(),
            );
            #[cfg(target_arch = "wasm32")]
            self.terminate_active(TaskTermination::ExplicitCancellation);
            return;
        };
        if let Some(error) = self.device_health_error() {
            self.session.borrow_mut().reject(error);
            #[cfg(target_arch = "wasm32")]
            self.terminate_active(TaskTermination::ExplicitCancellation);
            return;
        }
        let prepared = match memory::prepare_launch(spec) {
            Ok(prepared) => prepared,
            Err(message) => {
                self.session.borrow_mut().reject(message);
                #[cfg(target_arch = "wasm32")]
                self.terminate_active(TaskTermination::ExplicitCancellation);
                return;
            }
        };
        let retained_curve_capacities = memory::RetainedCurveCapacities {
            session: self.session.borrow().curve.capacity(),
            backend: self.curve.capacity(),
        };
        if let Some(message) = memory::preflight_error(
            spec,
            &prepared,
            &ready,
            self.adapter_budget,
            retained_curve_capacities,
            options.smoothness,
        ) {
            self.session.borrow_mut().reject(message);
            #[cfg(target_arch = "wasm32")]
            self.terminate_active(TaskTermination::ExplicitCancellation);
            return;
        }
        let Some((spec, options)) = self
            .session
            .borrow_mut()
            .request_start(spec.clone(), options)
        else {
            // An existing owner is stopping. Its terminal guard will make this pending spec
            // eligible on a later tick; no model allocation happens in this branch.
            #[cfg(target_arch = "wasm32")]
            self.terminate_active(TaskTermination::ExplicitCancellation);
            return;
        };
        self.launch(&spec, options, ready, prepared);
    }

    fn tick(&mut self, ctx: &egui::Context, _rtf: f32, _shown_lanes: usize) {
        #[cfg(target_arch = "wasm32")]
        if let Some(task) = &self.active_task {
            if task.signal.panicked.get() {
                let error =
                    "resident task panicked under the browser's panic=abort strategy".to_string();
                self.session.borrow_mut().reject(error.clone());
                task.terminate(TaskTermination::DeviceFailed(error));
            } else if let Some(error) = self.device_health_error() {
                self.session.borrow_mut().reject(error.clone());
                task.terminate(TaskTermination::DeviceFailed(error));
            }
        } else if let Some(error) = self
            .device_health_error()
            .filter(|error| self.session.borrow().error.as_ref() != Some(error))
        {
            self.session.borrow_mut().fail(error);
        }
        {
            let s = self.session.borrow();
            self.running = s.running;
            self.done = s.done;
            self.iter = s.iter;
            self.target = s.target;
            self.error.clone_from(&s.error);
            // Within one epoch the session only appends, so copy just the new points; a clear
            // since the last tick moves the epoch and refreshes the mirror in full.
            if self.curve_epoch == s.curve_epoch() && self.curve.len() <= s.curve.len() {
                self.curve.extend_from_slice(&s.curve[self.curve.len()..]);
            } else {
                self.curve.clear();
                self.curve.extend_from_slice(&s.curve);
                self.curve_epoch = s.curve_epoch();
            }
            // Chunk the flattened [lanes, dim] snapshot into per-lane obs rows for the shared
            // renderer. A run keeps one lane count and width, so after its first snapshot the rows
            // are refilled in place and a steady swarm allocates nothing per tick.
            if s.snapshot_lanes > 0 && !s.obs_snapshot.is_empty() {
                let dim = (s.obs_snapshot.len() / s.snapshot_lanes).max(1);
                let rows = s.obs_snapshot.chunks(dim);
                if rows.len() == self.display_obs.len()
                    && self.display_obs.first().is_some_and(|row| row.len() == dim)
                {
                    for (row, obs) in self.display_obs.iter_mut().zip(rows) {
                        row.clear();
                        row.extend_from_slice(obs);
                    }
                } else {
                    self.display_obs = rows.map(<[f32]>::to_vec).collect();
                }
            } else {
                self.display_obs.clear();
            }
        }
        #[cfg(target_arch = "wasm32")]
        if self.session.borrow().active_tasks == 0 {
            self.active_task = None;
            wedge::set_measuring(false);
        }
        let pending = self.session.borrow_mut().take_pending();
        if let Some(PendingRun { spec, options }) = pending {
            if let Some(ready) = self.ready.clone() {
                if let Some(error) = self.device_health_error() {
                    self.session.borrow_mut().fail(error);
                } else {
                    match memory::prepare_launch(&spec) {
                        Err(error) => self.session.borrow_mut().fail(error),
                        Ok(prepared) => {
                            let retained_curve_capacities = memory::RetainedCurveCapacities {
                                session: self.session.borrow().curve.capacity(),
                                backend: self.curve.capacity(),
                            };
                            if let Some(error) = memory::preflight_error(
                                &spec,
                                &prepared,
                                &ready,
                                self.adapter_budget,
                                retained_curve_capacities,
                                options.smoothness,
                            ) {
                                self.session.borrow_mut().fail(error);
                            } else {
                                self.launch(&spec, options, ready, prepared);
                                // Mirror the session rather than assume success: a refused launch
                                // has already failed it, and must not show as running for a frame.
                                let session = self.session.borrow();
                                self.running = session.running;
                                self.done = session.done;
                                self.error.clone_from(&session.error);
                                self.iter = 0;
                                self.target = session.target;
                                drop(session);
                                self.curve.clear();
                                self.display_obs.clear();
                            }
                        }
                    }
                }
            } else {
                self.session
                    .borrow_mut()
                    .fail("WebGPU device is unavailable; pending run was rejected".to_string());
            }
        }
        if self.running {
            ctx.request_repaint();
        }
    }

    fn set_paused(&mut self, _paused: bool) {}

    fn stop(&mut self) {
        self.session
            .borrow_mut()
            .request_stop(session::StopPolicy::Stop);
        #[cfg(target_arch = "wasm32")]
        self.terminate_active(TaskTermination::ExplicitCancellation);
    }

    fn reset(&mut self) {
        self.session
            .borrow_mut()
            .request_stop(session::StopPolicy::Reset);
        #[cfg(target_arch = "wasm32")]
        self.terminate_active(TaskTermination::ExplicitCancellation);
        self.curve.clear();
        self.display_obs.clear();
        self.running = false;
        self.done = false;
        self.iter = 0;
        self.target = 0;
        self.error = None;
        self.render_env.clear();
        wedge::set_measuring(false);
    }

    fn pending_spec(&self) -> Option<RunSpec> {
        self.session
            .borrow()
            .pending
            .as_ref()
            .map(|pending| pending.spec.clone())
    }

    fn is_running(&self) -> bool {
        self.running
    }

    fn is_paused(&self) -> bool {
        false
    }

    fn is_done(&self) -> bool {
        self.done
    }

    fn error(&self) -> Option<&str> {
        // Mirrored from the session in `tick`: validation failures and typed async terminal errors
        // are both surfaced here; cancellation remains a successful terminal state.
        self.error.as_deref()
    }

    fn updates(&self) -> usize {
        self.iter
    }

    fn target(&self) -> usize {
        self.target
    }

    fn curve(&self) -> &Curve {
        &self.curve
    }

    fn first_threshold_crossing(&self, _threshold: f32) -> Option<CurveCrossing> {
        self.session.borrow().first_crossing
    }

    fn display_lanes(&self) -> &[Vec<f32>] {
        &self.display_obs
    }

    fn live_obs(&self) -> Option<&[f32]> {
        None
    }

    fn render_env(&self) -> &str {
        &self.render_env
    }
}

// Unit tests run in a browser-hosted wasm harness: this crate cannot be built natively (eframe is
// taken with `default-features = false`, so winit has no native platform backend), and this module
// explicitly selects `run_in_browser`. Nothing here requests a WebGPU adapter — the tests exercise
// boundary validation, the owner state machine, terminal guard, and checked memory arithmetic.
#[cfg(all(test, target_arch = "wasm32"))]
mod tests;
