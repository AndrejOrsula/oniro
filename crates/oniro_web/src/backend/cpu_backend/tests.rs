use super::super::display;
use super::{CpuBackend, MAX_DISPLAY_STEPS_PER_FRAME, PRETRAINED_POLICIES};
use crate::backend::cpu_backend::TEST_CONSOLE_JSON_RECORDS;
use crate::config;
use display::DisplayContractError;
use eframe::egui;
use oniro::browser_measurement::{
    BrowserMeasurementIdentity, BrowserMeasurementStatus, BrowserMeasurementTier,
    BrowserSmoothnessReporter,
};
use oniro_web_ui::{CurveCrossing, MAX_NUM_ENVS, MAX_SHOWN_LANES, PlaygroundBackend, RunSpec};
use std::cell::{Cell, RefCell};
use std::mem;
use std::rc::Rc;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
fn cpu_smoothness_lifecycle_serializes_intervals_and_one_terminal_summary() {
    let mut backend = CpuBackend::new(None);
    let identity = BrowserMeasurementIdentity::try_new(
        1,
        "ppo",
        "Pendulum-v1",
        42,
        BrowserMeasurementTier::Cpu,
    )
    .expect("CPU measurement identity should be valid");
    backend.smoothness_reporter = Some(BrowserSmoothnessReporter::new(identity));
    let event = oniro::MetricEvent::new(3, "train", "action.smoothness")
        .with_value("version", 1.0)
        .with_value("dimensions", 1.0)
        .with_value("window_decisions", 256.0)
        .with_value("windows", 1.0)
        .with_value("decisions", 4.0)
        .with_value("spectral_decisions", 4.0)
        .with_value("first_differences", 3.0)
        .with_value("third_differences", 1.0)
        .with_value("saturation_decisions", 4.0)
        .with_value("dimension.0.spectral_sm", 0.25)
        .with_value("dimension.0.mean_abs_first_difference", 0.5)
        .with_value("dimension.0.mean_abs_third_difference", 1.0)
        .with_value("dimension.0.saturation_fraction", 0.25)
        .with_value("spectral_sm", 0.25)
        .with_value("mean_abs_first_difference", 0.5)
        .with_value("mean_abs_third_difference", 1.0)
        .with_value("saturation_fraction", 0.25);
    let interval = backend
        .record_smoothness(event)
        .expect("smoothness interval should record")
        .expect("smoothness interval should be returned");
    assert!(
        interval.contains("\"kind\":\"interval\""),
        "recorded smoothness event must serialize as an interval: {interval}"
    );
    assert!(
        interval.contains("\"run_id\":\"1\""),
        "interval must retain the measurement run id: {interval}"
    );

    let summary = backend
        .finish_smoothness_record(BrowserMeasurementStatus::Stopped)
        .expect("terminal smoothness summary should serialize");
    assert!(
        summary.contains("\"kind\":\"summary\""),
        "finished reporter must serialize a terminal summary: {summary}"
    );
    assert!(
        summary.contains("\"status\":\"stopped\""),
        "summary must preserve the stopped status: {summary}"
    );
    assert!(
        summary.contains("\"intervals\":1"),
        "summary must count the one recorded interval: {summary}"
    );
    assert!(
        backend
            .finish_smoothness_record(BrowserMeasurementStatus::Failed,)
            .is_none(),
        "smoothness reporter must emit only one terminal summary"
    );
}

/// The wasm build lists every registered family, in name order.
#[wasm_bindgen_test]
fn the_wasm_registry_lists_every_family() {
    let names: Vec<&str> = oniro::list_algos().into_iter().map(|a| a.name).collect();
    assert_eq!(
        names,
        [
            "dqn",
            "dreamer",
            "ppo",
            "q_learning",
            "reinforce",
            "sac",
            "tdmpc2"
        ],
        "the wasm registry must list every family"
    );
}

/// The CPU picker must not offer discrete environments for `sac`, whose browser stepper
/// rejects them. `cartpole` is the first `ENVS` row and the shared UI selects it on algo
/// change.
#[wasm_bindgen_test]
fn sac_is_never_offered_a_discrete_env() {
    let backend = CpuBackend::new(None);
    let envs: Vec<String> = backend
        .envs_for("sac")
        .into_iter()
        .map(|e| e.name)
        .collect();
    assert!(
        !envs.iter().any(|e| e == "cartpole"),
        "cartpole is the default landing env after an algo switch and sac cannot step it: {envs:?}"
    );
    assert!(
        envs.iter().any(|e| e == "pendulum"),
        "sac must still keep the continuous envs it CAN step: {envs:?}"
    );
}

/// The CPU Pages picker keeps the discrete MountainCar demo and omits its continuous variant
/// for every otherwise compatible browser family. The latter remains a core capability, but
/// a direct autostart URL must receive a refusal instead of bypassing the picker.
#[wasm_bindgen_test]
fn cpu_picker_curates_mountaincar_variants_and_rejects_direct_omitted_start() {
    let backend = CpuBackend::new(None);
    let mut mountaincar_families = 0;
    let web_algos = oniro::list_algos()
        .into_iter()
        .filter(|algo| algo.web_enabled);
    for algo in web_algos {
        let envs: Vec<String> = backend
            .envs_for(algo.name)
            .into_iter()
            .map(|env| env.name)
            .collect();
        assert!(
            !envs.iter().any(|env| env == "mountaincarcontinuous"),
            "{} must not offer mountaincarcontinuous: {envs:?}",
            algo.name
        );
        if oniro::cpu_browser_combination_error(algo.name, "mountaincar").is_none() {
            assert!(
                envs.iter().any(|env| env == "mountaincar"),
                "{} can step discrete mountaincar, so keep it in the picker: {envs:?}",
                algo.name
            );
            mountaincar_families += 1;
        }
    }
    assert!(
        mountaincar_families > 0,
        "at least one family must retain MountainCar"
    );
    assert!(
        oniro::can_run("sac", "mountaincarcontinuous", false),
        "picker curation must not remove the core/native capability"
    );
    let registry_error = oniro::cpu_browser_combination_error("dqn", "mountaincarcontinuous")
        .expect("dqn must retain its registry-owned CPU-tier refusal");
    let unsupported = RunSpec {
        algo: "dqn".to_string(),
        env: "mountaincarcontinuous".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    };
    assert_eq!(
        super::cpu_spec_error(&unsupported, &backend.roster),
        Some(registry_error),
        "dqn refusal must match the registry-owned CPU tier error"
    );

    let spec = RunSpec {
        algo: "sac".to_string(),
        env: "mountaincarcontinuous".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    };
    let mut backend = CpuBackend::new(None);
    backend.start(&spec);
    assert_eq!(
        backend.error(),
        Some("mountaincarcontinuous is not offered by the CPU browser picker"),
        "direct autostart must report that the environment is omitted from the picker"
    );
    assert!(
        backend.trainer.is_none(),
        "omitted autostart must not construct a trainer"
    );
}

/// Native/offline-only additions must leave the existing CPU page picker roster intact,
/// including its MountainCarContinuous curation.
#[wasm_bindgen_test]
fn cpu_picker_roster_remains_the_existing_18_cells() {
    let backend = CpuBackend::new(None);
    let expected: &[(&str, &[&str])] = &[
        (
            "dreamer",
            &[
                "cartpole",
                "mountaincar",
                "acrobot",
                "pendulum",
                "pointmass",
            ],
        ),
        ("ppo", &["cartpole", "mountaincar", "acrobot"]),
        ("reinforce", &["cartpole", "mountaincar", "acrobot"]),
        ("sac", &["pendulum", "pointmass"]),
        (
            "tdmpc2",
            &[
                "cartpole",
                "mountaincar",
                "acrobot",
                "pendulum",
                "pointmass",
            ],
        ),
    ];
    let mut count = 0;
    for (algo, expected_envs) in expected {
        let envs: Vec<_> = backend
            .envs_for(algo)
            .into_iter()
            .map(|env| env.name)
            .collect();
        let expected_envs: Vec<String> =
            expected_envs.iter().map(|env| (*env).to_string()).collect();
        assert_eq!(envs, expected_envs, "{algo} CPU browser roster");
        count += envs.len();
    }
    assert_eq!(
        count, 18,
        "CPU picker must retain its 18 curated algo/environment cells"
    );
}

/// fixture leg (wasm side): CPU picker family roster, order, defaults and solved bars are
/// registry-driven. Environment availability also applies the documented Pages curation;
/// native `capability_matrix.rs` pins the broader registry capability data.
#[wasm_bindgen_test]
fn the_cpu_picker_mirrors_the_registry_browser_data() {
    let backend = CpuBackend::new(None);
    let offered: Vec<String> = backend.algos().into_iter().map(|a| a.name).collect();
    let expected: Vec<&str> = oniro::list_algos()
        .iter()
        .filter(|a| a.web_enabled)
        .map(|a| a.name)
        .collect();
    assert_eq!(
        offered, expected,
        "the picker roster must equal the registry's web-enabled families in registry order"
    );
    for algo in oniro::list_algos() {
        assert_eq!(
            backend.default_iterations(algo.name),
            algo.browser_cpu_default_iterations,
            "{}: default iterations must come from the registry",
            algo.name
        );
        assert_eq!(
            backend.default_num_envs(algo.name),
            algo.browser_cpu_default_num_envs,
            "{}: default num_envs must come from the registry",
            algo.name
        );
        assert_eq!(
            backend.max_num_envs(algo.name),
            algo.browser_cpu_max_num_envs.min(MAX_NUM_ENVS),
            "{}: the envs cap must come from the registry",
            algo.name
        );
    }
    for env in oniro::list_envs() {
        assert_eq!(
            backend.solved_threshold(env.name),
            env.solved_threshold,
            "{}: the solved bar must come from the registry",
            env.name
        );
    }
}

/// Every pair the picker offers must satisfy the browser stepper's action-space contract too, not
/// just `can_run` — symmetrically for the reinforce/ppo × continuous direction. The restriction
/// is the registry-owned `AlgoInfo::web_spaces`, the same typed data `cpu_spec_error`
/// enforces through `oniro::cpu_browser_combination_error`.
#[wasm_bindgen_test]
fn every_offered_pair_matches_its_browser_steppers_action_space() {
    let backend = CpuBackend::new(None);
    let kinds: Vec<(String, oniro::ActionKind)> = oniro::list_envs()
        .into_iter()
        .map(|e| (e.name.to_string(), e.action_kind))
        .collect();
    for algo in oniro::list_algos() {
        if !algo.web_enabled {
            continue;
        }
        for env in backend.envs_for(algo.name) {
            let kind = kinds
                .iter()
                .find(|(name, _)| *name == env.name)
                .map(|(_, k)| *k)
                .expect("the picker only lists registered envs");
            assert!(
                algo.web_spaces.contains(&kind),
                "the picker offers {} × {}, which its browser stepper rejects",
                algo.name,
                env.name
            );
        }
    }
}

/// Drift guard for the same filter: `AlgoInfo::web_spaces` is DECLARED per family next to its
/// trainer, and the test above only re-derives that same data — it would stay green if oniro
/// grew (or lost) a browser stepper while the declaration went stale. So ask `oniro` itself,
/// through the very call the Train button makes: a pair the declaration EXCLUDES must be
/// refused by `build_step_trainer` (that error is what the filter spares the user), and a pair
/// it OFFERS must actually build, or the filter is over-tight and hides a cell that trains
/// fine. Two steppers, one per direction of the restriction. (The native
/// `capability_matrix.rs` fixture sweeps every family × kind; this wasm leg keeps the
/// wasm-linked registry accurate too.)
#[wasm_bindgen_test]
fn the_registry_web_spaces_agree_with_oniros_step_trainers() {
    // `steps` maps 1:1 onto the trainer's iteration budget, so 2 keeps construction real
    // (`iterations >= 1`) without training anything — nothing is stepped here.
    let build = |algo: &str, env: &str| {
        let cfg = config::build_run_config(algo, env, 0, 2, 1)
            .unwrap_or_else(|e| panic!("{algo} × {env} must produce a RunConfig: {e}"));
        oniro::build_step_trainer(&cfg)
    };
    assert!(
        build("sac", "cartpole").is_err(),
        "sac's browser stepper rejects Discrete, so the table must keep excluding cartpole"
    );
    assert!(
        build("reinforce", "pendulum").is_err(),
        "reinforce's browser stepper rejects Continuous, so pendulum must stay excluded"
    );
    assert!(
        build("sac", "pendulum").is_ok(),
        "sac × pendulum is offered by the picker, so oniro must be able to build it"
    );
    assert!(
        build("reinforce", "cartpole").is_ok(),
        "reinforce × cartpole is offered by the picker, so oniro must be able to build it"
    );
}

#[wasm_bindgen_test]
fn empty_or_invalid_display_rows_are_explicit_errors() {
    assert_eq!(
        display::validate_display_rows(&[], 1),
        Err(DisplayContractError::RowCount {
            expected: 1,
            actual: 0,
        }),
        "missing display row must report the expected and actual row counts"
    );
    assert_eq!(
        display::validate_display_rows(&[Vec::new()], 1),
        Err(DisplayContractError::EmptyObservation),
        "empty observation row must be rejected"
    );
    assert_eq!(
        display::validate_display_rows(&[vec![f32::NAN]], 1),
        Err(DisplayContractError::NonFiniteObservation),
        "non-finite observation row must be rejected"
    );
    assert_eq!(
        display::validate_display_rows(&[vec![0.0, 1.0]], 1),
        Ok(()),
        "finite nonempty observation row must pass validation"
    );
}

#[wasm_bindgen_test]
fn initial_display_requests_one_step_even_without_elapsed_time() {
    assert_eq!(
        display::requested_display_steps(false, 0),
        1,
        "first frame must request one display step at zero elapsed time"
    );
    assert_eq!(
        display::requested_display_steps(true, 0),
        0,
        "later frame must request no catch-up steps at zero elapsed time"
    );

    let calls = Rc::new(Cell::new(0));
    let mut stepper = ScriptedDisplayStepper::new(&calls, |_| vec![vec![0.0]]);
    let mut observations = Vec::new();
    display::advance_display_with_budget(
        &mut stepper,
        display::requested_display_steps(false, 0),
        1,
        &mut observations,
        || 100.0,
    )
    .expect("initial display step should succeed");

    assert_eq!(
        calls.get(),
        1,
        "initial display request must perform one step"
    );
    assert_eq!(
        observations,
        vec![vec![0.0]],
        "initial display step must populate observations"
    );
}

#[wasm_bindgen_test]
fn first_tick_populates_display_observations_at_zero_cadence() {
    let calls = Rc::new(Cell::new(0));
    let requested_width = Rc::new(Cell::new(0));
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(RecordingDisplayStepper::new(
        &calls,
        &requested_width,
        false,
        None,
    )));

    backend.tick(&egui::Context::default(), 0.0, 2);

    assert_eq!(
        calls.get(),
        1,
        "first tick must populate missing display observations"
    );
    assert_eq!(
        requested_width.get(),
        2,
        "first tick must request both display lanes"
    );
    assert_eq!(
        backend.display_lanes(),
        &[vec![0.0], vec![0.0]],
        "first tick must expose observations for both lanes"
    );
}

#[wasm_bindgen_test]
fn existing_display_observations_do_not_advance_at_zero_cadence() {
    let calls = Rc::new(Cell::new(0));
    let requested_width = Rc::new(Cell::new(0));
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(RecordingDisplayStepper::new(
        &calls,
        &requested_width,
        false,
        None,
    )));
    backend.display_obs = vec![vec![1.0], vec![2.0]];

    backend.tick(&egui::Context::default(), 0.0, 2);

    assert_eq!(
        calls.get(),
        0,
        "zero cadence must not advance existing observations"
    );
    assert_eq!(
        backend.display_lanes(),
        &[vec![1.0], vec![2.0]],
        "zero cadence must preserve existing lane observations"
    );
    assert!(
        backend.trainer.is_some(),
        "zero cadence must keep the active trainer"
    );
}

#[wasm_bindgen_test]
fn display_budget_allows_slow_first_step_and_stops_catch_up_at_budget() {
    let slow_calls = Rc::new(Cell::new(0));
    let mut stepper = ScriptedDisplayStepper::new(&slow_calls, |_| vec![vec![0.0]]);
    display::advance_display_with_budget(&mut stepper, 10, 1, &mut Vec::new(), || 8.1)
        .expect("slow display step should succeed");
    assert_eq!(
        slow_calls.get(),
        1,
        "one indivisible call may exceed budget"
    );

    let cheap_calls = Rc::new(Cell::new(0));
    let mut stepper = ScriptedDisplayStepper::new(&cheap_calls, |_| vec![vec![0.0]]);
    let elapsed_calls = Rc::new(Cell::new(0.0_f32));
    let clock_calls = Rc::clone(&elapsed_calls);
    display::advance_display_with_budget(&mut stepper, 10, 1, &mut Vec::new(), move || {
        let elapsed = clock_calls.get() + 2.0;
        clock_calls.set(elapsed);
        elapsed
    })
    .expect("catch-up display step should succeed");
    assert_eq!(cheap_calls.get(), 4, "cheap steps continue through 8 ms");
}

#[wasm_bindgen_test]
fn display_catch_up_is_capped_at_thirty_individual_steps() {
    let calls = Rc::new(Cell::new(0));
    let mut stepper = ScriptedDisplayStepper::new(&calls, |_| vec![vec![0.0]]);
    display::advance_display_with_budget(&mut stepper, 45, 1, &mut Vec::new(), || 0.0)
        .expect("capped display steps should succeed");
    assert_eq!(
        calls.get(),
        MAX_DISPLAY_STEPS_PER_FRAME,
        "catch-up must stop at the per-frame step cap"
    );
}

#[wasm_bindgen_test]
fn invalid_intermediate_display_result_stops_catch_up_immediately() {
    let calls = Rc::new(Cell::new(0));
    let mut stepper = ScriptedDisplayStepper::new(&calls, |call| {
        if call == 1 {
            vec![vec![0.0]]
        } else {
            vec![Vec::new()]
        }
    });
    let mut observations = vec![vec![7.0]];
    let result =
        display::advance_display_with_budget(&mut stepper, 5, 1, &mut observations, || 0.0);

    assert_eq!(
        calls.get(),
        2,
        "catch-up must stop on the first invalid intermediate row"
    );
    assert_eq!(
        result,
        Err(DisplayContractError::EmptyObservation),
        "invalid intermediate row must return its contract error"
    );
    assert_eq!(
        observations,
        vec![vec![7.0]],
        "a failed request renders nothing"
    );
}

struct RecordingDisplayStepper {
    calls: Rc<Cell<usize>>,
    requested_width: Rc<Cell<usize>>,
    finished: bool,
    fault: Option<DisplayFault>,
    rows: Vec<Vec<f32>>,
}

/// How a [`RecordingDisplayStepper`] fails its display requests.
#[derive(Clone, Copy)]
enum DisplayFault {
    /// A typed `display_step` error.
    Error,
    /// An empty row, which only the page's row contract catches.
    EmptyRow,
}

impl RecordingDisplayStepper {
    fn new(
        calls: &Rc<Cell<usize>>,
        requested_width: &Rc<Cell<usize>>,
        finished: bool,
        fault: Option<DisplayFault>,
    ) -> Self {
        Self {
            calls: Rc::clone(calls),
            requested_width: Rc::clone(requested_width),
            finished,
            fault,
            rows: Vec::new(),
        }
    }
}

/// Answers display call `n` (from 1) with `script(n)`, counting calls.
struct ScriptedDisplayStepper {
    calls: Rc<Cell<usize>>,
    script: fn(usize) -> Vec<Vec<f32>>,
    rows: Vec<Vec<f32>>,
}

impl ScriptedDisplayStepper {
    #[must_use]
    fn new(calls: &Rc<Cell<usize>>, script: fn(usize) -> Vec<Vec<f32>>) -> Self {
        Self {
            calls: Rc::clone(calls),
            script,
            rows: Vec::new(),
        }
    }
}

impl oniro::StepTrainer for ScriptedDisplayStepper {
    fn step(&mut self) -> oniro::Result<Option<oniro::StepUpdate>> {
        Ok(None)
    }

    fn updates(&self) -> usize {
        0
    }

    fn target(&self) -> usize {
        1
    }

    fn finished(&self) -> bool {
        false
    }

    fn mean_returns(&self) -> &[f32] {
        &[]
    }

    fn observation(&self) -> &[f32] {
        &[]
    }

    fn display_step(&mut self, _m: usize, _steps: usize) -> oniro::Result<&[Vec<f32>]> {
        let call = self.calls.get() + 1;
        self.calls.set(call);
        self.rows = (self.script)(call);
        Ok(&self.rows)
    }
}

struct NonFiniteReturnStepper;

/// Ends two episodes on its first update and one on its second.
struct BurstReturnStepper {
    returns: Vec<f32>,
    updates: usize,
    rows: Vec<Vec<f32>>,
}

impl oniro::StepTrainer for BurstReturnStepper {
    fn step(&mut self) -> oniro::Result<Option<oniro::StepUpdate>> {
        let fresh: &[f32] = if self.updates == 0 {
            &[1.0, 2.0]
        } else {
            &[9.0]
        };
        self.returns.extend_from_slice(fresh);
        self.updates += 1;
        Ok(Some(oniro::StepUpdate::new(self.updates - 1, 0.0, 0.0)))
    }

    fn updates(&self) -> usize {
        self.updates
    }

    fn target(&self) -> usize {
        2
    }

    fn finished(&self) -> bool {
        self.updates >= 2
    }

    fn mean_returns(&self) -> &[f32] {
        &self.returns
    }

    fn observation(&self) -> &[f32] {
        &[0.0]
    }

    fn display_step(&mut self, m: usize, _steps: usize) -> oniro::Result<&[Vec<f32>]> {
        self.rows.resize(m, vec![0.0]);
        Ok(&self.rows)
    }
}

#[wasm_bindgen_test]
fn cpu_curve_crossing_reports_the_update_not_the_point() {
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(BurstReturnStepper {
        returns: Vec::new(),
        updates: 0,
        rows: Vec::new(),
    }));
    backend.training = true;

    // A frame may stop at its time budget, so tick until the run completes.
    for _ in 0..16 {
        if backend.is_done() {
            break;
        }
        backend.tick(&egui::Context::default(), 1.0, 1);
    }

    assert!(
        backend.is_done(),
        "burst-return trainer must finish within the tick budget"
    );
    assert_eq!(
        backend.curve().values(),
        &[1.0, 2.0, 9.0],
        "CPU curve must retain every episode return in order"
    );
    assert_eq!(
        backend.first_threshold_crossing(2.0),
        Some(CurveCrossing {
            point_index: 1,
            iteration: 1,
        }),
        "threshold 2.0 must report the first crossing's update and point"
    );
    assert_eq!(
        backend.first_threshold_crossing(5.0),
        Some(CurveCrossing {
            point_index: 2,
            iteration: 2,
        }),
        "threshold 5.0 must report the first crossing's update and point"
    );
    assert_eq!(
        backend.first_threshold_crossing(10.0),
        None,
        "threshold above all returns must have no crossing"
    );
}

impl oniro::StepTrainer for NonFiniteReturnStepper {
    fn step(&mut self) -> oniro::Result<Option<oniro::StepUpdate>> {
        Ok(Some(oniro::StepUpdate::new(0, f32::NAN, 0.0)))
    }

    fn updates(&self) -> usize {
        0
    }

    fn target(&self) -> usize {
        1
    }

    fn finished(&self) -> bool {
        false
    }

    fn mean_returns(&self) -> &[f32] {
        &[]
    }

    fn observation(&self) -> &[f32] {
        &[0.0]
    }
}

#[wasm_bindgen_test]
fn non_finite_cpu_return_is_rejected_before_curve_commit() {
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(NonFiniteReturnStepper));
    backend.training = true;

    backend.tick(&egui::Context::default(), 1.0, 1);

    assert!(
        backend.curve().is_empty(),
        "non-finite return must not be committed to the curve"
    );
    assert!(
        backend.trainer.is_none(),
        "trainer with a non-finite return must be dropped"
    );
    assert!(
        !backend.is_running(),
        "invalid return must terminalize the run"
    );
    assert!(
        !backend.is_done(),
        "invalid return must not mark the run completed"
    );
    assert!(
        backend
            .error()
            .is_some_and(|error| error.contains("non-finite mean return")),
        "CPU backend must report the non-finite return failure"
    );
}

#[wasm_bindgen_test]
fn cpu_tier_is_available_before_webgpu_probe_completes() {
    let probe = Rc::new(RefCell::new(None));
    let mut backend = CpuBackend::new_with_probe(probe.clone());

    assert!(
        backend.tier_available(),
        "CPU tier must be available before the WebGPU probe completes"
    );
    assert_eq!(
        backend.tier(),
        "CPU · WASM",
        "unresolved probe must leave the backend on CPU WASM"
    );
    *probe.borrow_mut() = Some(oniro::WebGpuCapability {
        adapter_name: "late adapter".to_string(),
        is_software: false,
        max_buffer_size: 4096,
        max_storage_buffer_binding_size: 2048,
    });
    backend.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        backend.tier_available(),
        "late WebGPU capability must not disable CPU tier availability"
    );
    assert_eq!(
        backend.tier(),
        "CPU · WebGPU available",
        "completed probe must update the tier label"
    );
    assert_eq!(
        backend.device_label().as_deref(),
        Some("late adapter"),
        "completed probe must expose its adapter label"
    );
}

impl oniro::StepTrainer for RecordingDisplayStepper {
    fn step(&mut self) -> oniro::Result<Option<oniro::StepUpdate>> {
        Ok(None)
    }

    fn updates(&self) -> usize {
        0
    }

    fn target(&self) -> usize {
        1
    }

    fn finished(&self) -> bool {
        self.finished
    }

    fn mean_returns(&self) -> &[f32] {
        &[]
    }

    fn observation(&self) -> &[f32] {
        &[]
    }

    fn display_step(&mut self, m: usize, _steps: usize) -> oniro::Result<&[Vec<f32>]> {
        self.calls.set(self.calls.get() + 1);
        self.requested_width.set(m);
        match self.fault {
            Some(DisplayFault::Error) => {
                return Err(oniro::OniroError::Component(
                    "synthetic display failure".to_string(),
                ));
            }
            Some(DisplayFault::EmptyRow) => self.rows = vec![Vec::new()],
            None => self.rows.resize(m, vec![0.0]),
        }
        Ok(&self.rows)
    }
}

#[wasm_bindgen_test]
fn display_failure_terminalizes_once_and_drops_the_trainer() {
    let calls = Rc::new(Cell::new(0));
    let requested_width = Rc::new(Cell::new(0));
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(RecordingDisplayStepper::new(
        &calls,
        &requested_width,
        false,
        Some(DisplayFault::EmptyRow),
    )));
    backend.training = false;

    let context = egui::Context::default();
    backend.tick(&context, 1.0, 1);
    assert_eq!(calls.get(), 1, "invalid display row must be requested once");
    assert!(
        backend.trainer.is_none(),
        "invalid display result must drop the trainer"
    );
    assert!(
        !backend.is_running(),
        "invalid display result must terminalize the run"
    );
    assert!(
        !backend.is_done(),
        "invalid display result must not mark the run completed"
    );
    assert!(
        backend
            .error()
            .expect("the terminal failure must stay visible")
            .contains("empty observation"),
        "empty observation failure must remain visible"
    );

    backend.tick(&context, 1.0, 1);
    assert_eq!(calls.get(), 1, "a terminal failure must not be retried");
}

#[wasm_bindgen_test]
fn a_typed_display_error_terminalizes_with_its_message() {
    let calls = Rc::new(Cell::new(0));
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(RecordingDisplayStepper::new(
        &calls,
        &Rc::default(),
        false,
        Some(DisplayFault::Error),
    )));

    backend.tick(&egui::Context::default(), 1.0, 1);

    assert_eq!(
        calls.get(),
        1,
        "typed display failure must occur on the first request"
    );
    assert!(
        backend.trainer.is_none(),
        "typed display failure must drop the trainer"
    );
    assert!(
        backend
            .error()
            .is_some_and(|error| error.contains("synthetic display failure")),
        "typed display error message must remain visible"
    );
}

#[wasm_bindgen_test]
fn display_rows_are_copied_into_the_page_buffers_in_place() {
    let calls = Rc::new(Cell::new(0));
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(RecordingDisplayStepper::new(
        &calls,
        &Rc::default(),
        false,
        None,
    )));
    backend.display_obs = vec![vec![1.0], vec![2.0]];
    let rows = backend.display_obs.as_ptr();
    let first_row = backend.display_obs.first().map(Vec::as_ptr);
    // One display step is due this frame.
    backend.display_accum = 1.0;

    backend.tick(&egui::Context::default(), 0.0, 2);

    assert_eq!(calls.get(), 1, "one due display step must be requested");
    assert_eq!(
        backend.display_lanes(),
        &[vec![0.0], vec![0.0]],
        "copied observations must update both page lanes"
    );
    assert_eq!(
        backend.display_obs.as_ptr(),
        rows,
        "the page reuses its row list"
    );
    assert_eq!(
        backend.display_obs.first().map(Vec::as_ptr),
        first_row,
        "the page reuses each row"
    );
}

#[wasm_bindgen_test]
fn finished_tick_with_invalid_final_display_emits_only_failed_summary() {
    TEST_CONSOLE_JSON_RECORDS.with(|records| records.borrow_mut().clear());

    let calls = Rc::new(Cell::new(0));
    let requested_width = Rc::new(Cell::new(0));
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(RecordingDisplayStepper::new(
        &calls,
        &requested_width,
        true,
        Some(DisplayFault::EmptyRow),
    )));
    backend.training = true;
    let identity = BrowserMeasurementIdentity::try_new(
        1,
        "ppo",
        "Pendulum-v1",
        42,
        BrowserMeasurementTier::Cpu,
    )
    .expect("CPU measurement identity should be valid");
    backend.smoothness_reporter = Some(BrowserSmoothnessReporter::new(identity));

    let context = egui::Context::default();
    backend.tick(&context, 1.0, 1);

    assert_eq!(
        calls.get(),
        1,
        "finished trainer must attempt one final display step"
    );
    assert!(
        backend.trainer.is_none(),
        "invalid final display must drop the trainer"
    );
    assert!(
        !backend.is_running(),
        "invalid final display must terminalize the run"
    );
    assert!(
        !backend.is_done(),
        "invalid final display must not mark the run completed"
    );
    assert!(
        backend
            .error()
            .is_some_and(|error| error.contains("empty observation")),
        "invalid final observation failure must remain visible"
    );

    backend.tick(&context, 1.0, 1);
    backend.stop();
    backend.reset();

    let records = TEST_CONSOLE_JSON_RECORDS.with(|records| mem::take(&mut *records.borrow_mut()));
    assert_eq!(
        records.len(),
        1,
        "terminal actions must not emit duplicates"
    );
    let record = records
        .first()
        .expect("one summary record was asserted above");
    assert!(
        record.contains("\"kind\":\"summary\""),
        "terminal display failure must emit a summary: {record}"
    );
    assert!(
        record.contains("\"status\":\"failed\""),
        "summary must report failed status: {record}"
    );
    assert!(
        !record.contains("\"status\":\"completed\""),
        "invalid final display must not emit completed status: {record}"
    );
    assert!(
        !record.contains("\"kind\":\"interval\""),
        "invalid final display must not emit an interval: {record}"
    );
}

#[wasm_bindgen_test]
fn live_display_width_is_capped_before_step_and_validation() {
    let calls = Rc::new(Cell::new(0));
    let requested_width = Rc::new(Cell::new(0));
    let mut backend = CpuBackend::new(None);
    backend.trainer = Some(Box::new(RecordingDisplayStepper::new(
        &calls,
        &requested_width,
        false,
        None,
    )));
    backend.training = false;

    backend.tick(&egui::Context::default(), 1.0, 4096);

    assert_eq!(
        calls.get(),
        1,
        "large requested width must still perform one display step"
    );
    assert_eq!(
        requested_width.get(),
        MAX_SHOWN_LANES,
        "display request must be capped before stepping"
    );
    assert_eq!(
        backend.display_lanes().len(),
        MAX_SHOWN_LANES,
        "validated display width must stay within the lane cap"
    );
    assert!(
        backend.trainer.is_some(),
        "valid capped display must keep the trainer"
    );
    assert!(
        backend.error().is_none(),
        "valid capped display must not report an error"
    );
}

/// Every watch link loads its shipped artifact into a watcher for its own cell.
#[wasm_bindgen_test]
fn shipped_policies_load_and_watch_their_cells() {
    macro_rules! shipped {
        ($name:literal) => {
            (
                $name,
                &include_bytes!(concat!("../../../policies/", $name, ".policy.json"))[..],
                &include_bytes!(concat!("../../../policies/", $name, ".safetensors"))[..],
            )
        };
    }
    let files = [
        shipped!("cartpole"),
        shipped!("acrobot"),
        shipped!("pendulum"),
    ];
    assert_eq!(
        files.len(),
        PRETRAINED_POLICIES.len(),
        "every shipped policy entry must have a fixture artifact"
    );
    let backend = CpuBackend::new(None);
    let links = backend.pretrained_policies();
    for (shipped, link) in PRETRAINED_POLICIES.iter().zip(&links) {
        let (_, manifest, weights) = files
            .iter()
            .find(|(name, ..)| *name == shipped.name)
            .unwrap_or_else(|| panic!("{} has no test fixture", shipped.name));
        let manifest_json: serde_json::Value =
            serde_json::from_slice(manifest).expect("shipped policy manifest should parse as JSON");
        assert_eq!(
            manifest_json
                .get("weights")
                .and_then(serde_json::Value::as_str),
            Some(format!("{}.safetensors", shipped.name).as_str()),
            "{} manifest must name its matching weights artifact",
            shipped.name
        );
        let policy = oniro::LoadedPolicy::from_bytes(manifest, weights)
            .unwrap_or_else(|error| panic!("{}: {error}", shipped.name));
        assert_eq!(
            policy.family(),
            shipped.algo,
            "{} policy family must match its registry link",
            shipped.name
        );
        assert!(
            oniro_web_ui::is_same_origin_policy_url(&link.manifest_url),
            "{} manifest URL must be same-origin: {}",
            shipped.name,
            link.manifest_url
        );
        assert!(
            link.manifest_url
                .ends_with(&format!("/policies/{}.policy.json", shipped.name)),
            "{} manifest URL must point to its shipped policy file: {}",
            shipped.name,
            link.manifest_url
        );
        let config = config::build_run_config(shipped.algo, shipped.env, 0, 2, 1)
            .expect("shipped policy run config should build");
        let mut watcher = oniro::build_policy_watcher(&config, policy).unwrap_or_else(|error| {
            panic!("{} cannot watch {}: {error}", shipped.name, shipped.env)
        });
        // A solving policy never terminates CartPole or Pendulum; the evaluation horizon
        // must still end its episodes so Watch can show a return.
        watcher.display_step(1, 1_000).expect("display step");
        assert!(
            !watcher.watch_episode_returns().is_empty(),
            "{} never finished an episode of {}",
            shipped.name,
            shipped.env
        );
    }
}
