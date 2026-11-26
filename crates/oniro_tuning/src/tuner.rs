//! Tuning invocations: the persisted spec, the on-disk layout, the study, and resume.
//!
//! An invocation is one directory that owns everything a tuning run produces:
//!
//! ```text
//! <invocation>/
//!   tuning.toml   the TuneSpec (protocol, budget, shapes), written once
//!   space.toml    the search-space overlay, written once
//!   base.toml     the normalized base RunConfig, written once
//!   build.toml    the creating build's version, Oniro backend and features, written once
//!   study.atj     the atune study journal (or study.db with the `sqlite` feature)
//!   runs/         every Oniro run directory: trials `t<trial>-s<seed>-g<segment>` (Oniro appends
//!                 `-<n>` on a name collision), baselines `baseline-s<seed>-g0` and acceptance
//!                 runs `gate-s<seed>-g0`
//!   checkpoint-eval/ seeded config views used to evaluate saved checkpoints on held-out seeds
//!   logs/         worker-process stderr, one file per operation
//!   curves/       per recorded segment checkpoint, the chain's in-run curve up to it, which a
//!                 PBT fork child continues
//!   baseline.json the measured baseline, reused on resume
//!   report.json   the latest TuneReport, replaced after every run or resume
//!   lock          held exclusively by the process driving the invocation
//! ```
//!
//! [`Invocation::try_new`] validates the spec, space and base config completely before creating
//! the directory, so a refused invocation leaves nothing behind. [`Invocation::open`] reloads the
//! inputs and the journal; running it again continues the same study. Only a build with the
//! recorded Oniro backend runs it, because the backend changes run values.

use crate::config::{BaseConfig, MAX_CONFIG_BYTES};
use crate::error::{Result, TuneError};
use crate::objective::{
    ChainEnd, FIDELITY_KEY, Gate, GateMeasurement, GateStop, ObjectiveContext, OniroObjective,
    TrialShape,
};
use crate::plan::{Admission, MAX_TRIALS, SegmentPlan};
use crate::report::{Baseline, Build, GateReport, GateRun, ReportInput, TrialSummary, TuneReport};
use crate::runtime::{Cancellation, InProcess, Runtime, WorkerProcesses};
use crate::space::OverlaySpace;
use crate::{plan, report, runtime, space};
use atune::sampler::Dehb;
use atune::scheduler::Scheduler;
use atune::storage::Storage;
use atune::study::{Budget, Direction, Study, StudyConfig, StudyLoadOutcome, StudyLocator};
use sha2::Sha256;
use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::config;
pub use crate::spec::{
    AggregateKind, GateSpec, HeldOutKind, MAX_GPU_EVAL_EPISODES, PairingKind, SPEC_VERSION,
    SamplerKind, SchedulerKind, TuneSpec,
};
use atune::id::{StudyId, WorkerId};
use atune::study::FinalReport;
use oniro::policy_export;
use oniro::policy_export::ExportOptions;
use std::collections::BTreeMap;
use std::time::SystemTime;
use std::{fs, path, time};

/// Process-level options that are not part of the persisted spec.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// The `oniro-tune` executable that serves `worker` requests; required when operations run in
    /// worker processes. The CLI passes its own path.
    pub worker_program: Option<PathBuf>,
    /// Cancellation for this run.
    pub cancel: Cancellation,
    /// A new trial budget (counting existing trials); `None` keeps the spec's.
    pub trials: Option<u64>,
    /// Wall-clock budget: no new trial starts after it expires. Running trials finish, followed by
    /// held-out ranking and the base run.
    pub time_budget: Option<Duration>,
}

/// A created or reopened tuning invocation.
#[derive(Debug)]
pub struct Invocation {
    dir: PathBuf,
    spec: TuneSpec,
    space: OverlaySpace,
    base: Arc<BaseConfig>,
    build: Build,
}

/// The recommended trial's latest checkpoint, resolved inside the invocation.
struct RecommendedRun<'a> {
    /// Run reference as recorded in the trial report.
    run: &'a str,
    /// Resolved directory of the completed checkpoint run.
    path: PathBuf,
}

/// The budget and exclusive lock acquired to drive an invocation.
struct InvocationClaim {
    /// Validated trial budget.
    trials: u64,
    /// File keeping the invocation locked until the report is written.
    lock: File,
}

impl Drop for InvocationClaim {
    /// Unlock explicitly: a worker forked before it execs holds a copy of the file, which would
    /// otherwise keep the lock until that exec.
    fn drop(&mut self) {
        let _ = self.lock.unlock();
    }
}

const SPEC_FILE: &str = "tuning.toml";
const SPACE_FILE: &str = "space.toml";
const BASE_FILE: &str = "base.toml";
const BUILD_FILE: &str = "build.toml";
const REPORT_FILE: &str = "report.json";
const BASELINE_FILE: &str = "baseline.json";
const LOCK_FILE: &str = "lock";
/// The trial number the baseline's test seeds derive from; trials never reach it, so under
/// independent pairing the baseline seeds differ from every trial's.
const BASELINE_TRIAL: u64 = u64::MAX;

impl Invocation {
    /// Validates the inputs and creates a fresh invocation directory at `dir`.
    ///
    /// `dir` must not exist; its parent is created if needed. `base_toml` of `None` uses Oniro's
    /// default config.
    ///
    /// # Errors
    ///
    /// Returns an error if `space_toml` or `base_toml` does not parse or validate, if the space or
    /// `spec` does not fit the base config, if `dir` already exists, or if the invocation's
    /// directories or files cannot be created or written.
    pub fn try_new(
        dir: &Path,
        mut spec: TuneSpec,
        space_toml: &str,
        base_toml: Option<&str>,
    ) -> Result<Self> {
        // Stored in the spec, so it must not depend on where `resume` later runs.
        if let Some(path) = &mut spec.export_policy {
            *path = path::absolute(&*path)?;
        }
        let space = space::parse_overlay(space_toml)?;
        let base = match base_toml {
            Some(text) => BaseConfig::from_toml_str(text)?,
            None => BaseConfig::default_config()?,
        };
        space.validate_against(&base)?;
        spec.validate(&space, &base)?;
        let spec_text = toml::to_string(&spec).map_err(|error| {
            TuneError::Invocation(format!("could not encode the spec: {error}"))
        })?;
        let build = Build::current();
        let build_text = toml::to_string(&build).map_err(|error| {
            TuneError::Invocation(format!("could not encode the build: {error}"))
        })?;

        if let Some(parent) = dir.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(dir).map_err(|error| {
            TuneError::Invocation(format!(
                "could not create the invocation {}: {error} (resume an existing invocation with \
                 `oniro-tune resume`)",
                dir.display()
            ))
        })?;
        let created = (|| {
            let dir = dir.canonicalize()?;
            dir.to_str().ok_or_else(|| {
                TuneError::Invocation(format!("{} is not a UTF-8 path", dir.display()))
            })?;
            config::write_create_new(&dir.join(SPACE_FILE), space_toml)?;
            config::write_create_new(&dir.join(BASE_FILE), base.text())?;
            config::write_create_new(&dir.join(SPEC_FILE), &spec_text)?;
            config::write_create_new(&dir.join(BUILD_FILE), &build_text)?;
            fs::create_dir(dir.join("runs"))?;
            fs::create_dir(dir.join("logs"))?;
            Ok(dir)
        })();
        match created {
            Ok(dir) => Ok(Self {
                dir,
                spec,
                space,
                base: Arc::new(base),
                build,
            }),
            Err(error) => Err(discard_partial(dir, error)),
        }
    }

    /// Reopens an invocation created by [`Invocation::try_new`].
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Invocation`] if `dir` cannot be opened, lacks `build.toml`, `runs/`
    /// or `logs/`, or holds an invalid stored file, [`TuneError::ResourceCap`] if a stored file
    /// exceeds the config size limit, and an error if the stored space or spec no longer
    /// validates against the stored base config.
    pub fn open(dir: &Path) -> Result<Self> {
        let dir = dir.canonicalize().map_err(|error| {
            TuneError::Invocation(format!(
                "cannot open the invocation {}: {error}",
                dir.display()
            ))
        })?;
        let spec_text = config::read_bounded(&dir.join(SPEC_FILE), MAX_CONFIG_BYTES)?;
        let spec: TuneSpec = toml::from_str(&spec_text).map_err(|error| {
            TuneError::Invocation(format!("{SPEC_FILE} is invalid: {}", error.message()))
        })?;
        let space = space::parse_overlay(&config::read_bounded(
            &dir.join(SPACE_FILE),
            MAX_CONFIG_BYTES,
        )?)?;
        let base = BaseConfig::from_toml_str(&config::read_bounded(
            &dir.join(BASE_FILE),
            MAX_CONFIG_BYTES,
        )?)?;
        space.validate_against(&base)?;
        let build_path = dir.join(BUILD_FILE);
        if !build_path.is_file() {
            return Err(TuneError::Invocation(format!(
                "{} has no {BUILD_FILE}, so the backend its values come from is unknown; start a \
                 new invocation",
                dir.display()
            )));
        }
        let build: Build = toml::from_str(&config::read_bounded(&build_path, MAX_CONFIG_BYTES)?)
            .map_err(|error| {
                TuneError::Invocation(format!("{BUILD_FILE} is invalid: {}", error.message()))
            })?;
        // The spec's preflights consult this build's capabilities (which cells it can run, which
        // tier `auto` resolves to), so they hold only for the backend that created the invocation.
        // Another build still opens it to read the report; `run` then refuses it by backend.
        if build.backend == runtime::compiled_backend() {
            spec.validate(&space, &base)?;
        }
        for child in ["runs", "logs"] {
            if !dir.join(child).is_dir() {
                return Err(TuneError::Invocation(format!(
                    "{} is missing `{child}/`",
                    dir.display()
                )));
            }
        }
        Ok(Self {
            dir,
            spec,
            space,
            base: Arc::new(base),
            build,
        })
    }

    /// The canonical invocation directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The persisted spec.
    #[must_use]
    pub const fn spec(&self) -> &TuneSpec {
        &self.spec
    }

    /// The search space.
    #[must_use]
    pub const fn space(&self) -> &OverlaySpace {
        &self.space
    }

    /// The build that created the invocation.
    #[must_use]
    pub const fn build(&self) -> &Build {
        &self.build
    }

    /// The path of the latest report.
    #[must_use]
    pub fn report_path(&self) -> PathBuf {
        self.dir.join(REPORT_FILE)
    }

    /// Runs (or continues) the study until its budget is spent or `options.cancel` fires, then
    /// re-ranks the best trials on the test seeds and writes `report.json`.
    ///
    /// Checks the build backend before opening the study. Trial, held-out, base, and acceptance
    /// scores must come from the same backend to be comparable.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Protocol`] if worker processes are needed without
    /// `RunOptions::worker_program`, [`TuneError::Invocation`] if this build's backend differs
    /// from the invocation's or another process holds its lock, [`TuneError::ResourceCap`] if the
    /// trial budget is out of range, and an error if the study cannot be opened, held-out
    /// re-ranking fails, the report cannot be built or written, or the recommended policy cannot
    /// be exported. A failed optimization or a cancellation is recorded in the report instead.
    pub fn run(&self, options: &RunOptions) -> Result<TuneReport> {
        let runtime: Arc<dyn Runtime> = if self.spec.workers > 1 || self.spec.isolate {
            let program = options.worker_program.clone().ok_or_else(|| {
                TuneError::Protocol(
                    "worker processes need `RunOptions::worker_program` (the oniro-tune binary)"
                        .to_owned(),
                )
            })?;
            Arc::new(WorkerProcesses::new(program, self.dir.join("logs")))
        } else {
            Arc::new(InProcess)
        };
        self.run_with(options, runtime)
    }

    /// Refuses a build whose Oniro backend differs from the one that created the invocation.
    fn check_build(&self) -> Result<()> {
        if self.build.backend != runtime::compiled_backend() {
            return Err(TuneError::Invocation(format!(
                "{} was created by a `{}`-backend build and this oniro-tune is a `{}`-backend \
                 build; Oniro's backend changes run values, so resume it with a `{}`-backend \
                 build (`wedge` selects `gpu`)",
                self.dir.display(),
                self.build.backend,
                runtime::compiled_backend(),
                self.build.backend
            )));
        }
        Ok(())
    }

    pub(crate) fn run_with(
        &self,
        options: &RunOptions,
        runtime: Arc<dyn Runtime>,
    ) -> Result<TuneReport> {
        self.check_build()?;
        let claim = self.claim(options)?;
        let trials = claim.trials;

        let spec = &self.spec;
        let default = self.base.materialize_default()?;
        let full = spec.full_steps(&default);
        let dehb = match spec.sampler {
            SamplerKind::Dehb => Some(Arc::new(Dehb::try_new_with_eta(
                spec.dehb_min_steps.unwrap_or(1),
                full,
                spec.dehb_eta,
            )?)),
            _ => None,
        };
        let gate = spec.floors();
        let study = self.open_study(trials, full, dehb.as_ref(), options)?;
        options.cancel.stop_on_cancel(study.stop_handle());
        let stop = spec
            .gate
            .stop
            .then(|| Arc::new(GateStop::new(spec.tune_seeds, study.stop_handle())));
        // If this study already has a trial that met every tune-seed minimum, start no more.
        if let Some(stop) = &stop
            && journal_meets_gate(&study)?
        {
            stop.trip();
        }

        let context = ObjectiveContext {
            names: self.space.keys().to_vec(),
            base: Arc::clone(&self.base),
            invocation: self.dir.clone(),
            runs: self.dir.join("runs"),
            source: spec.objective,
            episodes: spec.episodes,
            curve_window: spec.curve_window,
            trial_timeout: spec.trial_timeout(),
            runtime,
            cancel: options.cancel.clone(),
            admission: Arc::new(Admission::default()),
            gate,
            max_params: spec.gate.max_params,
            max_macs: spec.gate.max_macs,
            record_policy_cost: spec.export_policy.is_some(),
            save_checkpoints: spec.held_out == HeldOutKind::Checkpoints,
            stop: stop.clone(),
        };
        let objective =
            OniroObjective::new(context.clone(), self.trial_shape(dehb.as_ref(), full)?);
        let optimized = study.optimize_with(&objective);

        // Rank the top trials on held-out seeds using the saved evaluation settings.
        let reevaluate = OniroObjective::new(
            ObjectiveContext {
                stop: None,
                ..context
            },
            TrialShape::Single {
                default_steps: Some(full),
                rungs: Arc::from([]),
            },
        );
        let reevaluation = self.held_out(&study, &reevaluate, options, optimized.is_ok())?;
        let baseline = match &reevaluation {
            Some(Ok(_)) if spec.baseline && !options.cancel.is_cancelled() => {
                Some(self.baseline(&reevaluate, full))
            }
            _ => None,
        };

        let mut report = TuneReport::build(ReportInput {
            study: &study,
            space: &self.space,
            spec,
            invocation: &self.dir,
            budget_trials: trials,
            cancelled: options.cancel.is_cancelled(),
            error: optimized.as_ref().err().map(ToString::to_string),
            reevaluation,
            baseline,
        })?;
        report.stopped_on_gate = stop.as_ref().is_some_and(|stop| stop.is_met());
        if let Some(gate) = gate
            && report.error.is_none()
            && !options.cancel.is_cancelled()
        {
            self.accept(&mut report, &reevaluate, gate, full);
        }
        // Check last so cancellation during ranking, base scoring, or acceptance still appears
        // in the report.
        report.cancelled = options.cancel.is_cancelled();
        report.write(&self.report_path())?;
        let acceptance_passed =
            spec.gate.seeds.is_empty() || report.gate.as_ref().is_some_and(|gate| gate.passed);
        if let Some(out_dir) = &spec.export_policy
            && acceptance_passed
            && report.gate_error.is_none()
        {
            self.export_recommended(&report, out_dir)?;
        }
        drop(study);
        drop(claim);
        Ok(report)
    }

    /// Scores the untuned base config on test seeds, reusing `baseline.json` when available. A
    /// fixed `run.steps` value from the search space applies here too; otherwise use `full`.
    fn baseline(&self, objective: &OniroObjective, full: u64) -> Result<Baseline> {
        let path = self.dir.join(BASELINE_FILE);
        let protocol = self.spec.seed_protocol();
        let seeds: Vec<u64> = (0..protocol.test_seeds())
            .map(|replicate| protocol.test_seed(self.spec.seed, BASELINE_TRIAL, replicate))
            .collect();
        let overrides = self.space.fixed_overrides();
        let full = OniroObjective::rendered_total(&overrides, full)?;
        if path.exists() {
            let cached = Baseline::read(&path)?;
            if cached.seeds == seeds && cached.overrides == overrides && cached.steps == full {
                return Ok(cached);
            }
            return Err(TuneError::Invocation(format!(
                "{} does not match this invocation's seeds, overrides or length",
                path.display()
            )));
        }
        let completed = objective.cold_runs("baseline", &overrides, &seeds, Some(full))?;
        let values: Vec<f64> = completed.iter().map(|run| run.value).collect();
        let value = protocol.aggregate().apply(&values)?;
        let runs = completed
            .iter()
            .map(|run| config::checkpoint_reference(&self.dir, &run.run_dir))
            .collect::<Result<_>>()?;
        let baseline = Baseline {
            value,
            values,
            seeds,
            steps: full,
            overrides,
            runs,
        };
        baseline.write(&path)?;
        Ok(baseline)
    }

    /// The recommended trial's latest run: its recorded reference, and the directory it resolves
    /// to once proven to hold a completed run inside this invocation.
    fn recommended_run<'a>(&self, recommended: &'a TrialSummary) -> Result<RecommendedRun<'a>> {
        let run = report::latest_segment_run(&recommended.runs).ok_or_else(|| {
            TuneError::Invocation(format!(
                "recommended trial {} has no checkpoint run",
                recommended.number
            ))
        })?;
        Ok(RecommendedRun {
            run,
            path: config::resolve_checkpoint(&self.dir, run)?,
        })
    }

    pub(crate) fn export_recommended(&self, report: &TuneReport, out_dir: &Path) -> Result<()> {
        use sha2::Digest;
        let recommended = report.recommended().ok_or_else(|| {
            TuneError::Invocation("no completed trial is available to export".to_owned())
        })?;
        let run_path = self.recommended_run(recommended)?.path;
        let held_out_return = report
            .held_out
            .as_ref()
            .and_then(|held_out| {
                held_out
                    .entries
                    .iter()
                    .find(|entry| entry.number == recommended.number)
                    .and_then(|entry| entry.test_value)
            })
            .ok_or_else(|| {
                TuneError::Invocation(format!(
                    "recommended trial {} has no successful held-out checkpoint result to export",
                    recommended.number
                ))
            })?;
        let protocol = self.spec.seed_protocol();
        let eval_seeds: Vec<u64> = (0..protocol.test_seeds())
            .map(|replicate| {
                // Record the seeds the checkpoint evaluation actually ran with.
                config::oniro_seed(protocol.test_seed(
                    self.spec.seed,
                    recommended.number,
                    replicate,
                ))
            })
            .collect();
        let report_path = self.report_path();
        let report_bytes = fs::read(&report_path)?;
        let report_sha256 = lower_hex(&Sha256::digest(&report_bytes));
        policy_export::export_policy(
            run_path,
            out_dir,
            ExportOptions {
                held_out_return: Some(held_out_return),
                eval_seeds: Some(eval_seeds),
                oniro_commit: self.spec.oniro_commit.clone(),
                gymnasium_commit: self.spec.gymnasium_commit.clone(),
                report_sha256: Some(report_sha256),
                ..Default::default()
            },
        )
        .map_err(|error| TuneError::Oniro(error.to_string()))?;
        Ok(())
    }

    fn held_out(
        &self,
        study: &Study,
        objective: &OniroObjective,
        options: &RunOptions,
        optimized: bool,
    ) -> Result<Option<atune::Result<FinalReport>>> {
        if !optimized
            || options.cancel.is_cancelled()
            || study.best_trial()?.is_none()
            || self.spec.test_seeds == 0
            || self.spec.top_k == 0
        {
            return Ok(None);
        }
        let report = match self.spec.held_out {
            HeldOutKind::Retrain => study.reevaluate_with(objective, self.spec.top_k),
            HeldOutKind::Checkpoints => study.evaluate_checkpoints_with(objective, self.spec.top_k),
        };
        Ok(Some(report))
    }

    /// The run's trial budget, checked, and the invocation lock, held until the report is written.
    fn claim(&self, options: &RunOptions) -> Result<InvocationClaim> {
        let trials = options.trials.unwrap_or(self.spec.trials);
        if !(1..=MAX_TRIALS).contains(&trials) {
            return Err(TuneError::ResourceCap(format!(
                "trials must be 1..={MAX_TRIALS}, got {trials}"
            )));
        }
        let lock = File::create(self.dir.join(LOCK_FILE))?;
        lock.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => TuneError::Invocation(format!(
                "{} is driven by another process (its `lock` is held)",
                self.dir.display()
            )),
            TryLockError::Error(error) => TuneError::Io(error),
        })?;
        Ok(InvocationClaim { trials, lock })
    }

    /// The population schedulers' horizon: the trial length every trial ends at, unless the space
    /// tunes `run.steps`.
    #[must_use]
    fn pbt_horizon(&self, full: u64) -> Option<u64> {
        (!self.space.schema().contains(FIDELITY_KEY)).then_some(full)
    }

    /// How every trial of this invocation spends its steps.
    fn trial_shape(&self, dehb: Option<&Arc<Dehb>>, full: u64) -> Result<TrialShape> {
        let spec = &self.spec;
        Ok(match (dehb, spec.segment_steps) {
            (Some(dehb), _) => TrialShape::Fidelity {
                dehb: Arc::clone(dehb),
                full,
            },
            (None, Some(stride)) => TrialShape::Segmented {
                plan: SegmentPlan::try_new(full, stride)?,
                resume: spec.resume_segments,
                floor: spec.learn_floor,
                end: match (spec.scheduler.forks(), self.pbt_horizon(full)) {
                    (true, Some(_)) => ChainEnd::Reported,
                    (true, None) => ChainEnd::Silent,
                    (false, _) => ChainEnd::Recorded,
                },
            },
            (None, None) => TrialShape::Single {
                default_steps: spec.total_steps,
                rungs: match (spec.rung_steps, spec.asha(full)?) {
                    (Some(_), Some(asha)) => asha.ladder().rungs().into(),
                    _ => Arc::from([]),
                },
            },
        })
    }

    /// Runs acceptance checks for the recommended trial on the selected seeds and records the
    /// results or error.
    fn accept(&self, report: &mut TuneReport, objective: &OniroObjective, gate: Gate, full: u64) {
        if self.spec.gate.seeds.is_empty() {
            return;
        }
        let Some((number, params)) = report
            .recommended()
            .map(|trial| (trial.number, trial.params.clone()))
        else {
            return;
        };
        let result = if self.spec.held_out == HeldOutKind::Checkpoints {
            self.checkpoint_acceptance(report, objective, gate, number, &params, full)
        } else {
            self.acceptance(objective, gate, number, &params, full)
        };
        match result {
            Ok(accepted) => report.gate = Some(accepted),
            Err(error) => report.gate_error = Some(error.to_string()),
        }
    }

    /// Evaluates the recommended saved checkpoint on each selected seed.
    fn checkpoint_acceptance(
        &self,
        report: &TuneReport,
        objective: &OniroObjective,
        gate: Gate,
        trial: u64,
        params: &BTreeMap<String, String>,
        full: u64,
    ) -> Result<GateReport> {
        let recommended = report.recommended().ok_or_else(|| {
            TuneError::Invocation("no completed trial is available for final acceptance".to_owned())
        })?;
        let RecommendedRun {
            run,
            path: run_path,
        } = self.recommended_run(recommended)?;
        objective.reserve(self.spec.gate.seeds.len() as u64)?;
        let mut runs = Vec::with_capacity(self.spec.gate.seeds.len());
        let steps = OniroObjective::rendered_total(params, full)?;
        for &seed in &self.spec.gate.seeds {
            let value = oniro::evaluate_run_with_seed(
                &run_path,
                self.spec.episodes,
                config::oniro_seed(seed),
            )
            .map_err(|error| TuneError::Oniro(error.to_string()))?
            .mean_return();
            if !value.is_finite() {
                return Err(TuneError::Oniro(format!(
                    "final acceptance on seed {seed} produced a non-finite score"
                )));
            }
            let passed = gate.passes(value, value);
            runs.push(GateRun {
                seed,
                best: value,
                last: value,
                passed,
                run: run.to_owned(),
                points: 1,
                curve: vec![value],
                evaluation: Some(value),
            });
        }
        Ok(GateReport {
            best_floor: gate.best,
            last_floor: gate.last,
            trial,
            steps,
            passed: runs.iter().all(|run| run.passed),
            runs,
        })
    }

    /// Trains the recommended configuration from scratch on each selected seed and checks its full
    /// evaluation curve. A tuned `run.steps` keeps the trial's length; otherwise each run uses
    /// the full length.
    fn acceptance(
        &self,
        objective: &OniroObjective,
        gate: Gate,
        trial: u64,
        params: &BTreeMap<String, String>,
        full: u64,
    ) -> Result<GateReport> {
        let steps = match params.get(FIDELITY_KEY) {
            Some(raw) => raw
                .parse::<u64>()
                .map_err(|_| TuneError::Segment(format!("`{FIDELITY_KEY}` rendered as `{raw}`")))?,
            None => full,
        };
        let seeds = &self.spec.gate.seeds;
        let completed = objective.for_acceptance().cold_runs(
            "gate",
            params,
            seeds,
            (!params.contains_key(FIDELITY_KEY)).then_some(full),
        )?;
        let runs = completed
            .iter()
            .zip(seeds)
            .map(|(run, &seed)| {
                let GateMeasurement { best, last } = Gate::measure(&run.curve)?;
                Ok(GateRun {
                    seed,
                    best,
                    last,
                    passed: gate.passes(best, last),
                    run: config::checkpoint_reference(&self.dir, &run.run_dir)?,
                    points: run.curve.points(),
                    curve: run.curve.tail().to_vec(),
                    evaluation: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(GateReport {
            best_floor: gate.best,
            last_floor: gate.last,
            trial,
            steps,
            passed: runs.iter().all(|run| run.passed),
            runs,
        })
    }

    /// Opens the invocation's journal and creates or loads its study, failing over any trial a
    /// dead driver left running.
    fn open_study(
        &self,
        trials: u64,
        full: u64,
        dehb: Option<&Arc<Dehb>>,
        options: &RunOptions,
    ) -> Result<Study> {
        let spec = &self.spec;
        let storage = atune::open_storage(
            self.dir
                .join(&spec.storage)
                .to_str()
                .ok_or_else(|| TuneError::Invocation("non-UTF-8 storage path".to_owned()))?,
        )?;

        let scheduler: Option<Arc<dyn Scheduler>> = match (spec.scheduler, spec.segment_steps) {
            (SchedulerKind::Pbt, Some(stride)) => Some(Arc::new(plan::fork_safe_pbt(
                stride,
                self.space.schema(),
                self.pbt_horizon(full),
            )?)),
            (SchedulerKind::Pb2, Some(stride)) => Some(Arc::new(plan::fork_safe_pb2(
                stride,
                self.space.schema(),
                self.pbt_horizon(full),
            )?)),
            _ => spec.asha(full)?.map(|asha| {
                let scheduler: Arc<dyn Scheduler> = Arc::new(asha);
                scheduler
            }),
        };
        let mut budget = Budget::new_with_trials(trials);
        if let Some(units) = spec.fidelity_units {
            budget = budget.with_fidelity_units(units);
        }
        if let Some(time) = options.time_budget {
            // atune's default study clock is Unix-epoch milliseconds.
            let now = SystemTime::now()
                .duration_since(time::UNIX_EPOCH)
                .map_err(|error| {
                    TuneError::Invocation(format!("the clock is before 1970: {error}"))
                })?;
            let deadline = now.checked_add(time).ok_or_else(|| {
                TuneError::ResourceCap("the time budget cannot fit a deadline".to_owned())
            })?;
            budget = budget
                .with_deadline_millis(u64::try_from(deadline.as_millis()).unwrap_or(u64::MAX));
        }
        let mut builder = Study::builder()
            .storage(Arc::clone(&storage))
            .sampler(spec.search_sampler(dehb))
            .budget(budget)
            .parallelism(spec.workers)
            .policy(self.space.policy().clone());
        if let Some(scheduler) = scheduler {
            builder = builder.scheduler(scheduler);
        }
        let study = match StudyLocator::new(&*storage).find_by_name(&spec.name)? {
            StudyLoadOutcome::Loaded(id) => {
                fail_over_interrupted(&*storage, id)?;
                builder.load(id)?
            }
            StudyLoadOutcome::NotFound => builder.create(
                StudyConfig::new(spec.name.clone())
                    .with_seed(spec.seed)
                    .with_directions([Direction::Maximize])?
                    .with_space(self.space.schema().clone())
                    .with_seed_protocol(spec.seed_protocol()),
            )?,
            StudyLoadOutcome::Conflict => {
                return Err(TuneError::Invocation(format!(
                    "the journal holds more than one study named `{}`",
                    spec.name
                )));
            }
        };
        if study.seed_protocol() != spec.seed_protocol() {
            return Err(TuneError::Invocation(
                "the journal's seed protocol differs from tuning.toml".to_owned(),
            ));
        }
        Ok(study)
    }
}

/// Lowercase hexadecimal digits of a digest; digest 0.11 outputs do not implement `LowerHex`.
#[must_use]
fn lower_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

/// Whether the journal has a completed trial that met all tune-seed minimums. atune stores
/// each trial's worst constraint across its replicates.
fn journal_meets_gate(study: &Study) -> Result<bool> {
    for trial in study.view()?.completed() {
        if study
            .trial_constraints(trial.id)?
            .is_some_and(|values| values.iter().all(|value| *value <= 0.0))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Fails every trial a previous, now-dead driver left `Running`.
///
/// The invocation lock proves no other driver is alive and only the driver touches the journal, so
/// the sweep declares exclusive ownership: one observation proves each running lease stale.
fn fail_over_interrupted(storage: &dyn Storage, study: StudyId) -> Result<()> {
    use atune::storage;
    use atune::storage::FailoverPolicy;
    let policy = FailoverPolicy::new(1, WorkerId::new(u64::MAX)).with_exclusive_owner(true);
    let now = SystemTime::now()
        .duration_since(time::UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        });
    match storage::fail_over_stale(storage, study, now, &policy) {
        Ok(_) | Err(atune::Error::Unsupported(_)) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Removes an invocation directory [`Invocation::try_new`] made but could not finish, so refused
/// inputs create nothing. If the removal fails too, the returned error says so, since the
/// directory then blocks a corrected rerun at the same path.
#[must_use]
pub(crate) fn discard_partial(dir: &Path, error: TuneError) -> TuneError {
    match fs::remove_dir_all(dir) {
        Ok(()) => error,
        Err(cleanup) => TuneError::Invocation(format!(
            "{error}; the partial invocation {} could not be removed: {cleanup}",
            dir.display()
        )),
    }
}
