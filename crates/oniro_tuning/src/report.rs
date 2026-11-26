//! The invocation report: what was tuned, what won on the tune seeds, and what held up on the
//! held-out test seeds.

use crate::error::{Result, TuneError};
use crate::objective::{POLICY_COST_ATTR, TRANSITIONS_ATTR};
use crate::space::OverlaySpace;
use crate::tuner::TuneSpec;
use crate::{config, runtime, space};
use atune::id::TrialNumber;
use atune::study::{FinalReport, Study};
use atune::trial::{FrozenTrial, Intermediate, TrialState};
use oniro::policy_export;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::{fs, process};

/// The version of the `report.json` format.
pub const REPORT_VERSION: u32 = 1;

/// A tuning run's results, written as `report.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TuneReport {
    /// Format version; [`REPORT_VERSION`].
    pub version: u32,
    /// The study name.
    pub study: String,
    /// The invocation directory.
    pub invocation: PathBuf,
    /// The `oniro-tune` build that wrote this report; its backend is the invocation's.
    pub build: Build,
    /// The trial budget of the run that wrote this report.
    pub budget_trials: u64,
    /// Trial counts by state.
    pub counts: TrialCounts,
    /// Whether the run was cancelled.
    pub cancelled: bool,
    /// The study-level error that stopped optimization, if any (failed trials are not errors).
    pub error: Option<String>,
    /// The best trial by the tune-seed aggregate.
    pub best: Option<TrialSummary>,
    /// The held-out re-ranking, when the protocol has test seeds and a trial completed.
    pub held_out: Option<HeldOut>,
    /// Why the held-out re-ranking failed, if it did.
    pub held_out_error: Option<String>,
    /// The untuned base config on the same test seeds, when enabled and re-ranking succeeded.
    pub baseline: Option<Baseline>,
    /// Why the baseline failed, if it did.
    pub baseline_error: Option<String>,
    /// Whether early stopping ended the study after a trial met every minimum on every tune seed.
    #[serde(default)]
    pub stopped_on_gate: bool,
    /// The recommended trial's final acceptance results on the selected seeds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate: Option<GateReport>,
    /// Why the acceptance runs failed, if they did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_error: Option<String>,
    /// Every trial in number order.
    pub trials: Vec<TrialSummary>,
}

/// An `oniro-tune` build, recorded as the invocation's `build.toml` and in every report.
///
/// Oniro's compiled backend changes run values (see [`runtime::compiled_backend`]), so an
/// invocation runs only under a build with the backend it was created with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Build {
    /// The `oniro_tuning` package version.
    pub version: String,
    /// Oniro's compiled compute backend: `cpu`, or `gpu` in a `wedge` build.
    pub backend: String,
    /// The enabled `oniro_tuning` features.
    pub features: Vec<String>,
}

impl Build {
    /// This executable's build.
    #[must_use]
    pub fn current() -> Self {
        let features = [
            ("sqlite", cfg!(feature = "sqlite")),
            ("wedge", cfg!(feature = "wedge")),
        ]
        .into_iter()
        .filter(|(_, enabled)| *enabled)
        .map(|(name, _)| name.to_owned())
        .collect();
        Self {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            backend: runtime::compiled_backend().to_owned(),
            features,
        }
    }
}

/// Trial counts by state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TrialCounts {
    /// All trials in the journal.
    pub total: u64,
    /// Completed with a value.
    pub complete: u64,
    /// Stopped by the scheduler.
    pub pruned: u64,
    /// Failed (including cancelled and timed-out trials).
    pub failed: u64,
    /// Neither finished nor failed over (running, waiting or paused).
    pub unfinished: u64,
}

/// A trial's latest intermediate score, serialized as `[step, value]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "(u64, f64)", into = "(u64, f64)")]
#[non_exhaustive]
pub struct LastReport {
    /// The step the trial reported at: its segment's cumulative steps, or its fidelity rung.
    pub step: u64,
    /// The objective value it reported there.
    pub value: f64,
}

impl LastReport {
    /// Records the intermediate objective `value` reported at `step`.
    #[must_use]
    pub const fn new(step: u64, value: f64) -> Self {
        Self { step, value }
    }
}

impl From<(u64, f64)> for LastReport {
    fn from((step, value): (u64, f64)) -> Self {
        Self::new(step, value)
    }
}

impl From<LastReport> for (u64, f64) {
    fn from(report: LastReport) -> Self {
        (report.step, report.value)
    }
}

/// A trial's state, score, sampled parameters and run directories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TrialSummary {
    /// The per-study trial number.
    pub number: u64,
    /// `complete`, `pruned`, `failed`, `running`, `waiting` or `paused`.
    pub state: String,
    /// The tune-seed aggregate, for a completed trial.
    pub value: Option<f64>,
    /// The last reported step and value, for a segmented or multi-fidelity trial.
    pub last_report: Option<LastReport>,
    /// The sampled configuration, as written at each dotted key.
    pub params: BTreeMap<String, String>,
    /// The trial's run directories, relative to the invocation.
    pub runs: Vec<String>,
    /// Atune constraints in order: best-return minimum, last-return minimum, parameter cap, MAC
    /// cap, omitting unset entries; atune treats `<= 0` as feasible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints: Option<Vec<f64>>,
    /// The environment transitions each of the trial's runs collected, in order: one entry per
    /// segment of a segmented trial (a fork child's list starts at its own first segment), else
    /// one. Absent for a multi-seed fan and for a GPU-resident run, which counts none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transitions: Option<Vec<u64>>,
    /// Estimated policy model cost for the sampled configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_cost: Option<PolicyCost>,
}

/// Estimated policy model cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct PolicyCost {
    /// Number of learned policy parameters.
    pub parameters: usize,
    /// Estimated multiply-adds for one policy forward pass.
    pub multiply_adds: usize,
    /// Parameter storage bytes.
    pub bytes: usize,
}

impl PolicyCost {
    /// The report's form of Oniro's estimate.
    #[must_use]
    pub(crate) const fn estimated(cost: policy_export::PolicyCost) -> Self {
        Self {
            parameters: cost.parameters,
            multiply_adds: cost.multiply_adds,
            bytes: cost.bytes,
        }
    }
}

impl TrialSummary {
    /// Whether the trial met every set minimum on every tune seed.
    #[must_use]
    pub fn feasible(&self) -> Option<bool> {
        self.constraints
            .as_ref()
            .map(|values| values.iter().all(|value| *value <= 0.0))
    }
}

/// Final acceptance scores for the recommended trial.
///
/// Each selected seed must exceed every set minimum. Retrain mode starts from scratch.
/// Checkpoint mode evaluates saved weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct GateReport {
    /// Minimum the best curve score must exceed; unsupported for checkpoint evaluations.
    pub best_floor: Option<f64>,
    /// Minimum the last curve score or checkpoint score must exceed.
    pub last_floor: Option<f64>,
    /// The trial whose configuration ran.
    pub trial: u64,
    /// Training length, in steps. Checkpoint mode reports the length used to train the saved
    /// weights.
    pub steps: u64,
    /// Whether every run passed.
    pub passed: bool,
    /// One run per selected seed, in seed order.
    pub runs: Vec<GateRun>,
}

/// One final acceptance result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct GateRun {
    /// The explicit `run.seed`.
    pub seed: u64,
    /// The best in-run evaluation, or the checkpoint return when `evaluation` is present.
    pub best: f64,
    /// The last in-run evaluation, or the checkpoint return when `evaluation` is present.
    pub last: f64,
    /// Whether this run exceeded every set minimum.
    pub passed: bool,
    /// The run directory, relative to the invocation.
    pub run: String,
    /// How many in-run evaluations the run recorded.
    #[serde(default)]
    pub points: u64,
    /// The in-run evaluation curve in order: every point, or the last 4096 of a longer run.
    #[serde(default)]
    pub curve: Vec<f64>,
    /// Greedy checkpoint evaluation used in checkpoint-held-out acceptance; absent for retrained
    /// acceptance runs, which are judged from their full in-run curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<f64>,
}

/// The top tune-ranked trials re-ranked on held-out test seeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct HeldOut {
    /// The trial with the best test-seed aggregate.
    pub best: Option<u64>,
    /// Whether the test seeds picked a different trial than the tune seeds did.
    pub best_changed_under_test: bool,
    /// The re-evaluated trials in tune-rank order.
    pub entries: Vec<HeldOutEntry>,
}

/// One re-evaluated trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct HeldOutEntry {
    /// The trial number.
    pub number: u64,
    /// The tune-seed aggregate.
    pub tune_value: f64,
    /// The test-seed aggregate; `None` when a test run failed, so the trial has no held-out value.
    pub test_value: Option<f64>,
    /// Positive when the trial looked better on its tune seeds than on the test seeds; `None`
    /// without a test value.
    pub overfit_gap: Option<f64>,
}

/// The base config with only the space's fixed overrides, measured on the test seeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Baseline {
    /// The test-seed aggregate, comparable with [`HeldOutEntry::test_value`].
    pub value: f64,
    /// Each test seed's value, in seed order.
    pub values: Vec<f64>,
    /// The atune test seeds (`run.seed` is each reduced to 63 bits).
    pub seeds: Vec<u64>,
    /// The training length of each run.
    pub steps: u64,
    /// The fixed overrides applied to the base config.
    pub overrides: BTreeMap<String, String>,
    /// The run directories, relative to the invocation.
    pub runs: Vec<String>,
}

impl Baseline {
    pub(crate) fn write(&self, path: &Path) -> Result<()> {
        write_json(self, path)
    }

    pub(crate) fn read(path: &Path) -> Result<Self> {
        let text = config::read_bounded(path, 1024 * 1024)?;
        serde_json::from_str(&text).map_err(|error| {
            TuneError::Invocation(format!("{} is invalid: {error}", path.display()))
        })
    }
}

/// Replaces `path` with `value` as JSON (written to a sibling, synced, then renamed).
pub(crate) fn write_json<T: Serialize>(value: &T, path: &Path) -> Result<()> {
    let mut text = serde_json::to_string_pretty(value)
        .map_err(|error| TuneError::Invocation(format!("could not encode JSON: {error}")))?;
    text.push('\n');
    let temporary = path.with_extension(format!("json.{}.tmp", process::id()));
    let result = (|| {
        use std::io::Write as _;
        let mut file = File::create(&temporary)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(Into::into)
}

#[must_use]
fn summarize(
    trial: &FrozenTrial,
    space: &OverlaySpace,
    runs: &BTreeMap<u64, Vec<String>>,
    constraints: Option<Vec<f64>>,
) -> TrialSummary {
    let number = trial.number.get();
    let params = trial
        .params
        .iter()
        .filter(|(name, _)| space.schema().contains(name))
        .map(|(name, value)| {
            let rendered = trial
                .distributions
                .get(name)
                .or_else(|| space.schema().distribution(name))
                .and_then(|distribution| space::render_param(name, distribution, *value).ok())
                .unwrap_or_else(|| value.to_string());
            (name.clone(), rendered)
        })
        .collect();
    TrialSummary {
        number,
        state: trial.state.as_str().to_owned(),
        value: trial
            .values
            .as_ref()
            .and_then(|values| values.first().copied())
            .filter(|_| trial.state == TrialState::Complete),
        last_report: trial
            .intermediates
            .last()
            .and_then(|Intermediate { step, values }| {
                values.first().map(|&value| LastReport::new(*step, value))
            }),
        params,
        runs: runs.get(&number).cloned().unwrap_or_default(),
        constraints,
        transitions: trial
            .user_attrs
            .get(TRANSITIONS_ATTR)
            .and_then(|value| serde_json::from_value(value.clone()).ok()),
        policy_cost: trial
            .user_attrs
            .get(POLICY_COST_ATTR)
            .and_then(|value| serde_json::from_value(value.clone()).ok()),
    }
}

/// Groups `runs/t<number>-*` directories by trial number.
#[must_use]
fn runs_by_trial(invocation: &Path) -> BTreeMap<u64, Vec<String>> {
    let mut grouped: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    let Ok(entries) = fs::read_dir(invocation.join("runs")) else {
        return grouped;
    };
    for entry in entries.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let Some(number) = name
            .strip_prefix('t')
            .and_then(|rest| rest.split('-').next())
            .and_then(|digits| digits.parse::<u64>().ok())
        else {
            continue;
        };
        grouped
            .entry(number)
            .or_default()
            .push(format!("runs/{name}"));
    }
    for runs in grouped.values_mut() {
        runs.sort();
    }
    grouped
}

/// Selects the run for the highest segment index, breaking duplicate-index ties by path.
///
/// Oniro names trial runs `t<trial>-s<seed>-g<segment>` and may append a collision suffix.
/// Lexical path order does not preserve numeric segment order (`g10` sorts before `g2`).
#[must_use]
pub(crate) fn latest_segment_run(runs: &[String]) -> Option<&str> {
    runs.iter()
        .filter_map(|run| segment_index(run).map(|index| (index, run.as_str())))
        .max_by(|(left_index, left_path), (right_index, right_path)| {
            left_index
                .cmp(right_index)
                .then_with(|| left_path.cmp(right_path))
        })
        .map(|(_, path)| path)
}

#[must_use]
fn segment_index(run: &str) -> Option<u64> {
    let name = Path::new(run).file_name()?.to_str()?;
    let mut parts = name.split('-');
    parts.next()?.strip_prefix('t')?.parse::<u64>().ok()?;
    parts.next()?.strip_prefix('s')?.parse::<u64>().ok()?;
    parts.next()?.strip_prefix('g')?.parse::<u64>().ok()
}

pub(crate) struct ReportInput<'a> {
    pub study: &'a Study,
    pub space: &'a OverlaySpace,
    pub spec: &'a TuneSpec,
    pub invocation: &'a Path,
    pub budget_trials: u64,
    pub cancelled: bool,
    pub error: Option<String>,
    pub reevaluation: Option<atune::Result<FinalReport>>,
    pub baseline: Option<Result<Baseline>>,
}

impl TuneReport {
    pub(crate) fn build(input: ReportInput<'_>) -> Result<Self> {
        let ReportInput {
            study,
            space,
            spec,
            invocation,
            budget_trials,
            cancelled,
            error,
            reevaluation,
            baseline,
        } = input;
        let view = study.view()?;
        let runs = runs_by_trial(invocation);
        let mut counts = TrialCounts::default();
        let mut trials: Vec<TrialSummary> = Vec::new();
        let constraints = |trial: &FrozenTrial| -> Result<Option<Vec<f64>>> {
            if (spec.floors().is_none()
                && spec.gate.max_params.is_none()
                && spec.gate.max_macs.is_none())
                || trial.state != TrialState::Complete
            {
                return Ok(None);
            }
            Ok(study.trial_constraints(trial.id)?)
        };
        for trial in view.all() {
            counts.total += 1;
            match trial.state {
                TrialState::Complete => counts.complete += 1,
                TrialState::Pruned => counts.pruned += 1,
                TrialState::Failed => counts.failed += 1,
                _ => counts.unfinished += 1,
            }
            trials.push(summarize(trial, space, &runs, constraints(trial)?));
        }
        trials.sort_by_key(|trial| trial.number);
        let best = match study.best_trial()? {
            Some(trial) => Some(summarize(&trial, space, &runs, constraints(&trial)?)),
            None => None,
        };
        let (held_out, held_out_error) = match reevaluation {
            None => (None, None),
            Some(Err(error)) => (None, Some(error.to_string())),
            Some(Ok(report)) => (
                Some(HeldOut {
                    best: report.best.map(TrialNumber::get),
                    best_changed_under_test: report.best_changed_under_test(),
                    entries: report
                        .entries
                        .iter()
                        .map(|entry| HeldOutEntry {
                            number: entry.number.get(),
                            tune_value: entry.tune_value,
                            test_value: Some(entry.test_value).filter(|v| v.is_finite()),
                            overfit_gap: Some(entry.overfit_gap).filter(|v| v.is_finite()),
                        })
                        .collect(),
                }),
                None,
            ),
        };
        let (baseline, baseline_error) = match baseline {
            None => (None, None),
            Some(Ok(baseline)) => (Some(baseline), None),
            Some(Err(error)) => (None, Some(error.to_string())),
        };
        Ok(Self {
            version: REPORT_VERSION,
            study: spec.name.clone(),
            invocation: invocation.to_path_buf(),
            build: Build::current(),
            budget_trials,
            counts,
            cancelled,
            error,
            best,
            held_out,
            held_out_error,
            baseline,
            baseline_error,
            stopped_on_gate: false,
            gate: None,
            gate_error: None,
            trials,
        })
    }

    /// Replaces `path` with this report (written to a sibling, synced, then renamed).
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Invocation`] if the report cannot be encoded, and an I/O error if the
    /// sibling cannot be created, written or synced, or cannot be renamed over `path`.
    pub fn write(&self, path: &Path) -> Result<()> {
        write_json(self, path)
    }

    /// Reads a report written by [`TuneReport::write`].
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Invocation`] if `path` cannot be opened, is not UTF-8, is not a valid
    /// report or has another report version, [`TuneError::ResourceCap`] if it exceeds the read
    /// limit, and an I/O error if reading it fails.
    pub fn read(path: &Path) -> Result<Self> {
        let text = config::read_bounded(path, 64 * 1024 * 1024)?;
        let report: Self = serde_json::from_str(&text).map_err(|error| {
            TuneError::Invocation(format!("{} is invalid: {error}", path.display()))
        })?;
        if report.version != REPORT_VERSION {
            return Err(TuneError::Invocation(format!(
                "report version {} is not {REPORT_VERSION}",
                report.version
            )));
        }
        Ok(report)
    }

    /// The trial a caller should deploy: the held-out best when re-ranking ran, else the tune best.
    ///
    /// With score limits, atune ranks trials that meet every limit ahead of the others. It then
    /// uses tune scores for the study winner and held-out scores for the test winner.
    #[must_use]
    pub fn recommended(&self) -> Option<&TrialSummary> {
        let held_out_best = self.held_out.as_ref().and_then(|held_out| held_out.best);
        let number = held_out_best.or_else(|| self.best.as_ref().map(|best| best.number))?;
        self.trials.iter().find(|trial| trial.number == number)
    }

    /// A terminal summary.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        let counts = self.counts;
        let _ = writeln!(
            out,
            "study `{}`: {} trial(s) of {} budgeted — {} complete, {} pruned, {} failed{}",
            self.study,
            counts.total,
            self.budget_trials,
            counts.complete,
            counts.pruned,
            counts.failed,
            if counts.unfinished > 0 {
                format!(", {} unfinished", counts.unfinished)
            } else {
                String::new()
            }
        );
        let _ = writeln!(
            out,
            "build: oniro-tune {}, {} backend{}",
            self.build.version,
            self.build.backend,
            if self.build.features.is_empty() {
                String::new()
            } else {
                format!(", features {}", self.build.features.join(", "))
            }
        );
        if self.cancelled {
            let _ = writeln!(
                out,
                "cancelled: resume with `oniro-tune resume {}`",
                self.invocation.display()
            );
        }
        if let Some(error) = &self.error {
            let _ = writeln!(out, "optimization stopped: {error}");
        }
        match &self.best {
            Some(best) => {
                let _ = writeln!(
                    out,
                    "best on tune seeds: trial {} = {:.6}",
                    best.number,
                    best.value.unwrap_or(f64::NAN)
                );
            }
            None => {
                let _ = writeln!(out, "no trial completed");
            }
        }
        self.render_measurements(&mut out);
        if let Some(recommended) = self.recommended() {
            let _ = writeln!(out, "recommended trial {}:", recommended.number);
            for (key, value) in &recommended.params {
                let _ = writeln!(out, "  {key} = {value}");
            }
            if let Some(transitions) = &recommended.transitions {
                let per_run: Vec<String> = transitions.iter().map(u64::to_string).collect();
                let _ = writeln!(
                    out,
                    "  environment transitions per run: {}",
                    per_run.join(", ")
                );
            }
            if let Some(cost) = recommended.policy_cost {
                let _ = writeln!(
                    out,
                    "  policy cost: {} parameters, {} multiply-adds, {} bytes",
                    cost.parameters, cost.multiply_adds, cost.bytes
                );
            }
        }
        out
    }

    /// The held-out results and base-score comparison from [`Self::render`].
    fn render_measurements(&self, out: &mut String) {
        if let Some(held_out) = &self.held_out {
            let _ = writeln!(out, "held-out test seeds (tune rank order):");
            let _ = writeln!(
                out,
                "  {:>6}  {:>14}  {:>14}  {:>12}",
                "trial", "tune", "test", "overfit gap"
            );
            for entry in &held_out.entries {
                let marker = if Some(entry.number) == held_out.best {
                    "*"
                } else {
                    " "
                };
                let cell = |value: Option<f64>, width: usize| {
                    value.map_or_else(
                        || format!("{:>width$}", "failed"),
                        |v| format!("{v:>width$.6}"),
                    )
                };
                let _ = writeln!(
                    out,
                    "{marker} {:>6}  {:>14.6}  {}  {}",
                    entry.number,
                    entry.tune_value,
                    cell(entry.test_value, 14),
                    cell(entry.overfit_gap, 12)
                );
            }
            if held_out.best_changed_under_test {
                let _ = writeln!(
                    out,
                    "note: the test seeds chose a different trial than the tune seeds"
                );
            }
        }
        if let Some(error) = &self.held_out_error {
            let _ = writeln!(out, "held-out re-ranking failed: {error}");
        }
        if let Some(baseline) = &self.baseline {
            let _ = writeln!(
                out,
                "untuned score on the same test seeds: {:.6}",
                baseline.value
            );
            let best_test = self.held_out.as_ref().and_then(|held_out| {
                held_out
                    .entries
                    .iter()
                    .find(|entry| Some(entry.number) == held_out.best)
            });
            if let Some(test_value) = best_test.and_then(|entry| entry.test_value) {
                let _ = writeln!(
                    out,
                    "held-out winner minus untuned score: {:+.6}",
                    test_value - baseline.value
                );
            }
        }
        if let Some(error) = &self.baseline_error {
            let _ = writeln!(out, "untuned score failed: {error}");
        }
        self.render_gate(out);
    }

    /// Early stopping and acceptance results from [`Self::render`].
    fn render_gate(&self, out: &mut String) {
        if self.stopped_on_gate {
            let _ = writeln!(
                out,
                "Stopped after a trial met every target on every tuning seed."
            );
        }
        if let Some(gate) = &self.gate {
            let floor = |floor: Option<f64>| {
                floor.map_or_else(|| "unset".to_owned(), |value| format!("> {value}"))
            };
            let _ = writeln!(
                out,
                "acceptance checks (best {}, last {}) for trial {} at {} steps: {}",
                floor(gate.best_floor),
                floor(gate.last_floor),
                gate.trial,
                gate.steps,
                if gate.passed { "PASSED" } else { "FAILED" }
            );
            for run in &gate.runs {
                if let Some(value) = run.evaluation {
                    let _ = writeln!(
                        out,
                        "  seed {}: checkpoint score {:.6} {}",
                        run.seed,
                        value,
                        if run.passed { "passed" } else { "failed" }
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  seed {}: best {:.6}, last {:.6} {}",
                        run.seed,
                        run.best,
                        run.last,
                        if run.passed { "passed" } else { "failed" }
                    );
                }
            }
        }
        if let Some(error) = &self.gate_error {
            let _ = writeln!(out, "acceptance checks failed: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Baseline, Build, GateReport, GateRun, HeldOut, HeldOutEntry, LastReport, REPORT_VERSION,
        TrialCounts, TrialSummary, TuneReport, latest_segment_run,
    };
    use std::collections::BTreeMap;
    use std::fs;

    #[test]
    fn gate_runs_without_checkpoint_evaluation_deserialize() {
        let json = serde_json::json!({
            "seed": 7,
            "best": 2.0,
            "last": 1.5,
            "passed": true,
            "run": "runs/gate-s7-g0",
            "points": 2,
            "curve": [2.0, 1.5]
        });
        let run: GateRun = serde_json::from_value(json).expect("from_value succeeds");
        assert_eq!(run.evaluation, None);
    }

    #[test]
    fn last_report_keeps_its_step_value_pair_on_the_wire() {
        let report = LastReport::new(40, 1.5);
        assert_eq!(
            serde_json::to_string(&report).expect("to_string succeeds"),
            "[40,1.5]"
        );
        assert_eq!(
            serde_json::from_str::<LastReport>("[40,1.5]").expect("from_str succeeds"),
            report
        );
    }

    #[must_use]
    fn trial(number: u64, value: f64) -> TrialSummary {
        TrialSummary {
            number,
            state: "complete".to_owned(),
            value: Some(value),
            last_report: None,
            params: BTreeMap::from([("ppo.clip".to_owned(), format!("{value}"))]),
            runs: vec![format!("runs/t{number:05}-s1-g0")],
            constraints: None,
            transitions: None,
            policy_cost: None,
        }
    }

    #[test]
    fn latest_segment_run_uses_numeric_index_and_deterministic_ties() {
        let runs = vec![
            "runs/t00000-s7-g10".to_owned(),
            "runs/t00000-s7-g2".to_owned(),
            "runs/t00000-s7-g10-1".to_owned(),
        ];
        assert_eq!(latest_segment_run(&runs), Some("runs/t00000-s7-g10-1"));
        assert_eq!(
            latest_segment_run(&runs.into_iter().rev().collect::<Vec<_>>()),
            Some("runs/t00000-s7-g10-1")
        );
        assert_eq!(latest_segment_run(&[]), None);
    }

    #[test]
    fn reports_round_trip_and_recommend_the_held_out_best() {
        let report = TuneReport {
            version: REPORT_VERSION,
            study: "s".to_owned(),
            invocation: "/tmp/i".into(),
            build: Build::current(),
            budget_trials: 2,
            counts: TrialCounts {
                total: 2,
                complete: 2,
                ..TrialCounts::default()
            },
            cancelled: false,
            error: None,
            best: Some(trial(0, 2.0)),
            held_out: Some(HeldOut {
                best: Some(1),
                best_changed_under_test: true,
                entries: vec![
                    HeldOutEntry {
                        number: 0,
                        tune_value: 2.0,
                        test_value: Some(0.5),
                        overfit_gap: Some(1.5),
                    },
                    HeldOutEntry {
                        number: 1,
                        tune_value: 1.0,
                        test_value: Some(0.9),
                        overfit_gap: Some(0.1),
                    },
                    HeldOutEntry {
                        number: 2,
                        tune_value: 0.8,
                        test_value: None,
                        overfit_gap: None,
                    },
                ],
            }),
            held_out_error: None,
            baseline: Some(Baseline {
                value: 0.4,
                values: vec![0.4],
                seeds: vec![7],
                steps: 10,
                overrides: BTreeMap::from([("train.algo".to_owned(), "ppo".to_owned())]),
                runs: vec!["runs/baseline-s7-g0".to_owned()],
            }),
            baseline_error: None,
            stopped_on_gate: false,
            gate: None,
            gate_error: None,
            trials: vec![trial(0, 2.0), trial(1, 1.0)],
        };
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let path = dir.path().join("report.json");
        report.write(&path).expect("write succeeds");
        report.write(&path).expect("write succeeds");
        assert_eq!(
            TuneReport::read(&path).expect("TuneReport::read succeeds"),
            report
        );
        assert_eq!(
            report.recommended().expect("recommended succeeds").number,
            1
        );
        let text = report.render();
        assert!(text.contains("different trial"), "{text}");
        assert!(text.contains("recommended trial 1"), "{text}");
        assert!(
            text.contains("held-out winner minus untuned score: +0.500000"),
            "{text}"
        );
        assert!(text.contains("failed"), "{text}");
        assert_eq!(
            fs::read_dir(dir.path()).expect("read_dir succeeds").count(),
            1
        );
    }

    /// With score limits, atune favors trials that meet them on their tune and test seeds. The
    /// test-seed winner can differ from the tune-seed winner. The report also shows final
    /// acceptance results.
    #[test]
    fn gated_reports_recommend_the_held_out_best_and_render_acceptance() {
        let gated = |number: u64, value: f64, constraint: f64| TrialSummary {
            constraints: Some(vec![constraint]),
            ..trial(number, value)
        };
        let entry = |number: u64, test_value: f64| HeldOutEntry {
            number,
            tune_value: 1.0,
            test_value: Some(test_value),
            overfit_gap: Some(0.0),
        };
        let mut report = TuneReport {
            version: REPORT_VERSION,
            study: "s".to_owned(),
            invocation: "/tmp/i".into(),
            build: Build::current(),
            budget_trials: 3,
            counts: TrialCounts::default(),
            cancelled: false,
            error: None,
            best: Some(gated(1, 1.0, -1.0)),
            held_out: Some(HeldOut {
                best: Some(0),
                best_changed_under_test: true,
                entries: vec![entry(0, 0.9), entry(1, 0.5), entry(2, 0.7)],
            }),
            held_out_error: None,
            baseline: None,
            baseline_error: None,
            stopped_on_gate: true,
            gate: Some(GateReport {
                best_floor: Some(-250.0),
                last_floor: Some(-300.0),
                trial: 2,
                steps: 200,
                passed: false,
                runs: vec![GateRun {
                    seed: 0,
                    best: -183.8,
                    last: -338.9,
                    passed: false,
                    run: "runs/gate-s0-g0".to_owned(),
                    points: 2,
                    curve: vec![-183.8, -338.9],
                    evaluation: None,
                }],
            }),
            gate_error: None,
            trials: vec![gated(0, 2.0, 0.5), gated(1, 1.0, -1.0), gated(2, 0.8, 0.0)],
        };
        assert_eq!(report.trials[0].feasible(), Some(false));
        assert_eq!(report.trials[2].feasible(), Some(true));
        // Trial 0 missed a tune target but had the best held-out score.
        assert_eq!(
            report.recommended().expect("recommended succeeds").number,
            0
        );
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let path = dir.path().join("report.json");
        report.write(&path).expect("write succeeds");
        assert_eq!(
            TuneReport::read(&path).expect("TuneReport::read succeeds"),
            report
        );
        let text = report.render();
        assert!(
            text.contains("Stopped after a trial met every target on every tuning seed."),
            "{text}"
        );
        assert!(
            text.contains(
                "acceptance checks (best > -250, last > -300) for trial 2 at 200 steps: FAILED"
            ),
            "{text}"
        );
        assert!(
            text.contains("seed 0: best -183.800000, last -338.900000 failed"),
            "{text}"
        );
        // Without a held-out best (every re-run failed), the tune best stands.
        report.held_out.as_mut().expect("the value is present").best = None;
        assert_eq!(
            report.recommended().expect("recommended succeeds").number,
            1
        );
        let gate = report.gate.as_mut().expect("the value is present");
        gate.best_floor = None;
        gate.last_floor = Some(5.0);
        assert!(
            report.render().contains(
                "acceptance checks (best unset, last > 5) for trial 2 at 200 steps: FAILED"
            )
        );
    }
}
