//! Study-level tests over a deterministic fake runtime.
//!
//! The fake stands in for Oniro's trainer only: spaces, materialization (including Oniro's real
//! config validation), seeds, the study, schedulers, journals, reports and the invocation
//! layout are all the production paths. Real training is covered by `tests/oniro_tune.rs`.

use crate::error::{Result, TuneError};
use crate::population::Arm;
use crate::report::{Baseline, Build, GateReport, HeldOut, TrialCounts, TrialSummary, TuneReport};
use crate::runtime::{
    Cancellation, Completed, Curve, ObjectiveSource, Operation, Reporter, Runtime,
};
use crate::tuner::{
    AggregateKind, GateSpec, HeldOutKind, Invocation, RunOptions, SamplerKind, SchedulerKind,
    TuneSpec,
};
use atune::study::{Study, StudyLoadOutcome};
use clap::ValueEnum;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{env, fs, result, thread};

const PPO_SPACE: &str = r#"
[space]
"train.algo"        = "choice(ppo)"
"ppo.learning_rate" = "loguniform(1e-5, 1e-2)"
"ppo.clip"          = "uniform(0.1, 0.3)"
"ppo.hidden"        = "choice(32, 64)"
"#;

const REINFORCE_SPACE: &str = "[space]\n\"train.learning_rate\" = \"loguniform(1e-4, 1e-2)\"\n";
/// [`REINFORCE_SPACE`] pinned to the CPU tier, which a `wedge` build's `auto` would not pick.
const CPU_REINFORCE_SPACE: &str = r#"
[space]
"train.learning_rate" = "loguniform(1e-4, 1e-2)"
"run.tier"            = "choice(cpu)"
"#;

/// Learning-rate schedule recorded for a fake operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunSchedule {
    /// Total schedule steps when supplied by the invocation.
    steps: Option<u64>,
    /// Schedule offset at the start of this operation.
    offset: u64,
}

/// Which operation requests cancellation from the fake runtime.
#[derive(Debug)]
struct CancelAfter {
    /// Number of operations allowed to start before requesting cancellation.
    calls: usize,
    /// Cancellation token shared with the invocation.
    token: Cancellation,
    /// Request cancellation between trials instead: the last operation allowed to start requests
    /// it once its run is done and this many later operations are running, and those finish their
    /// runs after the request, so every trial started before it completes.
    between: Option<usize>,
}

/// One recorded operation.
#[derive(Debug, Clone)]
struct Call {
    trial: String,
    seed: u64,
    steps: u64,
    learning_rate: f64,
    hidden: usize,
    resume_from: Option<PathBuf>,
    run_dir: PathBuf,
    curve: Curve,
    /// `[run] schedule_steps` and `schedule_offset`.
    schedule: RunSchedule,
}

/// Value: a smooth function of the learning rate (peak at 3e-3) that grows with trained steps,
/// plus a small seed-dependent offset. Each run directory records its cumulative steps so a
/// resumed run continues from its parent.
#[derive(Debug, Default)]
struct Fake {
    calls: Mutex<Vec<Call>>,
    cancel_after: Option<CancelAfter>,
    sleep: Option<Duration>,
    fail_learning_rate_above: Option<f64>,
    count: AtomicUsize,
    /// Operations that passed the cancellation check at their start.
    admitted: AtomicUsize,
    pruned: AtomicUsize,
    /// Every training step taken, including those of runs a scheduler stopped.
    trained: AtomicUsize,
    /// Report no transitions, as a GPU-resident run does.
    uncounted: bool,
}

impl Fake {
    #[must_use]
    fn calls(&self) -> Vec<Call> {
        self.calls.lock().expect("the lock is not poisoned").clone()
    }

    /// Requests an immediate [`CancelAfter`] when operation `index` starts.
    fn cancel_on_start(&self, index: usize) {
        if let Some(CancelAfter {
            calls,
            token,
            between: None,
        }) = &self.cancel_after
            && index >= *calls
        {
            token.cancel();
        }
    }

    /// Requests a between-trials [`CancelAfter`] from operation `index`, once its run is done, or
    /// holds a later operation's run until the request.
    fn cancel_between_trials(&self, index: usize, cancel: &Cancellation) {
        let Some(CancelAfter {
            calls,
            token,
            between: Some(running),
        }) = &self.cancel_after
        else {
            return;
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        if index + 1 == *calls {
            while self.admitted.load(Ordering::SeqCst) < calls + running
                && Instant::now() < deadline
            {
                thread::sleep(Duration::from_millis(1));
            }
            token.cancel();
        } else if index >= *calls {
            while !cancel.is_cancelled() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

#[must_use]
fn claim(root: &Path, name: &str) -> PathBuf {
    let mut candidate = root.join(name);
    let mut suffix = 1;
    while fs::create_dir(&candidate).is_err() {
        candidate = root.join(format!("{name}-{suffix}"));
        suffix += 1;
    }
    candidate
}

impl Runtime for Fake {
    fn run(
        &self,
        operation: &Operation,
        cancel: &Cancellation,
        mut reporter: Option<Reporter<'_>>,
    ) -> Result<Completed> {
        let index = self.count.fetch_add(1, Ordering::SeqCst);
        self.cancel_on_start(index);
        if cancel.is_cancelled() {
            return Err(TuneError::Cancelled("fake".to_owned()));
        }
        self.admitted.fetch_add(1, Ordering::SeqCst);
        if let Some(sleep) = self.sleep {
            if sleep > operation.timeout {
                thread::sleep(operation.timeout);
                return Err(TuneError::Timeout(format!("{} (fake)", operation.label)));
            }
            thread::sleep(sleep);
        }
        let config = &operation.config;
        let lr = config.ppo.learning_rate;
        if self
            .fail_learning_rate_above
            .is_some_and(|limit| lr > limit)
        {
            return Err(TuneError::Oniro("diverged (fake)".to_owned()));
        }
        let prior = match &operation.resume_from {
            Some(parent) => fs::read_to_string(parent.join("steps"))
                .map_err(|error| TuneError::Oniro(format!("bad resume: {error}")))?
                .trim()
                .parse::<u64>()
                .expect("the text parses"),
            None => 0,
        };
        let trained = prior + config.run.steps;
        let quality = -(lr.ln() - 3e-3_f64.ln()).powi(2);
        let noise = f64::from(u8::try_from(config.run.seed % 7).expect("try_from succeeds")) * 1e-3;
        #[expect(
            clippy::cast_precision_loss,
            reason = "the fake objective's step counts are exact in f64"
        )]
        let value_at = |steps: u64| {
            let progress = steps as f64 / (steps as f64 + 20.0);
            quality * (2.0 - progress) + noise
        };
        // The in-run curve evaluates every step; rungs report its latest point, as `Last` does.
        let mut curve = Curve::default();
        let keep = Curve::keep(operation.curve_window);
        let mut rungs = operation.rungs.iter().copied().peekable();
        for step in 1..=config.run.steps {
            self.trained.fetch_add(1, Ordering::SeqCst);
            curve.push(value_at(prior + step), keep);
            while let Some(rung) = rungs.next_if(|rung| *rung <= step) {
                if let Some(reporter) = reporter.as_mut()
                    && !reporter(rung, value_at(prior + step))
                {
                    self.pruned.fetch_add(1, Ordering::SeqCst);
                    return Err(TuneError::Pruned(format!("{} (fake)", operation.label)));
                }
            }
        }
        let run_dir = claim(
            &config.run.root,
            &format!("{}-{}", config.run.timestamp, config.run.slug),
        );
        fs::create_dir_all(run_dir.join("checkpoints")).expect("create_dir_all succeeds");
        fs::write(run_dir.join("checkpoints").join("meta.json"), "{}").expect("write succeeds");
        fs::write(run_dir.join("steps"), trained.to_string()).expect("write succeeds");
        let value = if operation.source.is_curve() {
            curve
                .statistic(operation.source.statistic(), operation.curve_window)
                .unwrap_or(f64::NAN)
        } else {
            value_at(trained)
        };
        self.calls
            .lock()
            .expect("the lock is not poisoned")
            .push(Call {
                trial: config.run.timestamp.clone(),
                seed: config.run.seed,
                steps: config.run.steps,
                learning_rate: lr,
                hidden: config.ppo.hidden,
                resume_from: operation.resume_from.clone(),
                run_dir: run_dir.clone(),
                curve: curve.clone(),
                schedule: RunSchedule {
                    steps: config.run.schedule_steps,
                    offset: config.run.schedule_offset,
                },
            });
        self.cancel_between_trials(index, cancel);
        Ok(Completed {
            run_dir,
            value,
            curve,
            // Two environment transitions per step, as a two-lane rollout would collect; none
            // counted when the fake stands in for a GPU-resident runtime.
            transitions: (!self.uncounted).then_some(2 * config.run.steps),
        })
    }
}

#[must_use]
fn spec(trials: u64) -> TuneSpec {
    TuneSpec {
        trials,
        tune_seeds: 1,
        test_seeds: 0,
        top_k: 0,
        ..TuneSpec::default()
    }
}

#[must_use]
fn base(steps: u64) -> String {
    format!("[run]\nsteps = {steps}\n[train]\nalgo = \"ppo\"\n")
}

/// A finished test invocation and the report it wrote.
struct StudyRun {
    /// Invocation used to run the study.
    invocation: Invocation,
    /// Result returned by the study.
    report: TuneReport,
}

fn run(dir: &Path, spec: TuneSpec, fake: &Arc<Fake>) -> StudyRun {
    let invocation = Invocation::try_new(dir, spec, PPO_SPACE, Some(&base(40)))
        .expect("Invocation::try_new succeeds");
    let report = invocation
        .run_with(&RunOptions::default(), fake.clone())
        .expect("run_with succeeds");
    StudyRun { invocation, report }
}

#[test]
fn a_sequential_study_completes_and_writes_its_artifacts() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let fake = Arc::new(Fake::default());
    let StudyRun { invocation, report } = run(&dir, spec(6), &fake);
    assert_eq!(report.counts.total, 6);
    assert_eq!(report.counts.complete, 6);
    assert!(report.best.is_some());
    assert!(report.held_out.is_none());
    for name in [
        "tuning.toml",
        "space.toml",
        "base.toml",
        "study.atj",
        "report.json",
        "runs",
        "logs",
    ] {
        assert!(invocation.dir().join(name).exists(), "{name} missing");
    }
    assert_eq!(
        TuneReport::read(&invocation.report_path()).expect("TuneReport::read succeeds"),
        report
    );
    let best = report.best.as_ref().expect("the value is present");
    assert_eq!(best.params["train.algo"], "ppo");
    assert!(["32", "64"].contains(&best.params["ppo.hidden"].as_str()));
    assert_eq!(best.runs.len(), 1);
    assert!(best.runs[0].starts_with(&format!("runs/t{:05}-", best.number)));
    for call in fake.calls() {
        assert!(call.run_dir.starts_with(invocation.dir().join("runs")));
        assert_eq!(call.steps, 40);
    }
}

#[test]
fn default_report_omits_policy_cost() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let StudyRun { invocation, report } = run(&root.path().join("inv"), spec(1), &fake);

    assert_eq!(report.counts.complete, 1);
    assert!(report.trials[0].policy_cost.is_none());
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(invocation.report_path()).expect("read succeeds"))
            .expect("from_slice succeeds");
    assert!(json["trials"][0].get("policy_cost").is_none());
}

#[test]
fn command_line_values_are_the_spec_spellings() {
    fn assert_spellings<T: ValueEnum + Serialize>() {
        for variant in T::value_variants() {
            let value = variant
                .to_possible_value()
                .expect("every variant is a command-line value");
            assert_eq!(
                serde_json::to_value(variant).expect("to_value succeeds"),
                value.get_name(),
            );
        }
    }
    assert_spellings::<SamplerKind>();
    assert_spellings::<SchedulerKind>();
    assert_spellings::<ObjectiveSource>();
    assert_spellings::<AggregateKind>();
    assert_spellings::<HeldOutKind>();
    assert_spellings::<Arm>();
}

#[test]
fn runs_that_count_no_transitions_report_none() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let counted = Arc::new(Fake::default());
    let StudyRun { report, .. } = run(&root.path().join("counted"), spec(1), &counted);
    assert_eq!(report.trials[0].transitions, Some(vec![80]));
    assert!(
        report
            .render()
            .contains("environment transitions per run: 80")
    );

    // A GPU-resident run counts no transitions: the report omits them instead of claiming zero.
    let uncounted = Arc::new(Fake {
        uncounted: true,
        ..Fake::default()
    });
    let StudyRun { invocation, report } = run(&root.path().join("uncounted"), spec(1), &uncounted);
    assert_eq!(report.counts.complete, 1);
    assert_eq!(report.trials[0].transitions, None);
    assert!(
        !report.render().contains("environment transitions"),
        "{}",
        report.render()
    );
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(invocation.report_path()).expect("read succeeds"))
            .expect("from_slice succeeds");
    assert!(json["trials"][0].get("transitions").is_none());
}

#[test]
fn default_report_keeps_its_wire_shape() {
    /// The last intermediate report, encoded as a `[step, value]` pair.
    struct WireLastReport {
        /// Step at which the trial reported.
        step: u64,
        /// Objective value reported at that step.
        value: f64,
    }

    impl Serialize for WireLastReport {
        fn serialize<S: serde::Serializer>(
            &self,
            serializer: S,
        ) -> result::Result<S::Ok, S::Error> {
            // Encoded independently of the report's own serializer.
            (self.step, self.value).serialize(serializer)
        }
    }

    #[derive(Serialize)]
    struct WireTrialSummary {
        number: u64,
        state: String,
        value: Option<f64>,
        last_report: Option<WireLastReport>,
        params: BTreeMap<String, String>,
        runs: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        constraints: Option<Vec<f64>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transitions: Option<Vec<u64>>,
    }

    #[derive(Serialize)]
    struct WireReport<'a> {
        version: u32,
        study: String,
        invocation: PathBuf,
        build: &'a Build,
        budget_trials: u64,
        counts: TrialCounts,
        cancelled: bool,
        error: Option<String>,
        best: Option<WireTrialSummary>,
        held_out: Option<&'a HeldOut>,
        held_out_error: Option<String>,
        baseline: Option<&'a Baseline>,
        baseline_error: Option<String>,
        #[serde(default)]
        stopped_on_gate: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate: Option<&'a GateReport>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_error: Option<String>,
        trials: Vec<WireTrialSummary>,
    }

    #[must_use]
    fn wire_trial(trial: &TrialSummary) -> WireTrialSummary {
        WireTrialSummary {
            number: trial.number,
            state: trial.state.clone(),
            value: trial.value,
            last_report: trial.last_report.map(|report| WireLastReport {
                step: report.step,
                value: report.value,
            }),
            params: trial.params.clone(),
            runs: trial.runs.clone(),
            constraints: trial.constraints.clone(),
            transitions: trial.transitions.clone(),
        }
    }

    let root = tempfile::tempdir().expect("tempdir succeeds");
    let StudyRun { invocation, report } = run(
        &root.path().join("inv"),
        spec(1),
        &Arc::new(Fake::default()),
    );
    assert!(report.trials[0].policy_cost.is_none());
    let shape = WireReport {
        version: report.version,
        study: report.study.clone(),
        invocation: report.invocation.clone(),
        build: &report.build,
        budget_trials: report.budget_trials,
        counts: report.counts,
        cancelled: report.cancelled,
        error: report.error.clone(),
        best: report.best.as_ref().map(wire_trial),
        held_out: report.held_out.as_ref(),
        held_out_error: report.held_out_error.clone(),
        baseline: report.baseline.as_ref(),
        baseline_error: report.baseline_error.clone(),
        stopped_on_gate: report.stopped_on_gate,
        gate: report.gate.as_ref(),
        gate_error: report.gate_error.clone(),
        trials: report.trials.iter().map(wire_trial).collect(),
    };
    let mut expected = serde_json::to_string_pretty(&shape).expect("to_string_pretty succeeds");
    expected.push('\n');
    assert_eq!(
        fs::read_to_string(invocation.report_path()).expect("read_to_string succeeds"),
        expected
    );
}

#[test]
fn equal_seeds_give_identical_studies_and_different_seeds_do_not() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let values = |name: &str, seed: u64| {
        let fake = Arc::new(Fake::default());
        let spec = TuneSpec { seed, ..spec(8) };
        let StudyRun { report, .. } = run(&root.path().join(name), spec, &fake);
        report
            .trials
            .iter()
            .map(|trial| (trial.params.clone(), trial.value.map(f64::to_bits)))
            .collect::<Vec<_>>()
    };
    assert_eq!(values("a", 11), values("b", 11));
    assert_ne!(values("c", 11), values("d", 12));
}

#[test]
fn tpe_beats_random_search_on_a_smooth_objective() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let best = |name: &str, sampler: SamplerKind, seed: u64| {
        let fake = Arc::new(Fake::default());
        let spec = TuneSpec {
            seed,
            sampler,
            ..spec(40)
        };
        let StudyRun { report, .. } = run(&root.path().join(name), spec, &fake);
        report
            .best
            .expect("best is present")
            .value
            .expect("value is present")
    };
    let mut tpe_wins = 0;
    for seed in 1..=5 {
        if best(&format!("tpe{seed}"), SamplerKind::Tpe, seed)
            >= best(&format!("rnd{seed}"), SamplerKind::Random, seed)
        {
            tpe_wins += 1;
        }
    }
    assert!(tpe_wins >= 4, "TPE won only {tpe_wins}/5 seeds");
}

#[test]
fn paired_tune_seeds_repeat_across_trials_and_test_seeds_are_disjoint() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        tune_seeds: 3,
        test_seeds: 5,
        top_k: 2,
        ..spec(4)
    };
    let StudyRun { invocation, report } = run(&root.path().join("inv"), spec, &fake);
    let calls = fake.calls();
    let (baseline_calls, calls): (Vec<Call>, Vec<Call>) =
        calls.into_iter().partition(|call| call.trial == "baseline");
    let mut by_trial: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for call in &calls {
        by_trial
            .entry(call.trial.clone())
            .or_default()
            .push(call.seed);
    }
    // Tune stage: trial 0..4 each ran the same three paired seeds first.
    let tune: Vec<Vec<u64>> = by_trial.values().map(|seeds| seeds[..3].to_vec()).collect();
    assert!(tune.windows(2).all(|pair| pair[0] == pair[1]), "{tune:?}");
    let held_out = report.held_out.as_ref().expect("test stage ran");
    assert_eq!(held_out.entries.len(), 2);
    let test_seeds: Vec<u64> = by_trial
        .values()
        .filter(|seeds| seeds.len() > 3)
        .flat_map(|seeds| seeds[3..].to_vec())
        .collect();
    assert_eq!(test_seeds.len(), 2 * 5);
    assert!(test_seeds.iter().all(|seed| !tune[0].contains(seed)));
    let recorded_seeds = calls.iter().map(|call| call.seed);
    for seed in recorded_seeds {
        i64::try_from(seed).expect("try_from succeeds");
    }
    assert_eq!(report.counts.complete, 4);

    // The untuned baseline ran the base config, cold and at full length, on exactly the test
    // seeds every re-ranked trial saw.
    let baseline = report.baseline.as_ref().expect("baseline ran");
    assert!(report.baseline_error.is_none());
    let baseline_seeds: Vec<u64> = baseline_calls.iter().map(|call| call.seed).collect();
    assert_eq!(baseline_seeds, test_seeds[..5].to_vec());
    assert_eq!(baseline_seeds, test_seeds[5..].to_vec());
    let default = oniro::RunConfig::default();
    for call in &baseline_calls {
        assert_eq!(call.steps, 40);
        assert!(call.resume_from.is_none());
        assert!((call.learning_rate - default.ppo.learning_rate).abs() < 1e-15);
    }
    assert_eq!(baseline.values.len(), 5);
    assert_eq!(
        baseline.overrides,
        BTreeMap::from([("train.algo".to_owned(), "ppo".to_owned())])
    );
    assert_eq!(baseline.runs.len(), 5);
    assert!(
        baseline
            .runs
            .iter()
            .all(|run| invocation.dir().join(run).is_dir())
    );
    let rendered = report.render();
    assert!(
        rendered.contains("held-out winner minus untuned score"),
        "{rendered}"
    );

    // A later run of the same invocation reuses the measured baseline instead of retraining it.
    let before = fake.calls().len();
    let again = invocation
        .run_with(
            &RunOptions {
                trials: Some(5),
                ..RunOptions::default()
            },
            fake.clone(),
        )
        .expect("run_with succeeds");
    assert_eq!(again.baseline.as_ref(), Some(baseline));
    assert!(
        fake.calls()[before..]
            .iter()
            .all(|call| call.trial != "baseline")
    );
}

#[test]
fn the_baseline_keeps_a_space_fixed_trial_length() {
    // A space that fixes `run.steps` trains every trial and re-ranked run at that length, so the
    // baseline it is compared against must train the same length, not the base config's.
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let space = format!("{PPO_SPACE}\"run.steps\"         = \"choice(25)\"\n");
    let spec = TuneSpec {
        test_seeds: 2,
        top_k: 1,
        ..spec(2)
    };
    let invocation = Invocation::try_new(&root.path().join("inv"), spec, &space, Some(&base(40)))
        .expect("Invocation::try_new succeeds");
    let report = invocation
        .run_with(&RunOptions::default(), fake.clone())
        .expect("run_with succeeds");
    let calls = fake.calls();
    assert!(calls.iter().any(|call| call.trial == "baseline"));
    for call in &calls {
        assert_eq!(
            call.steps, 25,
            "{} trained {} steps",
            call.trial, call.steps
        );
    }
    let baseline = report.baseline.as_ref().expect("baseline ran");
    assert_eq!(baseline.steps, 25);
    assert_eq!(
        baseline.overrides.get("run.steps").map(String::as_str),
        Some("25")
    );
}

#[test]
fn segmented_trials_resume_their_chain_and_report_every_rung() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        segment_steps: Some(15),
        ..spec(2)
    };
    let StudyRun { invocation, report } = run(&root.path().join("inv"), spec, &fake);
    let calls = fake.calls();
    assert_eq!(
        calls.len(),
        6,
        "40 steps in strides of 15 is 15+15+10 per trial"
    );
    assert_eq!(
        calls.iter().map(|call| call.steps).collect::<Vec<_>>(),
        [15, 15, 10, 15, 15, 10]
    );
    for chain in calls.chunks(3) {
        assert!(chain[0].resume_from.is_none());
        assert_eq!(chain[1].resume_from.as_ref(), Some(&chain[0].run_dir));
        assert_eq!(chain[2].resume_from.as_ref(), Some(&chain[1].run_dir));
        assert_eq!(
            fs::read_to_string(chain[2].run_dir.join("steps")).expect("read_to_string succeeds"),
            "40"
        );
        // One schedule spans the chain: each segment continues where the last left off.
        assert_eq!(
            chain.iter().map(|call| call.schedule).collect::<Vec<_>>(),
            [
                RunSchedule {
                    steps: Some(40),
                    offset: 0
                },
                RunSchedule {
                    steps: Some(40),
                    offset: 15
                },
                RunSchedule {
                    steps: Some(40),
                    offset: 30
                }
            ]
        );
    }
    let trial = &report.trials[0];
    assert_eq!(trial.last_report.expect("last_report is present").step, 40);
    assert_eq!(trial.runs.len(), 3);
    // Each trial's latest checkpoint is its chain's last segment, recorded as a reference inside
    // the invocation. Read through the study API, not the journal's file layout.
    let storage = atune::open_storage(
        invocation
            .dir()
            .join(&invocation.spec().storage)
            .to_str()
            .expect("the path is valid UTF-8"),
    )
    .expect("open_storage succeeds");
    let StudyLoadOutcome::Loaded(id) = atune::study::StudyLocator::new(&*storage)
        .find_by_name(&invocation.spec().name)
        .expect("find_by_name succeeds")
    else {
        panic!("the study is missing");
    };
    let study = Study::builder()
        .storage(storage)
        .load(id)
        .expect("load succeeds");
    let mut latest = study
        .view()
        .expect("view succeeds")
        .completed()
        .map(|trial| {
            study
                .latest_checkpoint(trial.id)
                .expect("latest_checkpoint succeeds")
        })
        .collect::<Vec<_>>();
    latest.sort();
    let mut expected = calls
        .chunks(3)
        .map(|chain| {
            let run_dir = chain[2]
                .run_dir
                .strip_prefix(invocation.dir())
                .expect("strip_prefix succeeds");
            Some(
                run_dir
                    .to_str()
                    .expect("the path is valid UTF-8")
                    .to_owned(),
            )
        })
        .collect::<Vec<_>>();
    expected.sort();
    assert_eq!(latest, expected, "checkpoint references");
    assert!(
        latest[0]
            .as_deref()
            .expect("as_deref succeeds")
            .starts_with("runs/t00000-")
    );
}

#[test]
fn segments_without_resume_train_cold() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        segment_steps: Some(20),
        resume_segments: false,
        ..spec(1)
    };
    run(&root.path().join("inv"), spec, &fake);
    assert!(fake.calls().iter().all(|call| call.resume_from.is_none()
        && call.schedule
            == RunSchedule {
                steps: None,
                offset: 0
            }));
}

#[test]
fn asha_prunes_weak_trials_at_rungs() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        sampler: SamplerKind::Random,
        scheduler: SchedulerKind::Asha,
        segment_steps: Some(5),
        asha_eta: 2,
        ..spec(16)
    };
    let StudyRun { report, .. } = run(&root.path().join("inv"), spec, &fake);
    assert!(report.counts.pruned > 0, "{:?}", report.counts);
    assert!(report.counts.complete > 0, "{:?}", report.counts);
    assert!(fake.calls().len() < 16 * 8, "pruning saved no segments");
}

#[test]
fn in_run_asha_prunes_one_continuous_run_in_place() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        sampler: SamplerKind::Random,
        scheduler: SchedulerKind::Asha,
        objective: ObjectiveSource::CurveLast,
        rung_steps: Some(5),
        asha_eta: 2,
        ..spec(16)
    };
    let StudyRun { report, .. } = run(&root.path().join("inv"), spec, &fake);
    let pruned = fake.pruned.load(Ordering::SeqCst);
    assert!(pruned > 0, "{:?}", report.counts);
    assert_eq!(report.counts.pruned, pruned as u64);
    assert_eq!(report.counts.complete + report.counts.pruned, 16);
    // One cold full-length operation per trial: nothing is segmented or resumed.
    let calls = fake.calls();
    assert_eq!(calls.len() as u64, report.counts.complete);
    assert_eq!(fake.count.load(Ordering::SeqCst), 16);
    for call in &calls {
        assert!(call.resume_from.is_none());
        assert_eq!(call.steps, 40);
    }
    for trial in &report.trials {
        let step = trial.last_report.expect("last_report is present").step;
        match trial.state.as_str() {
            "pruned" => assert!([5, 10, 20].contains(&step), "{trial:?}"),
            "complete" => assert!(step <= 20, "{trial:?}"),
            other => panic!("unexpected state {other}"),
        }
    }
}

/// The design comparison behind in-run rungs: on the same sampled trials, in-run ASHA trains
/// fewer steps than an unscheduled search, and needs one operation per trial with no checkpoint
/// resumes, where segment-rung ASHA needs one per segment and resumes every one after the first.
#[test]
fn in_run_asha_costs_less_than_its_alternatives() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let study = |name: &str, scheduler, rung_steps, segment_steps| {
        let fake = Arc::new(Fake::default());
        let spec = TuneSpec {
            sampler: SamplerKind::Random,
            objective: ObjectiveSource::CurveLast,
            scheduler,
            rung_steps,
            segment_steps,
            asha_eta: 2,
            ..spec(16)
        };
        let StudyRun { report, .. } = run(&root.path().join(name), spec, &fake);
        let resumes = fake
            .calls()
            .iter()
            .filter(|call| call.resume_from.is_some())
            .count();
        (
            fake.trained.load(Ordering::SeqCst),
            fake.count.load(Ordering::SeqCst),
            resumes,
            report,
        )
    };
    let (full_steps, full_ops, _, full) = study("full", SchedulerKind::None, None, None);
    let (seg_steps, seg_ops, seg_resumes, segmented) =
        study("segmented", SchedulerKind::Asha, None, Some(5));
    let (run_steps, run_ops, run_resumes, in_run) =
        study("in-run", SchedulerKind::Asha, Some(5), None);
    assert_eq!((full_steps, full_ops), (16 * 40, 16));
    assert!(in_run.counts.pruned > 0, "{:?}", in_run.counts);
    assert!(run_steps < full_steps, "{run_steps} >= {full_steps}");
    assert_eq!((run_ops, run_resumes), (16, 0));
    assert!(
        seg_ops > run_ops && seg_resumes > 0,
        "{seg_ops} {seg_resumes}"
    );
    // The same trials are sampled in each study, and the scheduled studies keep the best one.
    let params = |report: &TuneReport| {
        report
            .trials
            .iter()
            .map(|trial| trial.params.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(params(&full), params(&in_run));
    assert_eq!(params(&full), params(&segmented));
    let best = |report: &TuneReport| report.best.as_ref().map(|trial| trial.number);
    assert_eq!(best(&in_run), best(&full));
    eprintln!(
        "steps trained: full {full_steps}, segmented ASHA {seg_steps}, in-run ASHA {run_steps}; \
         operations: {full_ops}, {seg_ops}, {run_ops}; resumes: 0, {seg_resumes}, {run_resumes}"
    );
}

/// The fake's PPO trials reach a best curve point above -2 exactly when their learning rate is
/// near its 3e-3 optimum, so some trials meet this floor and some do not.
const FLOOR: f64 = -2.0;

/// Trials rank as feasible when their in-run curve meets the floor. The study stops after the
/// first feasible trial, then retrains the recommendation on explicit seeds that must each pass.
#[test]
#[expect(clippy::too_many_lines, reason = "one protocol, four studies")]
fn a_gate_ranks_trials_stops_the_study_and_accepts_on_explicit_seeds() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let gated = |gate: GateSpec| TuneSpec {
        sampler: SamplerKind::Random,
        objective: ObjectiveSource::CurveBest,
        gate,
        ..spec(16)
    };
    let floor = GateSpec {
        best: Some(FLOOR),
        ..GateSpec::default()
    };

    // Each trial records floor minus its best curve point; the best trial meets the floor.
    let fake = Arc::new(Fake::default());
    let StudyRun { report: full, .. } = run(&root.path().join("full"), gated(floor.clone()), &fake);
    assert_eq!(full.counts.complete, 16);
    let mut feasible = 0;
    for trial in &full.trials {
        let value = trial.value.expect("value is present");
        let constraints = trial.constraints.as_ref().expect("the value is present");
        assert!(
            (constraints[0] - (FLOOR - value)).abs() < 1e-12,
            "{trial:?}"
        );
        feasible += usize::from(trial.feasible() == Some(true));
    }
    assert!((1..16).contains(&feasible), "{feasible} feasible");
    assert_eq!(
        full.best.as_ref().expect("the value is present").feasible(),
        Some(true)
    );
    assert!(!full.stopped_on_gate && full.gate.is_none());

    // The study stops after the first trial meets the floor, without starting another trial.
    let first_feasible = full
        .trials
        .iter()
        .find(|trial| trial.feasible() == Some(true))
        .expect("the item is found")
        .number;
    assert!(
        first_feasible < 15,
        "the stop rule needs a later trial to refuse"
    );
    let fake = Arc::new(Fake::default());
    let stopping = GateSpec {
        stop: true,
        ..floor.clone()
    };
    let StudyRun {
        invocation: stop_invocation,
        report: stopped,
    } = run(&root.path().join("stop"), gated(stopping), &fake);
    assert!(stopped.stopped_on_gate);
    let completed: Vec<u64> = stopped
        .trials
        .iter()
        .filter(|trial| trial.state == "complete")
        .map(|trial| trial.number)
        .collect();
    assert_eq!(completed.last(), Some(&first_feasible));
    assert_eq!(completed.len() as u64, first_feasible + 1);
    assert_eq!(stopped.counts.failed, 0);
    assert_eq!(stopped.counts.total, first_feasible + 1);
    assert_eq!(fake.calls().len() as u64, first_feasible + 1);
    // What the rule saves: only the trials up to the first feasible one train.
    let trained = fake.trained.load(Ordering::SeqCst) as u64;
    assert_eq!(trained, (first_feasible + 1) * 40);
    eprintln!("stop rule: {trained} of {} steps trained", 16 * 40);
    assert!(
        stopped
            .render()
            .contains("Stopped after a trial met every target on every tuning seed.")
    );

    // Resuming after a trial met the floor starts no new trials.
    for _ in 0..2 {
        let resumed = stop_invocation
            .run_with(
                &RunOptions {
                    trials: Some(32),
                    ..RunOptions::default()
                },
                fake.clone(),
            )
            .expect("run_with succeeds");
        assert!(resumed.stopped_on_gate);
        assert_eq!(resumed.counts.failed, 0);
        assert_eq!(resumed.counts.total, first_feasible + 1);
    }
    assert_eq!(fake.calls().len() as u64, first_feasible + 1);

    // The recommendation is retrained on seeds 0 and 5; both must pass the thresholds.
    let fake = Arc::new(Fake::default());
    let accepting = GateSpec {
        seeds: vec![0, 5],
        ..floor
    };
    let StudyRun {
        report: accepted, ..
    } = run(&root.path().join("accept"), gated(accepting), &fake);
    let gate = accepted.gate.as_ref().expect("the value is present");
    assert_eq!(
        gate.trial,
        accepted.recommended().expect("recommended succeeds").number
    );
    assert_eq!(
        (gate.steps, gate.best_floor, gate.last_floor),
        (40, Some(FLOOR), None)
    );
    let seeds: Vec<u64> = gate.runs.iter().map(|run| run.seed).collect();
    assert_eq!(seeds, [0, 5]);
    let calls = fake.calls();
    for run in &gate.runs {
        assert_eq!(run.run, format!("runs/gate-s{}-g0", run.seed));
        assert_eq!(run.passed, run.best > FLOOR);
        // The whole curve, one point per fake step, judged without a separate evaluation.
        assert_eq!((run.points, run.curve.len()), (40, 40));
        assert_eq!(run.curve.last().copied(), Some(run.last));
        let best = run.curve.iter().copied().fold(f64::MIN, f64::max);
        assert_eq!(best.to_bits(), run.best.to_bits());
        let call = calls
            .iter()
            .find(|call| call.trial == "gate" && call.seed == run.seed)
            .expect("the item is found");
        assert_eq!(call.steps, 40);
    }
    assert_eq!(gate.passed, gate.runs.iter().all(|run| run.passed));
    assert!(gate.passed, "{gate:?}");
    assert!(
        accepted.render().contains("PASSED"),
        "{}",
        accepted.render()
    );

    // With an unreachable floor, no trial is feasible and acceptance runs fail.
    let fake = Arc::new(Fake::default());
    let unreachable = GateSpec {
        best: Some(10.0),
        seeds: vec![0],
        ..GateSpec::default()
    };
    let StudyRun { report: failed, .. } =
        run(&root.path().join("unreachable"), gated(unreachable), &fake);
    assert!(
        failed
            .trials
            .iter()
            .all(|trial| trial.feasible() == Some(false))
    );
    assert!(!failed.gate.as_ref().expect("the value is present").passed);
    assert!(failed.render().contains("FAILED"), "{}", failed.render());
}

#[test]
fn a_segmented_chain_scores_the_same_curve_as_one_run() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    for (index, window) in [None, Some(10)].into_iter().enumerate() {
        let study = |name: &str, segment_steps: Option<u64>| {
            let fake = Arc::new(Fake::default());
            let spec = TuneSpec {
                sampler: SamplerKind::Random,
                objective: ObjectiveSource::CurveMean,
                curve_window: window,
                segment_steps,
                ..spec(3)
            };
            let StudyRun { report, .. } =
                run(&root.path().join(format!("{name}{index}")), spec, &fake);
            report
                .trials
                .iter()
                .map(|trial| (trial.params.clone(), trial.value.expect("value is present")))
                .collect::<Vec<_>>()
        };
        let single = study("single", None);
        let chained = study("chained", Some(15));
        assert_eq!(single.len(), chained.len());
        for ((params, one), (other, chain)) in single.iter().zip(&chained) {
            assert_eq!(params, other);
            assert!(
                (one - chain).abs() <= 1e-12 * one.abs().max(1.0),
                "{window:?}: {one} != {chain}"
            );
        }
    }
}

#[test]
fn an_exhausted_time_budget_starts_no_trial() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let invocation = Invocation::try_new(
        &root.path().join("inv"),
        spec(4),
        PPO_SPACE,
        Some(&base(40)),
    )
    .expect("Invocation::try_new succeeds");
    let options = RunOptions {
        time_budget: Some(Duration::ZERO),
        ..RunOptions::default()
    };
    let report = invocation
        .run_with(&options, fake.clone())
        .expect("run_with succeeds");
    assert_eq!(report.counts.total, 0, "{:?}", report.counts);
    assert_eq!(fake.count.load(Ordering::SeqCst), 0);
}

#[test]
fn scheduled_studies_re_rank_on_cold_full_length_test_runs() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        scheduler: SchedulerKind::Asha,
        segment_steps: Some(10),
        asha_eta: 2,
        test_seeds: 2,
        top_k: 2,
        baseline: false,
        ..spec(6)
    };
    let StudyRun { report, .. } = run(&root.path().join("inv"), spec, &fake);
    let held_out = report.held_out.expect("held-out stage ran");
    assert!(!held_out.entries.is_empty());
    let calls = fake.calls();
    let test_runs = &calls[calls.len() - 2 * held_out.entries.len()..];
    for call in test_runs {
        assert_eq!(call.steps, 40);
        assert!(call.resume_from.is_none());
    }
}

#[test]
fn fanned_segmented_trials_aggregate_their_replicates() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        tune_seeds: 2,
        segment_steps: Some(20),
        ..spec(2)
    };
    let StudyRun { report, .. } = run(&root.path().join("inv"), spec, &fake);
    assert_eq!(report.counts.complete, 2);
    assert_eq!(fake.calls().len(), 2 * 2 * 2);
}

/// Set in the child process that plays the dead driver: the invocation directory it abandons.
const DEAD_DRIVER_DIR: &str = "ONIRO_TUNING_TEST_DEAD_DRIVER_DIR";

/// Asks for one trial and exits without running destructors, as a driver that dies mid-trial:
/// the trial stays `Running` with its lease in the journal, and process exit also ends the
/// lease's renewal thread, which a leaked in-process guard would keep renewing.
mod resume;

/// Reports are files an operator can edit, so a recorded run path is outside data at this boundary.
#[test]
fn exporting_refuses_a_run_reference_that_leaves_the_invocation() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let StudyRun {
        invocation,
        mut report,
    } = run(&root.path().join("inv"), spec(2), &fake);
    let recommended = report.recommended().expect("recommended succeeds").number;
    report
        .trials
        .iter_mut()
        .find(|trial| trial.number == recommended)
        .expect("the item is found")
        .runs = vec!["runs/../../t00000-s1-g0".to_owned()];

    let error = invocation
        .export_recommended(&report, &root.path().join("export"))
        .expect_err("export_recommended is refused")
        .to_string();

    assert!(error.contains("not a relative path inside"), "{error}");
}

/// `oniro-tune resume` may run from another directory, so the stored path cannot depend on it.
#[test]
fn a_relative_export_path_is_recorded_absolute() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let spec = TuneSpec {
        held_out: HeldOutKind::Checkpoints,
        tune_seeds: 1,
        test_seeds: 1,
        top_k: 1,
        export_policy: Some(PathBuf::from("policies/best")),
        oniro_commit: Some("0".repeat(40)),
        gymnasium_commit: Some("1".repeat(40)),
        ..spec(1)
    };
    let invocation =
        Invocation::try_new(&root.path().join("inv"), spec, PPO_SPACE, Some(&base(40)))
            .expect("Invocation::try_new succeeds");
    assert_eq!(
        invocation.spec().export_policy,
        Some(
            env::current_dir()
                .expect("current_dir succeeds")
                .join("policies/best")
        )
    );
}
