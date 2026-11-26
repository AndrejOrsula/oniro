use super::{
    CPU_REINFORCE_SPACE, Call, CancelAfter, DEAD_DRIVER_DIR, FLOOR, Fake, PPO_SPACE,
    REINFORCE_SPACE, RunSchedule, StudyRun,
};
use crate::error::TuneError;
use crate::plan::RungFloor;
use crate::report::{Build, TuneReport};
use crate::runtime::{Cancellation, Curve, ObjectiveSource, Statistic};
use crate::tuner;
use crate::tuner::{
    GateSpec, HeldOutKind, Invocation, RunOptions, SamplerKind, SchedulerKind, TuneSpec,
};
use atune::study::{Budget, Study, StudyLoadOutcome};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;
use std::{env, fs, mem, process};

fn abandon_one_trial(dir: &Path) -> ! {
    let invocation = Invocation::open(dir).expect("Invocation::open succeeds");
    let storage = atune::open_storage(
        dir.join(&invocation.spec().storage)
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
        .budget(Budget::new_with_trials(3))
        .load(id)
        .expect("load succeeds");
    mem::forget(
        study
            .ask()
            .expect("ask succeeds")
            .expect("the inner value is present"),
    );
    process::exit(0)
}

#[test]
fn resuming_fails_over_a_trial_a_dead_driver_left_running() {
    if let Some(dir) = env::var_os(DEAD_DRIVER_DIR) {
        abandon_one_trial(Path::new(&dir));
    }
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let fake = Arc::new(Fake::default());
    let StudyRun { report: first, .. } = super::run(&dir, super::spec(2), &fake);
    assert_eq!(first.counts.complete, 2);
    let status = Command::new(env::current_exe().expect("current_exe succeeds"))
        .args([
            "--exact",
            "tests::resume::resuming_fails_over_a_trial_a_dead_driver_left_running",
            "--test-threads",
            "1",
        ])
        .env(DEAD_DRIVER_DIR, &dir)
        .stdout(Stdio::null())
        .status()
        .expect("status succeeds");
    assert!(status.success(), "the dead driver failed: {status}");
    let second = Invocation::open(&dir)
        .expect("Invocation::open succeeds")
        .run_with(
            &RunOptions {
                trials: Some(4),
                ..RunOptions::default()
            },
            fake,
        )
        .expect("run_with succeeds");
    assert_eq!(second.counts.unfinished, 0, "{:?}", second.counts);
    assert_eq!(second.counts.failed, 1, "{:?}", second.counts);
    assert_eq!(second.counts.complete, 3, "{:?}", second.counts);
}

#[test]
fn pbt_forks_checkpoints_and_never_perturbs_shape_parameters() {
    population_scheduler_forks_checkpoints_and_never_perturbs_shape_parameters(SchedulerKind::Pbt);
}

#[test]
fn pb2_forks_checkpoints_and_never_perturbs_shape_parameters() {
    population_scheduler_forks_checkpoints_and_never_perturbs_shape_parameters(SchedulerKind::Pb2);
}

fn population_scheduler_forks_checkpoints_and_never_perturbs_shape_parameters(
    scheduler: SchedulerKind,
) {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let space = r#"
        [space]
        "train.algo"        = "choice(ppo)"
        "ppo.learning_rate" = "loguniform(1e-5, 1e-2)"
        "ppo.hidden"        = "int(16, 128)"
    "#;
    let spec = TuneSpec {
        sampler: SamplerKind::Random,
        scheduler,
        segment_steps: Some(10),
        ..super::spec(10)
    };
    let invocation = Invocation::try_new(
        &root.path().join("inv"),
        spec,
        space,
        Some(&super::base(40)),
    )
    .expect("Invocation::try_new succeeds");
    let report = invocation
        .run_with(&RunOptions::default(), fake.clone())
        .expect("run_with succeeds");
    let calls = fake.calls();
    let by_dir: BTreeMap<PathBuf, &Call> = calls
        .iter()
        .map(|call| (call.run_dir.clone(), call))
        .collect();
    let mut forks = 0;
    for call in &calls {
        // Every lineage trains exactly the trial's 40 steps, forks included.
        let trained: u64 = fs::read_to_string(call.run_dir.join("steps"))
            .expect("read_to_string succeeds")
            .trim()
            .parse()
            .expect("the text parses");
        assert!(
            trained <= 40,
            "{} trained {trained} steps",
            call.run_dir.display()
        );
        // A fork child continues its lineage's schedules where its parent's checkpoint left off.
        assert_eq!(
            call.schedule,
            RunSchedule {
                steps: Some(40),
                offset: trained - call.steps
            },
            "{}",
            call.run_dir.display()
        );
        let Some(parent) = call.resume_from.as_ref() else {
            continue;
        };
        let parent = by_dir[parent];
        assert!(parent.run_dir.starts_with(invocation.dir()));
        if parent.trial != call.trial {
            forks += 1;
            assert_eq!(
                call.hidden, parent.hidden,
                "{scheduler:?} perturbed a shape parameter"
            );
        }
    }
    assert!(forks > 0, "no trial forked another trial's checkpoint");
    assert!(report.counts.total >= 10);
    assert_eq!(report.counts.failed, 0, "{:#?}", report.trials);
    // The horizon makes the final report terminal, so every trial reports its final segment, and
    // since that checkpoint is never recorded, no fork resumes a finished chain.
    for trial in &report.trials {
        assert_eq!(
            trial.last_report.map(|report| report.step),
            Some(40),
            "trial {}",
            trial.number
        );
        assert_eq!(trial.last_report.map(|report| report.value), trial.value);
        // Every segment the trial itself ran records the transitions it consumed.
        let transitions = trial.transitions.as_deref().unwrap_or_default();
        assert!(
            !transitions.is_empty() && transitions.iter().all(|count| *count == 20),
            "trial {}: {transitions:?}",
            trial.number
        );
    }
}

#[test]
fn a_pbt_fork_child_scores_its_lineage_curve() {
    // A fork child continues its parent's chain, so a curve objective scores the parent's curve up
    // to the fork point followed by the child's own, exactly as one run of that length would be.
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        sampler: SamplerKind::Random,
        scheduler: SchedulerKind::Pbt,
        segment_steps: Some(10),
        objective: ObjectiveSource::CurveMean,
        ..super::spec(10)
    };
    let invocation = Invocation::try_new(
        &root.path().join("inv"),
        spec,
        PPO_SPACE,
        Some(&super::base(40)),
    )
    .expect("Invocation::try_new succeeds");
    let report = invocation
        .run_with(&RunOptions::default(), fake.clone())
        .expect("run_with succeeds");
    assert_eq!(report.counts.failed, 0, "{:#?}", report.trials);
    let calls = fake.calls();
    let by_dir: BTreeMap<PathBuf, &Call> = calls
        .iter()
        .map(|call| (call.run_dir.clone(), call))
        .collect();
    let resumed: BTreeSet<&PathBuf> = calls
        .iter()
        .filter_map(|call| call.resume_from.as_ref())
        .collect();
    let mut forked = 0;
    let lineage_ends = calls.iter().filter(|call| !resumed.contains(&call.run_dir));
    for last in lineage_ends {
        // The lineage's calls, oldest first, and whether it crossed into another trial.
        let mut lineage = vec![last];
        let mut crossed = false;
        while let Some(parent) = lineage
            .last()
            .expect("a last item is present")
            .resume_from
            .as_ref()
        {
            let parent = by_dir[parent];
            crossed |= parent.trial != lineage.last().expect("a last item is present").trial;
            lineage.push(parent);
        }
        if !crossed {
            continue;
        }
        forked += 1;
        let mut merged = Curve::default();
        for call in lineage.iter().rev() {
            merged.extend(&call.curve, Curve::keep(None));
        }
        assert_eq!(merged.points(), 40);
        let number: u64 = last
            .trial
            .trim_start_matches('t')
            .parse()
            .expect("the text parses");
        let trial = report
            .trials
            .iter()
            .find(|trial| trial.number == number)
            .expect("the item is found");
        assert_eq!(
            trial.value,
            merged.statistic(Statistic::Mean, None),
            "trial {number}"
        );
    }
    assert!(forked > 0, "no trial forked another trial's checkpoint");
}

#[test]
fn dehb_runs_each_trial_at_a_scheduled_fidelity() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        sampler: SamplerKind::Dehb,
        dehb_min_steps: Some(4),
        dehb_eta: 3,
        total_steps: Some(36),
        ..super::spec(12)
    };
    let StudyRun { report, .. } = super::run(&root.path().join("inv"), spec, &fake);
    let steps: BTreeSet<u64> = fake.calls().iter().map(|call| call.steps).collect();
    assert!(steps.len() > 1, "DEHB used one fidelity: {steps:?}");
    assert!(
        steps.iter().all(|step| (4..=36).contains(step)),
        "{steps:?}"
    );
    assert!(report.counts.complete > 0);
}

#[test]
fn fidelity_units_cap_a_dehb_study() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        sampler: SamplerKind::Dehb,
        dehb_min_steps: Some(4),
        total_steps: Some(36),
        fidelity_units: Some(40),
        ..super::spec(100)
    };
    super::run(&root.path().join("inv"), spec, &fake);
    let spent: u64 = fake.calls().iter().map(|call| call.steps).sum();
    assert!(
        spent <= 40 + 36,
        "spent {spent} units against a 40-unit budget"
    );
}

#[test]
fn failing_trials_are_recorded_and_do_not_stop_the_study() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake {
        fail_learning_rate_above: Some(1e-3),
        ..Fake::default()
    });
    let StudyRun { report, .. } = super::run(&root.path().join("inv"), super::spec(10), &fake);
    assert_eq!(report.counts.total, 10);
    assert!(report.counts.failed > 0);
    assert!(report.counts.complete > 0);
    assert!(report.error.is_none());
    let best = report.best.expect("best is present");
    assert!(
        best.params["ppo.learning_rate"]
            .parse::<f64>()
            .expect("the text parses")
            <= 1e-3
    );
    assert!(fake.calls().iter().all(|call| call.learning_rate <= 1e-3));
}

#[test]
fn trial_timeouts_fail_the_trial() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake {
        sleep: Some(Duration::from_secs(5)),
        ..Fake::default()
    });
    let spec = TuneSpec {
        trial_timeout_secs: 1,
        ..super::spec(1)
    };
    let StudyRun { report, .. } = super::run(&root.path().join("inv"), spec, &fake);
    assert_eq!(report.counts.failed, 1);
}

#[test]
fn cancelling_between_trials_fails_none_and_resume_completes_the_budget_keeping_artifacts() {
    // One worker runs three trials before the request; with two, the trial the other worker is
    // running when it arrives also completes.
    for (workers, started) in [(1, 3), (2, 4)] {
        let root = tempfile::tempdir().expect("tempdir succeeds");
        let dir = root.path().join("inv");
        let cancel = Cancellation::new();
        let fake = Arc::new(Fake {
            cancel_after: Some(CancelAfter {
                calls: 3,
                token: cancel.clone(),
                between: Some(workers - 1),
            }),
            ..Fake::default()
        });
        let spec = TuneSpec {
            workers,
            ..super::spec(8)
        };
        let invocation = Invocation::try_new(&dir, spec, PPO_SPACE, Some(&super::base(40)))
            .expect("Invocation::try_new succeeds");
        let options = RunOptions {
            cancel,
            ..RunOptions::default()
        };
        let first = invocation
            .run_with(&options, fake)
            .expect("run_with succeeds");
        assert!(first.cancelled, "{workers} worker(s)");
        // No trial is created to record the stop.
        assert_eq!(counts(&first), (started, 0, started), "{workers} worker(s)");
        let first_runs: Vec<String> = first
            .trials
            .iter()
            .flat_map(|trial| trial.runs.clone())
            .collect();
        assert_eq!(first_runs.len() as u64, started, "{workers} worker(s)");

        let reopened = Invocation::open(&dir).expect("Invocation::open succeeds");
        assert_eq!(reopened.spec(), invocation.spec());
        let fresh = Arc::new(Fake::default());
        let second = reopened
            .run_with(&RunOptions::default(), fresh.clone())
            .expect("run_with succeeds");
        assert!(!second.cancelled, "{workers} worker(s)");
        assert_eq!(counts(&second), (8, 0, 8), "{workers} worker(s)");
        for run in &first_runs {
            assert!(reopened.dir().join(run).is_dir(), "{run} lost on reopen");
            assert!(
                second.trials.iter().any(|trial| trial.runs.contains(run)),
                "{run} missing from the resumed report"
            );
        }

        // Raising the budget continues the same study.
        let third = reopened
            .run_with(
                &RunOptions {
                    trials: Some(10),
                    ..RunOptions::default()
                },
                fresh,
            )
            .expect("run_with succeeds");
        assert_eq!(third.counts.total, 10, "{workers} worker(s)");
    }
}

#[test]
fn cancelling_a_running_trial_fails_only_that_trial() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let cancel = Cancellation::new();
    let fake = Arc::new(Fake {
        // The fourth trial's run is interrupted.
        cancel_after: Some(CancelAfter {
            calls: 3,
            token: cancel.clone(),
            between: None,
        }),
        ..Fake::default()
    });
    let invocation = Invocation::try_new(&dir, super::spec(8), PPO_SPACE, Some(&super::base(40)))
        .expect("Invocation::try_new succeeds");
    let options = RunOptions {
        cancel,
        ..RunOptions::default()
    };
    let first = invocation
        .run_with(&options, fake)
        .expect("run_with succeeds");
    assert!(first.cancelled);
    assert_eq!(counts(&first), (3, 1, 4));

    let second = Invocation::open(&dir)
        .expect("Invocation::open succeeds")
        .run_with(&RunOptions::default(), Arc::new(Fake::default()))
        .expect("run_with succeeds");
    assert_eq!(counts(&second), (7, 1, 8));
}

/// A report's complete, failed and total trial counts.
#[must_use]
const fn counts(report: &TuneReport) -> (u64, u64, u64) {
    (
        report.counts.complete,
        report.counts.failed,
        report.counts.total,
    )
}

#[test]
fn parallel_workers_share_one_budget() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let fake = Arc::new(Fake {
        sleep: Some(Duration::from_millis(20)),
        ..Fake::default()
    });
    let spec = TuneSpec {
        workers: 4,
        ..super::spec(12)
    };
    let StudyRun { report, .. } = super::run(&root.path().join("inv"), spec, &fake);
    assert_eq!(report.counts.total, 12);
    assert_eq!(fake.calls().len(), 12);
}

#[test]
fn a_held_invocation_lock_refuses_a_second_driver() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let invocation = Invocation::try_new(&dir, super::spec(1), PPO_SPACE, None)
        .expect("Invocation::try_new succeeds");
    let lock = File::create(invocation.dir().join("lock")).expect("File::create succeeds");
    lock.try_lock().expect("try_lock succeeds");
    let error = invocation
        .run_with(&RunOptions::default(), Arc::new(Fake::default()))
        .expect_err("run_with is refused")
        .to_string();
    assert!(error.contains("another process"), "{error}");
}

#[test]
fn an_invocation_runs_only_under_the_backend_that_created_it() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let invocation = Invocation::try_new(&dir, super::spec(2), PPO_SPACE, Some(&super::base(40)))
        .expect("Invocation::try_new succeeds");
    assert_eq!(invocation.build(), &Build::current());
    let report = invocation
        .run_with(&RunOptions::default(), Arc::new(Fake::default()))
        .expect("run_with succeeds");
    assert_eq!(report.build, Build::current());
    assert!(report.render().contains("backend"), "{}", report.render());

    // A study created under the other backend still opens (its report stays readable), but
    // refuses to run before touching the journal.
    let other = if Build::current().backend == "cpu" {
        "gpu"
    } else {
        "cpu"
    };
    let build_file = invocation.dir().join("build.toml");
    let recorded = fs::read_to_string(&build_file).expect("read_to_string succeeds");
    let current = format!("backend = \"{}\"", Build::current().backend);
    assert!(recorded.contains(&current), "{recorded}");
    fs::write(
        &build_file,
        recorded.replace(&current, &format!("backend = \"{other}\"")),
    )
    .expect("write succeeds");
    let reopened = Invocation::open(&dir).expect("Invocation::open succeeds");
    assert_eq!(reopened.build().backend, other);
    let fake = Arc::new(Fake::default());
    let error = reopened
        .run_with(
            &RunOptions {
                trials: Some(4),
                ..RunOptions::default()
            },
            fake.clone(),
        )
        .expect_err("run_with is refused")
        .to_string();
    assert!(error.contains(&format!("`{other}`-backend")), "{error}");
    assert!(fake.calls().is_empty());
    assert_eq!(
        TuneReport::read(&reopened.report_path()).expect("TuneReport::read succeeds"),
        report
    );

    // An invocation without a build record cannot vouch for its values.
    fs::remove_file(&build_file).expect("remove_file succeeds");
    let error = Invocation::open(&dir)
        .expect_err("Invocation::open is refused")
        .to_string();
    assert!(error.contains("build.toml"), "{error}");
}

#[test]
fn the_curve_preflight_resolves_a_pixel_tier_as_oniro_does() {
    // Flappy has no resident state path but renders pixels, and REINFORCE has a resident pixel
    // encoder: a `wedge` build's `auto` tier trains it resident, which streams in-run evaluations.
    // A build without `wedge` refuses the cell outright.
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let spec = TuneSpec {
        objective: ObjectiveSource::CurveBest,
        ..super::spec(1)
    };
    let base = "[train]\nalgo = \"reinforce\"\nenv = \"flappy\"\npixel = 64\n";
    let created = Invocation::try_new(&root.path().join("inv"), spec, REINFORCE_SPACE, Some(base));
    if cfg!(feature = "wedge") {
        created.expect("created is present");
    } else {
        created.expect_err("created is refused");
    }
}

#[test]
fn another_backend_opens_an_invocation_its_own_capabilities_would_refuse() {
    // A `wedge` build creates a curve-objective REINFORCE study on CartPole (its `auto` tier trains
    // resident and evaluates in-run); a CPU build would refuse that spec, but must still open the
    // invocation to read its report, and then refuse to run it by backend, not by spec.
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let invocation = Invocation::try_new(&dir, super::spec(1), REINFORCE_SPACE, None)
        .expect("Invocation::try_new succeeds");
    let other = if Build::current().backend == "cpu" {
        "gpu"
    } else {
        "cpu"
    };
    let build_file = invocation.dir().join("build.toml");
    let recorded = fs::read_to_string(&build_file).expect("read_to_string succeeds");
    let current = format!("backend = \"{}\"", Build::current().backend);
    assert!(recorded.contains(&current), "{recorded}");
    fs::write(
        &build_file,
        recorded.replace(&current, &format!("backend = \"{other}\"")),
    )
    .expect("write succeeds");
    let spec_file = invocation.dir().join("tuning.toml");
    let text = fs::read_to_string(&spec_file).expect("read_to_string succeeds");
    assert!(text.contains("objective = \"eval\""), "{text}");
    fs::write(
        &spec_file,
        text.replace("objective = \"eval\"", "objective = \"curve-best\""),
    )
    .expect("write succeeds");

    let reopened = Invocation::open(&dir).expect("Invocation::open succeeds");
    let fake = Arc::new(Fake::default());
    let error = reopened
        .run_with(&RunOptions::default(), fake.clone())
        .expect_err("run_with is refused")
        .to_string();
    assert!(error.contains(&format!("`{other}`-backend")), "{error}");
    assert!(fake.calls().is_empty());
}

#[must_use]
fn gated(gate: GateSpec) -> TuneSpec {
    TuneSpec {
        gate,
        ..super::spec(1)
    }
}

#[test]
fn a_gate_steers_tpe_by_feasibility() {
    let floor = GateSpec {
        best: Some(1.0),
        ..GateSpec::default()
    };
    assert!(
        gated(floor.clone())
            .search_sampler(None)
            .reads_constraints()
    );
    assert!(!super::spec(1).search_sampler(None).reads_constraints());
    let random = TuneSpec {
        sampler: SamplerKind::Random,
        ..gated(floor)
    };
    assert!(!random.search_sampler(None).reads_constraints());
}

#[test]
fn model_cost_caps_compose_with_return_floor_constraints_and_report_cost() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let combined = TuneSpec {
        objective: ObjectiveSource::CurveBest,
        gate: GateSpec {
            best: Some(FLOOR),
            max_params: Some(0),
            max_macs: Some(0),
            ..GateSpec::default()
        },
        ..super::spec(2)
    };
    let fake = Arc::new(Fake::default());
    let StudyRun { report, .. } = super::run(&root.path().join("cost"), combined, &fake);
    assert_eq!(report.counts.complete, 2);
    for trial in report.trials {
        let cost = trial.policy_cost.expect("estimated policy cost");
        assert!(cost.parameters > 0 && cost.multiply_adds > 0 && cost.bytes > 0);
        let constraints = trial.constraints.expect("cost constraints");
        assert_eq!(constraints.len(), 3);
        assert!(constraints[1] > 0.0 && constraints[2] > 0.0);
    }

    let capped = TuneSpec {
        gate: GateSpec {
            max_params: Some(1),
            ..GateSpec::default()
        },
        ..super::spec(1)
    };
    assert!(capped.search_sampler(None).reads_constraints());
}

#[test]
fn checkpoint_held_out_accepts_last_floor() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("checkpoint-gated");
    let spec = TuneSpec {
        held_out: HeldOutKind::Checkpoints,
        tune_seeds: 1,
        test_seeds: 1,
        top_k: 1,
        gate: GateSpec {
            last: Some(FLOOR),
            ..GateSpec::default()
        },
        ..super::spec(1)
    };
    let invocation = Invocation::try_new(&dir, spec, PPO_SPACE, Some(&super::base(2)))
        .expect("Invocation::try_new succeeds");
    assert!(dir.is_dir());
    assert_eq!(
        invocation.spec().floors().expect("floors succeeds").last,
        Some(FLOOR)
    );
}

#[test]
fn checkpoint_held_out_refuses_best_floor() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("checkpoint-gated-best");
    let spec = TuneSpec {
        held_out: HeldOutKind::Checkpoints,
        tune_seeds: 1,
        test_seeds: 1,
        top_k: 1,
        gate: GateSpec {
            best: Some(FLOOR),
            ..GateSpec::default()
        },
        ..super::spec(1)
    };
    let error = Invocation::try_new(&dir, spec, PPO_SPACE, Some(&super::base(2)))
        .expect_err("Invocation::try_new is refused")
        .to_string();
    assert!(
        error.contains(
            "checkpoint evaluation supports `gate.last` only; a saved checkpoint has no curve for `gate.best`"
        ),
        "{error}"
    );
    assert!(!dir.exists());
}

/// A checkpoint study that exports its policy with the given source commits.
#[must_use]
fn export_spec(
    root: &Path,
    oniro_commit: Option<&str>,
    gymnasium_commit: Option<&str>,
) -> TuneSpec {
    TuneSpec {
        held_out: HeldOutKind::Checkpoints,
        tune_seeds: 1,
        test_seeds: 1,
        top_k: 1,
        export_policy: Some(root.join("policy")),
        oniro_commit: oniro_commit.map(str::to_owned),
        gymnasium_commit: gymnasium_commit.map(str::to_owned),
        baseline: false,
        ..super::spec(1)
    }
}

#[test]
fn checkpoint_policy_export_needs_no_source_commits() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("checkpoint-export-provenance");
    let invocation = Invocation::try_new(
        &dir,
        export_spec(root.path(), None, None),
        PPO_SPACE,
        Some(&super::base(2)),
    )
    .expect("Invocation::try_new succeeds");
    assert!(dir.is_dir());
    assert_eq!(invocation.spec().oniro_commit, None);
    assert_eq!(invocation.spec().gymnasium_commit, None);
}

#[test]
fn checkpoint_policy_export_refuses_a_malformed_source_commit() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("checkpoint-export-malformed");
    let full = "0123456789abcdef0123456789abcdef01234567";
    for (oniro_commit, gymnasium_commit, refused) in [
        (Some("0123456"), None, "oniro_commit"),
        (
            Some(full),
            Some("0123456789ABCDEF0123456789ABCDEF01234567"),
            "gymnasium_commit",
        ),
    ] {
        let spec = export_spec(root.path(), oniro_commit, gymnasium_commit);
        let error = Invocation::try_new(&dir, spec, PPO_SPACE, Some(&super::base(2)))
            .expect_err("Invocation::try_new is refused")
            .to_string();
        assert!(
            error.contains(&format!(
                "`{refused}` must be a full 40-character lowercase hexadecimal commit"
            )),
            "{error}"
        );
        assert!(!dir.exists());
    }
}

/// Oniro writes `held_out_return 0.0` and `eval_seeds []` as unshippable schema placeholders when
/// an export carries no held-out data; the tuner refuses every spec that could export them.
#[test]
fn policy_export_without_held_out_data_is_refused() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("placeholder-export");
    let exporting = |held_out, test_seeds| TuneSpec {
        held_out,
        tune_seeds: 1,
        test_seeds,
        top_k: 1,
        export_policy: Some(root.path().join("policy")),
        oniro_commit: Some("0123456789abcdef0123456789abcdef01234567".to_owned()),
        gymnasium_commit: Some("89abcdef0123456789abcdef0123456789abcdef".to_owned()),
        baseline: false,
        ..super::spec(1)
    };
    for (spec, refusal) in [
        // Retrained held-out runs leave no checkpoint evaluation to record.
        (
            exporting(HeldOutKind::Retrain, 1),
            "policy export requires held-out checkpoint evaluation",
        ),
        // No test seeds would record an empty seed list.
        (
            exporting(HeldOutKind::Checkpoints, 0),
            "needs test seeds and a positive top_k",
        ),
    ] {
        let error = Invocation::try_new(&dir, spec, PPO_SPACE, Some(&super::base(2)))
            .expect_err("Invocation::try_new is refused")
            .to_string();
        assert!(error.contains(refusal), "{error}");
        assert!(!dir.exists());
        assert!(!root.path().join("policy").exists());
    }
}

#[test]
fn a_partial_invocation_is_removed_or_its_removal_failure_reported() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let partial = root.path().join("partial");
    fs::create_dir_all(partial.join("runs")).expect("create_dir_all succeeds");
    let error = tuner::discard_partial(&partial, TuneError::Config("refused".to_owned()));
    assert!(matches!(error, TuneError::Config(ref message) if message == "refused"));
    assert!(!partial.exists());

    // A path `remove_dir_all` cannot remove: a regular file is not a directory.
    let file = root.path().join("file");
    fs::write(&file, "").expect("write succeeds");
    let error = tuner::discard_partial(&file, TuneError::Config("refused".to_owned()));
    assert!(
        matches!(error, TuneError::Invocation(ref message)
            if message.starts_with("could not materialize the trial config: refused; the partial")
                && message.contains("could not be removed")),
        "{error}"
    );
}

#[test]
fn checkpoint_export_failure_keeps_the_held_out_report() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("checkpoint-export");
    let spec = TuneSpec {
        held_out: HeldOutKind::Checkpoints,
        tune_seeds: 1,
        test_seeds: 1,
        top_k: 1,
        export_policy: Some(root.path().join("policy")),
        oniro_commit: Some("0123456789abcdef0123456789abcdef01234567".to_owned()),
        gymnasium_commit: Some("89abcdef0123456789abcdef0123456789abcdef".to_owned()),
        baseline: false,
        ..super::spec(1)
    };
    let invocation = Invocation::try_new(&dir, spec, PPO_SPACE, Some(&super::base(2)))
        .expect("Invocation::try_new succeeds");
    let error = invocation
        .run_with(&RunOptions::default(), Arc::new(Fake::default()))
        .expect_err("run_with is refused");
    assert!(
        error
            .to_string()
            .contains("no successful held-out checkpoint result"),
        "{error}"
    );

    let report_path = invocation.report_path();
    let saved = TuneReport::read(&report_path).expect("TuneReport::read succeeds");
    assert!(saved.held_out.is_some());
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(report_path).expect("read succeeds"))
            .expect("from_slice succeeds");
    assert_eq!(json.get("held_out_error"), Some(&serde_json::Value::Null));
}

#[test]
#[expect(clippy::too_many_lines, reason = "one table of refused specs")]
fn refused_invocations_create_nothing() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let asha = |rung_steps: Option<u64>, segment_steps: Option<u64>| TuneSpec {
        scheduler: SchedulerKind::Asha,
        rung_steps,
        segment_steps,
        ..super::spec(1)
    };
    let cases: Vec<(TuneSpec, &str)> = vec![
        (super::spec(0), PPO_SPACE),
        (asha(Some(5), Some(5)), PPO_SPACE),
        (asha(Some(0), None), PPO_SPACE),
        // Oniro's default config is REINFORCE on CartPole; on the CPU tier it streams no in-run
        // evaluation. (A `wedge` build resolves the `auto` tier to the resident trainer, which does.)
        (
            TuneSpec {
                objective: ObjectiveSource::CurveLast,
                ..super::spec(1)
            },
            CPU_REINFORCE_SPACE,
        ),
        (asha(Some(1), None), CPU_REINFORCE_SPACE),
        (super::spec(1), "[space]\n\"run.seed\" = \"int(0, 9)\"\n"),
        (asha(Some(40), None), PPO_SPACE),
        (
            TuneSpec {
                rung_steps: Some(5),
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                scheduler: SchedulerKind::Pbt,
                rung_steps: Some(5),
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                tune_seeds: 3,
                ..asha(Some(5), None)
            },
            PPO_SPACE,
        ),
        (
            asha(Some(5), None),
            "[space]\n\"train.algo\" = \"choice(ppo)\"\n\"run.steps\" = \"int(10, 40)\"\n",
        ),
        (
            TuneSpec {
                curve_window: Some(3),
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                objective: ObjectiveSource::CurveMean,
                curve_window: Some(0),
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                objective: ObjectiveSource::CurveMean,
                curve_window: Some(crate::MAX_CURVE_WINDOW + 1),
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (super::spec(5000), PPO_SPACE),
        // Seeds or stop-on-threshold without a floor, non-finite floors, duplicate or invalid seeds,
        // and thresholds on runs without in-run evaluation.
        (
            gated(GateSpec {
                seeds: vec![0],
                ..GateSpec::default()
            }),
            PPO_SPACE,
        ),
        (
            gated(GateSpec {
                stop: true,
                ..GateSpec::default()
            }),
            PPO_SPACE,
        ),
        (
            gated(GateSpec {
                best: Some(f64::NAN),
                ..GateSpec::default()
            }),
            PPO_SPACE,
        ),
        (
            gated(GateSpec {
                last: Some(0.0),
                seeds: vec![3, 3],
                ..GateSpec::default()
            }),
            PPO_SPACE,
        ),
        (
            gated(GateSpec {
                last: Some(0.0),
                seeds: vec![u64::MAX],
                ..GateSpec::default()
            }),
            PPO_SPACE,
        ),
        (
            gated(GateSpec {
                best: Some(0.0),
                ..GateSpec::default()
            }),
            CPU_REINFORCE_SPACE,
        ),
        (
            TuneSpec {
                workers: 0,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                episodes: 0,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                trial_timeout_secs: 0,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                scheduler: SchedulerKind::Asha,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                scheduler: SchedulerKind::Asha,
                segment_steps: Some(5),
                tune_seeds: 3,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                scheduler: SchedulerKind::Pbt,
                segment_steps: Some(5),
                resume_segments: false,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                scheduler: SchedulerKind::Pb2,
                segment_steps: Some(5),
                resume_segments: false,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                scheduler: SchedulerKind::Pb2,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                sampler: SamplerKind::Dehb,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                fidelity_units: Some(3),
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                segment_steps: Some(0),
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                storage: "../x.atj".to_owned(),
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            TuneSpec {
                version: 2,
                ..super::spec(1)
            },
            PPO_SPACE,
        ),
        (
            super::spec(1),
            "[space]\n\"ppo.learnin_rate\" = \"uniform(0, 1)\"\n",
        ),
        (
            super::spec(1),
            "[space]\n\"ppo.epochs\" = \"uniform(0.5, 1.5)\"\n",
        ),
        (
            super::spec(1),
            "[space]\n\"ppo.epochs\" = \"uniform(1, 20)\"\n",
        ),
        (super::spec(1), "not toml"),
        (
            super::spec(1),
            "[space]\n\"train.algo\" = \"choice(nosuch)\"\n",
        ),
        (
            super::spec(1),
            "[space]\n\"train.algo\" = \"choice(ppo)\"\n\"train.pixel\" = \"64\"\n",
        ),
    ];
    for (spec, space) in cases {
        let described = format!("{spec:?} / {space}");
        assert!(
            Invocation::try_new(&dir, spec, space, None).is_err(),
            "{described}"
        );
        assert!(!dir.exists(), "a refused invocation left {}", dir.display());
    }
    Invocation::try_new(&dir, super::spec(1), PPO_SPACE, Some("[ppo]\nhiden = 3\n"))
        .expect_err("Invocation::try_new is refused");
    assert!(!dir.exists());

    // GPU-resident evaluation caps its episode count; the fixed GPU tier is refused up front
    // (without the `wedge` feature, Oniro's config validation refuses the GPU tier itself).
    let gpu = "[run]\ntier = \"gpu\"\n[train]\nalgo = \"ppo\"\n";
    let many = TuneSpec {
        episodes: crate::MAX_GPU_EVAL_EPISODES + 1,
        ..super::spec(1)
    };
    let error = Invocation::try_new(&dir, many.clone(), PPO_SPACE, Some(gpu))
        .expect_err("Invocation::try_new is refused");
    #[cfg(feature = "wedge")]
    assert!(matches!(error, TuneError::ResourceCap(_)), "{error}");
    #[cfg(not(feature = "wedge"))]
    drop(error);
    assert!(!dir.exists());
    // So is an `auto` tier this build resolves to the GPU tier, as a `wedge` build does for PPO
    // on CartPole; where it resolves to the CPU tier, the count is not capped.
    let auto = "[train]\nalgo = \"ppo\"\n";
    let tier = oniro::RunConfig::from_toml_str(auto)
        .expect("RunConfig::from_toml_str succeeds")
        .resolved_tier()
        .expect("resolved_tier succeeds");
    #[cfg(feature = "wedge")]
    assert_eq!(tier, oniro::Tier::Gpu);
    let created = Invocation::try_new(&dir, many.clone(), PPO_SPACE, Some(auto));
    if tier == oniro::Tier::Gpu {
        let error = created.err();
        assert!(
            matches!(error, Some(TuneError::ResourceCap(_))),
            "{error:?}"
        );
        assert!(!dir.exists());
    } else {
        created.expect("created is present");
        fs::remove_dir_all(&dir).expect("remove_dir_all succeeds");
    }
    // Curve objectives never run the extra evaluation, so the cap does not apply to them.
    let curve = TuneSpec {
        objective: ObjectiveSource::CurveLast,
        ..many
    };
    match Invocation::try_new(&dir, curve, PPO_SPACE, Some(gpu)) {
        Ok(_) => fs::remove_dir_all(&dir).expect("remove_dir_all succeeds"),
        Err(error) => {
            assert!(!matches!(error, TuneError::ResourceCap(_)), "{error}");
            assert!(!dir.exists());
        }
    }

    // Reject a SAC chain when its segments cannot finish the 500-step learning warmup.
    let sac_space =
        "[space]\n\"train.algo\" = \"choice(sac)\"\n\"sac.tau\" = \"loguniform(1e-3, 2e-2)\"\n";
    let sac_base = "[run]\nsteps = 3000\n[sac]\nwarmup_steps = 500\nbatch_size = 256\n";
    let short = TuneSpec {
        scheduler: SchedulerKind::Asha,
        segment_steps: Some(100),
        ..super::spec(1)
    };
    let error = Invocation::try_new(&dir, short.clone(), sac_space, Some(sac_base))
        .expect_err("Invocation::try_new is refused");
    assert!(matches!(error, TuneError::Segment(_)), "{error}");
    assert!(!dir.exists());
    // ...unless the floor is off or long enough, or a tuned key moves it (each trial checks).
    for (spec, space) in [
        (
            TuneSpec {
                learn_floor: RungFloor::Off,
                ..short.clone()
            },
            sac_space.to_owned(),
        ),
        (
            TuneSpec {
                segment_steps: Some(500),
                ..short.clone()
            },
            sac_space.to_owned(),
        ),
        (
            short,
            format!("{sac_space}\"sac.warmup_steps\" = \"int(50, 500)\"\n"),
        ),
    ] {
        Invocation::try_new(&dir, spec, &space, Some(sac_base))
            .expect("Invocation::try_new succeeds");
        fs::remove_dir_all(&dir).expect("remove_dir_all succeeds");
    }

    // Continuous CPU REINFORCE evaluates in-run, so curve objectives and in-run rungs are admitted.
    // It reads its learning rate from its own section, not `[train]`.
    let continuous = r#"
        [space]
        "reinforce_continuous.learning_rate" = "loguniform(1e-4, 1e-2)"
        "train.env"                          = "choice(pendulum)"
    "#;
    for spec in [
        TuneSpec {
            objective: ObjectiveSource::CurveLast,
            ..super::spec(1)
        },
        asha(Some(1), None),
    ] {
        Invocation::try_new(&dir, spec, continuous, None).expect("Invocation::try_new succeeds");
        fs::remove_dir_all(&dir).expect("remove_dir_all succeeds");
    }

    // An existing directory is never adopted.
    fs::create_dir(&dir).expect("create_dir succeeds");
    Invocation::try_new(&dir, super::spec(1), PPO_SPACE, None)
        .expect_err("Invocation::try_new is refused");
    assert_eq!(fs::read_dir(&dir).expect("read_dir succeeds").count(), 0);
}

#[test]
fn a_tampered_invocation_does_not_open() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    Invocation::try_new(&dir, super::spec(1), PPO_SPACE, None)
        .expect("Invocation::try_new succeeds");
    let path = dir.join("tuning.toml");
    let original = fs::read_to_string(&path).expect("read_to_string succeeds");
    fs::write(&path, format!("{original}\nsurprise = 1\n")).expect("write succeeds");
    Invocation::open(&dir).expect_err("Invocation::open is refused");
    fs::write(&path, original.replace("trials = 1", "trials = 0")).expect("write succeeds");
    Invocation::open(&dir).expect_err("Invocation::open is refused");
    fs::write(&path, &original).expect("write succeeds");
    fs::write(
        dir.join("space.toml"),
        "[space]\n\"nope.x\" = \"uniform(0, 1)\"\n",
    )
    .expect("write succeeds");
    Invocation::open(&dir).expect_err("Invocation::open is refused");
    Invocation::open(&root.path().join("missing")).expect_err("Invocation::open is refused");
}

#[test]
fn a_resume_rejects_a_journal_with_a_different_protocol() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let invocation = Invocation::try_new(&dir, super::spec(1), PPO_SPACE, Some(&super::base(40)))
        .expect("Invocation::try_new succeeds");
    invocation
        .run_with(&RunOptions::default(), Arc::new(Fake::default()))
        .expect("run_with succeeds");
    let path = dir.join("tuning.toml");
    let text = fs::read_to_string(&path).expect("read_to_string succeeds");
    fs::write(&path, text.replace("tune_seeds = 1", "tune_seeds = 2")).expect("write succeeds");
    let error = Invocation::open(&dir)
        .expect("Invocation::open succeeds")
        .run_with(&RunOptions::default(), Arc::new(Fake::default()))
        .expect_err("run_with is refused")
        .to_string();
    assert!(error.contains("seed protocol"), "{error}");
}

#[cfg(feature = "sqlite")]
#[test]
fn a_sqlite_journal_reopens_and_continues() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let fake = Arc::new(Fake::default());
    let spec = TuneSpec {
        storage: "study.db".to_owned(),
        ..super::spec(3)
    };
    let StudyRun { report: first, .. } = super::run(&dir, spec, &fake);
    assert_eq!(first.counts.complete, 3);
    assert!(dir.join("study.db").is_file());
    assert!(!dir.join("study.atj").exists());

    let reopened = Invocation::open(&dir).expect("Invocation::open succeeds");
    let report = reopened
        .run_with(
            &RunOptions {
                trials: Some(5),
                ..RunOptions::default()
            },
            fake,
        )
        .expect("run_with succeeds");
    assert_eq!(report.counts.complete, 5);
    assert_eq!(report.trials[..3], first.trials[..]);
}

#[cfg(not(feature = "sqlite"))]
#[test]
fn a_sqlite_journal_needs_the_sqlite_feature() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let spec = TuneSpec {
        storage: "study.db".to_owned(),
        ..super::spec(1)
    };
    let error = Invocation::try_new(&dir, spec, PPO_SPACE, None)
        .expect_err("Invocation::try_new is refused");
    assert!(error.to_string().contains("sqlite"), "{error}");
    assert!(!dir.exists());
}

#[test]
fn cancelling_during_re_ranking_reports_cancelled_and_skips_the_baseline() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let dir = root.path().join("inv");
    let cancel = Cancellation::new();
    let fake = Arc::new(Fake {
        // Two tune runs, then the first held-out run cancels.
        cancel_after: Some(CancelAfter {
            calls: 2,
            token: cancel.clone(),
            between: None,
        }),
        ..Fake::default()
    });
    let spec = TuneSpec {
        test_seeds: 2,
        top_k: 1,
        ..super::spec(2)
    };
    let invocation = Invocation::try_new(&dir, spec, PPO_SPACE, Some(&super::base(40)))
        .expect("Invocation::try_new succeeds");
    let report = invocation
        .run_with(
            &RunOptions {
                cancel,
                ..RunOptions::default()
            },
            fake.clone(),
        )
        .expect("run_with succeeds");
    assert!(report.cancelled);
    assert_eq!(report.counts.complete, 2);
    assert!(report.baseline.is_none() && report.baseline_error.is_none());
    let held_out = report.held_out.as_ref().expect("re-ranking ran");
    assert_eq!(held_out.entries[0].test_value, None);
    assert!(!fake.calls().iter().any(|call| call.trial == "baseline"));
    // A held-out failure still round-trips through report.json.
    assert_eq!(
        TuneReport::read(&invocation.report_path()).expect("TuneReport::read succeeds"),
        report
    );
}
