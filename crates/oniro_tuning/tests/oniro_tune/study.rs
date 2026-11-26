#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn an_in_process_study_trains_reranks_and_is_reproducible() {
    let fixture = Fixture::new("an_in_process_study_trains_reranks_and_is_reproducible");
    let args = [
        "--trials",
        "3",
        "--tune-seeds",
        "2",
        "--test-seeds",
        "2",
        "--top-k",
        "2",
    ];
    let TuneOutcome { code, report } = fixture.tune("a", &args);
    assert_eq!(code, Some(0), "{report:#}");
    assert_eq!(report["counts"]["complete"], 3, "{report:#}");
    assert_eq!(report["held_out"]["entries"].as_array().expect("the value is an array").len(), 2);
    let baseline = &report["baseline"];
    assert_eq!(
        baseline["values"].as_array().expect("the value is an array").len(),
        2,
        "{report:#}"
    );
    assert!(baseline["value"].as_f64().expect("the value is a number").is_finite());

    // Every trial run is a real Oniro run directory with a checkpoint set.
    let invocation = fixture.out("a");
    let recommended = report["held_out"]["best"].as_u64().expect("the value is an unsigned integer");
    let trial = &report["trials"][usize::try_from(recommended).expect("try_from succeeds")];
    let runs = trial["runs"].as_array().expect("the value is an array");
    assert_eq!(runs.len(), 2 + 2, "two tune and two test runs: {trial:#}");
    for run in runs {
        let run_dir = invocation.join(run.as_str().expect("the value is a string"));
        assert!(meta(&run_dir).is_object());
        let evaluated = oniro::evaluate_run(&run_dir, 2).expect("evaluate_run succeeds").mean_return();
        assert!(evaluated.is_finite());
    }
    let reported = oniro_tune(&["report", path(&invocation)]);
    assert!(reported.status.success());
    assert!(text(&reported.stdout).contains(&format!("recommended trial {recommended}")));

    // Same seed, same study.
    let TuneOutcome { code, report: again } = fixture.tune("b", &args);
    assert_eq!(code, Some(0));
    assert_eq!(values_by_trial(&report), values_by_trial(&again));
    assert_eq!(report["held_out"], again["held_out"]);
    assert_eq!(report["baseline"]["values"], again["baseline"]["values"]);
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn worker_processes_reproduce_in_process_values() {
    let fixture = Fixture::new("worker_processes_reproduce_in_process_values");
    let common = [
        "--trials",
        "4",
        "--sampler",
        "random",
        "--tune-seeds",
        "1",
        "--test-seeds",
        "0",
    ];
    let TuneOutcome { code, report: in_process } = fixture.tune("local", &common);
    assert_eq!(code, Some(0), "{in_process:#}");
    let mut parallel_args = common.to_vec();
    parallel_args.extend(["--workers", "2"]);
    let TuneOutcome { code, report: parallel } = fixture.tune("parallel", &parallel_args);
    assert_eq!(code, Some(0), "{parallel:#}");
    assert_eq!(values_by_trial(&in_process), values_by_trial(&parallel));
    let logs = fs::read_dir(fixture.out("parallel").join("logs"))
        .expect("read_dir succeeds")
        .count();
    assert_eq!(logs, 4, "one stderr log per worker operation");
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn asha_segments_resume_a_checkpoint_chain() {
    let fixture = Fixture::new("asha_segments_resume_a_checkpoint_chain");
    let TuneOutcome { code, report } = fixture.tune(
        "asha",
        &[
            "--trials",
            "4",
            "--scheduler",
            "asha",
            "--asha-eta",
            "2",
            "--segment-steps",
            "2",
            "--test-seeds",
            "1",
            "--top-k",
            "1",
        ],
    );
    assert_eq!(code, Some(0), "{report:#}");
    let invocation = fixture.out("asha").canonicalize().expect("canonicalize succeeds");
    let mut chained = 0;
    for trial in report["trials"].as_array().expect("the value is an array") {
        let runs: Vec<PathBuf> = trial["runs"]
            .as_array()
            .expect("the value is an array")
            .iter()
            .map(|run| invocation.join(run.as_str().expect("the value is a string")))
            .collect();
        for run in &runs {
            let resumed = meta(run)["resumed_from"].clone();
            if let Some(parent) = resumed.as_str() {
                let parent = PathBuf::from(parent).canonicalize().expect("canonicalize succeeds");
                assert!(
                    runs.contains(&parent),
                    "{} resumed {}",
                    run.display(),
                    parent.display()
                );
                chained += 1;
            }
        }
        assert!(!runs.is_empty(), "{trial:#}");
        if trial["state"] == "complete" {
            let last = trial["last_report"][0].as_u64().expect("the value is an unsigned integer");
            assert_eq!(last, 6, "{trial:#}");
        }
    }
    assert!(
        chained > 0,
        "no segment resumed its predecessor: {report:#}"
    );
}

/// Every run of an in-run ASHA study is one cold run per trial: none resumes a checkpoint.
fn assert_single_cold_runs(invocation: &Path, report: &Value) {
    for trial in report["trials"]
        .as_array()
        .expect("test fixture setup and operations succeed")
    {
        let runs = trial["runs"]
            .as_array()
            .expect("test fixture setup and operations succeed");
        assert!(runs.len() <= 1, "{trial:#}");
        for run in runs {
            let run_dir = invocation.join(
                run.as_str()
                    .expect("test fixture setup and operations succeed"),
            );
            if run_dir.join("checkpoints").join("meta.json").is_file() {
                assert!(meta(&run_dir)["resumed_from"].is_null(), "{trial:#}");
            } else {
                assert_eq!(trial["state"], "pruned", "{trial:#}");
            }
        }
    }
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn in_run_asha_prunes_single_runs_in_place() {
    let fixture = Fixture::with_base(
        "in_run_asha_prunes_single_runs_in_place",
        &evaluating_ppo(8),
    );
    let common = [
        "--trials",
        "8",
        "--sampler",
        "random",
        "--scheduler",
        "asha",
        "--asha-eta",
        "2",
        "--rung-steps",
        "2",
        "--objective",
        "curve-last",
        "--tune-seeds",
        "1",
        "--test-seeds",
        "0",
    ];
    let mut parallel = common.to_vec();
    parallel.extend(["--workers", "2"]);
    for (name, args) in [("local", &common[..]), ("parallel", &parallel[..])] {
        let TuneOutcome { code, report } = fixture.tune(name, args);
        assert_eq!(code, Some(0), "{name}: {report:#}");
        let counts = &report["counts"];
        eprintln!("{name}: {counts}");
        assert_eq!(counts["failed"], 0, "{name}: {report:#}");
        assert!(
            counts["pruned"].as_u64().expect("the value is an unsigned integer") > 0,
            "{name}: nothing pruned: {report:#}"
        );
        assert!(
            counts["complete"].as_u64().expect("the value is an unsigned integer") > 0,
            "{name}: {report:#}"
        );
        let invocation = fixture.out(name).canonicalize().expect("canonicalize succeeds");
        assert_single_cold_runs(&invocation, &report);
        for trial in report["trials"].as_array().expect("the value is an array") {
            if trial["state"] == "pruned" {
                let rung = trial["last_report"][0].as_u64().expect("the value is an unsigned integer");
                assert!([2, 4].contains(&rung), "{name}: {trial:#}");
            }
        }
    }
}

/// A real study first finds a floor between two trial scores, then reruns the same trials with
/// that floor. It records each trial's distance from the floor, stops at the first pass, and tests
/// the selected trial on explicit acceptance seeds. Exit 0 means all passed; exit 4 means one failed.
#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn a_gated_study_stops_on_the_gate_and_accepts_on_explicit_seeds() {
    let fixture = Fixture::with_base(
        "a_gated_study_stops_on_the_gate_and_accepts_on_explicit_seeds",
        &evaluating_ppo(4),
    );
    let common = [
        "--trials",
        "6",
        "--sampler",
        "random",
        "--objective",
        "curve-best",
        "--tune-seeds",
        "1",
        "--test-seeds",
        "0",
    ];
    let TuneOutcome { code, report: open } = fixture.tune("open", &common);
    assert_eq!(code, Some(0), "{open:#}");
    let values: Vec<f64> = values_by_trial(&open)
        .iter()
        .map(|trial| trial.value.expect("value is present"))
        .collect();
    let mut sorted = values.clone();
    sorted.sort_by(f64::total_cmp);
    let (second, top) = (sorted[sorted.len() - 2], sorted[sorted.len() - 1]);
    assert!(top > second, "the two best trials tie: {values:?}");
    let floor = f64::midpoint(second, top);
    let winner = values
        .iter()
        .position(|value| value.to_bits() == top.to_bits())
        .expect("the item is found") as u64;

    let floor_arg = floor.to_string();
    let mut gated = common.to_vec();
    gated.extend([
        "--gate-best",
        floor_arg.as_str(),
        "--gate-seeds",
        "0,1",
        "--stop-on-gate",
    ]);
    let TuneOutcome { code, report } = fixture.tune("gated", &gated);
    eprintln!("floor {floor}, winner {winner}, gate {:#}", report["gate"]);
    let trials = report["trials"].as_array().expect("the value is an array");
    let complete = trials.iter().filter(|trial| trial["state"] == "complete");
    for trial in complete {
        let number = trial["number"].as_u64().expect("the value is an unsigned integer");
        let value = trial["value"].as_f64().expect("the value is a number");
        let replayed = values[usize::try_from(number).expect("try_from succeeds")];
        assert_eq!(value.to_bits(), replayed.to_bits(), "{trial:#}");
        let constraint = trial["constraints"][0].as_f64().expect("the value is a number");
        assert!((constraint - (floor - value)).abs() < 1e-9, "{trial:#}");
        assert_eq!(constraint <= 0.0, number == winner, "{trial:#}");
    }
    let complete = report["counts"]["complete"].as_u64().expect("the value is an unsigned integer");
    assert_eq!(complete, winner + 1, "{report:#}");
    assert_eq!(report["stopped_on_gate"], true, "{report:#}");
    // The stop handle ends the study before another trial starts.
    assert_eq!(report["counts"]["failed"].as_u64().expect("the value is an unsigned integer"), 0);
    assert_eq!(report["counts"]["total"].as_u64().expect("the value is an unsigned integer"), winner + 1);
    assert_eq!(report["best"]["number"].as_u64().expect("the value is an unsigned integer"), winner);

    let gate = &report["gate"];
    assert_eq!(gate["trial"].as_u64().expect("the value is an unsigned integer"), winner, "{report:#}");
    assert_eq!(gate["steps"], 4);
    let invocation = fixture.out("gated").canonicalize().expect("canonicalize succeeds");
    let runs = gate["runs"].as_array().expect("the value is an array");
    assert_eq!(runs.len(), 2);
    for (run, seed) in runs.iter().zip([0, 1]) {
        assert_eq!(run["seed"], seed);
        assert_eq!(run["run"], format!("runs/gate-s{seed}-g0"));
        let run_dir = invocation.join(run["run"].as_str().expect("the value is a string"));
        assert_eq!(meta(&run_dir)["resumed_from"], Value::Null);
        let best = run["best"].as_f64().expect("the value is a number");
        assert_eq!(run["passed"].as_bool().expect("the value is a boolean"), best > floor, "{run:#}");
        let curve: Vec<f64> = run["curve"]
            .as_array()
            .expect("the value is an array")
            .iter()
            .map(|point| point.as_f64().expect("the value is a number"))
            .collect();
        assert_eq!(run["points"].as_u64(), Some(curve.len() as u64), "{run:#}");
        assert_eq!(
            curve.iter().copied().fold(f64::MIN, f64::max).to_bits(),
            best.to_bits()
        );
    }
    let passed = gate["passed"].as_bool().expect("the value is a boolean");
    assert_eq!(passed, runs.iter().all(|run| run["passed"] == true));
    assert_eq!(code, Some(if passed { 0 } else { 4 }), "{report:#}");
    let rendered = oniro_tune(&["report", path(&invocation)]);
    let rendered = text(&rendered.stdout);
    assert!(
        rendered.contains("Stopped after a trial met every target on every tuning seed."),
        "{rendered}"
    );
    assert!(
        rendered.contains(if passed { "PASSED" } else { "FAILED" }),
        "{rendered}"
    );
}

/// Work done by the trial runs in a study.
#[derive(Clone, Copy, Debug, Default)]
struct StudyCost {
    /// Trial run directories created.
    runs: usize,
    /// Runs resumed from a checkpoint.
    resumed: usize,
    /// Runs that wrote a checkpoint.
    checkpointed: usize,
    /// Units trained, measured in metrics lines.
    units: usize,
}

/// What a study's trial runs cost, read from their run directories: run directories, runs resumed
/// from a checkpoint, runs that wrote checkpoints, and trained units (`metrics.jsonl` lines).
#[must_use]
fn study_cost(invocation: &Path, report: &Value) -> StudyCost {
    let mut cost = StudyCost::default();
    for trial in report["trials"]
        .as_array()
        .expect("test fixture setup and operations succeed")
    {
        for run in trial["runs"]
            .as_array()
            .expect("test fixture setup and operations succeed")
        {
            let run_dir = invocation.join(
                run.as_str()
                    .expect("test fixture setup and operations succeed"),
            );
            cost.runs += 1;
            if run_dir.join("checkpoints").is_dir() {
                cost.checkpointed += 1;
                cost.resumed += usize::from(!meta(&run_dir)["resumed_from"].is_null());
            }
            cost.units += fs::read_to_string(run_dir.join("metrics.jsonl"))
                .unwrap_or_else(|error| panic!("{}: {error}", run_dir.display()))
                .lines()
                .count();
        }
    }
    cost
}

/// The same eight sampled trials searched three ways. In-run ASHA trains fewer units than no
/// scheduler, and runs one cold run per trial where segment-rung ASHA starts and checkpoints a run
/// per segment and resumes all but the first.
#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn in_run_asha_costs_less_than_its_alternatives() {
    let fixture = Fixture::with_base(
        "in_run_asha_costs_less_than_its_alternatives",
        &evaluating_ppo(8),
    );
    let common = [
        "--trials",
        "8",
        "--sampler",
        "random",
        "--objective",
        "curve-last",
        "--tune-seeds",
        "1",
        "--test-seeds",
        "0",
    ];
    let asha = ["--scheduler", "asha", "--asha-eta", "2"];
    let studies: [(&str, Vec<&str>); 3] = [
        ("none", Vec::new()),
        ("segmented", [&asha[..], &["--segment-steps", "2"]].concat()),
        ("in-run", [&asha[..], &["--rung-steps", "2"]].concat()),
    ];
    let mut costs = Vec::new();
    let mut params = Vec::new();
    for (name, extra) in &studies {
        let TuneOutcome { code, report } = fixture.tune(name, &[&common[..], &extra[..]].concat());
        assert_eq!(code, Some(0), "{name}: {report:#}");
        assert_eq!(counts(&report).failed, 0, "{name}: {report:#}");
        let invocation = fixture.out(name).canonicalize().expect("canonicalize succeeds");
        let cost = study_cost(&invocation, &report);
        eprintln!(
            "{name}: counts {}, runs {}, resumed {}, checkpointed {}, trained units {}",
            report["counts"], cost.runs, cost.resumed, cost.checkpointed, cost.units
        );
        costs.push(cost);
        params.push(
            report["trials"]
                .as_array()
                .expect("the value is an array")
                .iter()
                .map(|trial| trial["params"].clone())
                .collect::<Vec<_>>(),
        );
        if *name == "in-run" {
            assert!(counts(&report).pruned > 0, "nothing pruned: {report:#}");
        }
    }
    assert!(params.iter().all(|trials| *trials == params[0]));
    let [none, segmented, in_run] = [costs[0], costs[1], costs[2]];
    assert_eq!((none.runs, none.resumed, none.units), (8, 0, 64));
    assert_eq!((in_run.runs, in_run.resumed), (8, 0));
    assert!(in_run.units < none.units, "{in_run:?} {none:?}");
    assert!(segmented.runs > in_run.runs && segmented.resumed > 0, "{segmented:?}");
    assert!(segmented.checkpointed > in_run.checkpointed, "{segmented:?} {in_run:?}");
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn curve_objectives_score_the_in_run_evaluations() {
    let fixture = Fixture::with_base(
        "curve_objectives_score_the_in_run_evaluations",
        &evaluating_ppo(6),
    );
    let common = [
        "--trials",
        "3",
        "--sampler",
        "random",
        "--tune-seeds",
        "1",
        "--test-seeds",
        "0",
        "--objective",
    ];
    let mut last_args = common.to_vec();
    last_args.push("curve-last");
    let TuneOutcome { code, report: last } = fixture.tune("last", &last_args);
    assert_eq!(code, Some(0), "{last:#}");
    let mut best_args = common.to_vec();
    best_args.push("curve-best");
    let TuneOutcome { code, report: best } = fixture.tune("best", &best_args);
    assert_eq!(code, Some(0), "{best:#}");

    // The last in-run evaluation is the run's own final metric, with no extra evaluation.
    let invocation = fixture.out("last");
    for trial in last["trials"].as_array().expect("the value is an array") {
        let value = trial["value"].as_f64().expect("the value is a number");
        let run_dir = invocation.join(trial["runs"][0].as_str().expect("the value is a string"));
        let final_metric = meta(&run_dir)["final_metric"].as_f64().expect("the value is a number");
        assert!(
            (value - final_metric).abs() <= 1e-6 * final_metric.abs().max(1.0),
            "{value} != {final_metric}: {trial:#}"
        );
    }
    // Same seed and sampler, same runs: the best point is never below the last.
    for (last_trial, best_trial) in
        values_by_trial(&last)
            .into_iter()
            .zip(values_by_trial(&best))
    {
        assert_eq!(
            (last_trial.number, &last_trial.params),
            (best_trial.number, &best_trial.params)
        );
        assert!(
            best_trial.value.expect("best_value is present")
                >= last_trial.value.expect("last_value is present"),
            "trial {}",
            last_trial.number
        );
    }
}

/// A four-step base for one CPU cell of Oniro's registry, evaluating every iteration or round
/// (CPU REINFORCE on a discrete environment has no in-run evaluation to configure).
#[must_use]
fn cell_base(algo: &str, env: &str, pixel: bool) -> String {
    let mut base = format!(
        "[run]\nsteps = 4\ntier = \"cpu\"\n\n[train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n"
    );
    // Oniro refuses a non-default `[train]` key the family does not read; only these families
    // read this one.
    if matches!(algo, "reinforce" | "dreamer" | "tdmpc2") {
        base.push_str("max_episode_steps = 50\n");
    }
    if pixel {
        base.push_str("pixel = 16\n");
    }
    let continuous = oniro::list_envs()
        .iter()
        .find(|info| info.name == env)
        .unwrap_or_else(|| panic!("no environment {env}"))
        .action_kind
        == oniro::ActionKind::Continuous;
    base.push_str(match (algo, continuous) {
        ("ppo", _) => {
            "[ppo]\nhidden = 16\nrollout_steps = 32\neval_every = 1\neval_episodes = 2\n\
             eval_max_steps = 100\nmax_episode_steps = 100\n"
        }
        ("sac", _) => {
            "[sac]\nhidden = 16\nbatch_size = 8\nwarmup_steps = 8\nreplay_cap = 1000\n\
             eval_every = 1\neval_episodes = 2\nmax_episode_steps = 50\neval_max_steps = 50\n"
        }
        ("reinforce", false) => "hidden = 16\nepisodes_per_update = 2\n",
        ("reinforce", true) => {
            "[reinforce_continuous]\nhidden = 16\nepisodes_per_update = 2\neval_every = 1\n\
             eval_episodes = 2\n"
        }
        ("tdmpc2", false) => {
            "[tdmpc2]\nlatent = 8\nhidden = 16\nhorizon = 2\nbatch_size = 8\n\
             prefill_episodes = 2\nepisodes_per_round = 1\nupdates_per_round = 2\neval_every = 1\n\
             eval_episodes = 1\n"
        }
        ("tdmpc2", true) => {
            "[tdmpc2_continuous]\nlatent = 8\nhidden = 16\nhorizon = 2\nbatch_size = 8\n\
             plan_samples = 16\nplan_pi_samples = 4\nplan_elites = 4\nprefill_episodes = 2\n\
             episodes_per_round = 1\nupdates_per_round = 2\neval_every = 1\neval_episodes = 1\n"
        }
        ("dreamer", _) => {
            "[dreamer]\nimag_horizon = 2\nimag_batch = 8\nepisodes_per_round = 1\n\
             wm_steps_per_round = 2\nac_steps_per_round = 2\npretrain_wm_steps = 2\n\
             eval_every = 1\neval_episodes_real = 1\n\n[world_model]\nbatch_size = 4\nwindow = 8\n\
             warmup = 2\n\n[world_model.rssm]\nhidden = 16\ngroups = 2\nclasses = 2\n\
             feature = 16\n"
        }
        ("q_learning", false) => "[q_learning]\nepsilon_decay_transitions = 4\n",
        other => panic!("no tiny base for {other:?}"),
    });
    base
}

/// Every CPU cell Oniro's registry can run, with one learning-rate key its family reads.
const CPU_CELLS: [(&str, &str, bool, &str); 12] = [
    ("ppo", "cartpole", false, "ppo.learning_rate"),
    ("ppo", "pendulum", false, "ppo.learning_rate"),
    ("sac", "cartpole", false, "sac.learning_rate"),
    ("sac", "pendulum", false, "sac.learning_rate"),
    ("reinforce", "cartpole", false, "train.learning_rate"),
    (
        "reinforce",
        "pendulum",
        false,
        "reinforce_continuous.learning_rate",
    ),
    ("tdmpc2", "cartpole", false, "tdmpc2.learning_rate"),
    (
        "tdmpc2",
        "pendulum",
        false,
        "tdmpc2_continuous.learning_rate",
    ),
    ("tdmpc2", "cartpole", true, "tdmpc2.learning_rate"),
    ("dreamer", "cartpole", false, "dreamer.actor_lr"),
    ("dreamer", "pendulum", false, "dreamer.actor_lr"),
    ("dreamer", "cartpole", true, "dreamer.actor_lr"),
];

/// One learning-rate key each CPU family reads, by action kind.
#[must_use]
fn rate_key(algo: &str, continuous: bool) -> &'static str {
    match (algo, continuous) {
        ("ppo", _) => "ppo.learning_rate",
        ("sac", _) => "sac.learning_rate",
        ("reinforce" | "q_learning", false) => "train.learning_rate",
        ("reinforce", true) => "reinforce_continuous.learning_rate",
        ("tdmpc2", false) => "tdmpc2.learning_rate",
        ("tdmpc2", true) => "tdmpc2_continuous.learning_rate",
        ("dreamer", _) => "dreamer.actor_lr",
        other => panic!("no learning-rate key for {other:?}"),
    }
}

/// Every CPU cell the registry can run on the environments [`CPU_CELLS`] does not train
/// (Flappy, MountainCar, Acrobot, MountainCarContinuous, PointMass, ...) completes a real tuned
/// study, so every environment Oniro offers is trained through the tuner, not only admitted.
#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn every_other_environment_trains_a_tuned_study() {
    let mut trained = Vec::new();
    for algo in oniro::list_algos() {
        for env in oniro::list_envs() {
            for pixel in [false, true] {
                if ["cartpole", "pendulum"].contains(&env.name)
                    || !algo.compiled_supports.contains(&(env.action_kind, "cpu"))
                    || !oniro::can_run(algo.name, env.name, pixel)
                {
                    continue;
                }
                let continuous = env.action_kind == oniro::ActionKind::Continuous;
                let cell = format!(
                    "{}-{}{}",
                    algo.name,
                    env.name,
                    if pixel { "-pixel" } else { "" }
                );
                let fixture = Fixture::with_base(
                    &format!("every_other_environment_trains_a_tuned_study/{cell}"),
                    &cell_base(algo.name, env.name, pixel),
                );
                fs::write(
                    fixture.path().join("space.toml"),
                    format!(
                        "[space]\n\"{}\" = \"loguniform(1e-4, 1e-2)\"\n",
                        rate_key(algo.name, continuous)
                    ),
                )
                .expect("write succeeds");
                let TuneOutcome { code, report } = fixture.tune(
                    "study",
                    &[
                        "--trials",
                        "2",
                        "--sampler",
                        "random",
                        "--tune-seeds",
                        "1",
                        "--test-seeds",
                        "1",
                        "--top-k",
                        "1",
                        "--episodes",
                        "1",
                    ],
                );
                assert_eq!(code, Some(0), "{cell}: {report:#}");
                assert_eq!(counts(&report), StudyTrialCounts { complete: 2, pruned: 0, failed: 0 }, "{cell}: {report:#}");
                assert!(
                    report["held_out"]["entries"][0]["test_value"]
                        .as_f64()
                        .is_some_and(f64::is_finite),
                    "{cell}: {report:#}"
                );
                eprintln!("{cell}: tuned 2 trials and re-ranked 1");
                trained.push(cell);
            }
        }
    }
    eprintln!("{} cells on the other environments", trained.len());
    assert!(trained.len() >= 15, "{trained:?}");
}

/// Terminal trial totals read from the CLI study report.
#[derive(Debug, PartialEq, Eq)]
struct StudyTrialCounts {
    /// Trials that completed.
    complete: u64,
    /// Trials pruned by the scheduler.
    pruned: u64,
    /// Trials that failed.
    failed: u64,
}

#[must_use]
fn counts(report: &Value) -> StudyTrialCounts {
    let counts = &report["counts"];
    StudyTrialCounts {
        complete: counts["complete"]
            .as_u64()
            .expect("test fixture setup and operations succeed"),
        pruned: counts["pruned"]
            .as_u64()
            .expect("test fixture setup and operations succeed"),
        failed: counts["failed"]
            .as_u64()
            .expect("test fixture setup and operations succeed"),
    }
}

/// The registry still offers exactly [`CPU_CELLS`] on CartPole and Pendulum; a new cell must join
/// the matrix.
fn assert_matrix_covers_the_registry() {
    let mut offered = Vec::new();
    for algo in oniro::list_algos() {
        for env in oniro::list_envs() {
            for pixel in [false, true] {
                if algo.compiled_supports.contains(&(env.action_kind, "cpu"))
                    && ["cartpole", "pendulum"].contains(&env.name)
                    && oniro::can_run(algo.name, env.name, pixel)
                {
                    offered.push((algo.name, env.name, pixel));
                }
            }
        }
    }
    offered.sort_unstable();
    let mut matrix: Vec<_> = CPU_CELLS.iter().map(|(a, e, p, _)| (*a, *e, *p)).collect();
    matrix.sort_unstable();
    assert_eq!(offered, matrix, "CPU_CELLS must cover every runnable registry cell");
}
