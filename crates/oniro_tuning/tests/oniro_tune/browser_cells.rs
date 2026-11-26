#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn every_cpu_cell_tunes_resumes_and_is_scheduled_in_run() {
    assert_matrix_covers_the_registry();
    for (algo, env, pixel, rate) in CPU_CELLS {
        let cell = format!("{algo}-{env}{}", if pixel { "-pixel" } else { "" });
        let fixture = Fixture::with_base(
            &format!("every_cpu_cell_tunes_resumes_and_is_scheduled_in_run/{cell}"),
            &cell_base(algo, env, pixel),
        );
        fs::write(
            fixture.path().join("space.toml"),
            format!("[space]\n\"{rate}\" = \"loguniform(1e-4, 1e-2)\"\n"),
        )
        .expect("write succeeds");
        let in_run_evaluation = !(algo == "reinforce" && env == "cartpole");
        let objective = if in_run_evaluation {
            "curve-last"
        } else {
            "eval"
        };

        // A two-segment resumed chain per trial, re-ranked on a held-out seed.
        let TuneOutcome { code, report } = fixture.tune(
            "chain",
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
                "--segment-steps",
                "2",
                "--learn-floor",
                "off",
                "--no-baseline",
                "--objective",
                objective,
            ],
        );
        assert_eq!(code, Some(0), "{cell}: {report:#}");
        assert_eq!(counts(&report), StudyTrialCounts { complete: 2, pruned: 0, failed: 0 }, "{cell}: {report:#}");
        let entry = &report["held_out"]["entries"][0];
        assert!(
            entry["test_value"].as_f64().expect("the value is a number").is_finite(),
            "{cell}: {report:#}"
        );
        let invocation = fixture.out("chain");
        for trial in report["trials"].as_array().expect("the value is an array") {
            let runs = trial["runs"].as_array().expect("the value is an array");
            let resumed = runs
                .iter()
                .filter(|run| {
                    let run_dir = invocation.join(run.as_str().expect("the value is a string"));
                    !meta(&run_dir)["resumed_from"].is_null()
                })
                .count();
            assert!(resumed >= 1, "{cell}: no segment resumed: {trial:#}");
        }

        // In-run ASHA, or its refusal where the family streams no in-run evaluation.
        let asha = [
            "--trials",
            "4",
            "--sampler",
            "random",
            "--scheduler",
            "asha",
            "--asha-eta",
            "2",
            "--rung-steps",
            "1",
            "--test-seeds",
            "0",
            "--no-baseline",
            "--objective",
            objective,
        ];
        if in_run_evaluation {
            let TuneOutcome { code, report } = fixture.tune("asha", &asha);
            assert_eq!(code, Some(0), "{cell}: {report:#}");
            let StudyTrialCounts { complete, pruned, failed } = counts(&report);
            eprintln!("{cell}: in-run ASHA complete {complete} pruned {pruned}");
            assert_eq!((complete + pruned, failed), (4, 0), "{cell}: {report:#}");
            assert!(complete >= 1, "{cell}: {report:#}");
        } else {
            let output = fixture.tune_command("asha", &asha).output().expect("output succeeds");
            assert_eq!(output.status.code(), Some(1), "{cell}");
            assert!(
                text(&output.stderr).contains("no in-run evaluation"),
                "{cell}: {}",
                text(&output.stderr)
            );
            assert!(!fixture.out("asha").exists());
        }
    }
}

/// Every GPU-resident cell Oniro's own resident suite trains (`tests/wedge_run.rs`), with one
/// learning-rate key its family reads.
#[cfg(feature = "wedge")]
const GPU_CELLS: [(&str, &str, bool, &str); 12] = [
    ("reinforce", "cartpole", false, "train.learning_rate"),
    ("reinforce", "cartpole", true, "train.learning_rate"),
    ("dqn", "cartpole", false, "train.learning_rate"),
    ("dqn", "cartpole", true, "train.learning_rate"),
    ("ppo", "cartpole", false, "ppo.learning_rate"),
    ("ppo", "pendulum", false, "ppo.learning_rate"),
    ("sac", "cartpole", false, "sac.learning_rate"),
    ("sac", "pendulum", false, "sac.learning_rate"),
    ("dreamer", "cartpole", false, "dreamer.actor_lr"),
    ("dreamer", "pendulum", false, "dreamer.actor_lr"),
    ("tdmpc2", "cartpole", false, "tdmpc2.learning_rate"),
    (
        "tdmpc2",
        "pendulum",
        false,
        "tdmpc2_continuous.learning_rate",
    ),
];

#[cfg(feature = "wedge")]
fn gpu_study_config(algo: &str, env: &str, pixel: bool) -> (String, String) {
    let (suffix, observation) = if pixel {
        ("-pixel", "pixel = 16\n")
    } else {
        ("", "")
    };
    let name = format!("{algo}-{env}{suffix}");
    let base = format!(
        "[run]\nsteps = 4\ntier = \"gpu\"\nnum_envs = 32\n\n[train]\nalgo = \"{algo}\"\n\
         env = \"{env}\"\n{observation}"
    );
    (name, base)
}

#[cfg(feature = "wedge")]
fn gpu_rate_space(rate: &str) -> String {
    format!("[space]\n\"{rate}\" = \"loguniform(1e-4, 1e-2)\"\n")
}

/// Check resume, held-out scoring and in-run ASHA for every GPU family.
/// Use `--features wedge` and `CUBECL_WGPU_DEFAULT_DEVICE=DiscreteGpu(0)`.
#[cfg(feature = "wedge")]
#[test]
#[ignore = "trains real GPU-resident Oniro runs; run on the GPU host with --features wedge"]
fn every_gpu_cell_tunes_resumes_and_is_scheduled_in_run() {
    use std::collections::BTreeSet;

    let gpu_families: BTreeSet<&str> = oniro::list_algos()
        .iter()
        .filter(|algo| {
            algo.compiled_supports
                .iter()
                .any(|(_, tier)| *tier == "gpu")
        })
        .map(|algo| algo.name)
        .collect();
    let matrix: BTreeSet<&str> = GPU_CELLS.iter().map(|(algo, ..)| *algo).collect();
    assert_eq!(
        gpu_families, matrix,
        "a GPU family is missing from the matrix"
    );

    for (algo, env, pixel, rate) in GPU_CELLS {
        let (cell, base) = gpu_study_config(algo, env, pixel);
        let fixture = Fixture::with_base(
            &format!("every_gpu_cell_tunes_resumes_and_is_scheduled_in_run/{cell}"),
            &base,
        );
        fs::write(fixture.path().join("space.toml"), gpu_rate_space(rate)).expect("write space");

        let TuneOutcome { code, report } = fixture.tune(
            "chain",
            &[
                "--trials",
                "1",
                "--tune-seeds",
                "1",
                "--test-seeds",
                "1",
                "--top-k",
                "1",
                "--segment-steps",
                "2",
                "--learn-floor",
                "off",
                "--no-baseline",
                "--objective",
                "curve-last",
            ],
        );
        assert_eq!(code, Some(0), "{cell}: {report:#}");
        assert_eq!(counts(&report), StudyTrialCounts { complete: 1, pruned: 0, failed: 0 }, "{cell}: {report:#}");
        let entry = &report["held_out"]["entries"][0];
        assert!(
            entry["test_value"].as_f64().expect("the value is a number").is_finite(),
            "{cell}: {report:#}"
        );
        let invocation = fixture.out("chain");
        let runs = report["trials"][0]["runs"].as_array().expect("the value is an array");
        let resumed = runs
            .iter()
            .filter(|run| !meta(&invocation.join(run.as_str().expect("the value is a string")))["resumed_from"].is_null())
            .count();
        assert_eq!(
            resumed, 1,
            "{cell}: the second segment must resume the first: {report:#}"
        );

        let TuneOutcome { code, report } = fixture.tune(
            "asha",
            &[
                "--trials",
                "3",
                "--sampler",
                "random",
                "--scheduler",
                "asha",
                "--asha-eta",
                "2",
                "--rung-steps",
                "1",
                "--test-seeds",
                "0",
                "--no-baseline",
                "--objective",
                "curve-last",
            ],
        );
        assert_eq!(code, Some(0), "{cell}: {report:#}");
        let StudyTrialCounts { complete, pruned, failed } = counts(&report);
        eprintln!("{cell}: GPU in-run ASHA complete {complete} pruned {pruned}");
        assert_eq!((complete + pruned, failed), (3, 0), "{cell}: {report:#}");
        assert!(complete >= 1, "{cell}: {report:#}");
    }
}

#[cfg(feature = "wedge")]
fn remaining_gpu_studies() -> Vec<(String, String, &'static str)> {
    let mut studies = Vec::new();
    for algo in oniro::list_algos() {
        for env in oniro::list_envs() {
            if !algo.compiled_supports.contains(&(env.action_kind, "gpu")) {
                continue;
            }
            for pixel in [false, true] {
                if GPU_CELLS
                    .iter()
                    .any(|(a, e, p, _)| (*a, *e, *p) == (algo.name, env.name, pixel))
                {
                    continue;
                }
                let (cell, base) = gpu_study_config(algo.name, env.name, pixel);
                if let Err(error) = oniro::RunConfig::from_toml_str(&base) {
                    eprintln!("{cell}: not a GPU cell: {error}");
                    continue;
                }
                let continuous = env.action_kind == oniro::ActionKind::Continuous;
                let rate = match algo.name {
                    "dqn" | "reinforce" => "train.learning_rate",
                    other => rate_key(other, continuous),
                };
                studies.push((cell, base, rate));
            }
        }
    }
    studies
}

#[cfg(feature = "wedge")]
#[test]
fn gpu_tuning_spaces_match_their_configs() {
    let primary = GPU_CELLS.into_iter().map(|(algo, env, pixel, rate)| {
        let (cell, base) = gpu_study_config(algo, env, pixel);
        (cell, base, rate)
    });
    let mut checked = 0;
    for (cell, base, rate) in primary.chain(remaining_gpu_studies()) {
        let base = oniro_tuning::BaseConfig::from_toml_str(&base).expect("valid GPU config");
        let space = oniro_tuning::parse_overlay(&gpu_rate_space(rate)).expect("valid rate space");
        space
            .validate_against(&base)
            .unwrap_or_else(|error| panic!("{cell}: {error}"));
        checked += 1;
    }
    assert!(checked > GPU_CELLS.len(), "no additional GPU configurations");
}

/// Tune the supported GPU configurations outside [`GPU_CELLS`]. Report the reason for each skip.
#[cfg(feature = "wedge")]
#[test]
#[ignore = "trains real GPU-resident Oniro runs; run on the GPU host with --features wedge"]
fn remaining_gpu_cells_train_a_tuned_study() {
    let mut trained = Vec::new();
    for (cell, base, rate) in remaining_gpu_studies() {
        let fixture = Fixture::with_base(
            &format!("remaining_gpu_cells_train_a_tuned_study/{cell}"),
            &base,
        );
        fs::write(fixture.path().join("space.toml"), gpu_rate_space(rate)).expect("write space");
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
                "--no-baseline",
                "--objective",
                "curve-last",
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
        eprintln!("{cell}: GPU tuned 2 trials and re-ranked 1");
        trained.push(cell);
    }
    eprintln!("{} remaining GPU cells trained", trained.len());
    assert!(
        trained.iter().any(|cell| cell.contains("flappy")),
        "no Flappy cell: {trained:?}"
    );
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn a_trial_that_never_evaluates_fails_under_in_run_rungs() {
    // The family is tuned, so the refusal cannot apply at creation; the REINFORCE trials train
    // without a single in-run evaluation and must fail rather than complete unscheduled. Oniro
    // refuses a PPO trial that sets a `[train]` key only REINFORCE reads, so the base sets none.
    let fixture = Fixture::with_base(
        "a_trial_that_never_evaluates_fails_under_in_run_rungs",
        &cell_base("ppo", "cartpole", false),
    );
    fs::write(
        fixture.path().join("space.toml"),
        "[space]\n\"train.algo\" = \"choice(ppo, reinforce)\"\n",
    )
    .expect("write succeeds");
    let TuneOutcome { code, report } = fixture.tune(
        "mixed",
        &[
            "--trials",
            "6",
            "--sampler",
            "random",
            "--scheduler",
            "asha",
            "--asha-eta",
            "2",
            "--rung-steps",
            "1",
            "--test-seeds",
            "0",
            "--no-baseline",
        ],
    );
    assert_eq!(code, Some(0), "{report:#}");
    let mut failed_reinforce = 0;
    for trial in report["trials"].as_array().expect("the value is an array") {
        match (
            trial["params"]["train.algo"].as_str().expect("the value is a string"),
            trial["state"].as_str().expect("the value is a string"),
        ) {
            ("reinforce", "failed") => failed_reinforce += 1,
            ("reinforce", state) => panic!("a REINFORCE trial ended {state}: {trial:#}"),
            ("ppo", "complete" | "pruned") => {}
            other => panic!("unexpected {other:?}: {trial:#}"),
        }
    }
    assert!(
        failed_reinforce > 0,
        "no REINFORCE trial was sampled: {report:#}"
    );
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn pbt_forks_stay_inside_the_invocation() {
    population_forks_stay_inside_the_invocation("pbt_forks_stay_inside_the_invocation", "pbt");
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn pb2_forks_stay_inside_the_invocation() {
    population_forks_stay_inside_the_invocation("pb2_forks_stay_inside_the_invocation", "pb2");
}

fn population_forks_stay_inside_the_invocation(name: &str, scheduler: &str) {
    let fixture = Fixture::new(name);
    let TuneOutcome { code, report } = fixture.tune(
        scheduler,
        &[
            "--trials",
            "12",
            "--sampler",
            "random",
            "--scheduler",
            scheduler,
            "--segment-steps",
            "2",
            "--episodes",
            "10",
            "--test-seeds",
            "0",
        ],
    );
    assert_eq!(code, Some(0), "{report:#}");
    let invocation = fixture
        .out(scheduler)
        .canonicalize()
        .expect("test fixture setup and operations succeed");
    let mut forks = 0;
    for trial in report["trials"]
        .as_array()
        .expect("test fixture setup and operations succeed")
    {
        // Every segment a trial ran reports the CartPole transitions its rollouts collected.
        let transitions = trial["transitions"]
            .as_array()
            .expect("test fixture setup and operations succeed");
        assert!(
            !transitions.is_empty() && transitions.iter().all(|count| count.as_u64() > Some(0)),
            "{trial:#}"
        );
        let own = format!(
            "t{:05}-",
            trial["number"]
                .as_u64()
                .expect("test fixture setup and operations succeed")
        );
        for run in trial["runs"]
            .as_array()
            .expect("test fixture setup and operations succeed")
        {
            let run_dir = invocation.join(
                run.as_str()
                    .expect("test fixture setup and operations succeed"),
            );
            if let Some(parent) = meta(&run_dir)["resumed_from"].as_str() {
                let parent = PathBuf::from(parent)
                    .canonicalize()
                    .expect("test fixture setup and operations succeed");
                assert!(parent.starts_with(&invocation), "{}", parent.display());
                if !parent
                    .file_name()
                    .expect("test fixture setup and operations succeed")
                    .to_string_lossy()
                    .starts_with(&own)
                {
                    forks += 1;
                }
            }
        }
    }
    // atune forks a reporter only when at least five trials reported at its step and it is
    // strictly in the bottom fifth. Two-episode evaluations of barely trained CartPole policies
    // tie at the floor and never fork; ten episodes separate them.
    eprintln!("{scheduler} cross-trial forks: {forks}");
    assert!(
        forks > 0,
        "no {scheduler} child resumed another trial's checkpoint: {report:#}"
    );
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn dehb_trains_trials_at_scheduled_fidelities() {
    let fixture = Fixture::new("dehb_trains_trials_at_scheduled_fidelities");
    let TuneOutcome { code, report } = fixture.tune(
        "dehb",
        &[
            "--trials",
            "6",
            "--sampler",
            "dehb",
            "--dehb-min-steps",
            "2",
            "--total-steps",
            "6",
            "--test-seeds",
            "0",
        ],
    );
    assert_eq!(code, Some(0), "{report:#}");
    let mut fidelities: Vec<u64> = report["trials"]
        .as_array()
        .expect("the value is an array")
        .iter()
        .filter_map(|trial| trial["last_report"][0].as_u64())
        .collect();
    fidelities.sort_unstable();
    fidelities.dedup();
    assert!(fidelities.len() > 1, "{fidelities:?}");
    assert!(fidelities.iter().all(|fidelity| (2..=6).contains(fidelity)));
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn the_worker_refuses_corrupt_and_mismatched_checkpoints() {
    let fixture = Fixture::new("the_worker_refuses_corrupt_and_mismatched_checkpoints");
    let root = fixture.path().join("runs");
    let with_identity = |hidden: usize, slug: &str| {
        let text = TINY_PPO.replace("hidden = 32", &format!("hidden = {hidden}"));
        let mut table: toml::Table = toml::from_str(&text).expect("from_str succeeds");
        let run = table.get_mut("run").expect("get_mut succeeds").as_table_mut().expect("as_table_mut succeeds");
        run.insert("root".into(), path(&root).into());
        run.insert("slug".into(), slug.into());
        run.insert("timestamp".into(), "t00000".into());
        toml::to_string(&table).expect("to_string succeeds")
    };

    let output = worker(&worker_request(&with_identity(32, "parent"), None));
    assert!(output.status.success(), "{}", text(&output.stderr));
    let parent = PathBuf::from(reply(&output)["completed"]["run_dir"].as_str().expect("the value is a string"));
    assert!(parent.join("checkpoints").join("meta.json").is_file());

    // A clean resume works.
    let output = worker(&worker_request(&with_identity(32, "child"), Some(&parent)));
    let answer = reply(&output);
    assert!(answer.get("completed").is_some(), "{answer}");

    // A different network width cannot load the parent's tensors.
    let output = worker(&worker_request(&with_identity(64, "wide"), Some(&parent)));
    let answer = reply(&output);
    assert!(answer.get("failed").is_some(), "{answer}");

    // A truncated checkpoint file is refused.
    let corrupt = root.join("corrupt");
    copy_dir(&parent, &corrupt);
    let mut damaged = 0;
    for entry in fs::read_dir(corrupt.join("checkpoints")).expect("read_dir succeeds") {
        let file = entry.expect("entry is present").path();
        if file.is_file() && file.file_name().expect("file_name succeeds") != "meta.json" {
            let bytes = fs::read(&file).expect("read succeeds");
            fs::write(&file, &bytes[..bytes.len() / 2]).expect("write succeeds");
            damaged += 1;
        }
    }
    assert!(damaged > 0);
    let output = worker(&worker_request(
        &with_identity(32, "after-corrupt"),
        Some(&corrupt),
    ));
    let answer = reply(&output);
    assert!(answer.get("failed").is_some(), "{answer}");

    // A path that is not a run is refused.
    let output = worker(&worker_request(
        &with_identity(32, "no-run"),
        Some(fixture.path()),
    ));
    let answer = reply(&output);
    assert!(answer.get("failed").is_some(), "{answer}");
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("test fixture setup and operations succeed");
    for entry in fs::read_dir(from).expect("test fixture setup and operations succeed") {
        let entry = entry.expect("test fixture setup and operations succeed");
        let target = to.join(entry.file_name());
        if entry
            .file_type()
            .expect("test fixture setup and operations succeed")
            .is_dir()
        {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).expect("test fixture setup and operations succeed");
        }
    }
}

fn wait_for_runs(invocation: &Path, at_least: usize, child: &mut Child) {
    let started = Instant::now();
    loop {
        let runs = fs::read_dir(invocation.join("runs")).map_or(0, Iterator::count);
        if runs >= at_least {
            return;
        }
        assert!(
            child
                .try_wait()
                .expect("test fixture setup and operations succeed")
                .is_none(),
            "oniro-tune exited before {at_least} run(s)"
        );
        assert!(started.elapsed() < Duration::from_mins(10), "no progress");
        thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(unix)]
fn signal(child: &Child, signal: Signal) {
    let pid = Pid::from_raw(
        i32::try_from(child.id()).expect("test fixture setup and operations succeed"),
    )
    .expect("test fixture setup and operations succeed");
    kill_process(pid, signal).expect("test fixture setup and operations succeed");
}

#[cfg(unix)]
#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn a_killed_driver_resumes_and_fails_over_the_interrupted_trial() {
    let fixture = Fixture::new("a_killed_driver_resumes_and_fails_over_the_interrupted_trial");
    let invocation = fixture.out("crash");
    let mut child = fixture
        .tune_command(
            "crash",
            &["--trials", "6", "--tune-seeds", "1", "--test-seeds", "0"],
        )
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn succeeds");
    wait_for_runs(&invocation, 2, &mut child);
    signal(&child, Signal::KILL);
    child.wait().expect("wait succeeds");
    let kept: Vec<_> = fs::read_dir(invocation.join("runs"))
        .expect("read_dir succeeds")
        .map(|entry| entry.expect("entry is present").file_name())
        .collect();

    let output = oniro_tune(&["resume", path(&invocation), "--json"]);
    assert_eq!(output.status.code(), Some(0), "{}", text(&output.stderr));
    let report: Value = serde_json::from_slice(&output.stdout).expect("from_slice succeeds");
    assert_eq!(report["counts"]["total"], 6, "{report:#}");
    assert_eq!(report["counts"]["unfinished"], 0, "{report:#}");
    assert!(
        report["counts"]["complete"].as_u64().expect("the value is an unsigned integer") >= 5,
        "{report:#}"
    );
    for name in kept {
        assert!(invocation.join("runs").join(name).exists());
    }
}

#[cfg(unix)]
#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn an_interrupted_study_reports_cancelled_and_resumes() {
    let fixture = Fixture::new("an_interrupted_study_reports_cancelled_and_resumes");
    let invocation = fixture.out("sigint");
    let mut child = fixture
        .tune_command(
            "sigint",
            &["--trials", "40", "--tune-seeds", "1", "--test-seeds", "0"],
        )
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn succeeds");
    wait_for_runs(&invocation, 2, &mut child);
    signal(&child, Signal::INT);
    let output = child.wait_with_output().expect("wait_with_output succeeds");
    assert_eq!(output.status.code(), Some(130));
    let report: Value = serde_json::from_slice(&output.stdout).expect("from_slice succeeds");
    assert_eq!(report["cancelled"], true, "{report:#}");
    let total = report["counts"]["total"].as_u64().expect("the value is an unsigned integer");
    assert!(total < 40, "{report:#}");

    let budget = (total + 1).to_string();
    let output = oniro_tune(&["resume", path(&invocation), "--trials", &budget, "--json"]);
    assert_eq!(output.status.code(), Some(0), "{}", text(&output.stderr));
    let resumed: Value = serde_json::from_slice(&output.stdout).expect("from_slice succeeds");
    assert_eq!(resumed["cancelled"], false);
    assert_eq!(resumed["counts"]["total"], total + 1);
    assert_eq!(resumed["counts"]["unfinished"], 0);
}

#[cfg(unix)]
#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn a_second_interrupt_kills_the_driver_at_once() {
    use std::os::unix::process::ExitStatusExt as _;
    let fixture = Fixture::new("a_second_interrupt_kills_the_driver_at_once");
    let invocation = fixture.out("twice");
    let mut child = fixture
        .tune_command(
            "twice",
            &["--trials", "40", "--tune-seeds", "1", "--test-seeds", "0"],
        )
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn succeeds");
    wait_for_runs(&invocation, 2, &mut child);
    // Two distinct signals, so the kernel cannot merge them into one pending interrupt.
    signal(&child, Signal::INT);
    signal(&child, Signal::TERM);
    let status = child.wait().expect("wait succeeds");
    // Killed rather than exited: an exit would run a GPU driver's exit-time teardown under a
    // training thread still using the device, which segfaulted.
    assert_eq!(
        status.signal(),
        Some(Signal::KILL.as_raw()),
        "{status}"
    );
}

#[test]
#[ignore = "trains real Oniro runs; run on a runtime host"]
fn trials_over_their_wall_clock_budget_fail_and_the_study_goes_on() {
    let fixture = Fixture::new("trials_over_their_wall_clock_budget_fail_and_the_study_goes_on");
    fs::write(
        fixture.path().join("base.toml"),
        TINY_PPO.replace("\nsteps = 6\n", "\nsteps = 100000\n"),
    )
    .expect("write succeeds");
    let started = Instant::now();
    let TuneOutcome { code, report } = fixture.tune(
        "timeout",
        &[
            "--trials",
            "2",
            "--tune-seeds",
            "1",
            "--test-seeds",
            "0",
            "--trial-timeout",
            "1",
        ],
    );
    assert_eq!(code, Some(3), "{report:#}");
    assert_eq!(report["counts"]["failed"], 2, "{report:#}");
    assert!(started.elapsed() < Duration::from_mins(2));
}
