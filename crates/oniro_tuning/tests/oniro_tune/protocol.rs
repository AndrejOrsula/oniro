#[test]
fn check_refuses_unknown_keys_and_bad_protocols() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let space = dir.path().join("space.toml");
    fs::write(
        &space,
        "[space]\n\"ppo.learnin_rate\" = \"loguniform(1e-5, 1e-2)\"\n",
    )
    .expect("write succeeds");
    let output = oniro_tune(&["check", "--space", path(&space)]);
    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).contains("ppo.learnin_rate"));

    let ppo = spaces().join("ppo_cartpole.toml");
    for extra in [
        &["--scheduler", "asha"][..],
        &["--sampler", "dehb"][..],
        &["--trials", "0"][..],
        &["--learn-floor", "sometimes"][..],
        &["--storage", "../escape.atj"][..],
        &["--rung-steps", "2", "--tune-seeds", "1"][..],
        &[
            "--scheduler",
            "pbt",
            "--rung-steps",
            "2",
            "--tune-seeds",
            "1",
        ][..],
        &["--scheduler", "pb2", "--tune-seeds", "1"][..],
        &[
            "--scheduler",
            "asha",
            "--rung-steps",
            "2",
            "--segment-steps",
            "2",
            "--tune-seeds",
            "1",
        ][..],
        &[
            "--scheduler",
            "asha",
            "--rung-steps",
            "2",
            "--tune-seeds",
            "3",
        ][..],
        &["--curve-window", "5"][..],
        &["--objective", "curve-last", "--curve-window", "0"][..],
        &["--objective", "curve-last", "--curve-window", "4097"][..],
        &["--gate-seeds", "0,1"][..],
        &["--stop-on-gate"][..],
        &["--gate-best", "-250", "--gate-seeds", "3,3"][..],
    ] {
        let mut args = vec!["check", "--space", path(&ppo)];
        args.extend_from_slice(extra);
        let output = oniro_tune(&args);
        assert_eq!(output.status.code(), Some(1), "{extra:?}");
    }

    // In-run ASHA on a curve objective is admitted without training anything.
    let output = oniro_tune(&[
        "check",
        "--space",
        path(&ppo),
        "--scheduler",
        "asha",
        "--rung-steps",
        "1",
        "--tune-seeds",
        "1",
        "--objective",
        "curve-mean",
        "--curve-window",
        "3",
    ]);
    assert!(output.status.success(), "{}", text(&output.stderr));

    let pixel = dir.path().join("pixel.toml");
    fs::write(
        &pixel,
        "[space]\n\"train.algo\" = \"choice(ppo)\"\n\"train.pixel\" = \"64\"\n",
    )
    .expect("write succeeds");
    let output = oniro_tune(&["check", "--space", path(&pixel)]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        text(&output.stderr).contains("pixel"),
        "{}",
        text(&output.stderr)
    );
}

#[test]
fn check_admits_the_gate_protocol() {
    let ppo = spaces().join("ppo_cartpole.toml");
    // Protocol flags: negative floors, explicit acceptance seeds and the stop rule.
    let output = oniro_tune(&[
        "check",
        "--space",
        path(&ppo),
        "--gate-best",
        "-250",
        "--gate-last",
        "-300",
        "--gate-seeds",
        "0,1,2",
        "--stop-on-gate",
    ]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(
        text(&output.stdout).contains(
            "score targets: best >= -250, last >= -300; final checks: 3 seed(s), each must score above its targets; stop after a trial meets every target on all tune seeds"
        ),
        "{}",
        text(&output.stdout)
    );
}

#[test]
fn check_admits_checkpoint_held_out_last_gate() {
    let ppo = spaces().join("ppo_cartpole.toml");
    let output = oniro_tune(&[
        "check",
        "--space",
        path(&ppo),
        "--held-out",
        "checkpoints",
        "--tune-seeds",
        "1",
        "--test-seeds",
        "1",
        "--top-k",
        "1",
        "--gate-last",
        "-300",
        "--gate-seeds",
        "0",
    ]);
    assert!(output.status.success(), "{}", text(&output.stderr));
}

#[test]
fn check_refuses_checkpoint_held_out_best_gate() {
    let ppo = spaces().join("ppo_cartpole.toml");
    let output = oniro_tune(&[
        "check",
        "--space",
        path(&ppo),
        "--held-out",
        "checkpoints",
        "--tune-seeds",
        "1",
        "--test-seeds",
        "1",
        "--top-k",
        "1",
        "--gate-best",
        "-300",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        text(&output.stderr).contains(
            "checkpoint evaluation supports `gate.last` only; a saved checkpoint has no curve for `gate.best`"
        ),
        "{}",
        text(&output.stderr)
    );
}

#[test]
fn a_refused_tune_creates_nothing() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let parent = dir.path().join("not-yet");
    let out = parent.join("inv");
    let ppo = spaces().join("ppo_cartpole.toml");
    let output = oniro_tune(&[
        "tune",
        "--space",
        path(&ppo),
        "--out",
        path(&out),
        "--scheduler",
        "pbt",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(!parent.exists());

    // SAC segments shorter than its 500-step learning warmup fail before creating a directory or run.
    let sac = spaces().join("sac_cartpole.toml");
    let base = spaces().join("sac_cartpole_base.toml");
    let output = oniro_tune(&[
        "tune",
        "--space",
        path(&sac),
        "--base",
        path(&base),
        "--out",
        path(&out),
        "--scheduler",
        "asha",
        "--segment-steps",
        "100",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        text(&output.stderr).contains("learn floor"),
        "{}",
        text(&output.stderr)
    );
    assert!(!parent.exists());

    // An existing directory is never adopted.
    fs::create_dir_all(&out).expect("create_dir_all succeeds");
    let output = oniro_tune(&["tune", "--space", path(&ppo), "--out", path(&out)]);
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(fs::read_dir(&out).expect("read_dir succeeds").count(), 0);
}

#[test]
fn report_and_resume_refuse_a_missing_or_foreign_directory() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let missing = dir.path().join("missing");
    for command in ["report", "resume"] {
        let output = oniro_tune(&[command, path(&missing)]);
        assert_eq!(output.status.code(), Some(1), "{command}");
        let output = oniro_tune(&[command, path(dir.path())]);
        assert_eq!(output.status.code(), Some(1), "{command}");
    }
    assert!(!missing.exists());
    assert_eq!(fs::read_dir(dir.path()).expect("read_dir succeeds").count(), 0);
}

#[must_use]
fn worker(request: &str) -> Output {
    let mut child = Command::new(BIN)
        .arg("worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("test fixture setup and operations succeed");
    child
        .stdin
        .take()
        .expect("test fixture setup and operations succeed")
        .write_all(request.as_bytes())
        .expect("test fixture setup and operations succeed");
    child
        .wait_with_output()
        .expect("test fixture setup and operations succeed")
}

#[must_use]
fn worker_request(config_toml: &str, resume_from: Option<&Path>) -> String {
    serde_json::json!({
        "backend": if cfg!(feature = "wedge") { "gpu" } else { "cpu" },
        "config_toml": config_toml,
        "resume_from": resume_from,
        "source": "eval",
        "episodes": 2,
        "curve_window": null,
        "rungs": [],
        "timeout_millis": 600_000,
        "label": "test",
    })
    .to_string()
}

#[must_use]
fn reply(output: &Output) -> Value {
    serde_json::from_str(text(&output.stdout).trim()).expect("one JSON reply line")
}

#[test]
fn the_worker_rejects_malformed_requests_and_reports_config_failures() {
    let output = worker("not json");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());

    let output = worker(r#"{"config_toml": "", "surprise": 1}"#);
    assert_eq!(output.status.code(), Some(1));

    let output = worker(&worker_request("[run]\nbogus = 1\n", None));
    assert!(output.status.success(), "{}", text(&output.stderr));
    let reply = reply(&output);
    assert_eq!(reply["failed"]["kind"], "config", "{reply}");
}

// ---------------------------------------------------------------------------------------------
// Runtime: real Oniro training (`--ignored`, runtime hosts only).
// ---------------------------------------------------------------------------------------------

/// A PPO-CartPole base small enough to train a trial in about a second.
const TINY_PPO: &str = r#"
[run]
steps = 6
tier = "cpu"

[train]
algo = "ppo"
env = "cartpole"

[ppo]
hidden = 32
rollout_steps = 64
eval_every = 1000
"#;

/// [`TINY_PPO`] evaluating every iteration, so each run carries an in-run evaluation curve.
#[must_use]
fn evaluating_ppo(steps: u64) -> String {
    TINY_PPO
        .replace("steps = 6", &format!("steps = {steps}"))
        .replace("eval_every = 1000", "eval_every = 1\neval_episodes = 5")
}

const TINY_SPACE: &str = r#"
[space]
"train.algo"        = "choice(ppo)"
"ppo.learning_rate" = "loguniform(1e-4, 1e-2)"
"ppo.clip"          = "uniform(0.1, 0.3)"
"#;

/// A scratch directory for one runtime test: a temporary directory, or, when `ONIRO_TUNE_KEEP` is
/// set, a fresh `<ONIRO_TUNE_KEEP>/<test>` directory that outlives the run.
struct Fixture {
    root: PathBuf,
    _temporary: Option<tempfile::TempDir>,
}

/// Outcome of an `oniro-tune tune` subprocess with a parsed report.
struct TuneOutcome {
    /// Exit code, if the process exited normally.
    code: Option<i32>,
    /// Study report read from standard output.
    report: Value,
}

impl Fixture {
    fn new(test: &str) -> Self {
        Self::with_base(test, TINY_PPO)
    }

    fn with_base(test: &str, base: &str) -> Self {
        let (root, temporary) = if let Some(keep) = env::var_os("ONIRO_TUNE_KEEP") {
            let root = PathBuf::from(keep).join(test);
            fs::create_dir_all(
                root.parent()
                    .expect("test fixture setup and operations succeed"),
            )
            .expect("test fixture setup and operations succeed");
            fs::create_dir(&root)
                .unwrap_or_else(|error| panic!("{}: {error}", root.display()));
            (root, None)
        } else {
            let temporary = tempfile::tempdir().expect("test fixture setup and operations succeed");
            (temporary.path().to_path_buf(), Some(temporary))
        };
        fs::write(root.join("space.toml"), TINY_SPACE)
            .expect("test fixture setup and operations succeed");
        fs::write(root.join("base.toml"), base)
            .expect("test fixture setup and operations succeed");
        Self {
            root,
            _temporary: temporary,
        }
    }

    #[must_use]
    fn path(&self) -> &Path {
        &self.root
    }

    #[must_use]
    fn out(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    #[must_use]
    fn tune_command(&self, name: &str, extra: &[&str]) -> Command {
        let mut command = Command::new(BIN);
        command
            .arg("tune")
            .arg("--space")
            .arg(self.root.join("space.toml"))
            .arg("--base")
            .arg(self.root.join("base.toml"))
            .arg("--out")
            .arg(self.out(name))
            .arg("--json")
            .args(extra);
        if !extra.contains(&"--episodes") {
            command.args(["--episodes", "2"]);
        }
        command
    }

    #[must_use]
    fn tune(&self, name: &str, extra: &[&str]) -> TuneOutcome {
        let output = self
            .tune_command(name, extra)
            .output()
            .expect("test fixture setup and operations succeed");
        let stderr = text(&output.stderr);
        let report: Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|error| panic!("no JSON report ({error}); stderr: {stderr}"));
        TuneOutcome {
            code: output.status.code(),
            report,
        }
    }
}

/// Values compared across runs of the same study.
#[derive(Debug, PartialEq)]
struct TrialValues {
    /// Trial number within the study.
    number: u64,
    /// Objective value if one was reported.
    value: Option<f64>,
    /// Sampled hyperparameter assignments.
    params: Value,
}

#[must_use]
fn values_by_trial(report: &Value) -> Vec<TrialValues> {
    report["trials"]
        .as_array()
        .expect("test fixture setup and operations succeed")
        .iter()
        .map(|trial| {
            TrialValues {
                number: trial["number"]
                    .as_u64()
                    .expect("test fixture setup and operations succeed"),
                value: trial["value"].as_f64(),
                params: trial["params"].clone(),
            }
        })
        .collect()
}

#[must_use]
fn meta(run_dir: &Path) -> Value {
    let text = fs::read_to_string(run_dir.join("checkpoints").join("meta.json"))
        .unwrap_or_else(|error| panic!("{}: {error}", run_dir.display()));
    serde_json::from_str(&text).expect("test fixture setup and operations succeed")
}
