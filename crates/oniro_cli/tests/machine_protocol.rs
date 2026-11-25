//! A local program that reads the Oniro command-line JSON protocol.
//!
//! Drives the shipped `oniro` executable rather than
//! any in-process helper. Every value it uses comes from a deserialized FIELD of the versioned
//! `--json` envelope. It declares its own `serde` structs — deliberately *not* Oniro's — because
//! that is what an out-of-repo consumer must do: the wire is the contract, not any Rust type.
//! The structs do not use `deny_unknown_fields`, which is the additive-compatibility rule in
//! executable form: a future key added inside schema version 1 must not break a version 1
//! consumer.
//!
//! Nothing here splits stdout on `':'` or strips a human prefix, and
//! `the_consumer_fixture_reads_fields_and_never_parses_labels` greps this file to keep it that
//! way. The human channel's byte stability is pinned separately, in
//! `tests/human_stdout_stability.rs`, precisely so that no human label appears in this file at
//! all.
//!
//! Path semantics under test — the rule is documented in `crates/oniro_cli/src/protocol.rs`: the
//! envelope reports every path ABSOLUTE and carries the `working_directory` it resolved relative
//! inputs against. `relative_run_root_resolves_against_the_process_working_directory` runs one
//! identical config from two different working directories and shows the envelope stays
//! unambiguous; the run and eval fixtures then open the emitted paths from the TEST process, whose
//! working directory is neither child's.

mod common;
use common::oniro;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use std::collections::BTreeMap;
#[cfg(unix)]
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::{env, fs, str};

/// The only schema version this consumer understands. A consumer MUST refuse an envelope whose
/// version it does not know rather than guess at the payload.
const SCHEMA_VERSION: u32 = 1;

/// Literal `[run] timestamp`; the run directory is `<timestamp>-<slug>`.
const TIMESTAMP: &str = "2000-01-13T00-00-00Z";

// --- The consumer's own view of the wire (no Oniro types involved) ---

#[derive(Debug, Deserialize)]
struct Envelope<T> {
    schema_version: u32,
    kind: String,
    status: String,
    working_directory: Option<PathBuf>,
    result: Option<T>,
    error: Option<ErrorBody>,
}

#[derive(Debug, Deserialize)]
struct ErrorBody {
    message: String,
}

#[derive(Debug, Deserialize)]
struct RunPayload {
    run_dir: PathBuf,
    config_path: PathBuf,
    metrics_path: PathBuf,
    run_metadata_path: PathBuf,
    checkpoint_set_dir: PathBuf,
    checkpoint_file_paths: Vec<PathBuf>,
    steps: u64,
}

/// `kind = "estimate"`: each value `null` when the family keeps no episodic replay.
#[derive(Debug, PartialEq, Eq, Deserialize)]
struct EstimatePayload {
    replay_episodes: Option<usize>,
    replay_bytes: Option<u64>,
    lane_buffer_bytes: Option<u64>,
    episodic_data_bytes: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct EvalPayload {
    run_dir: PathBuf,
    algo: String,
    env: String,
    episodes: usize,
    returns: Vec<f32>,
    mean_return: f64,
    train_final_metric: f64,
    evaluation_seed: u64,
    max_episode_steps: usize,
    evaluation_config_sha256: String,
    /// Present only for a measured run with an evaluation tap (supported, additive).
    #[serde(default)]
    action_smoothness: Option<BTreeMap<String, f64>>,
    /// The per-episode summaries, aligned with `returns` (supported, additive).
    #[serde(default)]
    action_smoothness_episodes: Option<Vec<EpisodeSmoothness>>,
}

#[derive(Debug, Deserialize)]
struct EpisodeSmoothness {
    lane: u32,
    episode: u32,
    values: BTreeMap<String, f64>,
}

#[derive(Debug, Deserialize)]
struct DefaultConfigPayload {
    config_toml: String,
}

#[derive(Debug, Deserialize)]
struct PolicyExportPayload {
    manifest_path: PathBuf,
    weights_path: PathBuf,
}

// --- Helpers ---

#[must_use]
fn stdout_of(output: &Output) -> &str {
    str::from_utf8(&output.stdout).expect("CLI stdout is UTF-8")
}

/// Write a tiny CPU config whose `[run] root` is RELATIVE, so the run directory it resolves to
/// depends on the working directory the CLI is invoked from — the case the path rule exists for.
fn write_relative_root_config(dir: &Path, slug: &str) -> PathBuf {
    let path = dir.join("config.toml");
    fs::write(
        &path,
        format!(
            "[run]\nslug = \"{slug}\"\ntimestamp = \"{TIMESTAMP}\"\nroot = \"runs\"\nsteps = 2\n"
        ),
    )
    .expect("CLI fixture setup and command execution succeed");
    path
}

#[must_use]
fn run_dir_name(slug: &str) -> String {
    format!("{TIMESTAMP}-{slug}")
}

/// `std::env::current_dir` on Unix reports the kernel's own answer, which carries no symlink
/// components; normalize expectations the same way.
#[must_use]
fn real_path(path: &Path) -> PathBuf {
    path.canonicalize()
        .expect("CLI fixture setup and command execution succeed")
}

/// Parse one envelope: the mode's whole stdout contract is "exactly one line, one JSON object,
/// newline-terminated".
#[must_use]
fn envelope<T: DeserializeOwned>(output: &Output) -> Envelope<T> {
    let stdout = stdout_of(output);
    assert!(
        stdout.ends_with('\n'),
        "--json stdout must be newline-terminated, got {stdout:?}"
    );
    assert_eq!(
        stdout.lines().count(),
        1,
        "--json stdout must be exactly one JSON line, got {stdout:?}"
    );
    let envelope: Envelope<T> = serde_json::from_str(stdout)
        .unwrap_or_else(|error| panic!("--json stdout must deserialize: {error}: {stdout:?}"));
    assert_eq!(
        envelope.schema_version, SCHEMA_VERSION,
        "this consumer only understands schema version {SCHEMA_VERSION}"
    );
    envelope
}

/// Train once with `--json` and hand back the payload the consumer read out of the envelope.
fn train(work_dir: &Path, slug: &str) -> RunPayload {
    train_with(work_dir, slug, "")
}

/// [`train`] with extra TOML sections appended to the tiny config.
#[must_use]
fn train_with(work_dir: &Path, slug: &str, extra_toml: &str) -> RunPayload {
    let config = write_relative_root_config(work_dir, slug);
    let mut toml =
        fs::read_to_string(&config).expect("CLI fixture setup and command execution succeed");
    toml.push_str(extra_toml);
    fs::write(&config, toml).expect("CLI fixture setup and command execution succeed");
    let output = oniro()
        .current_dir(work_dir)
        .args(["run", "--json", "--config", "config.toml"])
        .output()
        .expect("CLI fixture setup and command execution succeed");
    assert_eq!(output.status.code(), Some(0), "{:?}", stdout_of(&output));
    let envelope: Envelope<RunPayload> = envelope(&output);
    assert_eq!(envelope.status, "ok", "successful run emits an ok envelope");
    envelope.result.expect("an ok envelope carries a result")
}

/// The sorted keys of the envelope's `result` object. Not a consumer rule: it pins that the
/// producer names each value as the library does.
#[must_use]
fn result_keys(output: &Output) -> Vec<String> {
    let value: serde_json::Value =
        serde_json::from_str(stdout_of(output)).expect("stdout is one JSON envelope");
    let mut keys: Vec<String> = value["result"]
        .as_object()
        .expect("the result is an object")
        .keys()
        .cloned()
        .collect();
    keys.sort_unstable();
    keys
}

/// Process outcome and parsed machine envelope for an estimate command.
struct EstimateResult {
    /// Exit code, if the process exited normally.
    code: Option<i32>,
    /// Parsed standard-output response.
    envelope: Envelope<EstimatePayload>,
}

/// `oniro --json estimate --config <config>` from `work_dir`, parsed.
#[must_use]
fn estimate(work_dir: &Path, config: &str) -> EstimateResult {
    let output = oniro()
        .current_dir(work_dir)
        .args(["--json", "estimate", "--config", config])
        .output()
        .expect("CLI fixture setup and command execution succeed");
    EstimateResult {
        code: output.status.code(),
        envelope: envelope(&output),
    }
}

// --- The consumer fixture: run ---

#[test]
fn run_results_are_consumed_from_fields_of_the_versioned_envelope() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    write_relative_root_config(&work_dir, "json_run");

    let output = oniro()
        .current_dir(&work_dir)
        .args(["run", "--json", "--config", "config.toml"])
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(0));
    let envelope: Envelope<RunPayload> = envelope(&output);
    assert_eq!(envelope.kind, "run");
    assert_eq!(envelope.status, "ok");
    assert!(envelope.error.is_none(), "an ok envelope carries no error");
    assert_eq!(
        envelope.working_directory.as_deref(),
        Some(work_dir.as_path())
    );

    let result = envelope.result.expect("an ok envelope carries a result");
    let expected_run_dir = work_dir.join("runs").join(run_dir_name("json_run"));
    assert_eq!(result.run_dir, expected_run_dir);
    assert_eq!(result.config_path, expected_run_dir.join("config.toml"));
    assert_eq!(result.metrics_path, expected_run_dir.join("metrics.jsonl"));
    assert_eq!(
        result.checkpoint_set_dir,
        expected_run_dir.join("checkpoints")
    );
    assert_eq!(
        result.run_metadata_path,
        expected_run_dir.join("checkpoints/meta.json")
    );
    assert_eq!(result.steps, 2);

    // THE cross-working-directory proof: this process never entered the child's working
    // directory, and every emitted path still opens from here.
    let consumer_cwd = env::current_dir().expect("current_dir succeeds");
    assert_ne!(
        consumer_cwd, work_dir,
        "the consumer must be reading these paths from a different working directory"
    );
    for path in [
        &result.run_dir,
        &result.config_path,
        &result.metrics_path,
        &result.run_metadata_path,
        &result.checkpoint_set_dir,
    ] {
        assert!(path.is_absolute(), "{path:?} must be absolute");
        assert!(path.exists(), "{path:?} must open from another cwd");
    }

    assert!(
        !result.checkpoint_file_paths.is_empty(),
        "a committed run reports its checkpoint files"
    );
    for path in &result.checkpoint_file_paths {
        assert!(path.is_absolute(), "{path:?} must be absolute");
        assert!(path.is_file(), "{path:?} must open from another cwd");
        assert_eq!(path.parent(), Some(result.checkpoint_set_dir.as_path()));
        let name = path.file_name().expect("file_name succeeds");
        assert_ne!(name, "meta.json", "the ledger never lists its own metadata");
        assert_ne!(name, "manifest.json", "nor its own integrity manifest");
    }

    // The result carries exactly the library's `RunResult` keys.
    assert_eq!(
        result_keys(&output),
        [
            "checkpoint_file_paths",
            "checkpoint_set_dir",
            "config_path",
            "metrics_path",
            "run_dir",
            "run_metadata_path",
            "steps",
        ]
    );

    // One generation is what the run directory holds: one committed set, no staging left over.
    let mut checkpoint_sets = fs::read_dir(&result.run_dir)
        .expect("read_dir succeeds")
        .map(|entry| {
            entry
                .expect("entry is present")
                .file_name()
                .into_string()
                .expect("into_string succeeds")
        })
        .filter(|name| name.contains("checkpoints"))
        .collect::<Vec<_>>();
    checkpoint_sets.sort_unstable();
    assert_eq!(checkpoint_sets, ["checkpoints"]);
}

/// A resumed run claims a new run directory and leaves its ancestor's checkpoint set in place.
#[test]
fn a_resumed_run_reports_its_own_run_directory() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let first = train(&work_dir, "json_resume");

    let output = oniro()
        .current_dir(&work_dir)
        .args(["run", "--json", "--config", "config.toml", "--resume"])
        .arg(&first.run_dir)
        .output()
        .expect("output succeeds");
    assert_eq!(output.status.code(), Some(0), "{:?}", stdout_of(&output));
    let resumed = envelope::<RunPayload>(&output)
        .result
        .expect("an ok envelope carries a result");

    assert_ne!(resumed.run_dir, first.run_dir);
    assert!(resumed.checkpoint_set_dir.starts_with(&resumed.run_dir));
    assert!(resumed.run_metadata_path.is_file());
    assert!(first.run_metadata_path.is_file());
}

// --- The consumer fixture: estimate ---

/// The checked-in expected JSON response for `oniro estimate`, the wire form of
/// `oniro::estimate_resources` (`helper:estimate_resources`). `examples/dreamer.toml` resolves to
/// the CPU Dreamer trainer in a build without `wedge` (with it, `tier = "auto"` picks the
/// GPU-resident trainer, whose estimate is null), and its estimate is the exact replay its
/// admission prices. The only host-dependent value, `working_directory`, is normalized to a
/// placeholder; everything else — key order, values, the trailing newline — must match byte for
/// byte.
#[cfg(not(feature = "wedge"))]
#[test]
fn the_dreamer_estimate_envelope_matches_its_checked_in_golden() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repository = real_path(&manifest_dir.join("../.."));
    let output = oniro()
        .current_dir(&repository)
        .args(["--json", "estimate", "--config", "examples/dreamer.toml"])
        .output()
        .expect("output succeeds");
    assert_eq!(output.status.code(), Some(0), "{:?}", stdout_of(&output));

    let colon = ':';
    let actual = format!(
        "\"working_directory\"{colon}{}",
        serde_json::to_string(repository.to_str().expect("the path is valid UTF-8"))
            .expect("to_string succeeds")
    );
    let placeholder = format!("\"working_directory\"{colon}\"<working_directory>\"");
    let line = stdout_of(&output);
    assert_eq!(line.matches(&actual).count(), 1, "{line:?}");
    let normalized = line.replacen(&actual, &placeholder, 1);
    let golden =
        fs::read_to_string(manifest_dir.join("tests/fixtures/envelope/estimate_dreamer.json"))
            .expect("read_to_string succeeds");
    assert_eq!(normalized, golden);

    // The same document, read as a consumer reads it.
    let envelope: Envelope<EstimatePayload> = envelope(&output);
    assert_eq!(envelope.kind, "estimate");
    assert_eq!(envelope.status, "ok");
    let estimate = envelope.result.expect("an ok envelope carries a result");
    // 5 snapshots × 8 episodes of prefill, then 40 rounds × 6 episodes on one lane.
    assert_eq!(estimate.replay_episodes, Some(5 * 8 + 40 * 6));
    let replay = estimate.replay_bytes.expect("replay_bytes is present");
    let lanes = estimate
        .lane_buffer_bytes
        .expect("lane_buffer_bytes is present");
    assert!(lanes > 0 && lanes < replay);
    assert_eq!(estimate.episodic_data_bytes, Some(replay + lanes));
}

/// A configuration the run's replay admission refuses is refused by `estimate` with an error
/// envelope, and `run` refuses it with the same message and leaves no run directory.
#[test]
fn an_over_budget_config_is_an_estimate_error_envelope_and_exit_one() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let config = write_relative_root_config(&work_dir, "json_over_budget");
    let mut toml = fs::read_to_string(&config)
        .expect("read_to_string succeeds")
        .replace("steps = 2", "steps = 1000000\ntier = \"cpu\"");
    toml.push_str("[train]\nalgo = \"tdmpc2\"\nenv = \"cartpole\"\nmax_episode_steps = 100000\n");
    fs::write(&config, toml).expect("write succeeds");

    let estimated = estimate(&work_dir, "config.toml");
    assert_eq!(estimated.code, Some(1));
    let refused = estimated.envelope;
    assert_eq!(refused.kind, "estimate");
    assert_eq!(refused.status, "error");
    assert!(refused.result.is_none());
    let message = refused
        .error
        .expect("an error envelope carries an error")
        .message;
    assert!(!message.is_empty());

    let output = oniro()
        .current_dir(&work_dir)
        .args(["run", "--json", "--config", "config.toml"])
        .output()
        .expect("output succeeds");
    assert_eq!(output.status.code(), Some(1));
    let run: Envelope<serde_json::Value> = envelope(&output);
    assert_eq!(run.kind, "run");
    assert_eq!(run.status, "error");
    assert_eq!(run.error.expect("an error envelope").message, message);
    assert!(
        !work_dir
            .join("runs")
            .join(run_dir_name("json_over_budget"))
            .exists(),
        "the refused run leaves no run directory"
    );
}

// --- The consumer fixture: eval ---

#[test]
fn eval_results_are_consumed_from_fields_of_the_versioned_envelope() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let trained = train(&work_dir, "json_eval");

    // Drive eval from the CONSUMER's working directory, using only the absolute `run_dir` field
    // the previous envelope reported. No cwd agreement between the two processes is needed.
    let consumer_cwd = real_path(&env::current_dir().expect("current_dir succeeds"));
    assert_ne!(consumer_cwd, work_dir);
    let output = oniro()
        .current_dir(&consumer_cwd)
        .args(["eval", "--json", "--episodes", "2", "--run-dir"])
        .arg(&trained.run_dir)
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(0));
    let envelope: Envelope<EvalPayload> = envelope(&output);
    assert_eq!(envelope.kind, "eval");
    assert_eq!(envelope.status, "ok");
    assert!(envelope.error.is_none());
    assert_eq!(
        envelope.working_directory.as_deref(),
        Some(consumer_cwd.as_path())
    );

    let report = envelope.result.expect("an ok envelope carries a result");
    assert_eq!(report.run_dir, trained.run_dir);
    assert_eq!(report.algo, "reinforce");
    assert_eq!(report.env, "cartpole");
    assert_eq!(report.episodes, 2);
    assert_eq!(report.returns.len(), 2);
    let mean = f64::from(report.returns.iter().sum::<f32>()) / 2.0;
    assert!(
        (report.mean_return - mean).abs() < 1e-6,
        "mean_return {} is the mean of {:?}",
        report.mean_return,
        report.returns
    );
    assert!(report.train_final_metric.is_finite());
    assert_eq!(report.evaluation_seed, 0);
    assert_eq!(report.max_episode_steps, 500);
    assert!(report.evaluation_config_sha256.starts_with("sha256:"));
    assert!(
        report.action_smoothness.is_none(),
        "an unmeasured run reports no smoothness summary"
    );
    assert!(
        report.action_smoothness_episodes.is_none(),
        "an unmeasured run reports no per-episode summaries"
    );
    // The evaluated directory beside exactly the library's `EvalReport` keys.
    assert_eq!(
        result_keys(&output),
        [
            "algo",
            "env",
            "episodes",
            "evaluation_config_sha256",
            "evaluation_seed",
            "max_episode_steps",
            "mean_return",
            "returns",
            "run_dir",
            "train_final_metric",
        ]
    );
}

/// `--seed` replaces the evaluation seed the run recorded, and the report says so.
#[test]
fn eval_seed_overrides_the_recorded_evaluation_seed() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let trained = train(&work_dir, "json_eval_seed");
    let output = oniro()
        .args([
            "eval",
            "--json",
            "--episodes",
            "2",
            "--seed",
            "7",
            "--run-dir",
        ])
        .arg(&trained.run_dir)
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(0), "{:?}", stdout_of(&output));
    let report = envelope::<EvalPayload>(&output)
        .result
        .expect("an ok envelope carries a result");
    assert_eq!(report.evaluation_seed, 7);
    assert_eq!(report.returns.len(), 2);
}

/// A run trained with the smoothing opt-in carries its evaluation smoothness summary
/// through `EvalReport` into the eval payload, so the report-to-envelope handoff is pinned.
///
/// The run pins `tier = "cpu"`: in a `wedge` build the `auto` tier picks the resident evaluator,
/// whose pooled summary also counts its lanes' trailing partial episodes, so only the CPU
/// evaluation's episodes partition the pooled decisions.
#[test]
fn a_measured_run_reports_its_eval_smoothness_summary_in_the_envelope() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    // The tiny config ends inside `[run]`, so the tier line lands there.
    let trained = train_with(
        &work_dir,
        "json_eval_measured",
        "tier = \"cpu\"\n[smoothing]\nmeasure = true\n",
    );
    let output = oniro()
        .args(["eval", "--json", "--episodes", "2", "--run-dir"])
        .arg(&trained.run_dir)
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(0), "{:?}", stdout_of(&output));
    let envelope: Envelope<EvalPayload> = envelope(&output);
    assert_eq!(envelope.status, "ok");
    let report = envelope.result.expect("an ok envelope carries a result");
    let summary = report
        .action_smoothness
        .expect("a measured CPU evaluation reports a smoothness summary");
    assert_eq!(summary.get("version"), Some(&1.0), "{summary:?}");
    assert!(
        summary.get("windows").is_some_and(|&n| n >= 2.0),
        "every episode closes at least one window: {summary:?}"
    );
    assert!(
        summary.get("decisions").is_some_and(|&n| n > 0.0),
        "{summary:?}"
    );
    // One summary per return, in order: the CPU evaluation steps its episodes on lane 0, and its
    // complete episodes partition the pooled decisions.
    let episodes = report
        .action_smoothness_episodes
        .expect("a measured CPU evaluation reports per-episode summaries");
    assert_eq!(episodes.len(), report.returns.len());
    let identity: Vec<(u32, u32)> = episodes.iter().map(|e| (e.lane, e.episode)).collect();
    assert_eq!(identity, [(0, 0), (0, 1)]);
    let decisions: f64 = episodes.iter().map(|e| e.values["decisions"]).sum();
    assert_eq!(Some(&decisions), summary.get("decisions"), "{episodes:?}");
}

// --- The path rule ---

#[test]
fn relative_run_root_resolves_against_the_process_working_directory() {
    let first = tempfile::tempdir().expect("tempdir succeeds");
    let second = tempfile::tempdir().expect("tempdir succeeds");
    let first_dir = real_path(first.path());
    let second_dir = real_path(second.path());

    // ONE config file, with a relative `[run] root`, addressed absolutely from two different
    // working directories. Identical input; the run directories must differ, and the envelope
    // must say exactly which working directory produced which.
    let config = write_relative_root_config(&first_dir, "json_cwd");

    let mut run_dirs = Vec::new();
    for work_dir in [&first_dir, &second_dir] {
        let output = oniro()
            .current_dir(work_dir)
            .args(["run", "--json", "--config"])
            .arg(&config)
            .output()
            .expect("output succeeds");
        assert_eq!(output.status.code(), Some(0));
        let envelope: Envelope<RunPayload> = envelope(&output);
        assert_eq!(
            envelope.working_directory.as_deref(),
            Some(work_dir.as_path())
        );
        let result = envelope.result.expect("an ok envelope carries a result");
        assert_eq!(
            result.run_dir,
            work_dir.join("runs").join(run_dir_name("json_cwd")),
            "a relative `[run] root` resolves against the working directory, reported absolute"
        );
        assert!(result.metrics_path.exists());
        run_dirs.push(result.run_dir);
    }
    let [first_run_dir, second_run_dir] = run_dirs.as_slice() else {
        panic!("expected two run directories, got {}", run_dirs.len());
    };
    assert_ne!(
        first_run_dir, second_run_dir,
        "the same config run from two working directories wrote two different run directories"
    );
}

// --- The third subcommand is in the protocol too ---

#[test]
fn default_config_is_carried_in_the_versioned_envelope() {
    let output = oniro()
        .args(["default-config", "--json"])
        .output()
        .expect("output succeeds");
    assert_eq!(output.status.code(), Some(0));
    let envelope: Envelope<DefaultConfigPayload> = envelope(&output);
    assert_eq!(envelope.kind, "default_config");
    assert_eq!(envelope.status, "ok");
    let payload = envelope.result.expect("an ok envelope carries a result");
    assert!(
        payload.config_toml.starts_with("[run]"),
        "the envelope carries the whole default TOML document as one field"
    );
}

#[test]
fn policy_export_result_is_carried_in_the_versioned_envelope() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let trained = train(&work_dir, "json_export");
    let out_dir = work_dir.join("exported");

    let output = oniro()
        .current_dir(&work_dir)
        .arg("export-policy")
        .arg("--run-dir")
        .arg(&trained.run_dir)
        .arg("--out")
        .arg("exported")
        .args(["--name", "json_policy", "--json"])
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(0), "{:?}", stdout_of(&output));
    let envelope: Envelope<PolicyExportPayload> = envelope(&output);
    assert_eq!(envelope.kind, "policy_export");
    assert_eq!(envelope.status, "ok");
    assert_eq!(
        envelope.working_directory.as_deref(),
        Some(work_dir.as_path())
    );
    let result = envelope.result.expect("an ok envelope carries a result");
    assert!(result.manifest_path.is_absolute());
    assert!(result.weights_path.is_absolute());
    assert!(result.manifest_path.starts_with(&out_dir));
    assert!(result.weights_path.starts_with(&out_dir));
    assert!(result.manifest_path.is_file());
    assert!(result.weights_path.is_file());
    assert_eq!(result_keys(&output), ["manifest_path", "weights_path"]);
}

#[test]
fn invalid_policy_export_provenance_is_an_error_envelope_and_exit_one() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let trained = train(&work_dir, "json_export_bad_provenance");
    let output = oniro()
        .current_dir(&work_dir)
        .arg("export-policy")
        .arg("--run-dir")
        .arg(&trained.run_dir)
        .arg("--out")
        .arg("bad-provenance")
        .args([
            "--json",
            "--held-out-return",
            "12.5",
            "--eval-seeds",
            "1,2",
            "--oniro-commit",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "--gymnasium-commit",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "--report-sha256",
            "bad-hash",
        ])
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(1));
    let envelope: Envelope<serde_json::Value> = envelope(&output);
    assert_eq!(envelope.kind, "policy_export");
    assert_eq!(envelope.status, "error");
    assert!(envelope.result.is_none());
    assert!(
        envelope
            .error
            .expect("error is present")
            .message
            .contains("report_sha256")
    );
}

// --- Failure is part of the protocol ---

#[test]
fn a_failed_eval_reports_error_status_and_exit_code_one() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let missing = work_dir.join("not-a-run");

    let output = oniro()
        .current_dir(&work_dir)
        .args(["eval", "--json", "--episodes", "2", "--run-dir"])
        .arg(&missing)
        .output()
        .expect("output succeeds");

    assert_eq!(
        output.status.code(),
        Some(1),
        "a failed operation exits 1 in --json mode, exactly as it does without the flag"
    );
    let envelope: Envelope<serde_json::Value> = envelope(&output);
    assert_eq!(envelope.kind, "eval");
    assert_eq!(
        envelope.status, "error",
        "the consumer branches on `status`, never on the message text"
    );
    assert!(
        envelope.result.is_none(),
        "an error envelope carries no result"
    );
    assert_eq!(
        envelope.working_directory.as_deref(),
        Some(work_dir.as_path())
    );
    assert!(
        !envelope
            .error
            .expect("an error envelope carries an error")
            .message
            .is_empty()
    );
}

#[test]
fn a_failed_run_reports_error_status_and_exit_code_one() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());

    let output = oniro()
        .current_dir(&work_dir)
        .args(["run", "--json", "--config", "absent.toml"])
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(1));
    let envelope: Envelope<serde_json::Value> = envelope(&output);
    assert_eq!(envelope.kind, "run");
    assert_eq!(envelope.status, "error");
    assert!(envelope.result.is_none());
    assert!(
        !envelope
            .error
            .expect("an error envelope carries an error")
            .message
            .is_empty()
    );
}

#[cfg(unix)]
#[test]
fn a_non_utf8_working_directory_still_emits_one_error_envelope() {
    use std::os::unix::ffi::OsStringExt as _;

    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = tmp
        .path()
        .join(OsString::from_vec(b"non-unicode-\xff".to_vec()));
    fs::create_dir(&work_dir).expect("create_dir succeeds");

    let output = oniro()
        .current_dir(&work_dir)
        .args(["default-config", "--json"])
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(1), "{:?}", output.stderr);
    let envelope: Envelope<serde_json::Value> = envelope(&output);
    assert_eq!(envelope.kind, "default_config");
    assert_eq!(envelope.status, "error");
    assert!(envelope.working_directory.is_none());
    assert!(envelope.result.is_none());
    assert!(
        envelope
            .error
            .expect("an error envelope carries a diagnostic")
            .message
            .contains("not representable as JSON")
    );
}

#[test]
fn usage_errors_are_outside_the_envelope_and_exit_two() {
    // `--json` cannot cover argument parsing: the flag itself may be what failed to parse. The
    // documented consumer rule is "no parseable envelope on stdout is a protocol failure,
    // whatever the exit code".
    let output = oniro()
        .args(["run", "--json"])
        .output()
        .expect("output succeeds");
    assert_eq!(output.status.code(), Some(2));
    assert!(
        output.stdout.is_empty(),
        "clap's usage diagnostics belong to stderr; stdout stays empty"
    );
}

// --- The guard that keeps this fixture a FIELD consumer ---

#[test]
fn the_consumer_fixture_reads_fields_and_never_parses_labels() {
    let source =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/machine_protocol.rs"))
            .expect("read_to_string succeeds");

    // Needles are assembled at runtime so this test cannot trip over its own source. Each one is
    // a human label inside a string literal (an opening quote, the label, a colon) — what a
    // stdout scraper has to write down and what a field consumer never needs. The bare
    // `field: Type` forms in the structs above declare WIRE KEYS, and are exactly the point.
    let colon = ':';
    for label in [
        "run_dir",
        "metrics",
        "checkpoints",
        "algo",
        "env",
        "episodes",
        "returns",
        "mean_return",
        "train_final_metric",
        "evaluation_seed",
        "max_episode_steps",
        "evaluation_config_sha256",
        "replay_episodes",
        "replay_bytes",
        "lane_buffer_bytes",
        "episodic_data_bytes",
    ] {
        let needle = format!("\"{label}{colon}");
        assert!(
            !source.contains(&needle),
            "the consumer fixture must not look for the human label {needle:?}; \
             read the deserialized field instead"
        );
    }
    // Same trick for the scraping idioms: assemble the call syntax rather than spell it.
    let open = '(';
    for idiom in [
        format!("split{open}'{colon}'"),
        format!("splitn{open}2, '{colon}'"),
        format!("strip_prefix{open}"),
        format!("trim_start_matches{open}"),
    ] {
        assert!(
            !source.contains(&idiom),
            "the consumer fixture must not scrape stdout with {idiom:?}"
        );
    }
}
