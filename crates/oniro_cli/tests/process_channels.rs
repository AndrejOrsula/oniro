//! Which process channel each kind of CLI output uses, and the exit code of a parse failure.
//!
//! Diagnostics from the `tracing` subscriber belong to stderr only: stdout carries the result
//! lines or the single `--json` envelope, so one stray log line there would break a consumer.
//! The subscriber's filter comes from `RUST_LOG`, defaulting to `oniro=info`. Argument parsing
//! happens before the `--json` arm can run, so any parse failure exits 2 with empty stdout,
//! whatever the flag position or the kind of mistake.
//!
//! The channel cases use an `eval` of a missing run directory: it fails before any training,
//! enters the runtime admission and logs its failure, both as `debug` events. The CLI reports the
//! error once: as one `error: ` line on stderr in human mode, and in the envelope with `--json`.

mod common;
use common::oniro;
use std::process::Output;
use std::{fs, str};

/// The failure event `evaluate_run` logs at `debug`, outside the default `oniro=info` filter.
const FAILURE_EVENT: &str = "evaluation failed";
/// The runtime admission event, at `debug`, outside the default filter.
const ADMISSION_EVENT: &str = "run admission granted";

#[must_use]
fn text(bytes: &[u8]) -> &str {
    str::from_utf8(bytes).expect("CLI output is UTF-8")
}

/// The lines the CLI itself writes for a failed command.
#[must_use]
fn error_lines(stderr: &str) -> usize {
    stderr
        .lines()
        .filter(|line| line.starts_with("error: "))
        .count()
}

#[must_use]
fn failed_eval(rust_log: Option<&str>, json: bool) -> Output {
    let tmp = tempfile::tempdir().expect("create a scratch working directory");
    let mut command = oniro();
    command.current_dir(tmp.path()).env_remove("RUST_LOG");
    if let Some(filter) = rust_log {
        command.env("RUST_LOG", filter);
    }
    if json {
        command.arg("--json");
    }
    let output = command
        .args(["eval", "--episodes", "2", "--run-dir", "not-a-run"])
        .output()
        .expect("run the oniro binary");
    assert_eq!(output.status.code(), Some(1), "{rust_log:?} json={json}");
    output
}

#[test]
fn tracing_writes_only_to_stderr_and_honours_rust_log() {
    // Default filter: neither debug event reaches stderr, which holds only the CLI's own report.
    let output = failed_eval(None, false);
    let stderr = text(&output.stderr);
    assert!(
        output.stdout.is_empty(),
        "stdout: {:?}",
        text(&output.stdout)
    );
    assert_eq!(error_lines(stderr), 1, "stderr: {stderr}");
    assert!(!stderr.contains(FAILURE_EVENT), "stderr: {stderr}");
    assert!(!stderr.contains(ADMISSION_EVENT), "stderr: {stderr}");

    // `RUST_LOG=off` silences the subscriber entirely; the CLI still reports the error.
    let output = failed_eval(Some("off"), false);
    let stderr = text(&output.stderr);
    assert!(
        output.stdout.is_empty(),
        "stdout: {:?}",
        text(&output.stdout)
    );
    assert_eq!(error_lines(stderr), 1, "stderr: {stderr}");
    assert!(!stderr.contains(FAILURE_EVENT), "stderr: {stderr}");
    assert!(!stderr.contains(ADMISSION_EVENT), "stderr: {stderr}");

    // A wider `RUST_LOG` adds both debug events, still on stderr, while stdout stays exactly one
    // envelope line with no log text in it. The envelope carries the error, so stderr repeats none.
    let output = failed_eval(Some("oniro=debug"), true);
    let stderr = text(&output.stderr);
    let stdout = text(&output.stdout);
    assert!(stderr.contains(FAILURE_EVENT), "stderr: {stderr}");
    assert!(stderr.contains(ADMISSION_EVENT), "stderr: {stderr}");
    assert_eq!(error_lines(stderr), 0, "stderr: {stderr}");
    assert_eq!(stdout.lines().count(), 1, "stdout: {stdout:?}");
    let envelope: serde_json::Value =
        serde_json::from_str(stdout).expect("stdout is one JSON envelope");
    assert_eq!(envelope["status"], "error");
    assert!(!stdout.contains(FAILURE_EVENT), "stdout: {stdout:?}");
    assert!(!stdout.contains(ADMISSION_EVENT), "stdout: {stdout:?}");
}

/// A failed command prints its error's `Display` text once. A TOML error names the offending line
/// without repeating the rest of the file, as its `Debug` form would.
#[test]
fn a_failed_command_prints_its_error_once_without_the_input() {
    let tmp = tempfile::tempdir().expect("create a scratch working directory");
    fs::write(
        tmp.path().join("config.toml"),
        "# a line the error must not repeat\n[run]\nsteps = \"two\"\n",
    )
    .expect("write the config");
    let output = oniro()
        .current_dir(tmp.path())
        .env_remove("RUST_LOG")
        .args(["run", "--config", "config.toml"])
        .output()
        .expect("run the oniro binary");
    let stderr = text(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr: {stderr}");
    assert!(
        output.stdout.is_empty(),
        "stdout: {:?}",
        text(&output.stdout)
    );
    assert!(
        stderr.starts_with("error: TOML decode error: "),
        "stderr: {stderr}"
    );
    assert_eq!(error_lines(stderr), 1, "stderr: {stderr}");
    assert!(stderr.contains("steps"), "stderr: {stderr}");
    assert!(!stderr.contains("must not repeat"), "stderr: {stderr}");
}

#[test]
fn a_parse_error_under_json_exits_two_with_empty_stdout() {
    for args in [
        vec![
            "--json",
            "eval",
            "--episodes",
            "not-a-number",
            "--run-dir",
            "x",
        ],
        vec!["--json", "not-a-command"],
        vec!["--json", "--not-a-flag", "default-config"],
        vec!["eval", "--json", "--episodes", "2"],
        vec!["default-config", "--json", "extra"],
        vec!["--json=yes", "default-config"],
    ] {
        let tmp = tempfile::tempdir().expect("create a scratch working directory");
        let output = oniro()
            .current_dir(tmp.path())
            .args(&args)
            .output()
            .expect("run the oniro binary");
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(
            output.stdout.is_empty(),
            "{args:?} must leave stdout empty: {:?}",
            text(&output.stdout)
        );
        assert!(!output.stderr.is_empty(), "{args:?} must explain on stderr");
        let created = fs::read_dir(tmp.path())
            .expect("read the scratch working directory")
            .count();
        assert_eq!(created, 0, "{args:?} must not touch the working directory");
    }
}
