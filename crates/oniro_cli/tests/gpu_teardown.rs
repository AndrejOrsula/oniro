//! The `oniro` binary releases every wgpu device it acquired before the process exits,
//! on the ordinary return path and on the `--json` error path, which returns exit code 1
//! through `main`.
//!
//! The release logs a `debug` event with the count, outside the default `oniro=info` filter, so
//! these cases widen `RUST_LOG` to the CLI's own target to observe it.

mod common;
use common::oniro;
use std::process::Output;
use std::{fs, str};

/// The CLI's teardown event, at `debug`.
const RELEASED_EVENT: &str = "gpu devices released";
/// The filter that admits the CLI's own `debug` events.
const RUST_LOG: &str = "oniro_cli=debug";

#[must_use]
fn text(bytes: &[u8]) -> &str {
    str::from_utf8(bytes).expect("CLI output is UTF-8")
}

/// `text` without its ANSI SGR styling (`ESC [ ... m`), which the subscriber adds to field names.
#[must_use]
fn strip_styling(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            chars.by_ref().find(|&c| c == 'm');
        } else {
            plain.push(c);
        }
    }
    plain
}

/// The `released` count of the single teardown event on stderr.
#[must_use]
fn released_count(stderr: &str) -> usize {
    let stderr = strip_styling(stderr);
    let events: Vec<&str> = stderr
        .lines()
        .filter(|line| line.contains(RELEASED_EVENT))
        .collect();
    let [event] = events.as_slice() else {
        panic!("one teardown event expected; stderr: {stderr}");
    };
    let field = event
        .split_whitespace()
        .find_map(|token| token.strip_prefix("released="))
        .unwrap_or_else(|| panic!("the event carries a `released` field: {event}"));
    field
        .parse()
        .unwrap_or_else(|_| panic!("`released` is a count: {event}"))
}

#[must_use]
fn run_in(tmp: &tempfile::TempDir, args: &[&str]) -> Output {
    oniro()
        .current_dir(tmp.path())
        .env("RUST_LOG", RUST_LOG)
        .args(args)
        .output()
        .expect("run the oniro binary")
}

#[test]
fn a_resident_run_releases_its_gpu_device_before_exit() {
    let tmp = tempfile::tempdir().expect("create a scratch working directory");
    let config_path = tmp.path().join("config.toml");
    let run_root = tmp.path().join("runs");
    // The smallest resident run: REINFORCE on cartpole, `tier = "gpu"`, two steps.
    fs::write(
        &config_path,
        format!(
            r#"[run]
slug = "gpu_teardown"
timestamp = "2000-01-17T00-00-00Z"
root = "{}"
steps = 2
num_envs = 64
tier = "gpu"

[train]
algo = "reinforce"
env = "cartpole"
"#,
            run_root.display()
        ),
    )
    .expect("write the run config");
    let config = config_path.to_str().expect("the scratch path is UTF-8");

    let output = run_in(&tmp, &["run", "--config", config]);
    let stdout = text(&output.stdout);
    let stderr = text(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "stderr: {stderr}");
    assert!(stdout.contains("metrics.jsonl"), "stdout: {stdout:?}");
    assert!(
        !stdout.contains(RELEASED_EVENT),
        "the event belongs on stderr: {stdout:?}"
    );
    let released = released_count(stderr);
    assert!(released >= 1, "the run acquired a device; stderr: {stderr}");
}

#[test]
fn the_json_error_path_releases_before_exiting_one() {
    let tmp = tempfile::tempdir().expect("create a scratch working directory");
    let output = run_in(
        &tmp,
        &[
            "--json",
            "eval",
            "--episodes",
            "2",
            "--run-dir",
            "not-a-run",
        ],
    );
    let stdout = text(&output.stdout);
    let stderr = text(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr: {stderr}");
    assert_eq!(stdout.lines().count(), 1, "stdout: {stdout:?}");
    let envelope: serde_json::Value =
        serde_json::from_str(stdout).expect("stdout is one JSON envelope");
    assert_eq!(envelope["status"], "error");
    // The failed eval acquired no device, so the count is 0; the event proves the path reached
    // the release before exiting.
    assert_eq!(released_count(stderr), 0, "stderr: {stderr}");
}
