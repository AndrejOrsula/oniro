//! The human stdout channel is frozen, and the `--json` protocol is additive to it.
//!
//! `crates/oniro_cli/tests/cli.rs` asserts that human stdout *contains* the right things; this
//! file checks its exact bytes, keeping existing CLI output unchanged as the protocol grows.
//! Without `--json`, every one of these invocations must produce
//! the exact output:
//!
//! * `run` — three lines, `run_dir:` / `metrics:` / `checkpoints:`, each path formatted exactly as
//!   the process formed it. A relative `[run] root` therefore stays RELATIVE here (it is the
//!   `--json` envelope, not this channel, that absolutizes). `checkpoints:` names the committed
//!   checkpoint set directory.
//! * `eval` — five lines, with `{:?}` returns and two-decimal means.
//! * `default-config` — the default TOML document, no trailing label.
//! * `estimate` — four `label: value` lines, an integer or `none` each.
//! * any failure — stdout stays completely EMPTY; diagnostics are stderr's, exit code 1.
//!
//! The eval, default-config and estimate expectations are built from the `--json` envelope's own
//! FIELDS rather than hard-coded numbers. Greedy evaluation is deterministic across invocations,
//! so that pins the human formatting exactly while also proving both channels report the same
//! values — a hard-coded return vector would instead re-freeze whatever the trainer happened to
//! produce.
//! This file is the only place in the CLI suite that may mention a human label; the consumer
//! fixture in `tests/machine_protocol.rs` greps itself to stay free of them.

mod common;
use common::oniro;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::{fs, str};

const TIMESTAMP: &str = "2000-01-13T00-00-00Z";

#[must_use]
fn stdout_of(output: &Output) -> &str {
    str::from_utf8(&output.stdout).expect("CLI stdout is UTF-8")
}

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
fn real_path(path: &Path) -> PathBuf {
    path.canonicalize()
        .expect("CLI fixture setup and command execution succeed")
}

/// Train with `--json` and return the machine envelope's `result` object.
fn train(work_dir: &Path, slug: &str) -> serde_json::Value {
    write_relative_root_config(work_dir, slug);
    let output = oniro()
        .current_dir(work_dir)
        .args(["run", "--json", "--config", "config.toml"])
        .output()
        .expect("CLI fixture setup and command execution succeed");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the setup run must succeed before its JSON result can anchor human-output expectations"
    );
    let envelope: serde_json::Value = serde_json::from_str(stdout_of(&output))
        .expect("CLI fixture setup and command execution succeed");
    envelope["result"].clone()
}

#[test]
fn human_run_stdout_is_byte_identical_without_the_json_flag() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    write_relative_root_config(&work_dir, "human_run");

    let output = oniro()
        .current_dir(&work_dir)
        .args(["run", "--config", "config.toml"])
        .output()
        .expect("output succeeds");

    assert_eq!(output.status.code(), Some(0));
    let name = format!("{TIMESTAMP}-human_run");
    let expected = format!(
        "run_dir: runs/{name}\n\
         metrics: runs/{name}/metrics.jsonl\n\
         checkpoints: runs/{name}/checkpoints\n"
    );
    assert_eq!(
        stdout_of(&output),
        expected,
        "the human `run` channel is frozen: a relative `[run] root` stays relative"
    );
}

#[test]
fn human_eval_stdout_is_byte_identical_without_the_json_flag() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let run_dir = train(&work_dir, "human_eval")["run_dir"]
        .as_str()
        .expect("the run envelope carries an absolute run directory")
        .to_string();

    let eval = |json: bool| {
        let mut command = oniro();
        command.current_dir(&work_dir).arg("eval");
        if json {
            command.arg("--json");
        }
        let output = command
            .args(["--episodes", "2", "--run-dir", &run_dir])
            .output()
            .expect("output succeeds");
        assert_eq!(output.status.code(), Some(0));
        output
    };

    let machine = eval(true);
    let report: serde_json::Value =
        serde_json::from_str(stdout_of(&machine)).expect("from_str succeeds");
    let report = &report["result"];
    let returns: Vec<f32> =
        serde_json::from_value(report["returns"].clone()).expect("from_value succeeds");
    let expected = format!(
        "algo: {}   env: {}\nepisodes: {}\nreturns: {:?}\nmean_return: {:.2}\ntrain_final_metric: {:.2}\n",
        report["algo"].as_str().expect("the value is a string"),
        report["env"].as_str().expect("the value is a string"),
        report["episodes"]
            .as_u64()
            .expect("the value is an unsigned integer"),
        returns,
        report["mean_return"]
            .as_f64()
            .expect("the value is a number"),
        report["train_final_metric"]
            .as_f64()
            .expect("the value is a number"),
    );
    assert_eq!(
        stdout_of(&eval(false)),
        expected,
        "the human `eval` channel is frozen"
    );
}

#[test]
fn human_default_config_stdout_is_byte_identical_and_matches_the_envelope() {
    let human = oniro()
        .arg("default-config")
        .output()
        .expect("output succeeds");
    assert_eq!(human.status.code(), Some(0));
    assert!(stdout_of(&human).starts_with("[run]"));

    let machine = oniro()
        .args(["default-config", "--json"])
        .output()
        .expect("output succeeds");
    assert_eq!(machine.status.code(), Some(0));
    let envelope: serde_json::Value =
        serde_json::from_str(stdout_of(&machine)).expect("from_str succeeds");

    assert_eq!(
        stdout_of(&human),
        envelope["result"]["config_toml"]
            .as_str()
            .expect("the value is a string"),
        "the human `default-config` channel is frozen and the envelope carries the same bytes"
    );
}

#[test]
fn human_estimate_stdout_is_byte_identical_and_matches_the_envelope() {
    let repository = real_path(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());
    let reinforce = write_relative_root_config(&work_dir, "human_estimate");

    for (config, episodic) in [
        (repository.join("examples/dreamer.toml"), true),
        (reinforce, false),
    ] {
        let human = oniro()
            .args(["estimate", "--config"])
            .arg(&config)
            .output()
            .expect("output succeeds");
        assert_eq!(human.status.code(), Some(0));
        let machine = oniro()
            .args(["estimate", "--json", "--config"])
            .arg(&config)
            .output()
            .expect("output succeeds");
        assert_eq!(machine.status.code(), Some(0));
        let envelope: serde_json::Value =
            serde_json::from_str(stdout_of(&machine)).expect("from_str succeeds");
        let field = |key: &str| {
            let value = &envelope["result"][key];
            if value.is_null() {
                "none".to_string()
            } else {
                value.as_u64().expect("an integer field").to_string()
            }
        };
        let expected = format!(
            "replay_episodes: {}\nreplay_bytes: {}\nlane_buffer_bytes: {}\nepisodic_data_bytes: {}\n",
            field("replay_episodes"),
            field("replay_bytes"),
            field("lane_buffer_bytes"),
            field("episodic_data_bytes"),
        );
        assert_eq!(
            stdout_of(&human),
            expected,
            "the human `estimate` channel prints one line per envelope field"
        );
        // REINFORCE keeps no episodic replay; Dreamer's CPU trainer does (a `wedge` build
        // resolves `tier = "auto"` to the GPU-resident trainer, which keeps none).
        let none = !episodic || cfg!(feature = "wedge");
        assert_eq!(expected.matches("none").count(), if none { 4 } else { 0 });
    }
}

#[test]
fn a_human_mode_failure_writes_nothing_to_stdout() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let work_dir = real_path(tmp.path());

    for args in [
        vec!["run", "--config", "absent.toml"],
        vec!["eval", "--episodes", "2", "--run-dir", "not-a-run"],
        vec!["estimate", "--config", "absent.toml"],
    ] {
        let output = oniro()
            .current_dir(&work_dir)
            .args(&args)
            .output()
            .expect("output succeeds");
        assert_eq!(
            output.status.code(),
            Some(1),
            "{args:?} must keep failing with exit code 1"
        );
        assert!(
            output.stdout.is_empty(),
            "{args:?} must keep writing nothing to stdout: {:?}",
            stdout_of(&output)
        );
    }
}
