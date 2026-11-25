//! Checks for the `oniro` command-line program.
//!
//! The tests verify that help is exposed, a TOML run config produces the expected run
//! directory and metrics, and policy export writes named artifacts. Export coverage checks
//! both schema-placeholder and caller-supplied provenance, plus rejection of a malformed
//! report hash.

use std::process::{Command, Output};
use std::{fs, str};

mod common;
use common::oniro;

fn run(command: &mut Command, expected_code: i32) -> Output {
    let output = command.output().expect("run the oniro test command");
    assert_eq!(
        output.status.code(),
        Some(expected_code),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn help_exposes_the_oniro_command() {
    let output = run(oniro().arg("--help"), 0);
    let stdout = str::from_utf8(&output.stdout).expect("stdout is valid UTF-8");
    assert!(stdout.contains("oniro"), "{stdout}");
}

#[test]
fn export_policy_help_names_the_taxi_requirements() {
    let output = run(oniro().args(["export-policy", "--help"]), 0);
    let stdout = str::from_utf8(&output.stdout).expect("stdout is valid UTF-8");
    let help = stdout.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        help.contains("Taxi exports require --solve-bar, --held-out-return and --eval-seeds."),
        "{stdout}"
    );
}

#[test]
fn run_command_loads_toml_config_and_writes_metrics() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config_path = tmp.path().join("config.toml");
    let run_root = tmp.path().join("runs");
    fs::write(
        &config_path,
        format!(
            r#"[run]
slug = "cli_smoke"
timestamp = "2000-01-01T09-30-00Z"
root = "{}"
steps = 2
"#,
            run_root.display()
        ),
    )
    .expect("write succeeds");

    let output = run(
        oniro().args([
            "run",
            "--config",
            config_path.to_str().expect("the path is valid UTF-8"),
        ]),
        0,
    );
    let stdout = str::from_utf8(&output.stdout).expect("stdout is valid UTF-8");
    assert!(stdout.contains("metrics.jsonl"), "{stdout}");

    let metrics_path = run_root.join("2000-01-01T09-30-00Z-cli_smoke/metrics.jsonl");
    let metrics = fs::read_to_string(metrics_path).expect("read_to_string succeeds");
    assert_eq!(metrics.lines().count(), 2);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "runs export variants and checks artifacts and provenance"
)]
fn export_policy_command_writes_named_policy_artifacts() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config_path = tmp.path().join("config.toml");
    let run_root = tmp.path().join("runs");
    fs::write(
        &config_path,
        format!(
            "[run]\nslug = \"cli_export\"\ntimestamp = \"2000-01-01T09-30-00Z\"\nroot = \"{}\"\nsteps = 2\n",
            run_root.display()
        ),
    )
    .expect("write succeeds");

    run(
        oniro().args([
            "run",
            "--config",
            config_path.to_str().expect("the path is valid UTF-8"),
        ]),
        0,
    );

    let run_dir = run_root.join("2000-01-01T09-30-00Z-cli_export");
    let out_dir = tmp.path().join("exported");
    let output = run(
        oniro()
            .arg("export-policy")
            .arg("--run-dir")
            .arg(&run_dir)
            .arg("--out")
            .arg(&out_dir)
            .args(["--name", "named_policy"]),
        0,
    );

    let stdout = str::from_utf8(&output.stdout).expect("stdout is valid UTF-8");
    assert!(stdout.contains("manifest:"), "{stdout}");
    assert!(stdout.contains("weights:"), "{stdout}");
    assert!(
        fs::read_dir(&out_dir)
            .expect("read_dir succeeds")
            .next()
            .is_some()
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &fs::read(out_dir.join("named_policy.policy.json")).expect("read succeeds"),
    )
    .expect("from_slice succeeds");
    assert_eq!(
        manifest["provenance"]["note"],
        "Before publishing, set held_out_return to the measured return and list one or more held-out evaluation seeds in eval_seeds."
    );
    // Manifest readers require every provenance key; an unknown value is null.
    let provenance = manifest["provenance"]
        .as_object()
        .expect("provenance is an object");
    for key in [
        "oniro_commit",
        "gymnasium_commit",
        "report_sha256",
        "held_out_return",
        "eval_seeds",
        "solve_bar",
    ] {
        assert!(provenance.contains_key(key), "missing provenance key {key}");
    }
    for key in ["oniro_commit", "gymnasium_commit", "report_sha256"] {
        assert!(provenance[key].is_null(), "{key}: {}", provenance[key]);
    }

    let measured_out = tmp.path().join("measured");
    run(
        oniro()
            .arg("export-policy")
            .arg("--run-dir")
            .arg(&run_dir)
            .arg("--out")
            .arg(&measured_out)
            .args([
                "--name",
                "measured_policy",
                "--held-out-return",
                "12.5",
                "--eval-seeds",
                "1,2",
                "--solve-bar",
                "5.0",
                "--oniro-commit",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "--gymnasium-commit",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                "--report-sha256",
                "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            ]),
        0,
    );
    let measured: serde_json::Value = serde_json::from_slice(
        &fs::read(measured_out.join("measured_policy.policy.json")).expect("read succeeds"),
    )
    .expect("from_slice succeeds");
    assert_eq!(measured["provenance"]["held_out_return"], 12.5);
    assert_eq!(
        measured["provenance"]["eval_seeds"],
        serde_json::json!([1, 2])
    );
    assert_eq!(measured["provenance"]["solve_bar"], 5.0);
    assert_eq!(
        measured["provenance"]["oniro_commit"],
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    );
    assert_eq!(
        measured["provenance"]["gymnasium_commit"],
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    );
    assert_eq!(
        measured["provenance"]["report_sha256"],
        "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
    );
    assert_eq!(
        measured["provenance"]["note"],
        "held-out evaluation values supplied by the caller"
    );

    let output = run(
        oniro()
            .arg("export-policy")
            .arg("--run-dir")
            .arg(&run_dir)
            .arg("--out")
            .arg(tmp.path().join("invalid-provenance"))
            .args([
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
            ]),
        1,
    );
    let stderr = str::from_utf8(&output.stderr).expect("stderr is valid UTF-8");
    assert!(
        stderr.contains("report_sha256 must be a 64-character lowercase hexadecimal SHA-256"),
        "{stderr}"
    );
}
