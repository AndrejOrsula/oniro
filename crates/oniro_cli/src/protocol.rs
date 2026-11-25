//! Versioned JSON result for the `oniro --json` CLI wire.
//!
//! Human mode keeps its pinned stdout bytes (`crates/oniro_cli/tests/human_stdout_stability.rs`);
//! JSON mode replaces those lines with one JSON object and newline on stdout. Tracing remains on
//! stderr.
//!
//! # Envelope
//!
//! Each parsed operation across all five subcommands emits six keys. `result` and `error` are
//! always present; exactly one is non-null:
//!
//! ```json
//! {
//!   "schema_version": 1,
//!   "kind": "run",
//!   "status": "ok",
//!   "working_directory": "/project/experiments",
//!   "result": { "...": "kind-specific payload" },
//!   "error": null
//! }
//! ```
//!
//! * `schema_version`: integer, currently [`SCHEMA_VERSION`]. Refuse unknown versions.
//! * `kind`: `"run"`, `"eval"`, `"policy_export"`, `"default_config"` or `"estimate"`; selects the
//!   result shape and remains present on errors.
//! * `status`: `"ok"` or `"error"`; the success discriminator.
//! * `working_directory`: absolute process working directory, or `null` if its path is not UTF-8.
//! * `result`: operation payload on success; `null` on error.
//! * `error`: `{"message":"..."}` on error; `null` on success. The `Display` message is human
//!   diagnostic text, not a machine field; branch on `status`.
//!
//! # Results
//!
//! Each result uses the library's names:
//!
//! * `run`: the [`RunResult`] keys `run_dir`, `config_path`, `metrics_path`, `run_metadata_path`,
//!   `checkpoint_set_dir`, `checkpoint_file_paths` and `steps`.
//! * `eval`: the evaluated `run_dir` beside the [`EvalReport`] keys.
//! * `policy_export`: `manifest_path` and `weights_path`.
//! * `default_config`: `config_toml`, the document the human channel prints.
//! * `estimate`: the [`ResourceEstimate`] keys `replay_episodes`, `replay_bytes`,
//!   `lane_buffer_bytes` and `episodic_data_bytes`. They are `null` together when the resolved cell
//!   keeps no episodic replay.
//!
//! # Version rule
//!
//! Version 1 permits added keys; consumers must ignore unknown keys. Removing or renaming a key,
//! or changing an existing key's meaning or JSON type, requires a version bump.
//!
//! # Path semantics
//!
//! All envelope paths are absolute. Relative paths (including default `[run] root = "runs"`) are
//! joined to the process working directory; absolute paths pass through. Paths are not
//! canonicalized, so symlinks and input `.`/`..` components remain. `working_directory` reports
//! the prefix used; on Unix, `getcwd` supplies a prefix without symlink components.
//!
//! `--config`, `--resume`, `--run-dir` and `[run] root` keep their existing OS resolution against
//! the working directory; `--json` changes reporting only. Pass absolute inputs for cwd-independent
//! resolution.
//!
//! # Exit codes
//!
//! * `0`: `status = "ok"`; `--help` and `--version` also exit 0 without an envelope.
//! * `1`: `status = "error"`; operation failed, as in human mode.
//! * `2`: clap rejected arguments; no envelope, empty stdout, diagnostics on stderr.
//!
//! Parse stdout first. Missing envelopes and unknown versions are protocol failures at any exit
//! code; otherwise use `status`. Other missing-envelope cases include a panic before serialization
//! and an unreadable working directory (human-path exit 1, stderr, empty stdout).
//!
//! # Values
//!
//! Numeric fields are JSON numbers except the four nullable estimate fields. Result paths are
//! strings. The library refuses non-finite metrics, so none reaches an envelope. A non-UTF-8
//! result path (possible on Unix) produces an error envelope, since JSON cannot represent it as a
//! string. `working_directory` is nullable so a non-UTF-8 cwd can still be reported as an error.

use oniro::policy_export::ExportedPolicy;
use oniro::{EvalReport, ResourceEstimate, RunResult};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// The version this build emits. See the module docs for what does and does not bump it.
pub const SCHEMA_VERSION: u32 = 1;

/// Which operation produced the envelope; selects the shape of `result`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Kind {
    Run,
    Eval,
    PolicyExport,
    DefaultConfig,
    Estimate,
}

/// The success discriminator a consumer branches on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Status {
    Ok,
    Error,
}

#[derive(Debug, Serialize)]
pub struct Envelope {
    schema_version: u32,
    kind: Kind,
    status: Status,
    working_directory: Option<String>,
    result: Option<Payload>,
    error: Option<ErrorBody>,
}

/// Untagged because `kind` already names the shape; a consumer selects on `kind`, not on
/// structural guessing.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Payload {
    Run(RunPayload),
    Eval(EvalPayload),
    PolicyExport(PolicyExportPayload),
    DefaultConfig(DefaultConfigPayload),
    Estimate(ResourceEstimate),
}

/// `kind = "policy_export"`. Both exported artifact paths are absolute.
#[derive(Debug, Serialize)]
struct PolicyExportPayload {
    manifest_path: PathBuf,
    weights_path: PathBuf,
}

/// `kind = "run"`: the [`RunResult`] keys, with every path absolute.
#[derive(Debug, Serialize)]
struct RunPayload {
    run_dir: PathBuf,
    config_path: PathBuf,
    metrics_path: PathBuf,
    run_metadata_path: PathBuf,
    checkpoint_set_dir: PathBuf,
    checkpoint_file_paths: Vec<PathBuf>,
    steps: u64,
}

/// `kind = "eval"`. `run_dir` is the evaluated directory, absolutized, so a report identifies
/// itself without the consumer having to remember which invocation it belongs to.
#[derive(Debug, Serialize)]
struct EvalPayload {
    run_dir: PathBuf,
    #[serde(flatten)]
    report: EvalReport,
}

/// `kind = "default_config"`. The whole TOML document as one string, byte-identical to what the
/// human channel prints.
#[derive(Debug, Serialize)]
struct DefaultConfigPayload {
    config_toml: String,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    message: String,
}

/// The protocol's absolutization rule, in one place: join relative paths onto the working
/// directory, pass absolute ones through. `Path::join` already has exactly these semantics.
/// Nothing is canonicalized — see the module docs.
#[must_use]
fn absolute(working_directory: &Path, path: &Path) -> PathBuf {
    working_directory.join(path)
}

/// The rendered machine-protocol response and the status it carries.
pub(crate) struct EnvelopeLine {
    /// The complete newline-terminated JSON response.
    pub(crate) line: String,
    /// The status encoded in the response and used to select the process exit code.
    pub(crate) status: Status,
}

impl Envelope {
    fn new(working_directory: &Path, kind: Kind, payload: Payload) -> Self {
        let Some(working_directory) = working_directory.to_str() else {
            return Self::representation_error(None, kind);
        };
        Self {
            schema_version: SCHEMA_VERSION,
            kind,
            status: Status::Ok,
            working_directory: Some(working_directory.to_string()),
            result: Some(payload),
            error: None,
        }
    }

    pub fn run(working_directory: &Path, result: &RunResult) -> Self {
        Self::new(
            working_directory,
            Kind::Run,
            Payload::Run(RunPayload {
                run_dir: absolute(working_directory, result.run_dir()),
                config_path: absolute(working_directory, result.config_path()),
                metrics_path: absolute(working_directory, result.metrics_path()),
                run_metadata_path: absolute(working_directory, result.run_metadata_path()),
                checkpoint_set_dir: absolute(working_directory, result.checkpoint_set_dir()),
                checkpoint_file_paths: result
                    .checkpoint_file_paths()
                    .iter()
                    .map(|path| absolute(working_directory, path))
                    .collect(),
                steps: result.steps(),
            }),
        )
    }

    pub fn estimate(working_directory: &Path, estimate: &ResourceEstimate) -> Self {
        Self::new(
            working_directory,
            Kind::Estimate,
            Payload::Estimate(*estimate),
        )
    }

    pub fn eval(working_directory: &Path, run_dir: &Path, report: EvalReport) -> Self {
        Self::new(
            working_directory,
            Kind::Eval,
            Payload::Eval(EvalPayload {
                run_dir: absolute(working_directory, run_dir),
                report,
            }),
        )
    }

    pub fn default_config(working_directory: &Path, config_toml: String) -> Self {
        Self::new(
            working_directory,
            Kind::DefaultConfig,
            Payload::DefaultConfig(DefaultConfigPayload { config_toml }),
        )
    }

    pub fn policy_export(working_directory: &Path, exported: &ExportedPolicy) -> Self {
        Self::new(
            working_directory,
            Kind::PolicyExport,
            Payload::PolicyExport(PolicyExportPayload {
                manifest_path: absolute(working_directory, exported.manifest_path()),
                weights_path: absolute(working_directory, exported.weights_path()),
            }),
        )
    }

    pub fn error(working_directory: &Path, kind: Kind, message: String) -> Self {
        let Some(working_directory) = working_directory.to_str() else {
            return Self::representation_error(None, kind);
        };
        Self {
            schema_version: SCHEMA_VERSION,
            kind,
            status: Status::Error,
            working_directory: Some(working_directory.to_string()),
            result: None,
            error: Some(ErrorBody { message }),
        }
    }

    fn representation_error(working_directory: Option<String>, kind: Kind) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            kind,
            status: Status::Error,
            working_directory,
            result: None,
            error: Some(ErrorBody {
                message: "the result is not representable as JSON".to_string(),
            }),
        }
    }

    /// Render the single newline-terminated stdout line, together with the status a consumer will
    /// actually read on it.
    ///
    /// The returned status is not always the one the caller built. Serialization has one real
    /// failure mode on this wire: a result path that is not valid UTF-8 (legal on Unix) cannot be
    /// a JSON string. Emitting a truncated or invalid document would be worse than failing, so such
    /// an envelope DEGRADES to an error envelope and the caller exits 1. The final fixed fallback
    /// below contains no user-controlled value and cannot encounter the original serialization
    /// failure. (The library refuses non-finite metrics before they reach an envelope, because
    /// `serde_json` would write `null` rather than fail.)
    #[must_use]
    pub fn into_line(self) -> EnvelopeLine {
        let kind = self.kind;
        let status = self.status;
        match serde_json::to_string(&self) {
            Ok(json) => EnvelopeLine {
                line: format!("{json}\n"),
                status,
            },
            Err(error) => {
                let mut degraded = Self::representation_error(self.working_directory, kind);
                degraded.error = Some(ErrorBody {
                    message: format!("the result is not representable as JSON: {error}"),
                });
                if let Ok(json) = serde_json::to_string(&degraded) {
                    EnvelopeLine {
                        line: format!("{json}\n"),
                        status: Status::Error,
                    }
                } else {
                    let kind = match kind {
                        Kind::Run => "run",
                        Kind::Eval => "eval",
                        Kind::PolicyExport => "policy_export",
                        Kind::DefaultConfig => "default_config",
                        Kind::Estimate => "estimate",
                    };
                    EnvelopeLine {
                        line: format!(
                            "{{\"schema_version\":{SCHEMA_VERSION},\"kind\":\"{kind}\",\"status\":\"error\",\"working_directory\":null,\"result\":null,\"error\":{{\"message\":\"the result is not representable as JSON\"}}}}\n"
                        ),
                        status: Status::Error,
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::ffi::OsStr;

    #[must_use]
    fn parse(line: &str) -> serde_json::Value {
        assert!(line.ends_with('\n'), "the line must be newline-terminated");
        assert_eq!(line.lines().count(), 1, "the mode emits exactly one line");
        serde_json::from_str(line.trim_end()).expect("test fixture operation succeeds")
    }

    #[must_use]
    fn default_config_envelope() -> Envelope {
        Envelope::default_config(Path::new("/work"), "[run]\n".to_string())
    }

    #[test]
    fn relative_paths_are_joined_onto_the_working_directory() {
        assert_eq!(
            absolute(Path::new("/work"), Path::new("runs/a-b")),
            PathBuf::from("/work/runs/a-b")
        );
    }

    #[test]
    fn absolute_paths_pass_through_untouched() {
        assert_eq!(
            absolute(Path::new("/work"), Path::new("/elsewhere/runs/a-b")),
            PathBuf::from("/elsewhere/runs/a-b")
        );
    }

    /// Canonicalization is deliberately NOT part of the rule: a `..` the caller wrote survives,
    /// because the protocol reports the path this process used.
    #[test]
    fn absolutization_does_not_canonicalize() {
        assert_eq!(
            absolute(Path::new("/work"), Path::new("../runs/a-b")),
            PathBuf::from("/work/../runs/a-b")
        );
    }

    #[test]
    fn an_ok_envelope_carries_a_result_and_a_null_error() {
        let EnvelopeLine { line, status } = default_config_envelope().into_line();
        assert_eq!(status, Status::Ok);
        let value = parse(&line);
        assert_eq!(value["schema_version"], SCHEMA_VERSION);
        assert_eq!(value["kind"], "default_config");
        assert_eq!(value["status"], "ok");
        assert_eq!(value["working_directory"], "/work");
        assert!(value["error"].is_null());
        assert_eq!(
            value["result"],
            serde_json::json!({ "config_toml": "[run]\n" })
        );
    }

    #[test]
    fn an_error_envelope_names_the_kind_and_nulls_the_result() {
        let EnvelopeLine { line, status } =
            Envelope::error(Path::new("/work"), Kind::Run, "boom".to_string()).into_line();
        assert_eq!(status, Status::Error);
        let value = parse(&line);
        assert_eq!(value["kind"], "run");
        assert_eq!(value["status"], "error");
        assert!(value["result"].is_null());
        assert_eq!(value["error"]["message"], "boom");
    }

    /// Both keys exist on every envelope, so a consumer never has to test for key PRESENCE.
    #[test]
    fn result_and_error_keys_are_always_present() {
        for envelope in [
            default_config_envelope(),
            Envelope::error(Path::new("/work"), Kind::Eval, "boom".to_string()),
        ] {
            let value = parse(&envelope.into_line().line);
            let object = value.as_object().expect("the value is an object");
            let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                vec![
                    "error",
                    "kind",
                    "result",
                    "schema_version",
                    "status",
                    "working_directory"
                ]
            );
        }
    }

    #[test]
    fn an_estimate_envelope_carries_the_four_estimate_keys() {
        let estimate = oniro::estimate_resources(&oniro::RunConfig::default())
            .expect("estimate_resources succeeds");
        let EnvelopeLine { line, status } =
            Envelope::estimate(Path::new("/work"), &estimate).into_line();
        assert_eq!(status, Status::Ok);
        let value = parse(&line);
        assert_eq!(value["kind"], "estimate");
        assert_eq!(
            value["result"],
            serde_json::json!({
                "replay_episodes": null,
                "replay_bytes": null,
                "lane_buffer_bytes": null,
                "episodic_data_bytes": null,
            })
        );
    }

    /// The value version 1 cannot carry: a path that is not valid UTF-8. `serde_json` fails on
    /// it, and the envelope degrades rather than emitting a partial document.
    #[cfg(unix)]
    #[test]
    fn a_non_utf8_path_degrades_to_an_error_envelope() {
        use std::os::unix::ffi::OsStrExt;

        let invalid = PathBuf::from(OsStr::from_bytes(b"/work/runs/\xff"));
        let envelope = Envelope::new(
            Path::new("/work"),
            Kind::Run,
            Payload::Run(RunPayload {
                run_dir: invalid.clone(),
                config_path: invalid.clone(),
                metrics_path: invalid.clone(),
                run_metadata_path: invalid.clone(),
                checkpoint_set_dir: invalid.clone(),
                checkpoint_file_paths: vec![invalid],
                steps: 1,
            }),
        );

        let EnvelopeLine { line, status } = envelope.into_line();
        assert_eq!(status, Status::Error);
        let value = parse(&line);
        assert_eq!(value["kind"], "run");
        assert_eq!(value["status"], "error");
        assert!(value["result"].is_null());
        assert!(
            value["error"]["message"]
                .as_str()
                .expect("the value is a string")
                .contains("not representable as JSON")
        );
    }
}
