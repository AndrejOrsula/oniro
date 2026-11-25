//! Artifact-path API regression.
//!
//! `RunResult` names each artifact exactly: the run metadata (`run_metadata_path`), the committed
//! checkpoint set (`checkpoint_set_dir`) and the trainer-reported checkpoint files
//! (`checkpoint_file_paths`). Its serialized form uses the same names.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use std::path::PathBuf;

use oniro::{RunConfig, RunMeta, RunResult, Tier};
use std::fs;

/// Training holds the process-wide runtime lease. Serialize `run_training` calls to avoid `Busy`,
/// as in `tests/cli_path_golden.rs`.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

/// Small REINFORCE/CartPole run using the `RunConfig` defaults; checks artifact paths, not learning.
#[must_use]
fn tiny_run(slug: &str) -> (tempfile::TempDir, RunResult) {
    let tmp = tempfile::tempdir().expect("test fixture operation succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug(slug.to_string())
        .with_timestamp("2000-01-11T00-00-00Z".to_string())
        .with_steps(1)
        .with_tier(Tier::Cpu);
    config.run.seed = 7;
    config.train.hidden = 8;
    config.train.episodes_per_update = 1;
    config.train.max_episode_steps = 10;
    let result = {
        let _guard = TRAIN_GUARD.lock();
        oniro::run_training(&config).expect("test fixture operation succeeds")
    };
    (tmp, result)
}

#[must_use]
fn committed_meta(result: &RunResult) -> RunMeta {
    serde_json::from_str(
        &fs::read_to_string(result.run_metadata_path()).expect("test fixture operation succeeds"),
    )
    .expect("test fixture operation succeeds")
}

/// Acceptance test: each accessor identifies its artifact EXACTLY — the metadata
/// file, the committed set directory, and the trainer-reported checkpoint (weight/state) files —
/// and the three are distinct, mutually consistent views of one committed generation.
#[test]
fn accessors_identify_metadata_set_and_weight_paths_exactly() {
    let (_tmp, result) = tiny_run("artifact_paths_exact");

    // Metadata: exactly `checkpoints/meta.json`, and it IS run metadata (parses as `RunMeta`).
    assert_eq!(
        result.run_metadata_path(),
        result.run_dir().join("checkpoints").join("meta.json"),
        "run_metadata_path must identify the committed generation's meta.json exactly"
    );
    assert!(result.run_metadata_path().is_file());
    let meta = committed_meta(&result);

    // Set: exactly the committed `checkpoints/` directory, the parent of the metadata file.
    assert_eq!(
        result.checkpoint_set_dir(),
        result.run_dir().join("checkpoints"),
        "checkpoint_set_dir must identify the committed checkpoint-set directory exactly"
    );
    assert!(result.checkpoint_set_dir().is_dir());
    assert_eq!(
        result.run_metadata_path().parent(),
        Some(result.checkpoint_set_dir()),
        "the metadata file lives inside the checkpoint set"
    );
    assert_ne!(
        result.run_metadata_path(),
        result.checkpoint_set_dir(),
        "metadata and set accessors must be distinct artifacts"
    );

    // Weights/trainer state: exactly the trainer-reported `RunMeta::checkpoints` ledger resolved
    // inside the set, in ledger order — never the metadata or manifest files themselves.
    let expected: Vec<PathBuf> = meta
        .checkpoints
        .iter()
        .map(|file| result.checkpoint_set_dir().join(file))
        .collect();
    assert_eq!(
        result.checkpoint_file_paths(),
        expected.as_slice(),
        "checkpoint_file_paths must be the meta.json checkpoint ledger resolved in the set"
    );
    assert!(
        !result.checkpoint_file_paths().is_empty(),
        "a committed run reports at least one checkpoint file"
    );
    for path in result.checkpoint_file_paths() {
        assert!(
            path.is_file(),
            "reported checkpoint file must exist: {path:?}"
        );
        assert_eq!(
            path.parent(),
            Some(result.checkpoint_set_dir()),
            "every checkpoint file lives directly inside the set"
        );
        let name = path
            .file_name()
            .expect("file_name succeeds")
            .to_string_lossy();
        assert!(
            name != "meta.json" && name != "manifest.json",
            "checkpoint_file_paths must never report the set's own metadata/manifest: {name}"
        );
    }
    assert!(
        result
            .checkpoint_file_paths()
            .iter()
            .any(|path| path.extension().is_some_and(|ext| ext == "safetensors")),
        "the default REINFORCE run reports a real weight artifact among its checkpoint files"
    );
}

/// The serialized result carries every accessor under its own name, so the CLI and Python see
/// the same keys.
#[test]
fn run_result_serializes_every_accessor_under_its_name() {
    let (_tmp, result) = tiny_run("artifact_paths_wire");
    let json = serde_json::to_value(&result).expect("to_value succeeds");
    let object = json.as_object().expect("the value is an object");
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "checkpoint_file_paths",
            "checkpoint_set_dir",
            "config_path",
            "metrics_path",
            "run_dir",
            "run_metadata_path",
            "steps"
        ]
    );
    assert_eq!(
        object
            .get("run_metadata_path")
            .expect("the entry is present"),
        &serde_json::json!(result.run_metadata_path())
    );
    assert_eq!(
        object
            .get("checkpoint_set_dir")
            .expect("the entry is present"),
        &serde_json::json!(result.checkpoint_set_dir())
    );
    assert_eq!(
        object
            .get("checkpoint_file_paths")
            .expect("the entry is present"),
        &serde_json::json!(result.checkpoint_file_paths())
    );
}
