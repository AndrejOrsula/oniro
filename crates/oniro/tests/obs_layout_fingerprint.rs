//! The persisted observation-layout fingerprint (`docs/api_policy.md`, "Observation-layout
//! fingerprint"): a new run records it, and resume, evaluation and policy export refuse a
//! fingerprint that differs from the current environment's layout or is missing.
#![cfg(feature = "gymnasium")]

use oniro::policy_export;
use oniro::policy_export::ExportOptions;
use std::fs;
use std::path::Path;

/// SHA-256 of `{"schema_version":1,"components":[{"kind":"state","dim":4}]}`, CartPole's layout.
const CARTPOLE_LAYOUT_FINGERPRINT: &str =
    "sha256:42924e8a5e3e3ffc035ff46514281c1abbbb64242cb814c900602ad8be9c12b6";
/// The same encoding for a five-wide state: a layout CartPole does not have.
const OTHER_LAYOUT_CANONICAL: &str =
    r#"{"schema_version":1,"components":[{"kind":"state","dim":5}]}"#;

#[must_use]
fn tiny_config(root: &Path, slug: &str) -> oniro::RunConfig {
    let mut config = oniro::RunConfig::default()
        .with_run_root(root)
        .with_slug(slug)
        .with_steps(1)
        .with_tier(oniro::Tier::Cpu);
    config.train.episodes_per_update = 1;
    config.train.max_episode_steps = 4;
    config
}

#[must_use]
fn lower_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

#[must_use]
fn sha256_prefixed(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};

    format!("sha256:{}", lower_hex(&Sha256::digest(bytes)))
}

#[must_use]
fn read_json(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&fs::read(path).expect("read test JSON")).expect("parse test JSON")
}

fn write_json(path: &Path, value: &serde_json::Value) {
    fs::write(
        path,
        serde_json::to_vec_pretty(value).expect("encode test JSON"),
    )
    .expect("write test JSON");
}

/// Rewrite `meta.json` and reseal its manifest digest, so only the layout check can refuse it.
fn reseal_meta(
    run_dir: &Path,
    change: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>),
) {
    let meta_path = run_dir.join("checkpoints/meta.json");
    let mut meta = read_json(&meta_path);
    change(meta.as_object_mut().expect("meta.json is an object"));
    write_json(&meta_path, &meta);
    let digest = sha256_prefixed(&fs::read(&meta_path).expect("read resealed meta.json"));
    let manifest_path = run_dir.join("checkpoints/manifest.json");
    let mut manifest = read_json(&manifest_path);
    manifest["file_sha256"]["meta.json"] = digest.into();
    write_json(&manifest_path, &manifest);
}

/// `recorded` is the fingerprint `meta.json` holds, or `None` when the key is missing.
fn assert_layout_refusal(operation: &str, error: &oniro::OniroError, recorded: Option<&str>) {
    assert!(
        matches!(error, oniro::OniroError::ArtifactCompatibility(_)),
        "{operation}: {error:?}"
    );
    let message = error.to_string();
    let (problem, recorded) =
        recorded.map_or(("missing", "none"), |recorded| ("mismatch", recorded));
    assert!(
        message.contains(&format!(
            "observation layout fingerprint {problem} for env \"cartpole\""
        )) && message.contains(&format!("meta.json records {recorded}"))
            && message.contains(&format!(
                "the current layout is {{\"schema_version\":1,\"components\":[{{\"kind\":\"state\",\"dim\":4}}]}} ({CARTPOLE_LAYOUT_FINGERPRINT})"
            )),
        "{operation}: {message}"
    );
}

/// One test, because every managed entry point holds the process-wide runtime lease.
#[test]
fn layout_fingerprint_is_recorded_and_enforced() {
    let tmp = tempfile::tempdir().expect("temporary run root");
    let run_dir = oniro::run_training(&tiny_config(tmp.path(), "ancestor"))
        .expect("tiny CPU run")
        .run_dir()
        .to_path_buf();

    // A new run records the env-derived layout.
    let meta = read_json(&run_dir.join("checkpoints/meta.json"));
    assert_eq!(meta["obs_layout_fingerprint"], CARTPOLE_LAYOUT_FINGERPRINT);
    assert_eq!(
        CARTPOLE_LAYOUT_FINGERPRINT,
        sha256_prefixed(br#"{"schema_version":1,"components":[{"kind":"state","dim":4}]}"#)
    );

    // Matching fingerprint: every reader accepts it.
    oniro::evaluate_run(&run_dir, 1).expect("matching layout evaluates");
    policy_export::export_policy(
        &run_dir,
        tmp.path().join("export-match"),
        ExportOptions::default(),
    )
    .expect("matching layout exports");
    let resumed = oniro::run_training_resume(&tiny_config(tmp.path(), "resumed-match"), &run_dir)
        .expect("matching layout resumes");
    let resumed_meta = read_json(&resumed.run_dir().join("checkpoints/meta.json"));
    assert_eq!(
        resumed_meta["obs_layout_fingerprint"], CARTPOLE_LAYOUT_FINGERPRINT,
        "the resumed run records the current layout"
    );

    // A different recorded layout: resume, evaluation and export all refuse before loading.
    let other = sha256_prefixed(OTHER_LAYOUT_CANONICAL.as_bytes());
    reseal_meta(&run_dir, |meta| {
        meta.insert("obs_layout_fingerprint".to_string(), other.clone().into());
    });
    let error = oniro::evaluate_run(&run_dir, 1).expect_err("mismatched layout evaluation");
    assert_layout_refusal("evaluate_run", &error, Some(&other));
    let export_dir = tmp.path().join("export-mismatch");
    let error = policy_export::export_policy(&run_dir, &export_dir, ExportOptions::default())
        .expect_err("mismatched layout export");
    assert_layout_refusal("export_policy", &error, Some(&other));
    assert!(!export_dir.exists(), "a refused export writes nothing");
    let error = oniro::run_training_resume(&tiny_config(tmp.path(), "resumed-mismatch"), &run_dir)
        .expect_err("mismatched layout resume");
    assert_layout_refusal("run_training_resume", &error, Some(&other));
    assert!(
        fs::read_dir(tmp.path())
            .expect("list run root")
            .filter_map(Result::ok)
            .all(|entry| !entry
                .file_name()
                .to_string_lossy()
                .ends_with("resumed-mismatch")),
        "a refused resume claims no run directory"
    );

    // No recorded fingerprint for a run that has a layout: every reader refuses it too.
    reseal_meta(&run_dir, |meta| {
        meta.remove("obs_layout_fingerprint");
    });
    let error = oniro::evaluate_run(&run_dir, 1).expect_err("missing layout evaluation");
    assert_layout_refusal("evaluate_run", &error, None);
    let error = policy_export::export_policy(
        &run_dir,
        tmp.path().join("export-absent"),
        ExportOptions::default(),
    )
    .expect_err("missing layout export");
    assert_layout_refusal("export_policy", &error, None);
    let error = oniro::run_training_resume(&tiny_config(tmp.path(), "resumed-absent"), &run_dir)
        .expect_err("missing layout resume");
    assert_layout_refusal("run_training_resume", &error, None);
}
