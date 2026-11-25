use super::{
    ArtifactDirectory, MAX_MANIFEST_BYTES, MAX_RUN_CONFIG_BYTES, MAX_RUN_DIR_SIBLINGS,
    MAX_RUN_META_BYTES, MetricsJsonlObserver, RunArtifacts, RunClaim, WriteDirectory,
};
use crate::run_metadata::{ArtifactManifest, AtomicWritePoint, EvaluationSpec, RunIdentity};
use crate::toolkit::checkpoint;
use crate::{MetricEvent, RunEvent, RunObserver, run_metadata};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs as unix_fs;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::Command;
#[cfg(unix)]
use std::sync::mpsc;
#[cfg(unix)]
use std::time::Duration;
use std::{fs, slice, str, thread};

thread_local! {
    /// Checkpoint-file hash passes on this thread (`digest_checkpoint_file` calls).
    pub(super) static CHECKPOINT_DIGEST_PASSES: Cell<usize> =
        const { Cell::new(0) };
}

// Path-taking fixture adapters bind existing test directories. Production claim/commit/cleanup
// calls above receive retained capabilities and never use these adapters.
fn claim_run_dir(base: &Path) -> crate::Result<PathBuf> {
    super::claim_run_dir(base).map(|(path, _)| path)
}

fn release_claim_if_empty(run: &Path, _checkpoints: &Path, _metrics: &Path) {
    super::release_claim_if_empty(
        WriteDirectory::open(run, "fixture run").expect("WriteDirectory::open succeeds"),
    );
}

fn bind_manifest_files(
    path: &Path,
    manifest: &ArtifactManifest,
) -> crate::Result<ArtifactManifest> {
    super::bind_manifest_files(
        &ArtifactDirectory::open(path, "fixture generation")?,
        manifest,
    )
}

#[cfg(unix)]
#[test]
fn first_metrics_write_refuses_a_symlinked_parent_without_touching_its_target() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let external = dir.path().join("external");
    fs::create_dir(&external).expect("create_dir succeeds");
    let external_target = external.join("metrics.jsonl");
    fs::write(&external_target, b"external-original\n").expect("write succeeds");
    let linked_run = dir.path().join("claimed-run");
    unix_fs::symlink(&external, &linked_run).expect("symlink succeeds");

    let error = MetricsJsonlObserver::for_path(linked_run.join("metrics.jsonl"))
        .err()
        .expect("observer binding must refuse an initial run-directory symlink");

    assert!(error.to_string().contains("symlink"), "{error}");
    assert_eq!(
        fs::read(&external_target).expect("read succeeds"),
        b"external-original\n",
        "a refused metrics write must not truncate the symlink target"
    );
}

#[cfg(unix)]
#[test]
fn claimed_config_uses_opened_authority_before_setup_writes() {
    for symlink in [false, true] {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let config = crate::RunConfig::default()
            .with_tier(crate::Tier::Cpu)
            .with_run_root(tmp.path());
        let run = config.run_dir();
        let original = tmp.path().join("original");
        let external = tmp.path().join("external");
        fs::create_dir_all(external.join(".checkpoints-staging")).expect("create_dir_all succeeds");
        fs::write(external.join("config.toml"), b"external config").expect("write succeeds");
        let artifacts = RunArtifacts::claim_inner(&config, || {
            // The caller's setup precondition ends after both directory handles are held.
            fs::rename(&run, &original).expect("rename succeeds");
            if symlink {
                unix_fs::symlink(&external, &run).expect("symlink succeeds");
            } else {
                fs::rename(&external, &run).expect("rename succeeds");
            }
            Ok(())
        })
        .expect("RunArtifacts::claim_inner succeeds");
        assert_eq!(
            fs::read_to_string(original.join("config.toml")).expect("read_to_string succeeds"),
            config.to_toml_string().expect("to_toml_string succeeds")
        );
        assert_eq!(
            fs::read(run.join("config.toml")).expect("read succeeds"),
            b"external config"
        );
        drop(artifacts);
        assert_eq!(
            fs::read(run.join("config.toml")).expect("read succeeds"),
            b"external config"
        );
        assert!(run.join(".checkpoints-staging").is_dir());
    }
}

#[cfg(unix)]
#[must_use]
fn replace_claimed_run(artifacts: &RunArtifacts, root: &Path) -> PathBuf {
    let original = root.join("original-run");
    fs::rename(artifacts.run_dir(), &original).expect("rename succeeds");
    fs::create_dir_all(artifacts.checkpoint_dir()).expect("create_dir_all succeeds");
    fs::write(artifacts.run_dir().join("sentinel"), b"external run").expect("write succeeds");
    fs::write(
        artifacts.checkpoint_dir().join("sentinel"),
        b"external staging",
    )
    .expect("write succeeds");
    original
}

#[cfg(unix)]
#[test]
fn claimed_metrics_use_the_original_run_after_replacement() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    let original = replace_claimed_run(&artifacts, tmp.path());
    // Construct the observer AFTER replacement; it must inherit claim-time authority.
    let mut observer = artifacts.metrics_observer();
    let event = MetricEvent::new(1, "fixture", "value").with_value("value", 2.0);
    observer.append(&event).expect("append succeeds");
    observer
        .replace(slice::from_ref(&event))
        .expect("replace succeeds");
    assert!(original.join("metrics.jsonl").is_file());
    assert!(!artifacts.run_dir().join("metrics.jsonl").exists());
    assert_eq!(
        fs::read(artifacts.run_dir().join("sentinel")).expect("read succeeds"),
        b"external run"
    );
}

#[cfg(unix)]
#[test]
fn claimed_generation_commits_in_the_original_run_after_replacement() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let mut artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    fs::write(
        artifacts.checkpoint_dir().join("policy.safetensors"),
        b"owned weights",
    )
    .expect("write succeeds");
    let original = replace_claimed_run(&artifacts, tmp.path());
    // A replacement with matching names must never be re-sealed and published.
    fs::write(
        artifacts.checkpoint_dir().join("policy.safetensors"),
        b"external weights",
    )
    .expect("write succeeds");
    artifacts
        .commit_checkpoint(
            &meta(vec!["policy.safetensors".into()]),
            &manifest(vec!["meta.json".into(), "policy.safetensors".into()]),
        )
        .expect("commit_checkpoint succeeds");
    assert_eq!(
        fs::read(original.join("checkpoints/policy.safetensors")).expect("read succeeds"),
        b"owned weights"
    );
    assert!(!artifacts.run_dir().join("checkpoints").exists());
    assert_eq!(
        fs::read(
            artifacts
                .run_dir()
                .join(".checkpoints-staging/policy.safetensors")
        )
        .expect("read succeeds"),
        b"external weights"
    );
    let verified = RunArtifacts::at(original)
        .verify(None)
        .expect("verify succeeds");
    assert_eq!(verified.meta, meta(vec!["policy.safetensors".into()]));
}

#[cfg(unix)]
#[test]
fn claimed_rollback_preserves_replacement_run_and_staging() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let mut artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    fs::write(artifacts.checkpoint_dir().join("partial"), b"owned partial")
        .expect("write succeeds");
    let original = replace_claimed_run(&artifacts, tmp.path());
    artifacts.release_if_empty();
    assert_eq!(
        fs::read(artifacts.run_dir().join("sentinel")).expect("read succeeds"),
        b"external run"
    );
    assert_eq!(
        fs::read(artifacts.run_dir().join(".checkpoints-staging/sentinel")).expect("read succeeds"),
        b"external staging"
    );
    assert!(!original.join(".checkpoints-staging/partial").exists());
}

#[must_use]
fn meta(checkpoints: Vec<String>) -> crate::RunMeta {
    crate::RunMeta {
        schema_version: crate::RunMeta::SCHEMA_VERSION,
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        resumed_from: None,
        final_metric: 1.0,
        checkpoints,
        resolved_tier: crate::Tier::Cpu,
        normalize_obs: false,
        normalize_reward: false,
        normalize_epsilon: 1e-8,
        artifact_manifest_schema: Some(ArtifactManifest::SCHEMA_VERSION),
        obs_layout_fingerprint: None,
    }
}

/// A diverged run must FAIL to persist rather than leave an unloadable directory behind.
///
/// Non-finite `f64` values serialize to JSON as `null`, which cannot deserialize back into
/// `f64` on a subsequent resume or eval. The refusal ensures a diverged run fails immediately
/// rather than persisting an unreadable completion marker (`meta.json`).
///
/// The final assertions pin JSON's `null` encoding and its refusal to deserialize as `f64`.
#[test]
fn a_non_finite_final_metric_is_refused_instead_of_persisted_as_json_null() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut poisoned = meta(vec!["state.safetensors".to_string()]);
        poisoned.final_metric = bad;
        let path = tmp.path().join(format!("meta-{bad}.json"));

        let error = super::save_meta(&poisoned, &path)
            .expect_err("a non-finite final_metric must not reach the disk");
        assert!(
            matches!(error, crate::OniroError::ArtifactCompatibility(ref message)
                    if message.contains("final_metric must be finite")),
            "the refusal must name the field and the divergence, got: {error}"
        );
        assert!(
            !path.exists(),
            "a refused metadata write must leave NO completion marker behind, \
                 or the run still looks complete"
        );
    }

    // Not over-refusing: the ordinary finite case still writes.
    let good = meta(vec!["state.safetensors".to_string()]);
    let path = tmp.path().join("meta-good.json");
    super::save_meta(&good, &path).expect("a finite final_metric must still persist");
    assert!(path.is_file(), "the finite case must still write meta.json");

    // Non-finite values encode as `null`, which `RunMeta::from_slice` refuses to read as
    // `f64`; rejecting them before writing keeps the error at the source of divergence.
    let mut poisoned = meta(vec!["state.safetensors".to_string()]);
    poisoned.final_metric = f64::NAN;
    let json = serde_json::to_vec_pretty(&poisoned).expect("serialisation itself succeeds");
    assert!(
        String::from_utf8_lossy(&json).contains("\"final_metric\": null"),
        "a non-finite metric serialises to JSON null — the premise of this whole guard"
    );
    crate::RunMeta::from_slice(&json)
        .expect_err("and JSON null does not deserialize back into f64");
}

#[must_use]
fn manifest(files: Vec<String>) -> ArtifactManifest {
    let config = crate::RunConfig::default().with_tier(crate::Tier::Cpu);
    let identity = RunIdentity::from_config(&config, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    let evaluation = EvaluationSpec::from_config(&config, crate::Tier::Cpu)
        .expect("EvaluationSpec::from_config succeeds");
    ArtifactManifest::try_new(identity, evaluation, 1, files)
        .expect("ArtifactManifest::try_new succeeds")
}

#[must_use]
fn digest(path: &Path, file: &str) -> String {
    let mut total_bytes = 0;
    super::digest_checkpoint_file(
        File::open(path).expect("File::open succeeds"),
        None,
        1,
        file,
        &mut total_bytes,
    )
    .expect("digest_checkpoint_file succeeds")
}

#[must_use]
fn atomic_write_points() -> [AtomicWritePoint; 5] {
    [
        AtomicWritePoint::Create,
        AtomicWritePoint::PartialWrite,
        AtomicWritePoint::Flush,
        AtomicWritePoint::FileSync,
        AtomicWritePoint::Rename,
    ]
}

#[cfg(unix)]
fn make_fifo(path: &Path) {
    let status = Command::new("mkfifo")
        .arg(path)
        .status()
        .expect("mkfifo must be available for the Unix artifact test");
    assert!(status.success(), "mkfifo failed for {}", path.display());
}

#[cfg(unix)]
fn assert_special_file_rejected_without_blocking(
    operation: impl FnOnce() -> crate::Result<()> + Send + 'static,
) {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let result = operation().map_err(|error| error.to_string());
        let _ = sender.send(result);
    });
    let error = receiver
        .recv_timeout(Duration::from_secs(2))
        .expect("opening a special artifact file blocked instead of failing closed")
        .expect_err("a special artifact file must be rejected");
    assert!(
        error.contains("not a regular file"),
        "special-file refusal must name the file type: {error}"
    );
}

fn seed_committed_generation(run_dir: &Path) {
    let checkpoint_dir = run_dir.join("checkpoints");
    fs::create_dir_all(&checkpoint_dir).expect("create_dir_all succeeds");
    let previous_meta = meta(vec!["policy.safetensors".to_string()]);
    let previous_manifest = manifest(vec![
        "meta.json".to_string(),
        "policy.safetensors".to_string(),
    ]);
    fs::write(
        checkpoint_dir.join("policy.safetensors"),
        b"previous-valid-policy",
    )
    .expect("write succeeds");
    fs::write(
        checkpoint_dir.join("meta.json"),
        serde_json::to_vec_pretty(&previous_meta).expect("to_vec_pretty succeeds"),
    )
    .expect("write succeeds");
    let previous_manifest = bind_manifest_files(&checkpoint_dir, &previous_manifest)
        .expect("bind_manifest_files succeeds");
    fs::write(
        checkpoint_dir.join(ArtifactManifest::FILE_NAME),
        serde_json::to_vec_pretty(&previous_manifest).expect("to_vec_pretty succeeds"),
    )
    .expect("write succeeds");
}

#[test]
fn checkpoint_directory_becomes_visible_only_as_a_complete_generation() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let mut artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    assert!(!artifacts.run_dir.join("checkpoints").exists());
    fs::write(
        artifacts.checkpoint_dir().join("policy.safetensors"),
        b"weights",
    )
    .expect("write succeeds");
    let meta = meta(vec!["policy.safetensors".to_string()]);
    let manifest = manifest(vec![
        "meta.json".to_string(),
        "policy.safetensors".to_string(),
    ]);
    artifacts
        .commit_checkpoint(&meta, &manifest)
        .expect("commit_checkpoint succeeds");

    assert!(artifacts.run_dir.join("checkpoints/meta.json").is_file());
    assert!(
        artifacts
            .run_dir
            .join("checkpoints/manifest.json")
            .is_file()
    );
    let persisted = artifacts
        .load_manifest()
        .expect("load_manifest succeeds")
        .expect("the inner value is present");
    let snapshot = artifacts
        .snapshot_manifest_files(&persisted)
        .expect("snapshot_manifest_files succeeds");
    fs::write(
        artifacts.run_dir.join("checkpoints/policy.safetensors"),
        b"changed-after-verification",
    )
    .expect("write succeeds");
    assert_eq!(
        fs::read(snapshot.checkpoint_dir().join("policy.safetensors")).expect("read succeeds"),
        b"weights",
        "backend loaders must read the verified private snapshot, not a mutable source path"
    );
    assert!(!artifacts.run_dir.join(".checkpoints-staging").exists());
}

#[test]
fn commit_hashes_each_required_file_once() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let mut artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    fs::write(
        artifacts.checkpoint_dir().join("policy.safetensors"),
        b"weights",
    )
    .expect("write succeeds");
    let required = vec!["meta.json".to_string(), "policy.safetensors".to_string()];
    let before = CHECKPOINT_DIGEST_PASSES.with(Cell::get);
    artifacts
        .commit_checkpoint(
            &meta(vec!["policy.safetensors".to_string()]),
            &manifest(required.clone()),
        )
        .expect("commit_checkpoint succeeds");
    let passes = CHECKPOINT_DIGEST_PASSES.with(Cell::get) - before;
    assert_eq!(passes, required.len(), "one hash pass per required file");
    let persisted = artifacts
        .load_manifest()
        .expect("load_manifest succeeds")
        .expect("the inner value is present");
    assert_eq!(persisted.file_sha256.len(), required.len());
    artifacts
        .snapshot_manifest_files(&persisted)
        .expect("snapshot_manifest_files succeeds");
}

#[test]
fn claim_syncs_the_parent_once_per_claimed_run_directory() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let base = tmp.path().join("runs").join("00000000T000000Z-sync");
    let claims = |syncs: &[String]| {
        syncs
            .iter()
            .filter(|label| *label == "run directory claim")
            .count()
    };
    run_metadata::DIRECTORY_SYNCS.with(|syncs| syncs.borrow_mut().clear());
    claim_run_dir(&base).expect("claim_run_dir succeeds");
    claim_run_dir(&base).expect("claim_run_dir succeeds");
    run_metadata::DIRECTORY_SYNCS.with(|syncs| {
        assert_eq!(claims(&syncs.borrow()), 2, "{:?}", syncs.borrow());
    });
}

/// The longest run directory name a new claim admits leaves room for every sibling suffix:
/// a rerun claims its `-2` directory, and the last sibling, `-1001`, fits too. A longer name
/// still validates, so an archived run that claimed one keeps evaluating, but a new claim
/// refuses it before creating `[run] root`.
#[test]
fn a_maximum_length_run_name_claims_every_sibling() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = |slug_bytes: usize| {
        crate::RunConfig::default()
            .with_tier(crate::Tier::Cpu)
            .with_run_root(tmp.path().join("runs"))
            .with_slug("x".repeat(slug_bytes))
    };
    let timestamp_bytes = crate::RunConfig::default().run.timestamp.len();
    let longest = 255 - "-1001".len() - timestamp_bytes - 1;
    let too_long = config(longest + 1);
    too_long.validate().expect("validate succeeds");
    let Err(error) = RunArtifacts::claim(&too_long) else {
        panic!("a name without room for a collision suffix was claimed");
    };
    assert!(
        matches!(&error, crate::OniroError::InvalidConfig(message) if message.contains("slug")),
        "{error:?}"
    );
    assert!(!tmp.path().join("runs").exists());
    let config = config(longest);
    config.validate().expect("validate succeeds");

    let base = config.run_dir();
    assert_eq!(
        base.file_name().expect("file_name succeeds").len(),
        255 - "-1001".len()
    );
    let sibling = |n: usize| {
        let mut name = base.file_name().expect("file_name succeeds").to_os_string();
        name.push(format!("-{n}"));
        base.with_file_name(name)
    };
    assert_eq!(claim_run_dir(&base).expect("claim_run_dir succeeds"), base);
    assert_eq!(
        claim_run_dir(&base).expect("claim_run_dir succeeds"),
        sibling(2)
    );
    for n in 3..=MAX_RUN_DIR_SIBLINGS {
        fs::create_dir(sibling(n)).expect("create_dir succeeds");
    }
    let last = claim_run_dir(&base).expect("claim_run_dir succeeds");
    assert_eq!(last, sibling(MAX_RUN_DIR_SIBLINGS + 1));
    assert_eq!(last.file_name().expect("file_name succeeds").len(), 255);
    let error = claim_run_dir(&base).expect_err("claim_run_dir is refused");
    assert!(
        matches!(&error, crate::OniroError::InvalidConfig(message) if message.contains("siblings all exist")),
        "{error:?}"
    );
}

/// Raw record loads and run verification cap a `.bpk` file at one limit, so verification
/// admits no record the loader then refuses.
#[test]
fn record_loads_share_the_checkpoint_file_limit() {
    assert_eq!(
        super::checkpoint_file_limit("policy_optim.bpk"),
        checkpoint::MAX_RECORD_BYTES
    );
}

#[test]
fn a_failed_claim_sync_releases_the_run_directory() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let base = tmp.path().join("runs").join("00000000T000000Z-unsynced");
    run_metadata::DIRECTORY_SYNC_FAILURE.with(|failure| failure.set(Some("run directory claim")));
    let error = claim_run_dir(&base).expect_err("claim_run_dir is refused");
    assert!(error.to_string().contains("run directory claim"), "{error}");
    assert!(
        !base.exists(),
        "a failed claim must not leave {base:?} behind"
    );
    assert_eq!(
        claim_run_dir(&base).expect("claim_run_dir succeeds"),
        base,
        "the retry must reuse the released path"
    );
}

#[test]
fn incomplete_generation_is_rejected_before_a_family_loader() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let checkpoint = tmp.path().join("checkpoints");
    fs::create_dir(&checkpoint).expect("create_dir succeeds");
    fs::write(
        checkpoint.join("meta.json"),
        serde_json::to_vec(&meta(vec!["policy.safetensors".to_string()])).expect("to_vec succeeds"),
    )
    .expect("write succeeds");
    let manifest = manifest(vec![
        "meta.json".to_string(),
        "policy.safetensors".to_string(),
    ])
    .with_file_sha256(BTreeMap::from([
        (
            "meta.json".to_string(),
            digest(&checkpoint.join("meta.json"), "meta.json"),
        ),
        (
            "policy.safetensors".to_string(),
            format!("sha256:{}", "0".repeat(64)),
        ),
    ]))
    .expect("with_file_sha256 succeeds");
    fs::write(
        checkpoint.join("manifest.json"),
        serde_json::to_vec(&manifest).expect("to_vec succeeds"),
    )
    .expect("write succeeds");

    let artifacts = RunArtifacts::at(tmp.path());
    let manifest = artifacts
        .load_manifest()
        .expect("load_manifest succeeds")
        .expect("the inner value is present");
    let error = artifacts
        .snapshot_manifest_files(&manifest)
        .expect_err("missing required weight must reject the generation");
    assert!(
        error.to_string().contains("generation 1 is incomplete")
            && error.to_string().contains("policy.safetensors")
    );
}

#[test]
fn checkpoint_ledger_refuses_paths_outside_its_generation() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let checkpoint = tmp.path().join("checkpoints");
    fs::create_dir(&checkpoint).expect("create_dir succeeds");
    fs::write(tmp.path().join("outside.safetensors"), b"outside").expect("write succeeds");

    let directory = ArtifactDirectory::open(&checkpoint, "checkpoint generation 1")
        .expect("ArtifactDirectory::open succeeds");
    let error = directory
        .open_required_file("checkpoint generation 1", "../outside.safetensors")
        .expect_err("manifest metadata must not escape the checkpoint directory");
    assert!(error.to_string().contains("invalid required filename"));
}

#[cfg(unix)]
#[test]
fn checkpoint_root_and_required_file_symlinks_cannot_escape() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let external = tmp.path().join("external");
    fs::create_dir(&external).expect("create_dir succeeds");
    fs::write(external.join("policy.safetensors"), b"external").expect("write succeeds");

    let checkpoint_link = tmp.path().join("checkpoints");
    unix_fs::symlink(&external, &checkpoint_link).expect("symlink succeeds");
    let error = ArtifactDirectory::open(&checkpoint_link, "checkpoint generation 1")
        .expect_err("a symlinked checkpoint root must fail closed");
    assert!(error.to_string().contains("symlink"));

    fs::remove_file(&checkpoint_link).expect("remove_file succeeds");
    fs::create_dir(&checkpoint_link).expect("create_dir succeeds");
    unix_fs::symlink(
        external.join("policy.safetensors"),
        checkpoint_link.join("policy.safetensors"),
    )
    .expect("symlink succeeds");
    let directory = ArtifactDirectory::open(&checkpoint_link, "checkpoint generation 1")
        .expect("ArtifactDirectory::open succeeds");
    let error = directory
        .open_required_file("checkpoint generation 1", "policy.safetensors")
        .expect_err("a required-file symlink must not escape the stable directory handle");
    assert!(error.to_string().contains("unavailable"));
}

#[cfg(unix)]
#[test]
fn special_artifact_files_fail_without_blocking_open() {
    for file in [
        "config.toml",
        "meta.json",
        "manifest.json",
        "policy.safetensors",
    ] {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let run_dir = tmp.path().to_path_buf();
        let checkpoint_dir = run_dir.join("checkpoints");
        fs::create_dir(&checkpoint_dir).expect("create_dir succeeds");
        let path = match file {
            "config.toml" => run_dir.join(file),
            _ => checkpoint_dir.join(file),
        };
        make_fifo(&path);

        assert_special_file_rejected_without_blocking(move || {
            let _keep_tempdir_alive = tmp;
            let artifacts = RunArtifacts::at(&run_dir);
            match file {
                "config.toml" => artifacts.load_config_unvalidated().map(|_| ()),
                "meta.json" => artifacts.load_meta().map(|_| ()),
                "manifest.json" => artifacts.load_manifest().map(|_| ()),
                "policy.safetensors" => {
                    let directory =
                        ArtifactDirectory::open(&checkpoint_dir, "checkpoint generation 1")?;
                    directory
                        .open_required_file("checkpoint generation 1", file)
                        .map(|_| ())
                }
                _ => unreachable!(),
            }
        });
    }
}

#[test]
fn archived_inputs_are_bounded_before_parsing() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let checkpoint = tmp.path().join("checkpoints");
    fs::create_dir(&checkpoint).expect("create_dir succeeds");
    let artifacts = RunArtifacts::at(tmp.path());

    fs::write(
        tmp.path().join("config.toml"),
        vec![b' '; MAX_RUN_CONFIG_BYTES + 1],
    )
    .expect("write succeeds");
    let config_error = artifacts
        .load_config_unvalidated()
        .expect_err("oversized archived config must fail");
    assert!(config_error.to_string().contains("read limit"));

    fs::write(
        checkpoint.join("meta.json"),
        vec![b' '; MAX_RUN_META_BYTES + 1],
    )
    .expect("write succeeds");
    let metadata_error = artifacts
        .load_meta()
        .expect_err("oversized metadata must fail");
    assert!(metadata_error.to_string().contains("read limit"));

    let bounded_manifest = manifest(vec!["meta.json".to_string()])
        .with_file_sha256(BTreeMap::from([(
            "meta.json".to_string(),
            format!("sha256:{}", "0".repeat(64)),
        )]))
        .expect("with_file_sha256 succeeds");
    let snapshot_error = artifacts
        .snapshot_manifest_files(&bounded_manifest)
        .expect_err("snapshotting must enforce the metadata bound before copying");
    assert!(snapshot_error.to_string().contains("read limit"));

    fs::write(
        checkpoint.join("manifest.json"),
        vec![b' '; MAX_MANIFEST_BYTES + 1],
    )
    .expect("write succeeds");
    let manifest_error = artifacts
        .load_manifest()
        .expect_err("oversized manifest must fail");
    assert!(manifest_error.to_string().contains("read limit"));

    let replay_path = checkpoint.join("replay.json");
    File::create(&replay_path)
        .expect("File::create succeeds")
        .set_len(run_metadata::MAX_JSON_REPLAY_BYTES + 1)
        .expect("set_len succeeds");
    let replay_manifest = manifest(vec!["replay.json".to_string()])
        .with_file_sha256(BTreeMap::from([(
            "replay.json".to_string(),
            format!("sha256:{}", "0".repeat(64)),
        )]))
        .expect("with_file_sha256 succeeds");
    let replay_error = artifacts
        .snapshot_manifest_files(&replay_manifest)
        .expect_err("snapshotting must enforce the declared replay bound before copying");
    assert!(replay_error.to_string().contains("read limit"));

    for file in ["norm_state.json", "progress.json", "sac_state.json"] {
        File::create(checkpoint.join(file))
            .expect("File::create succeeds")
            .set_len(run_metadata::MAX_SMALL_JSON_ARTIFACT_BYTES + 1)
            .expect("set_len succeeds");
        let small_json_manifest = manifest(vec![file.to_string()])
            .with_file_sha256(BTreeMap::from([(
                file.to_string(),
                format!("sha256:{}", "0".repeat(64)),
            )]))
            .expect("with_file_sha256 succeeds");
        let error = artifacts
            .snapshot_manifest_files(&small_json_manifest)
            .expect_err("snapshotting must cap small JSON before copying");
        assert!(
            error.to_string().contains("read limit"),
            "{file} was not bounded before snapshotting: {error}"
        );
    }
}

#[cfg(unix)]
#[test]
fn replaced_staging_entry_is_not_published_or_swept_by_rollback() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let mut artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    let stage = artifacts.checkpoint_dir().to_owned();
    fs::write(stage.join("policy.safetensors"), b"owned weights").expect("write succeeds");
    let original = tmp.path().join("original-staging");
    fs::rename(&stage, &original).expect("rename succeeds");
    fs::create_dir(&stage).expect("create_dir succeeds");
    fs::write(stage.join("sentinel"), b"external staging").expect("write succeeds");
    let error = artifacts
        .commit_checkpoint(
            &meta(vec!["policy.safetensors".into()]),
            &manifest(vec!["meta.json".into(), "policy.safetensors".into()]),
        )
        .expect_err("commit_checkpoint is refused");
    assert!(
        error
            .to_string()
            .contains("staging directory entry was replaced"),
        "{error}"
    );
    artifacts.release_if_empty();
    assert!(!original.exists());
    assert_eq!(
        fs::read(stage.join("sentinel")).expect("read succeeds"),
        b"external staging"
    );
    assert!(!stage.join("meta.json").exists());
    assert!(!artifacts.run_dir().join("checkpoints").exists());
}

#[test]
fn claim_creates_nested_missing_ancestors_with_parent_components() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("new/child/../runs/deep");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(&root);
    let artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    assert!(artifacts.run_dir().join("config.toml").is_file());
    assert!(artifacts.checkpoint_dir().is_dir());
    assert!(tmp.path().join("new/child").is_dir());
}

#[cfg(unix)]
#[test]
fn claim_refuses_symlink_ancestors_before_creating_missing_children() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let external = tmp.path().join("external");
    fs::create_dir(&external).expect("create_dir succeeds");
    let link = tmp.path().join("link");
    unix_fs::symlink(&external, &link).expect("symlink succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(link.join("missing/child"));
    assert!(RunArtifacts::claim(&config).is_err());
    assert!(!external.join("missing").exists());
}

#[test]
fn failure_after_generation_publish_preserves_the_complete_generation() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let mut artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    let run = artifacts.run_dir().to_owned();
    fs::write(
        artifacts.checkpoint_dir().join("policy.safetensors"),
        b"complete weights",
    )
    .expect("write succeeds");
    let error = artifacts
        .commit_checkpoint_inner(
            &meta(vec!["policy.safetensors".into()]),
            &manifest(vec!["meta.json".into(), "policy.safetensors".into()]),
            || {
                Err(crate::OniroError::Component(
                    "injected post-publish sync failure".into(),
                ))
            },
        )
        .expect_err("commit_checkpoint_inner is refused");
    assert!(error.to_string().contains("post-publish sync failure"));
    drop(artifacts);
    let verified = RunArtifacts::at(&run)
        .verify(None)
        .expect("verify succeeds");
    assert_eq!(verified.meta, meta(vec!["policy.safetensors".into()]));
    assert_eq!(
        fs::read(run.join("checkpoints/policy.safetensors")).expect("read succeeds"),
        b"complete weights"
    );
}

#[test]
fn failed_generation_rename_preserves_the_previous_directory() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let mut artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    fs::write(
        artifacts.checkpoint_dir().join("policy.safetensors"),
        b"new",
    )
    .expect("write succeeds");
    fs::create_dir(&artifacts.checkpoint_dir).expect("create_dir succeeds");
    fs::write(artifacts.checkpoint_dir.join("previous"), b"old-valid").expect("write succeeds");
    let meta = meta(vec!["policy.safetensors".to_string()]);
    let manifest = manifest(vec![
        "meta.json".to_string(),
        "policy.safetensors".to_string(),
    ]);
    let error = artifacts
        .commit_checkpoint(&meta, &manifest)
        .expect_err("rename over a nonempty generation must fail");
    assert!(error.to_string().contains("commit rename failed"));
    assert_eq!(
        fs::read(artifacts.checkpoint_dir.join("previous")).expect("read succeeds"),
        b"old-valid"
    );
}

#[test]
fn actual_checkpoint_commit_keeps_the_previous_generation_at_every_write_boundary() {
    for target_label in ["run metadata", "artifact manifest"] {
        for point in atomic_write_points() {
            let tmp = tempfile::tempdir().expect("tempdir succeeds");
            let run_dir = tmp.path().join("run");
            fs::create_dir(&run_dir).expect("create_dir succeeds");
            seed_committed_generation(&run_dir);

            let mut artifacts = RunArtifacts::at(&run_dir);
            let staging = run_dir.join(".checkpoints-staging");
            fs::create_dir(&staging).expect("create_dir succeeds");
            fs::write(staging.join("policy.safetensors"), b"replacement-policy")
                .expect("write succeeds");
            artifacts.checkpoint_staging = Some(staging.clone());
            artifacts.claim = Some(RunClaim {
                directory: WriteDirectory::open(&run_dir, "fixture run")
                    .expect("WriteDirectory::open succeeds"),
                staging: Some(
                    WriteDirectory::open(&staging, "fixture staging")
                        .expect("WriteDirectory::open succeeds"),
                ),
            });

            let replacement_meta = meta(vec!["policy.safetensors".to_string()]);
            let replacement_manifest = manifest(vec![
                "meta.json".to_string(),
                "policy.safetensors".to_string(),
            ]);
            let fault = run_metadata::inject_atomic_write_failure_for_label(point, target_label);
            let error = artifacts
                .commit_checkpoint(&replacement_meta, &replacement_manifest)
                .expect_err("the requested checkpoint write fault must fire");
            drop(fault);

            assert!(error.to_string().contains("injected failure"));
            assert_eq!(
                fs::read(run_dir.join("checkpoints/policy.safetensors")).expect("read succeeds"),
                b"previous-valid-policy",
                "{target_label} failure after {point:?} must not publish replacement weights"
            );
            assert_eq!(
                artifacts
                    .load_manifest()
                    .expect("load_manifest succeeds")
                    .expect("the inner value is present")
                    .generation,
                1,
                "{target_label} failure after {point:?} must leave the prior manifest authoritative"
            );
            assert_eq!(
                artifacts.load_meta().expect("load_meta succeeds"),
                meta(vec!["policy.safetensors".to_string()]),
                "{target_label} failure after {point:?} must leave prior metadata readable"
            );

            artifacts.release_if_empty();
            assert!(
                !staging.exists(),
                "{target_label} failure after {point:?} must remove the uncommitted generation"
            );
        }
    }
}

#[test]
fn actual_final_metrics_replacement_keeps_valid_jsonl_at_every_write_boundary() {
    for point in atomic_write_points() {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let path = tmp.path().join("metrics.jsonl");
        let previous = MetricEvent::new(3, "train", "partial").with_value("return", 7.0);
        let replacement = MetricEvent::new(4, "train", "final").with_value("return", 9.0);
        let previous_line = format!(
            "{}\n",
            serde_json::to_string(&previous).expect("to_string succeeds")
        );
        let replacement_line = format!(
            "{}\n",
            serde_json::to_string(&replacement).expect("to_string succeeds")
        );

        let mut observer = MetricsJsonlObserver::for_path(path.clone())
            .expect("MetricsJsonlObserver::for_path succeeds");
        observer
            .observe(RunEvent::Progress(&previous))
            .expect("the previous diagnostic JSONL must be writable");
        assert_eq!(
            fs::read_to_string(&path).expect("read_to_string succeeds"),
            previous_line
        );
        let fault = run_metadata::inject_atomic_write_failure(point);
        let error = observer
            .observe(RunEvent::MetricsFinalized(slice::from_ref(&replacement)))
            .expect_err("the requested final-metrics write fault must fire");
        drop(fault);

        assert!(error.to_string().contains("injected failure"));
        let bytes = fs::read(&path).expect("read succeeds");
        let expected = if point == AtomicWritePoint::Rename {
            replacement_line.as_bytes()
        } else {
            previous_line.as_bytes()
        };
        assert_eq!(
            bytes, expected,
            "failure after {point:?} must leave either the prior JSONL or a complete replacement"
        );
        for line in str::from_utf8(&bytes).expect("from_utf8 succeeds").lines() {
            serde_json::from_str::<MetricEvent>(line)
                .expect("the surviving metrics file must remain valid JSONL");
        }
        assert!(
            !path.with_file_name("metrics.jsonl-tmp").exists(),
            "failure after {point:?} must not leave a metrics staging file"
        );
    }
}

/// The JSONL bytes `MetricsJsonlObserver::replace` produced before it streamed: every event
/// serialized into one `Vec<u8>`, each followed by a newline.
#[must_use]
fn buffered_metrics_body(events: &[MetricEvent]) -> Vec<u8> {
    let mut body = Vec::new();
    for event in events {
        serde_json::to_writer(&mut body, event).expect("to_writer succeeds");
        body.push(b'\n');
    }
    body
}

#[test]
fn streamed_final_metrics_match_the_buffered_encoding_at_every_write_boundary() {
    // 1001 events (odd, so the halves differ) span many `BufWriter` capacities; values include
    // escapes, non-ASCII names and floats whose shortest round-trip text is long.
    let events: Vec<MetricEvent> = (0..1001u32)
        .map(|index| {
            let step = u64::from(index) * 17;
            MetricEvent::new(step, "train", format!("event \"{index}\"\n\u{00e9}"))
                .with_value("return", f64::from(index).mul_add(0.1, -20.0))
                .with_value("loss", 1.0 / (f64::from(index) + 3.0))
                .with_value("tiny", f64::from(index) * 1e-300)
        })
        .collect();
    let expected = buffered_metrics_body(&events);
    assert!(
        expected.len() > 64 * 1024,
        "the body must span many buffer flushes"
    );

    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let path = tmp.path().join("metrics.jsonl");
    let mut observer = MetricsJsonlObserver::for_path(path.clone())
        .expect("MetricsJsonlObserver::for_path succeeds");
    observer
        .observe(RunEvent::MetricsFinalized(&events))
        .expect("the streamed final metrics must commit");
    assert_eq!(
        fs::read(&path).expect("read succeeds"),
        expected,
        "the streamed JSONL must be byte-identical to the buffered encoding"
    );

    let previous = buffered_metrics_body(&events[..3]);
    for point in atomic_write_points() {
        fs::write(&path, &previous).expect("write succeeds");
        let mut observer = MetricsJsonlObserver::for_path(path.clone())
            .expect("MetricsJsonlObserver::for_path succeeds");
        let fault = run_metadata::inject_atomic_write_failure(point);
        let error = observer
            .observe(RunEvent::MetricsFinalized(&events))
            .expect_err("the requested final-metrics write fault must fire");
        drop(fault);

        assert!(error.to_string().contains("injected failure"), "{error}");
        let survivor = if point == AtomicWritePoint::Rename {
            &expected
        } else {
            &previous
        };
        assert_eq!(
            &fs::read(&path).expect("read succeeds"),
            survivor,
            "failure after {point:?} must leave either the prior JSONL or the full stream"
        );
        assert!(
            !path.with_file_name("metrics.jsonl-tmp").exists(),
            "failure after {point:?} must not leave a metrics staging file"
        );
    }
}

#[test]
fn unwind_after_claim_removes_uncommitted_checkpoint_bytes() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let run_dir = config.run_dir();
    let panicked = thread::scope(|scope| {
        scope
            .spawn(|| {
                let artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
                fs::write(artifacts.checkpoint_dir().join("partial"), b"partial")
                    .expect("write succeeds");
                panic!("injected panic after claim");
            })
            .join()
            .is_err()
    });
    assert!(
        panicked,
        "the fixture must unwind after writing partial checkpoint bytes"
    );
    assert!(
        !run_dir.exists(),
        "a no-progress panic must roll back the claim and staging generation"
    );
}

/// The one commit seam orchestration calls: the caller hands over the trainer's opaque
/// checkpoint ledger and this module adds its own `meta.json` completion marker, so the
/// committed manifest carries exactly the required-file set without the caller ever
/// assembling a manifest or naming a checkpoint file.
#[test]
fn commit_generation_appends_the_completion_marker_to_the_trainer_ledger() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = crate::RunConfig::default()
        .with_tier(crate::Tier::Cpu)
        .with_run_root(tmp.path());
    let mut artifacts = RunArtifacts::claim(&config).expect("RunArtifacts::claim succeeds");
    fs::write(
        artifacts.checkpoint_dir().join("policy.safetensors"),
        b"weights",
    )
    .expect("write succeeds");
    let meta = meta(vec!["policy.safetensors".to_string()]);
    // The manifest-schema declaration is this module's rule: the caller hands over an
    // unstamped ledger and the committed metadata carries the schema the module commits
    // against.
    let mut unstamped = meta.clone();
    unstamped.artifact_manifest_schema = None;
    let identity = RunIdentity::from_config(
        &crate::RunConfig::default().with_tier(crate::Tier::Cpu),
        crate::Tier::Cpu,
    )
    .expect("RunIdentity::from_config succeeds");
    artifacts
        .commit_generation(unstamped, identity, &config, 1)
        .expect("commit_generation succeeds");

    let manifest = artifacts
        .load_manifest()
        .expect("load_manifest succeeds")
        .expect("the inner value is present");
    assert_eq!(
        manifest.required_files,
        vec!["meta.json".to_string(), "policy.safetensors".to_string()],
        "the module, not the caller, owns the meta.json ledger entry"
    );
    assert_eq!(manifest.generation, 1);
    assert_eq!(artifacts.load_meta().expect("load_meta succeeds"), meta);
    // The committed set round-trips through the same pre-loader verification path.
    let verified = artifacts
        .verify(Some(&manifest.identity))
        .expect("verify succeeds");
    assert_eq!(verified.generation, 1);
    assert_eq!(verified.meta, meta);
}

#[must_use]
fn family_meta(algo: &str, final_metric: f64) -> crate::RunMeta {
    let mut meta = meta(vec!["policy.safetensors".to_string()]);
    meta.algo = algo.to_string();
    meta.final_metric = final_metric;
    meta
}

/// `checkpoints/meta.json` is the only artefact in the set the ORCHESTRATOR writes rather than a
/// trainer, and `crate::run::evaluate_impl` hard-`?`s on parsing it — a truncated one breaks
/// `oniro eval` for that run dir permanently, with every weight file beside it intact. So it goes
/// through the same staged-then-renamed commit as the rest of the set; this is the crash
/// simulation that proves it, with the crash modelled (as in `toolkit::checkpoint`'s tests) by a
/// directory squatting on the staging path so the write fails. A direct truncating write would
/// have replaced the previous run's metadata.
#[test]
fn a_failed_meta_save_leaves_the_previous_meta_intact() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let path = tmp.path().join("meta.json");
    super::save_meta(&family_meta("dreamer", 7.0), &path).expect("seed the previous meta");
    assert!(
        !checkpoint::staging_path(&path).exists(),
        "the staging file must not outlive a successful save"
    );
    fs::create_dir(checkpoint::staging_path(&path)).expect("block the staging write");

    assert!(
        super::save_meta(&family_meta("sac", 9.0), &path).is_err(),
        "a blocked write must surface as an error"
    );
    let reloaded: crate::RunMeta =
        serde_json::from_str(&fs::read_to_string(&path).expect("previous meta readable"))
            .expect("the previous meta must still parse after a failed save");
    assert_eq!(
        reloaded,
        family_meta("dreamer", 7.0),
        "a failed save must leave the previous meta.json byte-intact, not truncate it"
    );
}

/// A run directory is CLAIMED, never reused: the config's own path is handed out once and every
/// later call for the same config gets a fresh `-<n>` sibling. This is what stops a rerun (the
/// timestamp in `[run]` is a literal that nothing regenerates) from truncating the previous
/// run's `metrics.jsonl` / `config.toml` / checkpoints, and what makes `--resume <dir>` land in
/// a NEW directory — as documented — even when the resumed config is byte-for-byte unedited.
#[test]
fn claim_run_dir_never_reuses_an_existing_directory() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let base = tmp.path().join("runs").join("00000000T000000Z-smoke");

    // The shared run root does not exist yet: it is created, the run dir itself is claimed.
    let first = claim_run_dir(&base).expect("claim_run_dir succeeds");
    assert_eq!(first, base);
    assert!(first.is_dir());

    // A second run of the SAME config gets a sibling and leaves the first run's files alone.
    let artefact = first.join("metrics.jsonl");
    fs::write(&artefact, "run 1\n").expect("write succeeds");
    let second = claim_run_dir(&base).expect("claim_run_dir succeeds");
    assert_ne!(
        second, first,
        "a rerun must not be handed the previous run's directory"
    );
    assert!(second.is_dir());
    assert_eq!(
        fs::read_to_string(&artefact).expect("read_to_string succeeds"),
        "run 1\n"
    );

    // …and a third skips both taken paths rather than colliding with the sibling just created.
    let third = claim_run_dir(&base).expect("claim_run_dir succeeds");
    assert_ne!(third, first);
    assert_ne!(third, second);
    assert!(third.is_dir());
}

/// Both directions of the release rule, at the seam itself (no trainer in the tree can be asked
/// to fail right after checkpointing): an empty `checkpoints/` hands the claim back, while a
/// `checkpoints/` holding a saved artefact KEEPS the directory — the cleanup must never throw
/// away weights a failed run had already written. The third case is the partial curve: a run
/// interrupted before its first checkpoint has an empty `checkpoints/` but a `metrics.jsonl`
/// worth keeping, and releasing the claim would delete the very thing the streaming exists for.
#[test]
fn a_claim_is_released_only_when_no_checkpoint_was_written() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let base = tmp.path().join("runs").join("00000000T000000Z-smoke");

    let setup_failed = claim_run_dir(&base).expect("claim_run_dir succeeds");
    fs::write(setup_failed.join("config.toml"), "# partial setup\n").expect("write succeeds");
    release_claim_if_empty(
        &setup_failed,
        &setup_failed.join("checkpoints"),
        &setup_failed.join("metrics.jsonl"),
    );
    assert!(
        !setup_failed.exists(),
        "a setup failure before checkpoints/ exists must release its claim"
    );

    let empty = claim_run_dir(&base).expect("claim_run_dir succeeds");
    let empty_ckpt = empty.join("checkpoints");
    fs::create_dir_all(&empty_ckpt).expect("create_dir_all succeeds");
    fs::write(empty.join("config.toml"), "# copied from the caller\n").expect("write succeeds");
    release_claim_if_empty(&empty, &empty_ckpt, &empty.join("metrics.jsonl"));
    assert!(
        !empty.exists(),
        "a failed run whose `checkpoints/` stayed empty must give its claim back"
    );

    // The path is free again, so the retry gets it rather than a `-2` sibling.
    let retry = claim_run_dir(&base).expect("claim_run_dir succeeds");
    assert_eq!(retry, empty, "the released path must be reusable");

    let ckpt_dir = retry.join("checkpoints");
    fs::create_dir_all(&ckpt_dir).expect("create_dir_all succeeds");
    fs::write(ckpt_dir.join("policy.safetensors"), b"weights").expect("write succeeds");
    release_claim_if_empty(&retry, &ckpt_dir, &retry.join("metrics.jsonl"));
    assert!(
        ckpt_dir.join("policy.safetensors").is_file(),
        "a failure that had already checkpointed must keep its directory AND its weights"
    );

    // Weightless but not empty-handed: a streamed partial curve alone keeps the directory.
    let curve_only = claim_run_dir(&base).expect("claim_run_dir succeeds");
    let curve_ckpt = curve_only.join("checkpoints");
    fs::create_dir_all(&curve_ckpt).expect("create_dir_all succeeds");
    let curve = curve_only.join("metrics.jsonl");
    fs::write(&curve, "{\"step\":0}\n").expect("write succeeds");
    release_claim_if_empty(&curve_only, &curve_ckpt, &curve);
    assert_eq!(
        fs::read_to_string(&curve).expect("read_to_string succeeds"),
        "{\"step\":0}\n",
        "a partial curve must survive the cleanup of the run that produced it"
    );
}
