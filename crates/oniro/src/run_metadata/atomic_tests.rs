use super::{AtomicWritePoint, RunMeta, StableWriteTarget};
use std::fs::OpenOptions;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs as unix_fs;
use std::path::Path;
use std::sync::mpsc;
use std::{fs, thread};

#[must_use]
fn metadata() -> RunMeta {
    RunMeta {
        schema_version: RunMeta::SCHEMA_VERSION,
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed: 7,
        iterations: 1,
        resumed_from: None,
        final_metric: 1.0,
        checkpoints: vec!["policy.safetensors".to_string()],
        resolved_tier: crate::Tier::Cpu,
        normalize_obs: false,
        normalize_reward: false,
        normalize_epsilon: 1e-8,
        artifact_manifest_schema: Some(super::ArtifactManifest::SCHEMA_VERSION),
        obs_layout_fingerprint: None,
    }
}

#[cfg(unix)]
fn replacement_during_atomic_write(symlink: bool, fail: bool, replace_run: bool) {
    use super::AtomicWritePoint::{Create, FileSync, Flush, PartialWrite, Rename};
    for point in [Create, PartialWrite, Flush, FileSync, Rename] {
        let root = tempfile::tempdir().expect("test fixture operation succeeds");
        let parent = root.path().join("ancestor");
        let directory = parent.join("run");
        fs::create_dir_all(&directory).expect("test fixture operation succeeds");
        let path = directory.join("meta.json");
        fs::write(&path, b"old").expect("test fixture operation succeeds");
        let original = root.path().join("original");
        let external = root.path().join("external");
        let replaced = if replace_run { &directory } else { &parent };
        let original_directory = if replace_run {
            original.clone()
        } else {
            original.join("run")
        };
        let external_directory = if replace_run {
            external.clone()
        } else {
            external.join("run")
        };
        fs::create_dir_all(&external_directory).expect("test fixture operation succeeds");
        fs::write(external_directory.join("meta.json"), b"external final")
            .expect("test fixture operation succeeds");
        fs::write(
            external_directory.join("meta.json-tmp"),
            b"external staging",
        )
        .expect("test fixture operation succeeds");
        let result = super::atomic_write_pipeline(&path, b"new complete", "fixture", |phase| {
            if phase == point {
                fs::rename(replaced, &original).expect("test fixture operation succeeds");
                if symlink {
                    unix_fs::symlink(&external, replaced).expect("test fixture operation succeeds");
                } else {
                    fs::rename(&external, replaced).expect("test fixture operation succeeds");
                }
                if fail {
                    return Err(crate::OniroError::Component("fixture failure".into()));
                }
            }
            Ok(())
        });
        assert_eq!(result.is_err(), fail, "phase {point:?}: {result:?}");
        let expected: &[u8] = if !fail || point == Rename {
            b"new complete"
        } else {
            b"old"
        };
        assert_eq!(
            fs::read(original_directory.join("meta.json"))
                .expect("test fixture operation succeeds"),
            expected,
            "original after {point:?}"
        );
        assert!(
            !original_directory.join("meta.json-tmp").exists(),
            "owned cleanup after {point:?}"
        );
        assert_eq!(
            fs::read(directory.join("meta.json")).expect("test fixture operation succeeds"),
            b"external final",
            "replacement final after {point:?}"
        );
        assert_eq!(
            fs::read(directory.join("meta.json-tmp")).expect("test fixture operation succeeds"),
            b"external staging",
            "replacement staging after {point:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn atomic_write_retains_parent_across_real_ancestor_replacement() {
    for replace_run in [false, true] {
        replacement_during_atomic_write(false, false, replace_run);
    }
}

#[cfg(unix)]
#[test]
fn atomic_write_retains_parent_across_symlink_ancestor_replacement() {
    for replace_run in [false, true] {
        replacement_during_atomic_write(true, false, replace_run);
    }
}

#[cfg(unix)]
#[test]
fn atomic_write_failure_cleans_only_the_retained_parent() {
    for replace_run in [false, true] {
        replacement_during_atomic_write(false, true, replace_run);
    }
    for replace_run in [false, true] {
        replacement_during_atomic_write(true, true, replace_run);
    }
}

#[cfg(unix)]
#[test]
fn atomic_write_sync_does_not_reopen_the_parent_path() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let parent = root.path().join("run");
    let original = root.path().join("original");
    fs::create_dir(&parent).expect("create_dir succeeds");
    super::atomic_write_pipeline(&parent.join("meta.json"), b"complete", "fixture", |phase| {
        if phase == AtomicWritePoint::Rename {
            fs::rename(&parent, &original).expect("rename succeeds");
            // No replacement exists: reopening the ambient parent for sync must fail.
        }
        Ok(())
    })
    .expect("atomic_write_pipeline succeeds");
    assert!(!parent.exists());
    assert_eq!(
        fs::read(original.join("meta.json")).expect("read succeeds"),
        b"complete"
    );
}

#[cfg(unix)]
#[test]
fn public_metadata_save_refuses_a_symlink_two_levels_above_target() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let external = root.path().join("external");
    fs::create_dir_all(external.join("nested")).expect("create_dir_all succeeds");
    let linked = root.path().join("linked");
    unix_fs::symlink(&external, &linked).expect("symlink succeeds");
    let target = linked.join("nested").join("meta.json");

    let error = metadata()
        .save(&target)
        .expect_err("save must refuse an ancestor symlink");
    assert!(matches!(error, crate::OniroError::Io(_)), "{error}");
    assert!(!external.join("nested/meta.json").exists());
    assert!(!external.join("nested/meta.json-tmp").exists());
}

#[test]
fn public_metadata_save_writes_to_a_normal_nested_path() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let nested = root.path().join("one").join("two");
    fs::create_dir_all(&nested).expect("create_dir_all succeeds");
    let target = nested.join("meta.json");

    metadata().save(&target).expect("save succeeds");
    let saved = RunMeta::from_slice(&fs::read(target).expect("read succeeds"))
        .expect("RunMeta::from_slice succeeds");
    assert_eq!(saved, metadata());
}

#[test]
fn metadata_collision_preserves_preexisting_staging_bytes() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let path = dir.path().join("meta.json");
    let staged = super::staging_path(&path);
    metadata().save(&path).expect("save succeeds");
    let original = fs::read(&path).expect("read succeeds");
    fs::write(&staged, b"another writer's staging bytes").expect("write succeeds");

    let error = metadata().save(&path).expect_err("create-new must collide");
    assert!(error.to_string().contains("create-new"), "{error}");
    assert_eq!(
        fs::read(&staged).expect("read succeeds"),
        b"another writer's staging bytes"
    );
    assert_eq!(fs::read(&path).expect("read succeeds"), original);
}

#[test]
fn metadata_collision_leaves_an_active_writer_able_to_finish() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let path = dir.path().join("meta.json");
    let staged = super::staging_path(&path);
    // Hold the first writer at its staging boundary until the competing save completes.
    // Channels make the collision deterministic without relying on scheduler timing.
    let (ready_tx, ready_rx) = mpsc::channel();
    let (finish_tx, finish_rx) = mpsc::channel();
    let writer_path = path.clone();
    let writer_staged = staged.clone();
    let writer = thread::spawn(move || {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&writer_staged)
            .expect("open succeeds");
        file.write_all(b"first-").expect("write_all succeeds");
        ready_tx.send(()).expect("the receiver is alive");
        finish_rx.recv().expect("the sender is alive");
        file.write_all(b"complete").expect("write_all succeeds");
        file.sync_all().expect("sync_all succeeds");
        drop(file);
        fs::rename(writer_staged, writer_path)
    });
    ready_rx.recv().expect("the sender is alive");
    let collision = metadata().save(&path);
    let surviving_bytes = fs::read(&staged);
    finish_tx.send(()).expect("the receiver is alive");
    let committed = writer.join().expect("the thread does not panic");

    assert!(collision.is_err(), "the competing save must be refused");
    assert_eq!(
        surviving_bytes.expect("surviving_bytes is present"),
        b"first-"
    );
    committed.expect("the owner must still be able to commit its staging file");
    assert_eq!(fs::read(&path).expect("read succeeds"), b"first-complete");
}

#[test]
fn every_atomic_write_failure_point_leaves_a_complete_value() {
    for point in [
        AtomicWritePoint::Create,
        AtomicWritePoint::PartialWrite,
        AtomicWritePoint::Flush,
        AtomicWritePoint::FileSync,
        AtomicWritePoint::Rename,
    ] {
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let path = dir.path().join("authoritative.jsonl");
        super::atomic_write(&path, b"old\n", "fixture").expect("atomic_write succeeds");
        let error = super::atomic_write_injected(&path, b"new-complete\n", "fixture", point)
            .expect_err("the requested fault must fire");
        assert!(error.to_string().contains("injected failure"));
        let bytes = fs::read(&path).expect("read succeeds");
        let expected: &[u8] = if point == AtomicWritePoint::Rename {
            b"new-complete\n"
        } else {
            b"old\n"
        };
        assert_eq!(bytes, expected, "failure after {point:?}");
        assert!(
            !path.with_file_name("authoritative.jsonl-tmp").exists(),
            "failure after {point:?} left a staging file"
        );
    }
}

/// Record the staged file's bytes each time the pipeline passes `PartialWrite`.
fn staged_at_partial_write(
    path: &Path,
    produce: impl FnOnce(&mut super::StagedBody<'_>) -> crate::Result<()>,
) -> Vec<Vec<u8>> {
    let staged = super::staging_path(path);
    let mut seen = Vec::new();
    StableWriteTarget::open(path, "fixture")
        .expect("test fixture operation succeeds")
        .write_pipeline(
            "fixture",
            |point| {
                if point == AtomicWritePoint::PartialWrite {
                    seen.push(fs::read(&staged).expect("test fixture operation succeeds"));
                }
                Ok(())
            },
            produce,
        )
        .expect("test fixture operation succeeds");
    seen
}

// The buffered staged body must not move the `PartialWrite` point: the body's first half is in
// the staged file when it fires, exactly once, for slice bodies and streamed producers alike.
#[test]
fn partial_write_point_sees_the_first_half_in_the_staged_file() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let path = dir.path().join("authoritative.jsonl");

    let seen = staged_at_partial_write(&path, |body| body.write_halves(b"new-complete\n"));
    assert_eq!(seen, [b"new-co".to_vec()]);
    assert_eq!(fs::read(&path).expect("read succeeds"), b"new-complete\n");

    let seen = staged_at_partial_write(&path, |body| {
        body.write_all(b"first,")
            .map_err(|error| body.write_failed(error))?;
        body.midpoint()?;
        body.midpoint()?;
        body.write_all(b"second")
            .map_err(|error| body.write_failed(error))
    });
    assert_eq!(seen, [b"first,".to_vec()], "only the first mark counts");
    assert_eq!(fs::read(&path).expect("read succeeds"), b"first,second");

    let seen = staged_at_partial_write(&path, |body| {
        body.write_all(b"unmarked")
            .map_err(|error| body.write_failed(error))
    });
    assert_eq!(
        seen,
        [b"unmarked".to_vec()],
        "an unmarked body passes the point once, after the whole body"
    );
    assert_eq!(fs::read(&path).expect("read succeeds"), b"unmarked");
}
