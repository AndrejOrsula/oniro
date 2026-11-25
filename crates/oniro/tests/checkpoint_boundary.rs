//! Check that checkpoint generation and preflight live in the family-neutral `run::artifacts` module.
//!
//! Run orchestration (`src/run.rs`) dispatches trainers and carries the checkpoint ledger without
//! inspecting it. These checks ensure it does not name artifact files, know the staging layout, or
//! assemble manifests.

use std::fs;
use std::path::{Path, PathBuf};

#[must_use]
fn source_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

#[must_use]
fn read_source(relative: &str) -> String {
    fs::read_to_string(source_path(relative))
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"))
}

/// Everything before the file's `#[cfg(test)] mod tests` marker. Tests may name concrete
/// artifacts (e.g. to sabotage a specific family file); production orchestration may not.
#[must_use]
fn production_section(relative: &str) -> String {
    let source = read_source(relative);
    if relative == "src/run/artifacts.rs" {
        return source;
    }
    let marker = "#[cfg(test)]\nmod tests";
    let index = source.find(marker).unwrap_or_else(|| {
        panic!("{relative} no longer carries the `{marker}` marker; update this boundary scan")
    });
    source[..index].to_string()
}

#[must_use]
fn run_production() -> String {
    [
        "src/run.rs",
        "src/run/observer.rs",
        "src/run/training.rs",
        "src/run/evaluation.rs",
    ]
    .into_iter()
    .map(|relative| {
        if matches!(relative, "src/run.rs" | "src/run/evaluation.rs") {
            production_section(relative)
        } else {
            read_source(relative)
        }
    })
    .collect::<Vec<_>>()
    .join("\n")
}

/// Orchestration does not know family checkpoint filenames (or any other checkpoint-set
/// filename/layout/manifest mechanics). Those belong to `run::artifacts`, the single
/// concrete storage module.
#[test]
fn run_orchestration_does_not_know_checkpoint_artifact_filenames() {
    let orchestration = run_production();
    for (forbidden, meaning) in [
        (".safetensors", "family weight artifact filenames"),
        (".bpk", "family optimizer/module record filenames"),
        ("replay.json", "the model-based replay artifact filename"),
        ("progress.json", "the training-progress artifact filename"),
        (
            "norm_state",
            "the normalization-statistics artifact filename",
        ),
        ("sac_state", "the SAC entropy-state artifact filename"),
        (
            "meta.json",
            "the checkpoint set's completion-marker filename",
        ),
        ("manifest.json", "the integrity-manifest filename"),
        // Since the artifacts module stamps `RunMeta::artifact_manifest_schema` at commit,
        // orchestration has no reason to mention the manifest type (or its schema constant) at all.
        (
            "ArtifactManifest",
            "artifact-manifest types, schema constants, or assembly",
        ),
        (
            ".checkpoints-staging",
            "the private staged-generation layout",
        ),
        (
            "join(\"checkpoints\")",
            "the committed checkpoint directory layout",
        ),
    ] {
        assert!(
            !orchestration.contains(forbidden),
            "managed run production owners reference {forbidden:?} ({meaning}); \
             checkpoint filenames, set layout, and manifest assembly belong to \
             `run::artifacts`"
        );
    }
}

/// `run::artifacts` owns the checkpoint ledger, manifest assembly, and verification before loading.
#[test]
fn checkpoint_set_mechanics_live_in_the_artifacts_module() {
    let artifacts = read_source("src/run/artifacts.rs");
    for (required, meaning) in [
        (
            "fn commit_generation",
            "the one commit seam orchestration calls",
        ),
        ("fn verify", "pre-loader generation verification"),
        (
            "\"meta.json\"",
            "ownership of the completion-marker filename",
        ),
        ("ArtifactManifest::try_new", "artifact-manifest assembly"),
    ] {
        assert!(
            artifacts.contains(required),
            "src/run/artifacts.rs must own {meaning} (expected {required:?}); \
             the checkpoint implementation stays behind this one concrete module"
        );
    }
}

/// The public storage boundary stays concrete: no speculative `RunStore`-style trait and
/// no second manifest protocol may appear while one production adapter exists.
#[test]
fn no_speculative_storage_trait_or_second_manifest_protocol_exists() {
    for relative in [
        "src/run.rs",
        "src/run/observer.rs",
        "src/run/training.rs",
        "src/run/evaluation.rs",
        "src/run/artifacts.rs",
        "src/run_metadata.rs",
    ] {
        let source = read_source(relative);
        assert!(
            !source.contains("trait RunStore") && !source.contains("trait ArtifactStore"),
            "{relative} declares a storage trait; none is allowed until an independently \
             required second production adapter exists"
        );
    }
    let metadata = read_source("src/run_metadata.rs");
    assert_eq!(
        metadata.matches("const FILE_NAME").count(),
        1,
        "run_metadata.rs must define exactly one manifest file protocol"
    );
}

/// Every production checkpoint/metadata writer funnels bytes through the shared
/// create-new/no-follow commit. A direct path writer would reopen the same-UID symlink race
/// even if manifest verification eventually rejected the resulting generation.
#[test]
fn artifact_writes_keep_the_capability_relative_no_follow_boundary() {
    let checkpoint = production_section("src/toolkit/checkpoint.rs");
    let artifacts = production_section("src/run/artifacts.rs");
    let toolkit = read_source("src/toolkit/mod.rs");
    let sac_adapter = read_source("src/sac_continuous/checkpoint_adapter.rs");

    for owner in [
        "pub fn save_module<",
        "pub(crate) fn save_module_to<",
        "pub fn load_module<",
        "pub fn load_module_from_bytes<",
        "fn refuse_foreign_dtypes<",
        "fn serialize_safetensors_module<",
    ] {
        assert!(
            checkpoint.contains(owner),
            "checkpoint.rs must own {owner:?}"
        );
        assert!(
            !toolkit.contains(owner),
            "toolkit/mod.rs must only re-export checkpoint owner {owner:?}"
        );
    }
    assert!(
        checkpoint.contains("fn serialize_module<M: Module>("),
        "checkpoint.rs retains the distinct consuming `.bpk` serializer"
    );
    for facade in [
        "pub use checkpoint::{load_module, load_module_from_bytes};",
        "pub(crate) use checkpoint::save_module_to;",
        "pub use checkpoint::save_module;",
    ] {
        assert!(toolkit.contains(facade), "toolkit facade lost {facade:?}");
    }

    let environment = read_source("src/toolkit/env.rs");
    assert!(environment.contains("pub fn env_error("));
    assert!(toolkit.contains("pub use env::env_error;"));
    assert!(!toolkit.contains("pub fn env_error("));

    for (source, forbidden) in [
        (&checkpoint, "fs::write(&staged"),
        (&checkpoint, ".record(record, staged"),
        (&artifacts, "File::create(&self.path)"),
        (&checkpoint, "SafetensorsStore::from_file(&staged)"),
        (&sac_adapter, "fs::write(&staged"),
        (&sac_adapter, "checkpoint::commit"),
    ] {
        assert!(
            !source.contains(forbidden),
            "production artifact writer bypasses the no-follow boundary via {forbidden:?}"
        );
    }

    for (source, required) in [
        (&checkpoint, "run_metadata::atomic_write("),
        (
            &checkpoint,
            "target.atomic_write(&serialize_safetensors_module(module)?, \"checkpoint\")",
        ),
        (&artifacts, "self.target.create_new(\"partial metrics\")"),
        (&sac_adapter, "run_metadata::atomic_write("),
    ] {
        assert!(
            source.contains(required),
            "production artifact writer must use {required:?}"
        );
    }

    let metadata = [
        read_source("src/run_metadata.rs"),
        read_source("src/run_metadata/storage.rs"),
        read_source("src/run/artifacts.rs"),
    ]
    .concat();
    for required in [
        "cap_fs::open_dir_nofollow",
        "create_new(true)",
        "cap_fs::FollowSymlinks::No",
        "cap_fs::rename",
    ] {
        assert!(
            metadata.contains(required),
            "shared artifact writer lost required primitive {required:?}"
        );
    }
}
