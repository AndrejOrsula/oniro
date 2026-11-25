//! Integration coverage for artifact admission and integrity guarantees.
//!
//! These tests train small Gymnasium-backed runs, then alter their saved configuration,
//! metadata, manifests, or checkpoint bytes. They verify that evaluation and resume reject
//! incompatible or tampered artifacts before loading a family model, while valid same-identity
//! artifacts remain usable. The tests require the `gymnasium` feature; cases that need CPU-only
//! checkpoint formats are excluded when the `wedge` feature is enabled.

#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

#[cfg(unix)]
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

type IdentityMutationCase = (&'static str, fn(&mut oniro::RunConfig), &'static str);

#[must_use]
fn runtime_test_guard() -> serial::SerialGuard {
    static GUARD: serial::SerialLock = serial::SerialLock::new();
    GUARD.lock()
}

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

/// `config` moved to `algo`, a family that reads none of [`tiny_config`]'s REINFORCE `[train]`
/// keys, which are reset to their defaults.
#[must_use]
fn retarget(mut config: oniro::RunConfig, algo: &str) -> oniro::RunConfig {
    let defaults = oniro::TrainSection::default();
    config.train.algo = algo.to_string();
    config.train.episodes_per_update = defaults.episodes_per_update;
    config.train.max_episode_steps = defaults.max_episode_steps;
    config
}

fn train(root: &Path, slug: &str) -> PathBuf {
    oniro::run_training(&tiny_config(root, slug))
        .expect("artifact integrity fixture setup succeeds")
        .run_dir()
        .to_path_buf()
}

fn rewrite_config(run_dir: &Path, change: impl FnOnce(&mut oniro::RunConfig)) {
    let path = run_dir.join("config.toml");
    let mut config =
        oniro::RunConfig::load(&path).expect("artifact integrity fixture setup succeeds");
    change(&mut config);
    fs::write(
        path,
        config
            .to_toml_string()
            .expect("artifact integrity fixture setup succeeds"),
    )
    .expect("artifact integrity fixture setup succeeds");
}

#[cfg(not(feature = "wedge"))]
fn rewrite_json(path: &Path, change: impl FnOnce(&mut serde_json::Value)) {
    let mut value: serde_json::Value =
        serde_json::from_slice(&fs::read(path).expect("test fixture operation succeeds"))
            .expect("test fixture operation succeeds");
    change(&mut value);
    fs::write(
        path,
        serde_json::to_vec_pretty(&value).expect("test fixture operation succeeds"),
    )
    .expect("test fixture operation succeeds");
}

#[cfg(not(feature = "wedge"))]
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

#[cfg(not(feature = "wedge"))]
fn refresh_manifest_digest(run_dir: &Path, file: &str) {
    use sha2::{Digest, Sha256};

    let bytes =
        fs::read(run_dir.join("checkpoints").join(file)).expect("test fixture operation succeeds");
    let digest = format!("sha256:{}", lower_hex(&Sha256::digest(bytes)));
    rewrite_json(&run_dir.join("checkpoints/manifest.json"), |manifest| {
        manifest["file_sha256"][file] = digest.into();
    });
}

#[cfg(not(feature = "wedge"))]
#[must_use]
fn evaluation_config_digest(run_dir: &Path, concrete_tier: oniro::Tier) -> String {
    use sha2::{Digest, Sha256};

    let mut canonical = oniro::RunConfig::load(run_dir.join("config.toml"))
        .expect("test fixture operation succeeds");
    canonical.run.root = PathBuf::new();
    canonical.run.slug.clear();
    canonical.run.timestamp.clear();
    canonical.run.steps = 0;
    canonical.run.tier = concrete_tier;
    format!(
        "sha256:{}",
        lower_hex(&Sha256::digest(
            serde_json::to_vec(&canonical).expect("test fixture operation succeeds")
        ))
    )
}

fn forge_schema_four_downgrade_marker(run_dir: &Path) {
    let path = run_dir.join("checkpoints/meta.json");
    let mut meta: serde_json::Value = serde_json::from_slice(
        &fs::read(&path).expect("artifact integrity fixture setup succeeds"),
    )
    .expect("artifact integrity fixture setup succeeds");
    meta["schema_version"] = 4.into();
    meta.as_object_mut()
        .expect("artifact integrity fixture setup succeeds")
        .remove("artifact_manifest_schema");
    fs::write(
        path,
        serde_json::to_vec_pretty(&meta).expect("artifact integrity fixture setup succeeds"),
    )
    .expect("artifact integrity fixture setup succeeds");
}

#[test]
fn mutable_config_cannot_change_family_environment_shape_or_normalization_identity() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let cases: [IdentityMutationCase; 4] = [
        (
            "family",
            |config| config.train.algo = "ppo".to_string(),
            "`family`",
        ),
        (
            "environment",
            |config| config.train.env = "mountaincar".to_string(),
            "`environment`",
        ),
        (
            "shape",
            |config| config.train.hidden += 8,
            "`architecture_fingerprint`",
        ),
        (
            "epsilon",
            |config| config.train.normalize_epsilon = 1e-7,
            "`normalize_epsilon`",
        ),
    ];

    for (slug, mutate, field) in cases {
        let run_dir = train(tmp.path(), slug);
        rewrite_config(&run_dir, mutate);
        let error = oniro::evaluate_run(&run_dir, 1).expect_err("evaluate_run is refused");
        assert!(
            error.to_string().contains(field),
            "{slug} mutation was not rejected by pre-loader identity verification: {error}"
        );
        assert_eq!(
            error.phase(),
            None,
            "{slug} ingress failure must not masquerade as an operational evaluation failure"
        );
    }
}

#[test]
fn mutable_config_cannot_change_manifest_bound_evaluation_conditions() {
    type ConfigMutation = fn(&mut oniro::RunConfig);
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let cases: [(&str, ConfigMutation); 3] = [
        ("seed", |config| {
            config.run.seed = config.run.seed.wrapping_add(1);
        }),
        ("step-limit", |config| config.train.max_episode_steps += 1),
        ("discount", |config| config.train.gamma = 0.5),
    ];
    for (slug, mutate) in cases {
        let run_dir = train(tmp.path(), slug);
        rewrite_config(&run_dir, mutate);
        let error = oniro::evaluate_run(&run_dir, 1)
            .expect_err("mutated evaluation conditions must be refused");
        assert!(
            error
                .to_string()
                .contains("archived evaluation config differs from the committed specification"),
            "{slug} mutation reached a family loader: {error}"
        );
    }
}

#[test]
fn same_identity_checkpoint_byte_substitution_is_rejected_before_a_family_loader() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let run_dir = train(tmp.path(), "same-identity-byte-substitution");
    let policy = run_dir.join("checkpoints/policy.safetensors");
    let mut bytes = fs::read(&policy).expect("read succeeds");
    assert!(
        !bytes.is_empty(),
        "the trained policy fixture must contain bytes"
    );
    let index = bytes.len() / 2;
    bytes[index] ^= 1;
    fs::write(&policy, bytes).expect("write succeeds");

    let error = oniro::evaluate_run(&run_dir, 1)
        .expect_err("same-identity checkpoint byte substitution must fail closed");
    let message = error.to_string();
    assert!(
        message.contains("checkpoint integrity failed")
            && message.contains("policy.safetensors")
            && message.contains("SHA-256"),
        "artifact integrity verification must reject changed bytes before a family loader: {message}"
    );
}

#[cfg(not(feature = "wedge"))]
#[test]
fn manifest_digest_is_an_integrity_ledger_not_a_signature() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let run_a = train(tmp.path(), "integrity-ledger-a");
    let run_b = oniro::run_training(&tiny_config(tmp.path(), "integrity-ledger-b").with_seed(1))
        .expect("run_training succeeds")
        .run_dir()
        .to_path_buf();

    let policy_a = run_a.join("checkpoints/policy.safetensors");
    let policy_b = run_b.join("checkpoints/policy.safetensors");
    let replacement = fs::read(&policy_b).expect("read succeeds");
    assert_ne!(fs::read(&policy_a).expect("read succeeds"), replacement);
    fs::write(&policy_a, replacement).expect("write succeeds");
    refresh_manifest_digest(&run_a, "policy.safetensors");

    let report = oniro::evaluate_run(&run_a, 1)
        .expect("a manifest owner may intentionally replace same-identity bytes and re-seal them");
    assert_eq!(report.returns().len(), 1);
}

/// The seed `meta.json` reports is provenance a caller reads back, so a re-sealed metadata file
/// cannot contradict the seed the committed evaluation runs with.
#[cfg(not(feature = "wedge"))]
#[test]
fn resealed_metadata_cannot_contradict_the_committed_evaluation_seed() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let run_dir = train(tmp.path(), "seed-provenance");
    rewrite_json(&run_dir.join("checkpoints/meta.json"), |meta| {
        let seed = meta["seed"]
            .as_u64()
            .expect("the value is an unsigned integer");
        meta["seed"] = (seed + 1).into();
    });
    refresh_manifest_digest(&run_dir, "meta.json");

    let error = oniro::evaluate_run(&run_dir, 1).expect_err("evaluate_run is refused");
    assert!(
        matches!(&error, oniro::OniroError::ArtifactCompatibility(_))
            && error.to_string().contains("seed"),
        "a metadata seed that disagrees with the evaluation seed must be refused: {error}"
    );
}

#[test]
fn recorded_concrete_tier_overrides_mutable_requested_tier() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let run_dir = train(tmp.path(), "tier");
    rewrite_config(&run_dir, |config| config.run.tier = oniro::Tier::Gpu);
    let report = oniro::evaluate_run(&run_dir, 1)
        .expect("evaluation must use the committed Cpu tier, not edited TOML");
    assert_eq!(report.returns().len(), 1);
}

#[cfg(not(feature = "wedge"))]
#[test]
fn recorded_gpu_tier_fails_closed_when_this_build_cannot_dispatch_it() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let run_dir = train(tmp.path(), "unavailable-gpu-tier");
    let gpu_evaluation_digest = evaluation_config_digest(&run_dir, oniro::Tier::Gpu);

    rewrite_json(&run_dir.join("checkpoints/manifest.json"), |manifest| {
        manifest["identity"]["concrete_tier"] = "gpu".into();
        manifest["evaluation"]["config_sha256"] = gpu_evaluation_digest.into();
    });
    rewrite_json(&run_dir.join("checkpoints/meta.json"), |meta| {
        meta["resolved_tier"] = "gpu".into();
    });
    refresh_manifest_digest(&run_dir, "meta.json");

    let error = oniro::evaluate_run(&run_dir, 1).expect_err("evaluate_run is refused");
    assert_eq!(
        error.phase(),
        None,
        "admission failures are not trainer phases"
    );
    assert!(matches!(&error, oniro::OniroError::InvalidConfig(_)));
    assert!(
        error.to_string().contains("wedge") && error.to_string().contains("cargo feature"),
        "an unavailable recorded tier must fail before a backend loader: {error}"
    );
}

#[test]
fn incompatible_resume_fails_before_loading_the_ancestor_model() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let run_dir = train(tmp.path(), "ancestor");
    let requested = retarget(tiny_config(tmp.path(), "descendant"), "ppo");
    let error = oniro::run_training_resume(&requested, &run_dir)
        .expect_err("run_training_resume is refused");
    assert!(
        error.to_string().contains("`family`"),
        "cross-family resume reached a backend loader: {error}"
    );
    assert!(!tmp.path().join("00000000T000000Z-descendant").exists());
}

#[cfg(feature = "wedge")]
#[test]
fn resident_reinforce_and_dqn_cross_resume_are_rejected_before_burn_loading() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");

    let mut resident_reinforce = tiny_config(tmp.path(), "resident-reinforce");
    resident_reinforce.run.tier = oniro::Tier::Gpu;
    resident_reinforce.run.num_envs = 8;
    let reinforce_dir = oniro::run_training(&resident_reinforce)
        .expect("tiny resident REINFORCE ancestor")
        .run_dir()
        .to_path_buf();

    let mut requested_dqn = retarget(resident_reinforce, "dqn");
    requested_dqn.run.slug = "requested-dqn".to_string();
    let error = oniro::run_training_resume(&requested_dqn, &reinforce_dir)
        .expect_err("run_training_resume is refused");
    assert!(
        error.to_string().contains("`family`"),
        "resident REINFORCE -> DQN resume reached Burn loading: {error}"
    );

    let mut resident_dqn = retarget(tiny_config(tmp.path(), "resident-dqn"), "dqn");
    resident_dqn.run.tier = oniro::Tier::Gpu;
    resident_dqn.run.num_envs = 8;
    let dqn_dir = oniro::run_training(&resident_dqn)
        .expect("tiny resident DQN ancestor")
        .run_dir()
        .to_path_buf();
    let mut requested_reinforce = resident_dqn;
    requested_reinforce.run.slug = "requested-reinforce".to_string();
    requested_reinforce.train.algo = "reinforce".to_string();
    let error = oniro::run_training_resume(&requested_reinforce, &dqn_dir)
        .expect_err("run_training_resume is refused");
    assert!(
        error.to_string().contains("`family`"),
        "resident DQN -> REINFORCE resume reached Burn loading: {error}"
    );
}

#[test]
fn valid_same_identity_resume_and_evaluation_remain_supported() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let base = train(tmp.path(), "same-identity-base");
    let report = oniro::evaluate_run(&base, 1).expect("same-identity evaluation");
    assert_eq!(report.returns().len(), 1);
    assert_eq!(report.episodes(), 1);
    assert_eq!(report.evaluation_seed(), 0);
    assert_eq!(report.max_episode_steps(), 4);
    assert!(report.evaluation_config_sha256().starts_with("sha256:"));

    let child = oniro::run_training_resume(&tiny_config(tmp.path(), "same-identity-child"), &base)
        .expect("same-identity resume");
    assert!(child.run_dir().join("checkpoints/manifest.json").is_file());
}

/// `RunMeta` records the ancestor as JSON text, so a non-UTF-8 ancestor cannot be recorded. It must
/// be refused before training rather than after, when the run's work would be lost.
#[cfg(unix)]
#[test]
fn non_utf8_resume_path_is_refused_before_a_run_is_claimed() {
    use std::os::unix::ffi::OsStrExt;

    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let base = train(tmp.path(), "non-utf8-base");
    let ancestors = tempfile::tempdir().expect("tempdir succeeds");
    let ancestor = ancestors.path().join(OsStr::from_bytes(b"ancestor-\xff"));
    fs::rename(&base, &ancestor).expect("rename succeeds");
    let runs = tempfile::tempdir().expect("tempdir succeeds");

    let error = oniro::run_training_resume(&tiny_config(runs.path(), "non-utf8-child"), &ancestor)
        .expect_err("run_training_resume is refused");

    assert!(
        matches!(&error, oniro::OniroError::InvalidConfig(message) if message.contains("UTF-8")),
        "unexpected error: {error:?}"
    );
    assert_eq!(
        fs::read_dir(runs.path())
            .expect("read_dir succeeds")
            .count(),
        0,
        "a refused resume must not claim a run directory"
    );
}

#[test]
fn committed_generation_increments_across_resume_chain() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let base = train(tmp.path(), "generation-base");
    let resumed = oniro::run_training_resume(&tiny_config(tmp.path(), "generation-child"), &base)
        .expect("run_training_resume succeeds");
    let manifest: serde_json::Value = serde_json::from_slice(
        &fs::read(resumed.run_dir().join("checkpoints/manifest.json")).expect("read succeeds"),
    )
    .expect("from_slice succeeds");
    assert_eq!(manifest["generation"], 2);
}

#[test]
fn future_manifest_and_incomplete_generation_fail_before_loading() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");

    let future = train(tmp.path(), "future");
    let manifest_path = future.join("checkpoints/manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).expect("read succeeds"))
            .expect("from_slice succeeds");
    manifest["schema_version"] = 99.into();
    fs::write(
        &manifest_path,
        serde_json::to_vec(&manifest).expect("to_vec succeeds"),
    )
    .expect("write succeeds");
    fs::write(future.join("checkpoints/policy.safetensors"), b"bad").expect("write succeeds");
    let error = oniro::evaluate_run(&future, 1).expect_err("evaluate_run is refused");
    assert!(
        error
            .to_string()
            .contains("unsupported artifact manifest schema 99")
    );

    let incomplete = train(tmp.path(), "incomplete");
    fs::remove_file(incomplete.join("checkpoints/policy.safetensors"))
        .expect("remove_file succeeds");
    let error = oniro::evaluate_run(&incomplete, 1).expect_err("evaluate_run is refused");
    assert!(
        error.to_string().contains("generation 1 is incomplete")
            && error.to_string().contains("policy.safetensors")
    );
}

#[test]
fn new_manifest_backed_generation_cannot_downgrade_when_manifest_is_deleted() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let run_dir = train(tmp.path(), "manifest-downgrade");
    fs::remove_file(run_dir.join("checkpoints/manifest.json")).expect("remove_file succeeds");
    fs::write(
        run_dir.join("checkpoints/policy.safetensors"),
        b"same-shape substitution must not reach a loader",
    )
    .expect("write succeeds");

    let error = oniro::evaluate_run(&run_dir, 1)
        .expect_err("a new manifest-backed run cannot downgrade into legacy handling");
    let message = error.to_string();
    assert!(
        message.contains("schema 6") && message.contains("manifest"),
        "missing mandatory manifest must fail before checkpoint bytes are loaded: {message}"
    );
}

#[test]
fn rewritten_schema_four_and_schema_three_metadata_are_refused() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");

    let downgraded = train(tmp.path(), "forged-schema4");
    forge_schema_four_downgrade_marker(&downgraded);
    fs::remove_file(downgraded.join("checkpoints/manifest.json")).expect("remove_file succeeds");
    fs::write(
        downgraded.join("checkpoints/policy.safetensors"),
        b"same-identity substitution behind a forged legacy marker",
    )
    .expect("write succeeds");
    let error = oniro::evaluate_run(&downgraded, 1).expect_err("evaluate_run is refused");
    assert!(
        error
            .to_string()
            .contains("unsupported run metadata schema 4"),
        "rewriting current metadata as schema 4 must not bypass the digest manifest: {error}"
    );

    let ambiguous = train(tmp.path(), "legacy3");
    fs::remove_file(ambiguous.join("checkpoints/manifest.json")).expect("remove_file succeeds");
    let meta_path = ambiguous.join("checkpoints/meta.json");
    let current: serde_json::Value =
        serde_json::from_slice(&fs::read(&meta_path).expect("read succeeds"))
            .expect("from_slice succeeds");
    let legacy = serde_json::json!({
        "schema_version": 3,
        "algo": current["algo"],
        "env": current["env"],
        "seed": current["seed"],
        "iterations": current["iterations"],
        "resumed_from": current["resumed_from"],
        "final_metric": current["final_metric"],
        "checkpoints": current["checkpoints"],
    });
    // Literal schema-3 wire fixture: no concrete tier or normalization provenance.
    fs::write(
        &meta_path,
        serde_json::to_vec(&legacy).expect("to_vec succeeds"),
    )
    .expect("write succeeds");
    let error = oniro::evaluate_run(&ambiguous, 1).expect_err("evaluate_run is refused");
    assert!(
        error
            .to_string()
            .contains("unsupported run metadata schema 3")
    );
}
