use super::{
    ArchitectureDescriptor, ArtifactActionKind, ArtifactManifest, EvaluationSpec,
    MAX_ARTIFACT_FILES, MAX_JSON_REPLAY_BYTES, ReplayPayloadPolicy, RunIdentity,
};
use std::collections::BTreeMap;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs as unix_fs;
use std::path::Path;

#[test]
fn sha256_prefixed_renders_the_fips_180_abc_vector_in_lowercase_hex() {
    assert_eq!(
        super::sha256_prefixed(b"abc"),
        "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(super::lower_hex(&[0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
}

#[cfg(unix)]
#[test]
fn atomic_writer_refuses_a_symlinked_parent_without_touching_its_target() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let external = dir.path().join("external");
    fs::create_dir(&external).expect("create_dir succeeds");
    let external_target = external.join("authoritative.json");
    fs::write(&external_target, b"external-original\n").expect("write succeeds");
    let linked_parent = dir.path().join("claimed-run");
    unix_fs::symlink(&external, &linked_parent).expect("symlink succeeds");

    let error = super::atomic_write(
        &linked_parent.join("authoritative.json"),
        b"attacker-controlled replacement\n",
        "symlink-race fixture",
    )
    .expect_err("artifact writes must not follow a replaced parent directory symlink");

    assert!(error.to_string().contains("symlink"), "{error}");
    assert_eq!(
        fs::read(&external_target).expect("read succeeds"),
        b"external-original\n",
        "a refused artifact write must not mutate the symlink target"
    );
}

#[test]
fn public_metadata_save_refuses_every_non_finite_final_metric() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    for (index, final_metric) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        let meta = super::RunMeta {
            schema_version: super::RunMeta::SCHEMA_VERSION,
            algo: "reinforce".to_string(),
            env: "cartpole".to_string(),
            seed: 7,
            iterations: 1,
            resumed_from: None,
            final_metric,
            checkpoints: vec!["policy.safetensors".to_string()],
            resolved_tier: crate::Tier::Cpu,
            normalize_obs: false,
            normalize_reward: false,
            normalize_epsilon: 1e-8,
            artifact_manifest_schema: Some(ArtifactManifest::SCHEMA_VERSION),
            obs_layout_fingerprint: None,
        };
        let path = dir.path().join(format!("invalid-{index}.json"));
        let error = meta
            .save(&path)
            .expect_err("public save must reject a non-finite metric");
        assert!(error.to_string().contains("final_metric"), "got: {error}");
        assert!(!path.exists(), "validation must precede file creation");
    }
}

#[test]
fn architecture_fingerprint_is_canonical_and_shape_only() {
    let config = crate::RunConfig::default().with_tier(crate::Tier::Cpu);
    let identity = RunIdentity::from_config(&config, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    assert_eq!(identity.action_kind, ArtifactActionKind::Discrete);
    assert_eq!(
        identity.architecture_fingerprint,
        "sha256:d5ba1681f65b45ab22b6335a17d09e8b9c99b119b3c2f767ea2355d3794e4173"
    );

    let scheduling_only = config
        .clone()
        .with_steps(999)
        .with_seed(u64::MAX)
        .with_run_root("elsewhere");
    let scheduling_identity = RunIdentity::from_config(&scheduling_only, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    assert_eq!(
        identity.architecture_fingerprint,
        scheduling_identity.architecture_fingerprint
    );

    let mut changed_shape = config;
    changed_shape.train.hidden += 1;
    let changed = RunIdentity::from_config(&changed_shape, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    assert_ne!(
        identity.architecture_fingerprint,
        changed.architecture_fingerprint
    );
}

#[test]
fn q_learning_identity_uses_fixed_table_shape_and_transition_evaluation_limit() {
    let mut config = crate::RunConfig::default().with_tier(crate::Tier::Cpu);
    config.train.algo = "q_learning".to_string();
    config.train.env = "taxi".to_string();
    config.q_learning = Some(crate::QLearningSection::default());
    let identity = RunIdentity::from_config(&config, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    let descriptor = serde_json::to_value(
        ArchitectureDescriptor::from_config(&config, ArtifactActionKind::Discrete)
            .expect("ArchitectureDescriptor::from_config succeeds"),
    )
    .expect("to_value succeeds");
    assert_eq!(descriptor["shape"]["family"], "q_learning");
    assert_eq!(descriptor["shape"]["states"], 500);
    assert_eq!(descriptor["shape"]["actions"], 6);

    let mut ignored_hidden = config.clone();
    ignored_hidden.train.hidden += 8;
    let ignored = RunIdentity::from_config(&ignored_hidden, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    assert_eq!(
        identity.architecture_fingerprint,
        ignored.architecture_fingerprint
    );

    let evaluation = EvaluationSpec::from_config(&config, crate::Tier::Cpu)
        .expect("EvaluationSpec::from_config succeeds");
    assert_eq!(evaluation.max_episode_steps, 200);

    let mut changed_schedule = config;
    changed_schedule
        .q_learning
        .as_mut()
        .expect("the value is present")
        .epsilon_floor = 0.1;
    let changed_evaluation = EvaluationSpec::from_config(&changed_schedule, crate::Tier::Cpu)
        .expect("EvaluationSpec::from_config succeeds");
    assert_ne!(evaluation.config_sha256, changed_evaluation.config_sha256);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential scenario; each expectation states its reason on its own line"
)]
fn manifest_round_trip_is_frozen_and_future_versions_fail_first() {
    let config = crate::RunConfig::default().with_tier(crate::Tier::Cpu);
    let identity = RunIdentity::from_config(&config, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    let evaluation = EvaluationSpec::from_config(&config, crate::Tier::Cpu)
        .expect("EvaluationSpec::from_config succeeds");
    let manifest = ArtifactManifest::try_new(
        identity,
        evaluation,
        1,
        vec!["policy.safetensors".to_string(), "meta.json".to_string()],
    )
    .expect("ArtifactManifest::try_new succeeds")
    .with_file_sha256(BTreeMap::from([
        (
            "meta.json".to_string(),
            format!("sha256:{}", "0".repeat(64)),
        ),
        (
            "policy.safetensors".to_string(),
            format!("sha256:{}", "1".repeat(64)),
        ),
    ]))
    .expect("with_file_sha256 succeeds");
    let bytes = serde_json::to_vec_pretty(&manifest).expect("to_vec_pretty succeeds");
    assert_eq!(
        ArtifactManifest::from_slice(&bytes).expect("ArtifactManifest::from_slice succeeds"),
        manifest
    );
    let frozen = br#"{
          "schema_version": 3,
          "generation": 1,
          "identity": {
            "schema_version": 1,
            "family": "reinforce",
            "environment": "cartpole",
            "action_kind": "discrete",
            "concrete_tier": "cpu",
            "normalize_obs": false,
            "normalize_reward": false,
            "normalize_epsilon": 1e-8,
            "architecture_fingerprint": "sha256:d5ba1681f65b45ab22b6335a17d09e8b9c99b119b3c2f767ea2355d3794e4173"
          },
          "evaluation": {
            "schema_version": 2,
            "config_sha256": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
            "seed": 0,
            "max_episode_steps": 500
          },
          "required_files": ["meta.json", "policy.safetensors"],
          "file_sha256": {
            "meta.json": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
            "policy.safetensors": "sha256:1111111111111111111111111111111111111111111111111111111111111111"
          },
          "replay": {"format": "json-v1", "max_bytes": 1073741824}
        }"#;
    let mut frozen: serde_json::Value =
        serde_json::from_slice(frozen).expect("from_slice succeeds");
    frozen["evaluation"]["config_sha256"] = manifest.evaluation.config_sha256.clone().into();
    assert_eq!(
        ArtifactManifest::from_slice(&serde_json::to_vec(&frozen).expect("to_vec succeeds"))
            .expect("ArtifactManifest::from_slice succeeds"),
        manifest
    );

    let mut evaluation_v1: serde_json::Value =
        serde_json::from_slice(&bytes).expect("from_slice succeeds");
    evaluation_v1["evaluation"]["schema_version"] = 1.into();
    let error =
        ArtifactManifest::from_slice(&serde_json::to_vec(&evaluation_v1).expect("to_vec succeeds"))
            .expect_err("ArtifactManifest::from_slice is refused");
    assert!(
        error
            .to_string()
            .contains("unsupported evaluation specification schema 1"),
        "evaluation specification schema 1 must be refused explicitly: {error}"
    );

    let mut digest_free_v1: serde_json::Value =
        serde_json::from_slice(&bytes).expect("from_slice succeeds");
    digest_free_v1["schema_version"] = 1.into();
    digest_free_v1
        .as_object_mut()
        .expect("as_object_mut succeeds")
        .remove("file_sha256");
    let error = ArtifactManifest::from_slice(
        &serde_json::to_vec(&digest_free_v1).expect("to_vec succeeds"),
    )
    .expect_err("ArtifactManifest::from_slice is refused");
    assert!(
        error
            .to_string()
            .contains("unsupported artifact manifest schema 1"),
        "digest-free schema 1 must be refused explicitly: {error}"
    );

    let mut future: serde_json::Value =
        serde_json::from_slice(&bytes).expect("from_slice succeeds");
    future["schema_version"] = 4.into();
    future["identity"] = serde_json::json!({});
    let error =
        ArtifactManifest::from_slice(&serde_json::to_vec(&future).expect("to_vec succeeds"))
            .expect_err("ArtifactManifest::from_slice is refused");
    assert!(
        error
            .to_string()
            .contains("unsupported artifact manifest schema 4"),
        "future version must fail before identity defaults/fields: {error}"
    );
}

#[test]
fn manifest_refuses_paths_and_unknown_replay_policy() {
    let config = crate::RunConfig::default().with_tier(crate::Tier::Cpu);
    let identity = RunIdentity::from_config(&config, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    let evaluation = EvaluationSpec::from_config(&config, crate::Tier::Cpu)
        .expect("EvaluationSpec::from_config succeeds");
    ArtifactManifest::try_new(
        identity.clone(),
        evaluation.clone(),
        1,
        vec!["../weights".to_string()],
    )
    .expect_err("ArtifactManifest::try_new is refused");
    let mut manifest = ArtifactManifest::try_new(
        identity,
        evaluation,
        1,
        vec!["policy.safetensors".to_string()],
    )
    .expect("ArtifactManifest::try_new succeeds");
    assert_eq!(manifest.replay.max_bytes, MAX_JSON_REPLAY_BYTES);
    manifest.replay.max_bytes = 64 * 1024 * 1024;
    assert!(manifest.validate_draft().is_err());
    manifest.replay = ReplayPayloadPolicy {
        format: "json-v2".to_string(),
        max_bytes: MAX_JSON_REPLAY_BYTES,
    };
    assert!(manifest.validate_draft().is_err());
}

#[test]
fn evaluation_spec_ignores_output_identity_but_binds_runtime_conditions() {
    let config = crate::RunConfig::default().with_tier(crate::Tier::Cpu);
    let base = EvaluationSpec::from_config(&config, crate::Tier::Cpu)
        .expect("EvaluationSpec::from_config succeeds");

    let output_only = config
        .clone()
        .with_run_root("different-root")
        .with_slug("different-slug")
        .with_timestamp("different-time")
        .with_steps(99);
    assert_eq!(
        EvaluationSpec::from_config(&output_only, crate::Tier::Cpu)
            .expect("EvaluationSpec::from_config succeeds"),
        base
    );

    let mut changed = config;
    changed.run.seed += 1;
    assert_ne!(
        EvaluationSpec::from_config(&changed, crate::Tier::Cpu)
            .expect("EvaluationSpec::from_config succeeds"),
        base
    );
    changed.run.seed -= 1;
    changed.train.max_episode_steps += 1;
    assert_ne!(
        EvaluationSpec::from_config(&changed, crate::Tier::Cpu)
            .expect("EvaluationSpec::from_config succeeds"),
        base
    );
}

#[test]
fn evaluation_spec_records_the_family_checkpoint_step_limit() {
    let mut config = crate::RunConfig::default().with_tier(crate::Tier::Cpu);
    config.train.max_episode_steps = 37;

    assert_eq!(
        EvaluationSpec::from_config(&config, crate::Tier::Cpu)
            .expect("EvaluationSpec::from_config succeeds")
            .schema_version,
        2,
        "the family-selected horizon changes evaluation-spec semantics and must be versioned"
    );

    for family in ["reinforce", "dreamer", "tdmpc2"] {
        config.train.algo = family.to_string();
        assert_eq!(
            EvaluationSpec::from_config(&config, crate::Tier::Cpu)
                .expect("EvaluationSpec::from_config succeeds")
                .max_episode_steps,
            37,
            "{family} checkpoint evaluation is capped by [train] max_episode_steps"
        );
    }

    config.train.algo = "ppo".to_string();
    config.ppo.eval_max_steps = 41;
    assert_eq!(
        EvaluationSpec::from_config(&config, crate::Tier::Cpu)
            .expect("EvaluationSpec::from_config succeeds")
            .max_episode_steps,
        41
    );

    config.train.algo = "sac".to_string();
    config.sac.eval_max_steps = 43;
    assert_eq!(
        EvaluationSpec::from_config(&config, crate::Tier::Cpu)
            .expect("EvaluationSpec::from_config succeeds")
            .max_episode_steps,
        43
    );

    config.train.algo = "dqn".to_string();
    config.dqn.eval_steps = 47;
    assert_eq!(
        EvaluationSpec::from_config(&config, crate::Tier::Gpu)
            .expect("EvaluationSpec::from_config succeeds")
            .max_episode_steps,
        47
    );
}

#[test]
fn manifest_requires_one_valid_digest_per_required_file() {
    let config = crate::RunConfig::default().with_tier(crate::Tier::Cpu);
    let identity = RunIdentity::from_config(&config, crate::Tier::Cpu)
        .expect("RunIdentity::from_config succeeds");
    let evaluation = EvaluationSpec::from_config(&config, crate::Tier::Cpu)
        .expect("EvaluationSpec::from_config succeeds");
    let draft = ArtifactManifest::try_new(
        identity,
        evaluation,
        1,
        vec!["policy.safetensors".to_string()],
    )
    .expect("ArtifactManifest::try_new succeeds");
    assert!(
        draft.validate().is_err(),
        "a digest-free wire manifest is invalid"
    );
    let duplicate_required = ArtifactManifest {
        required_files: vec![
            "policy.safetensors".to_string(),
            "policy.safetensors".to_string(),
        ],
        file_sha256: BTreeMap::from([
            (
                "policy.safetensors".to_string(),
                format!("sha256:{}", "0".repeat(64)),
            ),
            (
                "ignored.safetensors".to_string(),
                format!("sha256:{}", "1".repeat(64)),
            ),
        ]),
        ..draft.clone()
    };
    assert!(
        duplicate_required.validate().is_err(),
        "duplicate required files must not hide an extra digest key"
    );
    draft
        .clone()
        .with_file_sha256(BTreeMap::from([(
            "other.safetensors".to_string(),
            format!("sha256:{}", "0".repeat(64)),
        )]))
        .expect_err("with_file_sha256 is refused");
    draft
        .with_file_sha256(BTreeMap::from([(
            "policy.safetensors".to_string(),
            "sha256:not-a-digest".to_string(),
        )]))
        .expect_err("with_file_sha256 is refused");
}

#[test]
fn metadata_manifest_requirement_is_frozen_and_future_schema_fails_first() {
    let current = br#"{
          "schema_version": 6,
          "algo": "reinforce",
          "env": "cartpole",
          "seed": 7,
          "iterations": 3,
          "resumed_from": null,
          "final_metric": 1.5,
          "checkpoints": ["policy.safetensors"],
          "resolved_tier": "cpu",
          "normalize_obs": false,
          "normalize_reward": false,
          "normalize_epsilon": 1e-8,
          "artifact_manifest_schema": 3
        }"#;
    let current = super::RunMeta::from_slice(current).expect("RunMeta::from_slice succeeds");
    assert_eq!(current.schema_version, super::RunMeta::SCHEMA_VERSION);
    assert_eq!(
        current.artifact_manifest_schema,
        Some(ArtifactManifest::SCHEMA_VERSION)
    );

    let schema_four = br#"{
          "schema_version": 4,
          "algo": "reinforce",
          "env": "cartpole",
          "seed": 7,
          "iterations": 3,
          "resumed_from": null,
          "final_metric": 1.5,
          "checkpoints": ["policy.safetensors"],
          "resolved_tier": "cpu",
          "normalize_obs": false,
          "normalize_reward": false,
          "normalize_epsilon": 1e-8
        }"#;
    let schema_four_error =
        super::RunMeta::from_slice(schema_four).expect_err("RunMeta::from_slice is refused");
    assert!(
        schema_four_error
            .to_string()
            .contains("unsupported run metadata schema 4")
    );

    let mut schema_five = serde_json::to_value(&current).expect("to_value succeeds");
    schema_five["schema_version"] = 5.into();
    schema_five["artifact_manifest_schema"] = 2.into();
    let error =
        super::RunMeta::from_slice(&serde_json::to_vec(&schema_five).expect("to_vec succeeds"))
            .expect_err("schema-5 metadata cannot provide the schema-3 evaluation binding");
    assert!(
        error
            .to_string()
            .contains("unsupported run metadata schema 5"),
        "schema-5 metadata must be refused explicitly: {error}"
    );

    for marker in [
        serde_json::Value::Null,
        serde_json::json!(1),
        serde_json::json!(2),
    ] {
        let mut malformed = serde_json::to_value(&current).expect("to_value succeeds");
        malformed["artifact_manifest_schema"] = marker;
        let error =
            super::RunMeta::from_slice(&serde_json::to_vec(&malformed).expect("to_vec succeeds"))
                .expect_err("RunMeta::from_slice is refused");
        assert!(
            error
                .to_string()
                .contains("requires artifact manifest schema 3"),
            "current metadata must bind the required manifest version: {error}"
        );
    }

    let future = br#"{"schema_version":99}"#;
    let error = super::RunMeta::from_slice(future).expect_err("RunMeta::from_slice is refused");
    assert!(
        error
            .to_string()
            .contains("unsupported run metadata schema 99")
    );
}

#[must_use]
fn schema_fixture(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/run_metadata_schemas")
        .join(name);
    fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

#[must_use]
fn api_policy() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/api_policy.md");
    fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

/// The fingerprint `meta_v6_obs_layout.json` records: CartPole's single four-wide state.
const CARTPOLE_LAYOUT_FINGERPRINT: &str =
    "sha256:42924e8a5e3e3ffc035ff46514281c1abbbb64242cb814c900602ad8be9c12b6";

/// `docs/api_policy.md` ("Versioned artifact refusal"): the `meta.json` fixtures for schemas 2–5
/// and 7 are refused as an artifact-compatibility error with the documented message, and the
/// policy quotes that message.
#[test]
fn every_refused_metadata_schema_fixture_is_refused_with_the_documented_message() {
    let policy = api_policy();
    assert!(
        policy.contains("`unsupported run metadata schema <n> (supported: [6])`"),
        "docs/api_policy.md must quote the metadata refusal"
    );
    assert!(policy.contains("`run metadata has no valid integer schema_version`"));
    for version in [2_u32, 3, 4, 5, 7] {
        let bytes = schema_fixture(&format!("meta_v{version}.json"));
        let recorded: serde_json::Value =
            serde_json::from_slice(&bytes).expect("from_slice succeeds");
        assert_eq!(
            recorded["schema_version"], version,
            "fixture names its version"
        );
        let error = super::RunMeta::from_slice(&bytes)
            .expect_err("a refused metadata schema must not load");
        assert!(
            matches!(error, crate::OniroError::ArtifactCompatibility(_)),
            "schema {version} refusal kind: {error:?}"
        );
        assert_eq!(
            error.to_string(),
            format!(
                "artifact compatibility error: unsupported run metadata schema {version} \
                 (supported: [6])"
            ),
        );
    }

    let mut unversioned: serde_json::Value =
        serde_json::from_slice(&schema_fixture("meta_v6.json")).expect("from_slice succeeds");
    unversioned
        .as_object_mut()
        .expect("as_object_mut succeeds")
        .remove("schema_version");
    let error =
        super::RunMeta::from_slice(&serde_json::to_vec(&unversioned).expect("to_vec succeeds"))
            .expect_err("unversioned metadata must not load");
    assert_eq!(
        error.to_string(),
        "artifact compatibility error: run metadata has no valid integer schema_version"
    );
}

#[test]
fn schema_six_fixtures_are_accepted_with_and_without_a_layout_fingerprint() {
    let unrecorded = super::RunMeta::from_slice(&schema_fixture("meta_v6.json"))
        .expect("RunMeta::from_slice succeeds");
    assert_eq!(unrecorded.schema_version, super::RunMeta::SCHEMA_VERSION);
    assert_eq!(unrecorded.obs_layout_fingerprint, None);
    // An absent fingerprint is not written back as a key.
    assert!(
        !String::from_utf8(serde_json::to_vec_pretty(&unrecorded).expect("to_vec_pretty succeeds"))
            .expect("from_utf8 succeeds")
            .contains("obs_layout_fingerprint")
    );

    let current = super::RunMeta::from_slice(&schema_fixture("meta_v6_obs_layout.json"))
        .expect("RunMeta::from_slice succeeds");
    assert_eq!(
        current.obs_layout_fingerprint.as_deref(),
        Some(CARTPOLE_LAYOUT_FINGERPRINT)
    );
    let round_trip = serde_json::to_vec_pretty(&current).expect("to_vec_pretty succeeds");
    assert_eq!(
        super::RunMeta::from_slice(&round_trip).expect("RunMeta::from_slice succeeds"),
        current
    );
}

#[test]
fn observation_layout_is_env_derived() {
    use crate::toolkit::obs_layout::ObsLayout;

    let mut config = crate::RunConfig::default();
    assert_eq!(config.train.env, "cartpole");
    let state = super::observation_layout(&config, crate::Tier::Cpu)
        .expect("observation_layout succeeds")
        .expect("a vector env has a layout");
    assert_eq!(
        state,
        ObsLayout::state(4).expect("ObsLayout::state succeeds")
    );
    assert_eq!(
        super::obs_layout_fingerprint(&state),
        CARTPOLE_LAYOUT_FINGERPRINT
    );
    assert_eq!(
        super::observation_layout(&config, crate::Tier::Gpu).expect("observation_layout succeeds"),
        Some(state),
        "a resident state observation is the same vector"
    );

    config.train.pixel = Some(16);
    assert_eq!(
        super::observation_layout(&config, crate::Tier::Cpu).expect("observation_layout succeeds"),
        Some(ObsLayout::pixels(2, 16, 16).expect("ObsLayout::pixels succeeds"))
    );
    // The resident frame stack: CartPole renders 2 channels, one frame; Flappy stacks 4 frames
    // of 1 channel. Without `wedge` no resident pixel run exists to describe.
    let resident = |env: &str| {
        let mut config = config.clone();
        config.train.env = env.to_string();
        super::observation_layout(&config, crate::Tier::Gpu).expect("observation_layout succeeds")
    };
    #[cfg(feature = "wedge")]
    {
        assert_eq!(
            resident("cartpole"),
            Some(ObsLayout::pixels(2, 16, 16).expect("ObsLayout::pixels succeeds"))
        );
        assert_eq!(
            resident("flappy"),
            Some(ObsLayout::pixels(4, 16, 16).expect("ObsLayout::pixels succeeds"))
        );
    }
    #[cfg(not(feature = "wedge"))]
    assert_eq!(resident("cartpole"), None);
    super::observation_layout(&config, crate::Tier::Auto)
        .expect_err("a layout needs a concrete tier");

    config.train.pixel = None;
    config.train.env = "no-such-env".to_string();
    super::observation_layout(&config, crate::Tier::Cpu)
        .expect_err("an unknown environment has no layout");
}

#[test]
fn layout_fingerprint_matches_and_refuses_a_mismatch_or_an_absent_record() {
    use crate::toolkit::obs_layout::ObsLayout;

    let cartpole = ObsLayout::state(4).expect("ObsLayout::state succeeds");
    let recorded = super::RunMeta::from_slice(&schema_fixture("meta_v6_obs_layout.json"))
        .expect("RunMeta::from_slice succeeds");
    recorded
        .ensure_obs_layout_matches(Some(&cartpole))
        .expect("the recorded layout matches");

    let wider = ObsLayout::state(5).expect("ObsLayout::state succeeds");
    let error = recorded
        .ensure_obs_layout_matches(Some(&wider))
        .expect_err("a different layout is refused");
    assert!(matches!(error, crate::OniroError::ArtifactCompatibility(_)));
    assert_eq!(
        error.to_string(),
        format!(
            "artifact compatibility error: observation layout fingerprint mismatch for env \
             \"cartpole\": meta.json records {CARTPOLE_LAYOUT_FINGERPRINT}, but the current \
             layout is {} ({})",
            wider.canonical_json(),
            super::obs_layout_fingerprint(&wider)
        )
    );
    let error = recorded
        .ensure_obs_layout_matches(None)
        .expect_err("a recorded layout with none now is refused");
    assert!(matches!(error, crate::OniroError::ArtifactCompatibility(_)));
    assert!(
        error
            .to_string()
            .ends_with("but the current layout is undescribed")
    );

    let absent = super::RunMeta::from_slice(&schema_fixture("meta_v6.json"))
        .expect("RunMeta::from_slice succeeds");
    absent
        .ensure_obs_layout_matches(None)
        .expect("a run without a layout records none");
    let error = absent
        .ensure_obs_layout_matches(Some(&cartpole))
        .expect_err("a missing fingerprint is refused when a layout exists");
    assert!(matches!(error, crate::OniroError::ArtifactCompatibility(_)));
    assert_eq!(
        error.to_string(),
        format!(
            "artifact compatibility error: observation layout fingerprint missing for env \
             \"cartpole\": meta.json records none, but the current layout is {} \
             ({CARTPOLE_LAYOUT_FINGERPRINT})",
            cartpole.canonical_json()
        )
    );
}

#[test]
fn malformed_layout_fingerprints_are_refused_on_read_and_save() {
    for malformed in [
        "",
        "42924e8a",
        "sha256:xyz",
        "md5:42924e8a5e3e3ffc035ff46514281c1a",
    ] {
        let mut wire: serde_json::Value =
            serde_json::from_slice(&schema_fixture("meta_v6_obs_layout.json"))
                .expect("from_slice succeeds");
        wire["obs_layout_fingerprint"] = malformed.into();
        let error =
            super::RunMeta::from_slice(&serde_json::to_vec(&wire).expect("to_vec succeeds"))
                .expect_err("a malformed fingerprint must not load");
        assert_eq!(
            error.to_string(),
            "artifact compatibility error: run metadata obs_layout_fingerprint must be `sha256:` \
             plus 64 lowercase hex digits",
            "{malformed:?}"
        );
    }
    let mut meta = super::RunMeta::from_slice(&schema_fixture("meta_v6.json"))
        .expect("RunMeta::from_slice succeeds");
    meta.obs_layout_fingerprint = Some("sha256:short".to_string());
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    assert!(meta.save(tmp.path().join("meta.json")).is_err());
    assert!(!tmp.path().join("meta.json").exists());
}

#[test]
fn metadata_checkpoint_ledger_is_bounded_and_path_safe() {
    let base = serde_json::json!({
        "schema_version": 6,
        "algo": "reinforce",
        "env": "cartpole",
        "seed": 7,
        "iterations": 3,
        "resumed_from": null,
        "final_metric": 1.5,
        "checkpoints": ["policy.safetensors"],
        "resolved_tier": "cpu",
        "normalize_obs": false,
        "normalize_reward": false,
        "normalize_epsilon": 1e-8,
        "artifact_manifest_schema": 3
    });
    let invalid_checkpoint_ledgers = [
        serde_json::json!([]),
        serde_json::json!(["."]),
        serde_json::json!([".."]),
        serde_json::json!(["../outside.safetensors"]),
        serde_json::json!(["policy.safetensors", "policy.safetensors"]),
        serde_json::Value::Array(
            (0..MAX_ARTIFACT_FILES)
                .map(|index| serde_json::Value::String(format!("file-{index}.bpk")))
                .collect(),
        ),
    ];
    for checkpoints in invalid_checkpoint_ledgers {
        let mut wire = base.clone();
        wire["checkpoints"] = checkpoints;
        assert!(
            super::RunMeta::from_slice(&serde_json::to_vec(&wire).expect("to_vec succeeds"))
                .is_err(),
            "invalid checkpoint ledger must fail: {wire}"
        );
    }
}

/// Digests compare as strings, so an uppercase spelling of a matching hash would pass
/// validation and then fail every comparison.
#[test]
fn digests_accept_only_the_lowercase_form_the_writer_emits() {
    let digest = super::sha256_prefixed(b"artifact");
    super::validate_sha256("digest", &digest).expect("validate_sha256 succeeds");

    let upper = format!("sha256:{}", digest["sha256:".len()..].to_uppercase());
    let error = super::validate_sha256("digest", &upper)
        .expect_err("validate_sha256 is refused")
        .to_string();
    assert!(error.contains("64 lowercase hex digits"), "{error}");
}
