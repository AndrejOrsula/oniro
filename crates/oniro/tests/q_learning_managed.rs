//! Managed lifecycle checks for Taxi Q-learning.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::{OniroError, QLearningSection, RunConfig, Tier};
use std::fs;
use std::path::Path;

static RUN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn config(root: &Path, slug: &str, steps: u64) -> RunConfig {
    let mut config = RunConfig::default()
        .with_run_root(root.to_path_buf())
        .with_slug(slug.to_string())
        .with_timestamp("2000-01-15T00-00-00Z".to_string())
        .with_steps(steps)
        .with_tier(Tier::Cpu);
    config.train.algo = "q_learning".into();
    config.train.env = "taxi".into();
    config.run.seed = 2_026_101_503;
    config.run.num_envs = 1;
    config.q_learning = Some(QLearningSection::default());
    config
}

#[test]
fn managed_taxi_trains_evaluates_resumes_and_rejects_changed_or_corrupt_state() {
    let _guard = RUN_GUARD.lock();
    let root = tempfile::tempdir().expect("tempdir succeeds");

    let base_config = config(root.path(), "taxi_base", 9);
    let base = oniro::run_training(&base_config).expect("managed Taxi Q-learning run");
    let manifest_path = base.checkpoint_set_dir().join("manifest.json");
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).expect("read succeeds"))
            .expect("from_slice succeeds");
    assert!(manifest["file_sha256"]["policy.safetensors"].is_string());
    assert!(manifest["file_sha256"]["q_learning_state.json"].is_string());

    let state_path = base.checkpoint_set_dir().join("q_learning_state.json");
    let state: serde_json::Value =
        serde_json::from_slice(&fs::read(&state_path).expect("read succeeds"))
            .expect("from_slice succeeds");
    assert_eq!(state["cumulative_transitions"], 9);
    assert!(
        state["next_reset_index"]
            .as_u64()
            .expect("the value is an unsigned integer")
            >= 1
    );

    let evaluation = oniro::evaluate_run(base.run_dir(), 3).expect("raw Taxi managed evaluation");
    assert_eq!(evaluation.algo(), "q_learning");
    assert_eq!(evaluation.env(), "taxi");
    assert_eq!(evaluation.returns().len(), 3);
    assert!(evaluation.returns().iter().all(|value| value.is_finite()));

    let mut changed_recipe = config(root.path(), "taxi_changed", 3);
    changed_recipe
        .q_learning
        .as_mut()
        .expect("the value is present")
        .epsilon_floor = 0.1;
    let recipe_error = oniro::run_training_resume(&changed_recipe, base.run_dir())
        .expect_err("a changed epsilon recipe must be refused");
    assert!(
        recipe_error.to_string().contains("q_learning"),
        "changed trainer recipe should be refused before training: {recipe_error:?}"
    );

    let resumed =
        oniro::run_training_resume(&config(root.path(), "taxi_resume", 5), base.run_dir())
            .expect("same Taxi recipe resumes from verified checkpoint");
    let resumed_state: serde_json::Value = serde_json::from_slice(
        &fs::read(resumed.checkpoint_set_dir().join("q_learning_state.json"))
            .expect("read succeeds"),
    )
    .expect("from_slice succeeds");
    assert_eq!(resumed_state["cumulative_transitions"], 14);

    let policy_path = resumed.checkpoint_set_dir().join("policy.safetensors");
    let mut corrupt = fs::read(&policy_path).expect("read succeeds");
    let last = corrupt
        .last_mut()
        .expect("policy checkpoint fixture must not be empty");
    *last ^= 0x80;
    fs::write(policy_path, corrupt).expect("write succeeds");
    let corruption_error = oniro::run_training_resume(
        &config(root.path(), "taxi_corrupt_child", 2),
        resumed.run_dir(),
    )
    .expect_err("a corrupt managed table must fail integrity verification");
    assert!(
        matches!(&corruption_error, OniroError::ArtifactCompatibility(_)),
        "corrupt table must be rejected by managed artifact verification: {corruption_error:?}"
    );
}
