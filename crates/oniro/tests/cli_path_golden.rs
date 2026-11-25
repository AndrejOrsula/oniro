//! Expected metrics from the CLI's Gymnasium-backed `run_training` path.
//!
//! Checks discrete and continuous actions, config handling, registry selection, lane construction,
//! and training together.
//!
//! These small configs check stable behavior and finite metrics; they do not show that REINFORCE
//! learns CartPole or Pendulum.
//!
//! To print expected metrics, run
//! `cargo test --test cli_path_golden capture_golden -- --ignored --nocapture`.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

mod common;

use oniro::{RunConfig, Tier};
use std::fs;
use std::path::Path;

static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

/// Small config for checking CLI metrics. Discrete uses the `cartpole` default; continuous uses
/// `pendulum`. Both use the default `reinforce` algorithm and omit extra sections.
#[must_use]
fn tiny_config(root: &Path, slug: &str) -> RunConfig {
    let mut config = RunConfig::default()
        .with_run_root(root.to_path_buf())
        .with_slug(slug.to_string())
        .with_timestamp("2000-01-09T00-00-00Z".to_string())
        .with_steps(3)
        .with_tier(Tier::Cpu);
    config.run.seed = 7;
    config.train.hidden = 8;
    config.train.episodes_per_update = 1;
    config.train.max_episode_steps = 10;
    config
}

#[must_use]
fn discrete_config(root: &Path) -> RunConfig {
    // `env` and `algo` are both the `RunConfig` default (cartpole / reinforce).
    tiny_config(root, "cli_path_golden_discrete")
}

#[must_use]
fn continuous_config(root: &Path) -> RunConfig {
    let mut config = tiny_config(root, "cli_path_golden_continuous");
    config.train.env = "pendulum".to_string();
    // Continuous REINFORCE sizes its network and update batch in `[reinforce_continuous]`.
    let defaults = oniro::TrainSection::default();
    config.train.hidden = defaults.hidden;
    config.train.episodes_per_update = defaults.episodes_per_update;
    config
}

/// Prints the expected metrics. Run with
/// `cargo test --test cli_path_golden capture_golden -- --ignored --nocapture`.
#[test]
#[ignore = "prints metrics for updating the expected results"]
fn capture_golden() {
    let _guard = train_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");

    let discrete = oniro::run_training(&discrete_config(&root)).expect("run_training succeeds");
    let discrete_metrics =
        fs::read_to_string(discrete.metrics_path()).expect("read_to_string succeeds");
    println!("--- GOLDEN_DISCRETE_METRICS ---");
    println!("{discrete_metrics:?}");

    let continuous = oniro::run_training(&continuous_config(&root)).expect("run_training succeeds");
    let continuous_metrics =
        fs::read_to_string(continuous.metrics_path()).expect("read_to_string succeeds");
    println!("--- GOLDEN_CONTINUOUS_METRICS ---");
    println!("{continuous_metrics:?}");
}

// Expected metrics printed by `capture_golden`. The continuous family sizes its
// network with `reinforce_continuous.hidden`, not `train.hidden`.
const GOLDEN_DISCRETE_METRICS: &str = "{\"step\":0,\"phase\":\"train\",\"name\":\"reinforce.update\",\"values\":{\"loss\":0.01667984575033188,\"return\":8.0}}\n{\"step\":1,\"phase\":\"train\",\"name\":\"reinforce.update\",\"values\":{\"loss\":-0.025682639330625534,\"return\":10.0}}\n{\"step\":2,\"phase\":\"train\",\"name\":\"reinforce.update\",\"values\":{\"loss\":0.03206522390246391,\"return\":10.0}}\n";
const GOLDEN_CONTINUOUS_METRICS: &str = "{\"step\":0,\"phase\":\"train\",\"name\":\"reinforce_continuous.update\",\"values\":{\"loss\":-0.035237058997154236,\"return\":-58.5356559753418}}\n{\"step\":1,\"phase\":\"train\",\"name\":\"reinforce_continuous.update\",\"values\":{\"loss\":0.13328704237937927,\"return\":-43.421791076660156}}\n{\"step\":2,\"phase\":\"train\",\"name\":\"reinforce_continuous.update\",\"values\":{\"loss\":0.06951816380023956,\"return\":-59.1708984375}}\n";

/// `meta.json`'s `final_metric`, read while the run directory still exists.
#[must_use]
fn final_metric(result: &oniro::RunResult) -> f64 {
    let meta_json =
        fs::read_to_string(result.run_metadata_path()).expect("test fixture operation succeeds");
    let meta: oniro::RunMeta =
        serde_json::from_str(&meta_json).expect("test fixture operation succeeds");
    meta.final_metric
}

fn assert_final_metric_finite(final_metric: f64) {
    assert!(
        final_metric.is_finite(),
        "meta.json's final_metric was not finite: {final_metric}"
    );
}

fn assert_metrics_finite(metrics: &str) {
    for line in metrics.lines() {
        let event: serde_json::Value =
            serde_json::from_str(line).expect("test fixture operation succeeds");
        let values = event["values"]
            .as_object()
            .expect("test fixture operation succeeds");
        assert!(
            !values.is_empty(),
            "each metrics.jsonl line must carry at least one value"
        );
        for (key, value) in values {
            let n = value.as_f64().expect("test fixture operation succeeds");
            assert!(n.is_finite(), "metric {key} was not finite: {n}");
        }
    }
}

#[test]
fn cli_path_discrete_matches_golden() {
    let _guard = train_guard();
    let (metrics, final_metric) = common::repeatable("cli_path_discrete_matches_golden", || {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let result = oniro::run_training(&discrete_config(&tmp.path().join("runs")))
            .expect("run_training succeeds");
        let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
        (metrics, final_metric(&result))
    });
    // Report the first differing JSONL value before the byte-for-byte comparison.
    common::assert_jsonl_matches(
        "cli_path_discrete_matches_golden",
        discrete_config(Path::new("runs")).run.seed,
        "metrics.jsonl",
        &metrics,
        GOLDEN_DISCRETE_METRICS,
    );
    if common::EXACT {
        assert_eq!(
            metrics, GOLDEN_DISCRETE_METRICS,
            "discrete CLI training metrics differ from the expected values"
        );
    }
    assert_metrics_finite(&metrics);
    assert_final_metric_finite(final_metric);
    assert!(
        metrics.lines().count() == 3,
        "expected one metrics line per iteration"
    );
}

#[test]
fn cli_path_continuous_matches_golden() {
    let _guard = train_guard();
    let (metrics, final_metric) = common::repeatable("cli_path_continuous_matches_golden", || {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let result = oniro::run_training(&continuous_config(&tmp.path().join("runs")))
            .expect("run_training succeeds");
        let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
        (metrics, final_metric(&result))
    });
    common::assert_jsonl_matches(
        "cli_path_continuous_matches_golden",
        continuous_config(Path::new("runs")).run.seed,
        "metrics.jsonl",
        &metrics,
        GOLDEN_CONTINUOUS_METRICS,
    );
    if common::EXACT {
        assert_eq!(
            metrics, GOLDEN_CONTINUOUS_METRICS,
            "continuous CLI training metrics differ from the expected values"
        );
    }
    assert_metrics_finite(&metrics);
    assert_final_metric_finite(final_metric);
    assert!(
        metrics.lines().count() == 3,
        "expected one metrics line per iteration"
    );
}
