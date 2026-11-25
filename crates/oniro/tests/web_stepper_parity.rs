//! The public browser stepper (`build_step_trainer`) trains exactly the managed run
//! (`run_training`) of the same `RunConfig`, or refuses it. A browser trainer that silently trained
//! a different run (fewer lanes, another seed layout) would make every browser curve, and every
//! study tuned through the managed path for the browser, describe a run the browser never trains.
//!
//! One test function: both paths take the process-wide native lease and reseed Burn's
//! process-global RNG, so they must not interleave with each other.
#![cfg(feature = "gymnasium")]

use oniro::RunConfig;
#[cfg(not(feature = "gpu"))]
use std::collections::BTreeMap;
#[cfg(not(feature = "gpu"))]
use std::fs;
#[cfg(not(feature = "gpu"))]
use std::path::Path;

#[must_use]
fn config(algo: &str, num_envs: usize) -> RunConfig {
    // `hidden` and `episodes_per_update` are discrete REINFORCE's; the model-based families
    // refuse them.
    let reinforce = if algo == "reinforce" {
        "hidden = 16\nepisodes_per_update = 4\n"
    } else {
        ""
    };
    RunConfig::from_toml_str(&format!(
        "[run]\nseed = 3\nsteps = 4\nnum_envs = {num_envs}\ntier = \"cpu\"\n\n\
         [train]\nalgo = \"{algo}\"\nenv = \"cartpole\"\nmax_episode_steps = 60\n{reinforce}"
    ))
    .unwrap_or_else(|err| panic!("{algo} at {num_envs} lanes: {err}"))
}

/// A managed run's `metrics.jsonl` train curve: per-update (`return`, `loss`) and the opted-in
/// `action.smoothness` event values.
#[cfg(not(feature = "gpu"))]
struct ManagedCurve {
    returns: Vec<f32>,
    losses: Vec<f32>,
    smoothness: Vec<BTreeMap<String, f64>>,
}

#[cfg(not(feature = "gpu"))]
#[must_use]
fn managed_curve(metrics: &Path) -> ManagedCurve {
    let mut curve = ManagedCurve {
        returns: Vec::new(),
        losses: Vec::new(),
        smoothness: Vec::new(),
    };
    for line in fs::read_to_string(metrics)
        .expect("the managed run wrote metrics.jsonl")
        .lines()
    {
        let event: serde_json::Value =
            serde_json::from_str(line).expect("each metrics line is JSON");
        if event["phase"] != "train" {
            continue;
        }
        let values = &event["values"];
        if event["name"] == "action.smoothness" {
            curve.smoothness.push(
                values
                    .as_object()
                    .expect("smoothness values are an object")
                    .iter()
                    .map(|(key, value)| {
                        (
                            key.clone(),
                            value.as_f64().expect("smoothness values are numbers"),
                        )
                    })
                    .collect(),
            );
        } else if let (Some(ret), Some(loss)) = (values["return"].as_f64(), values["loss"].as_f64())
        {
            curve.returns.push(ret as f32);
            curve.losses.push(loss as f32);
        }
    }
    curve
}

#[test]
fn browser_steppers_train_the_managed_run_or_refuse_it() {
    // Bit-exact only on the deterministic CPU backend; under `gpu` both paths run on Wgpu, whose
    // reductions are not bit-reproducible.
    #[cfg(not(feature = "gpu"))]
    for num_envs in [1, 3] {
        let mut cfg = config("reinforce", num_envs);
        cfg.smoothing.measure = true;
        let root = tempfile::tempdir().expect("tempdir succeeds");
        cfg.run.root = root.path().to_path_buf();
        let result = oniro::run_training(&cfg).expect("run_training succeeds");
        let managed = managed_curve(result.metrics_path());
        assert_eq!(managed.returns.len(), 4, "one train event per update");
        assert_eq!(
            managed.smoothness.len(),
            4,
            "one smoothness event per update"
        );

        let mut stepper = oniro::build_step_trainer(&cfg).expect("build_step_trainer succeeds");
        let mut losses = Vec::new();
        let mut smoothness = Vec::new();
        while !stepper.finished() {
            if let Some(update) = stepper.step().expect("step succeeds") {
                losses.push(update.loss);
            }
            if let Some(event) = stepper.take_smoothness_event() {
                smoothness.push(event.values().clone());
            }
        }
        let bits = |curve: &[f32]| curve.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(stepper.mean_returns()),
            bits(&managed.returns),
            "reinforce at {num_envs} lanes: stepper returns {:?} vs managed {:?}",
            stepper.mean_returns(),
            managed.returns
        );
        assert_eq!(
            bits(&losses),
            bits(&managed.losses),
            "reinforce at {num_envs} lanes: stepper losses {losses:?} vs managed {:?}",
            managed.losses
        );
        // JSON text round-trips each `f64` to within an ulp, not bit for bit.
        assert_eq!(smoothness.len(), managed.smoothness.len());
        for (stepped, logged) in smoothness.iter().zip(&managed.smoothness) {
            assert_eq!(
                stepped.keys().collect::<Vec<_>>(),
                logged.keys().collect::<Vec<_>>()
            );
            for (key, value) in stepped {
                let expected = logged[key];
                assert!(
                    (value - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                    "reinforce at {num_envs} lanes: smoothness {key} {value} vs managed {expected}"
                );
            }
        }
    }

    // The model-based steppers replicate only the managed single-env setup: a wider config is
    // refused rather than trained on one lane.
    for algo in ["tdmpc2", "dreamer"] {
        let message = oniro::build_step_trainer(&config(algo, 2))
            .err()
            .unwrap_or_else(|| panic!("{algo} at 2 lanes must be refused"))
            .to_string();
        assert!(
            message.contains("run.num_envs = 2") && message.contains("at most 1"),
            "{algo}: {message}"
        );
    }
}
