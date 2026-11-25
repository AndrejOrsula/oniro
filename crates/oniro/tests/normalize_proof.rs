//! Tests for the `[train] normalize_*` settings, in two parts.
//!
//! 1. A CI test runs SAC on MountainCarContinuous through the CLI/config path with both normalizers
//!    on. Its position range (`[-1.2, 0.6]`) and velocity range (`[-0.07, 0.07]`) differ greatly.
//!    As in `scaffold::mountaincarcontinuous_run_and_eval_end_to_end`, it checks that training
//!    writes a policy checkpoint and `evaluate_run` reloads it and returns finite raw returns. It
//!    also checks `checkpoints/norm_state.json` for observation statistics matching the env width
//!    and one discounted-return accumulator per lane. This second check catches a normalization
//!    stack that is stubbed or silently empty.
//!
//! 2. An ignored comparison prints off / obs / reward / obs+reward curves for MCC-SAC and
//!    Pendulum-PPO at a fixed seed. It scores each final checkpoint with the same raw-unit greedy
//!    evaluation. It makes no assertion because one seed on these noisy tasks cannot show that
//!    normalization must improve results; a threshold could measure seed noise instead.
//!
//! Both halves go through `run_training`, because the gym-backed lane substrate that carries the
//! running statistics is the CLI/config path — the public generic `train_*` entry points keep the
//! Native backend, which cannot normalize by construction.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::RunConfig;
use std::fs;
use std::path::Path;

static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

/// MountainCarContinuous observation width (position, velocity) — the width the persisted
/// observation statistics must have.
const MOUNTAIN_CAR_CONTINUOUS_OBS_DIM: usize = 2;

/// Both parts use two lanes because normalization statistics are shared across lanes.
/// REINFORCE also requires more than one lane.
const NUM_ENVS: usize = 2;

#[derive(Clone, Copy)]
enum NormalizationMode {
    Disabled,
    Both,
}

impl NormalizationMode {
    #[must_use]
    const fn enabled(self) -> bool {
        matches!(self, Self::Both)
    }
}

/// A tiny MCC + SAC run through the CLI/config path, with an explicit normalization mode.
#[must_use]
fn mountain_car_continuous_sac_config(
    root: &Path,
    slug: &str,
    timestamp: &str,
    normalization: NormalizationMode,
    iterations: u64,
) -> RunConfig {
    let mut config = RunConfig::default()
        .with_run_root(root.to_path_buf())
        .with_slug(slug)
        .with_timestamp(timestamp)
        .with_steps(iterations);
    config.run.num_envs = NUM_ENVS;
    config.run.tier = oniro::Tier::Cpu;
    config.train.algo = "sac".to_string();
    config.train.env = "mountaincarcontinuous".to_string();
    config.train.normalize_obs = normalization.enabled();
    config.train.normalize_reward = normalization.enabled();
    config
}

#[test]
fn normalizing_mountaincarcontinuous_sac_trains_checkpoints_and_evals() {
    let _guard = train_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = mountain_car_continuous_sac_config(
        &tmp.path().join("runs"),
        "mcc_sac_normalize_smoke",
        "2000-01-08T09-00-00Z",
        NormalizationMode::Both,
        60,
    );
    // This CI budget leaves warmup and runs updates. It is too short to measure learning on
    // sparse-reward MountainCarContinuous, so the test checks finite returns.
    config.sac.hidden = 16;
    config.sac.warmup_steps = 20;
    config.sac.batch_size = 16;
    config.sac.replay_cap = 1_000;
    config.sac.eval_every = 30;
    config.sac.eval_episodes = 1;
    config.sac.max_episode_steps = 20;
    config.sac.eval_max_steps = 20;

    let result = oniro::run_training(&config).expect("run_training succeeds");

    // Check the same outcomes as the existing MCC end-to-end test.
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file()
    );
    let report = oniro::evaluate_run(result.run_dir(), 2).expect("evaluate_run succeeds");
    assert_eq!(report.algo(), "sac");
    assert_eq!(report.env(), "mountaincarcontinuous");
    assert_eq!(report.returns().len(), 2);
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "raw eval returns must be finite: {:?}",
        report.returns()
    );

    // ---- the BITE: the normalization stack really ran -------------------------------------
    // Without this, a normalization layer that was never attached (or one whose statistics were
    // never updated) would pass everything above unchanged.
    let blob = result.run_dir().join("checkpoints/norm_state.json");
    let raw = fs::read_to_string(&blob).unwrap_or_else(|err| {
        panic!(
            "a normalizing run must checkpoint {}: {err}",
            blob.display()
        )
    });
    let state: serde_json::Value = serde_json::from_str(&raw).expect("from_str succeeds");
    assert_eq!(state["version"].as_u64(), Some(1));
    assert!(
        state["obs"]["count"]
            .as_u64()
            .is_some_and(|count| count > 0),
        "the observation statistics must have seen batches: {state}"
    );
    for field in ["mean", "m2"] {
        assert_eq!(
            state["obs"][field].as_array().map(Vec::len),
            Some(MOUNTAIN_CAR_CONTINUOUS_OBS_DIM),
            "observation statistics must be MountainCarContinuous-wide ({field}): {state}"
        );
    }
    assert_eq!(
        state["reward"]["discounted_returns"]
            .as_array()
            .map(Vec::len),
        Some(NUM_ENVS),
        "one discounted-return accumulator per lane: {state}"
    );
}

/// The four normalization settings the ablation sweeps, so the two layers can be told apart —
/// `normalize_reward` alone is the one that moves the units of the collection curve, and lumping it
/// with `normalize_obs` would make an obs-only win unattributable.
#[derive(Clone, Copy)]
struct NormalizationSetting {
    label: &'static str,
    observations: bool,
    rewards: bool,
}

const SETTINGS: [NormalizationSetting; 4] = [
    NormalizationSetting {
        label: "off",
        observations: false,
        rewards: false,
    },
    NormalizationSetting {
        label: "obs",
        observations: true,
        rewards: false,
    },
    NormalizationSetting {
        label: "reward",
        observations: false,
        rewards: true,
    },
    NormalizationSetting {
        label: "obs+reward",
        observations: true,
        rewards: true,
    },
];

/// One ablation cell: the training curve the run filed, and the RAW greedy return of its final
/// checkpoint under one fixed evaluation protocol.
struct Cell {
    /// The per-iteration COLLECTION return from `metrics.jsonl`. In RAW env units when
    /// `normalize_reward` is off; SCALED by the reward normalizer when it is on (documented on the
    /// knob) — which is exactly why it is NOT the comparator below.
    collection: Vec<f64>,
    /// `meta.json`'s `final_metric`: for CPU PPO / continuous SAC this is a greedy real-env eval
    /// return, always in raw units.
    final_metric: f64,
    /// The comparator: `evaluate_run` over the SAME episode count for every setting — one greedy,
    /// deterministic, raw-unit protocol applied to each final checkpoint. Reward normalization
    /// cannot touch it, and observation normalization reaches it only through the frozen
    /// statistics the checkpoint carries, i.e. through the policy it actually trained.
    greedy_eval: f64,
}

#[must_use]
fn ablate(config: &RunConfig, episodes: usize) -> Cell {
    let result = oniro::run_training(config).expect("test fixture operation succeeds");
    let collection = fs::read_to_string(result.metrics_path())
        .expect("test fixture operation succeeds")
        .lines()
        .filter_map(|line| {
            let event: serde_json::Value = serde_json::from_str(line).ok()?;
            event["values"]["return"].as_f64()
        })
        .collect();
    let meta: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(result.run_metadata_path()).expect("test fixture operation succeeds"),
    )
    .expect("test fixture operation succeeds");
    Cell {
        collection,
        final_metric: meta["final_metric"]
            .as_f64()
            .expect("test fixture operation succeeds"),
        greedy_eval: oniro::evaluate_run(result.run_dir(), episodes)
            .expect("test fixture operation succeeds")
            .mean_return(),
    }
}

/// A curve of a few hundred points is unreadable in a ledger, so print at most `POINTS` evenly
/// spaced samples of it (first and last always included).
const POINTS: usize = 10;

#[derive(Clone, Copy)]
enum CollectionUnits {
    Raw,
    Scaled,
}

impl CollectionUnits {
    #[must_use]
    const fn label(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Scaled => "SCALED",
        }
    }

    #[must_use]
    const fn note(self) -> &'static str {
        match self {
            Self::Raw => "",
            Self::Scaled => "(units not comparable)",
        }
    }
}

fn print_cell(label: &str, cell: &Cell, units: CollectionUnits) {
    let n = cell.collection.len();
    let stride = n.div_ceil(POINTS).max(1);
    let sampled: Vec<String> = cell
        .collection
        .iter()
        .step_by(stride)
        .chain(
            cell.collection
                .last()
                .filter(|_| !(n - 1).is_multiple_of(stride)),
        )
        .map(|v| format!("{v:.2}"))
        .collect();
    println!(
        "  {label:<12} greedy_eval={:>9.2}  final_metric={:>9.2}  collection[{}]={} {}",
        cell.greedy_eval,
        cell.final_metric,
        units.label(),
        sampled.join(" "),
        units.note()
    );
}

/// Prints the ablation table. Run with:
///
/// ```bash
/// cargo test -p oniro --release --test normalize_proof -- --ignored --nocapture
/// ```
///
/// Makes no assertions. Each cell uses one seed on tasks where seed variation exceeds the effect
/// this could measure. A threshold would measure seed noise and could either reject valid behavior
/// or accept broken behavior.
#[test]
#[ignore = "ablation harness: prints normalize-on vs normalize-off curves (minutes)"]
fn normalize_ablation_curves() {
    let _guard = train_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");

    println!(
        "MountainCarContinuous / SAC (seed 0, num_envs {NUM_ENVS}, 20000 iterations, eval 5 ep)"
    );
    for setting in SETTINGS {
        let mut config = mountain_car_continuous_sac_config(
            &root,
            &format!(
                "ablation_mcc_sac_{}_{}",
                setting.observations, setting.rewards
            ),
            "2000-01-08T10-00-00Z",
            NormalizationMode::Disabled,
            20_000,
        );
        config.train.normalize_obs = setting.observations;
        config.train.normalize_reward = setting.rewards;
        config.sac.warmup_steps = 500;
        config.sac.eval_every = 2_000;
        config.sac.eval_episodes = 3;
        config.sac.max_episode_steps = 200;
        config.sac.eval_max_steps = 200;
        print_cell(
            setting.label,
            &ablate(&config, 5),
            if setting.rewards {
                CollectionUnits::Scaled
            } else {
                CollectionUnits::Raw
            },
        );
    }

    println!("Pendulum / PPO (seed 0, num_envs 8, 400 iterations, eval 5 ep)");
    for setting in SETTINGS {
        let mut config = RunConfig::default()
            .with_run_root(root.clone())
            .with_slug(format!(
                "ablation_pendulum_ppo_{}_{}",
                setting.observations, setting.rewards
            ))
            .with_timestamp("2000-01-08T11-00-00Z")
            .with_steps(400);
        config.run.num_envs = 8;
        config.run.tier = oniro::Tier::Cpu;
        config.train.algo = "ppo".to_string();
        config.train.env = "pendulum".to_string();
        config.train.normalize_obs = setting.observations;
        config.train.normalize_reward = setting.rewards;
        config.ppo.max_episode_steps = 200; // Pendulum-v1 never self-terminates.
        config.ppo.eval_every = 40;
        config.ppo.eval_episodes = 3;
        config.ppo.eval_max_steps = 200;
        print_cell(
            setting.label,
            &ablate(&config, 5),
            if setting.rewards {
                CollectionUnits::Scaled
            } else {
                CollectionUnits::Raw
            },
        );
    }
}
