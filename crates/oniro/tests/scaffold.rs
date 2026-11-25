//! End-to-end coverage for the public run, resume, evaluation, and export workflow.
//!
//! These tests also keep shipped example configs loadable and verify that successful runs
//! produce the expected artifacts and metrics. Tests that need an environment or trainer are
//! require `gymnasium`; smaller config and file-format checks run without it.

#[path = "support/serial.rs"]
mod serial;

#[cfg_attr(
    not(feature = "gymnasium"),
    expect(
        dead_code,
        unused_imports,
        reason = "this item and its imports are used only with the `gymnasium` feature"
    )
)]
mod test_api {
    use crate::serial;
    use std::path::Path;

    pub use oniro::{RunConfig, Tier};
    // Export reads a finished run's files and never trains, so it needs no runtime guard.
    #[cfg(feature = "gymnasium")]
    pub use oniro::policy_export;

    static RUNTIME_GUARD: serial::SerialLock = serial::SerialLock::new();

    #[must_use]
    fn runtime_guard() -> serial::SerialGuard {
        RUNTIME_GUARD.lock()
    }

    pub fn run_training(config: &RunConfig) -> ::oniro::Result<::oniro::RunResult> {
        let _guard = runtime_guard();
        ::oniro::run_training(config)
    }

    pub fn run_training_resume(
        config: &RunConfig,
        resume_from: impl AsRef<Path>,
    ) -> ::oniro::Result<::oniro::RunResult> {
        let _guard = runtime_guard();
        ::oniro::run_training_resume(config, resume_from)
    }

    pub fn evaluate_run(
        run_dir: impl AsRef<Path>,
        episodes: usize,
    ) -> ::oniro::Result<::oniro::EvalReport> {
        let _guard = runtime_guard();
        ::oniro::evaluate_run(run_dir, episodes)
    }
}

use oniro::RunConfig;
#[cfg(feature = "gymnasium")]
use oniro::policy_export;
#[cfg(feature = "gymnasium")]
use oniro::policy_export::ExportOptions;
#[cfg(feature = "gymnasium")]
use std::fs;
use std::path::Path;
use test_api as oniro;

#[cfg(feature = "gymnasium")]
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

#[cfg(feature = "gymnasium")]
fn refresh_checkpoint_digest(run_dir: &Path, file: &str) {
    use sha2::{Digest, Sha256};

    let checkpoints = run_dir.join("checkpoints");
    let digest = format!(
        "sha256:{}",
        lower_hex(&Sha256::digest(
            fs::read(checkpoints.join(file)).expect("test fixture operation succeeds")
        ))
    );
    let manifest_path = checkpoints.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).expect("test fixture operation succeeds"))
            .expect("test fixture operation succeeds");
    manifest["file_sha256"][file] = digest.into();
    fs::write(
        manifest_path,
        serde_json::to_vec_pretty(&manifest).expect("test fixture operation succeeds"),
    )
    .expect("test fixture operation succeeds");
}

#[test]
fn config_roundtrips_through_toml() {
    let mut config = RunConfig::default()
        .with_slug("cart_pole_smoke")
        .with_timestamp("2000-01-01T09-30-00Z")
        .with_steps(3);
    // Exercise a non-default `[dreamer]` section, including the `Option<f32>` and
    // `bool` toggles, so the whole config round-trips through TOML.
    config.train.algo = "dreamer".to_string();
    config.dreamer.critic_ema_tau = 0.9;
    config.dreamer.value_bins = 41;
    config.dreamer.entropy_coef_end = Some(2e-3);
    config.dreamer.adv_return_ema = true;
    config.tdmpc2.horizon = 7;
    config.tdmpc2.q_ema_tau = 0.95;

    let encoded = config.to_toml_string().expect("to_toml_string succeeds");
    let decoded = RunConfig::from_toml_str(&encoded).expect("RunConfig::from_toml_str succeeds");

    assert_eq!(decoded, config);
}

// The shipped Dreamer example config parses, selects the dreamer algo, and its
// `[dreamer]` section is read (guards the example against config-surface drift).
#[test]
fn dreamer_example_config_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/dreamer.toml");
    let config = RunConfig::load(path).expect("RunConfig::load succeeds");
    assert_eq!(config.train.algo, "dreamer");
    assert_eq!(config.dreamer.critic_ema_tau, 0.98);
    assert_eq!(config.dreamer.value_bins, 0);
    assert_eq!(config.dreamer.imag_horizon, 5);
}

// The shipped TD-MPC2 example config parses and selects the tdmpc2 algo.
#[test]
fn tdmpc2_example_config_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tdmpc2.toml");
    let config = RunConfig::load(path).expect("RunConfig::load succeeds");
    assert_eq!(config.train.algo, "tdmpc2");
    assert_eq!(config.train.env, "cartpole");
    assert_eq!(config.tdmpc2.horizon, 5);
    assert_eq!(config.tdmpc2.num_q, 2);
}

// The shipped continuous Pendulum example configs parse and select the continuous
// algos + env, and their `[*_continuous]` sections are read.
#[test]
fn pendulum_tdmpc2_example_config_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/pendulum_tdmpc2.toml");
    let config = RunConfig::load(path).expect("RunConfig::load succeeds");
    assert_eq!(config.train.algo, "tdmpc2");
    assert_eq!(config.train.env, "pendulum");
    assert_eq!(config.tdmpc2_continuous.reward_scale, 0.0625);
    assert_eq!(config.tdmpc2_continuous.updates_per_round, 60);
}

// The shipped PPO and SAC example configs parse and set the documented recipes.
#[test]
fn cartpole_ppo_example_config_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/cartpole_ppo.toml");
    let config = RunConfig::load(path).expect("RunConfig::load succeeds");
    assert_eq!(config.train.algo, "ppo");
    assert_eq!(config.train.env, "cartpole");
    assert_eq!(config.run.steps, 300);
    assert_eq!(config.run.num_envs, 4);
    assert_eq!(config.ppo.learning_rate, 1e-3);
}

#[test]
fn pendulum_sac_example_config_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/pendulum_sac.toml");
    let config = RunConfig::load(path).expect("RunConfig::load succeeds");
    assert_eq!(config.train.algo, "sac");
    assert_eq!(config.train.env, "pendulum");
    assert_eq!(config.run.steps, 30_000);
    assert_eq!(config.sac.reward_scale, 0.1);
}

// Each PPO and SAC example config trains briefly through the public run path. SAC's 1,010 steps
// include its 1,000 warm-up steps, so it makes ten updates.
#[cfg(feature = "gymnasium")]
#[test]
fn ppo_and_sac_example_configs_train() {
    for (name, steps) in [("cartpole_ppo", 2), ("pendulum_sac", 1_010)] {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../examples/{name}.toml"));
        let config = RunConfig::load(path)
            .expect("RunConfig::load succeeds")
            .with_run_root(tmp.path().join("runs"))
            .with_steps(steps);
        let result = oniro::run_training(&config).expect("run_training succeeds");
        assert_eq!(result.steps(), steps, "{name}");
        assert!(result.metrics_path().is_file(), "{name}");
    }
}

// Real training (REINFORCE on CartPole) writes the run directory + JSONL metrics.
// `run.steps` is the iteration count, so the metrics file has exactly that many
// lines. Requires `gymnasium` (the trainer and checkpointing use it).
#[cfg(feature = "gymnasium")]
#[test]
fn real_run_writes_run_directory_and_jsonl_metrics() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("cartpole_smoke")
        .with_timestamp("2000-01-01T09-30-00Z")
        .with_steps(3);

    let result: ::oniro::RunResult = oniro::run_training(&config).expect("run_training succeeds");

    assert_eq!(
        result.run_dir(),
        tmp.path().join("runs/2000-01-01T09-30-00Z-cartpole_smoke")
    );
    assert_eq!(result.steps(), 3);
    assert!(result.config_path().is_file());
    assert!(result.metrics_path().is_file());
    assert!(result.run_metadata_path().is_file()); // checkpoints/meta.json
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file()
    );

    let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
    let lines: Vec<&str> = metrics.lines().collect();
    assert_eq!(lines.len(), 3, "one metric line per training iteration");
    for line in &lines {
        assert!(
            line.contains(r#""name":"reinforce.update""#)
                && line.contains(r#""loss""#)
                && line.contains(r#""return""#),
            "metric line should be a real reinforce.update event: {line}"
        );
    }
}

// The `run.num_envs > 1` knob drives vectorized collection through the CLI `run`
// path for reinforce: it still trains, writes the metrics, checkpoints a policy, and
// round-trips the knob in the saved config.
#[cfg(feature = "gymnasium")]
#[test]
fn real_run_vectorized_num_envs_writes_metrics_and_checkpoint() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("cartpole_vec_smoke")
        .with_timestamp("2000-01-04T00-00-00Z")
        .with_steps(3);
    config.run.num_envs = 4;

    let result: ::oniro::RunResult = oniro::run_training(&config).expect("run_training succeeds");
    assert!(result.metrics_path().is_file());
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file()
    );
    let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
    let lines: Vec<&str> = metrics.lines().collect();
    assert_eq!(lines.len(), 3, "one metric line per iteration (vectorized)");
    for line in &lines {
        assert!(
            line.contains(r#""name":"reinforce.update""#),
            "vectorized run must emit real reinforce.update events: {line}"
        );
    }
    // The saved config round-trips the knob.
    let reloaded = RunConfig::load(result.config_path()).expect("RunConfig::load succeeds");
    assert_eq!(reloaded.run.num_envs, 4);
}

// `run.num_envs` must be >= 1: zero is rejected at validation before any training or
// filesystem work. Values > 1 (vectorized collection) are supported for every
// algorithm; the reinforce end-to-end
// path is covered by `real_run_vectorized_num_envs_writes_metrics_and_checkpoint`, and
// each agent's vectorized collection by its `train_*_vectorized` determinism test.
#[cfg(feature = "gymnasium")]
#[test]
fn run_num_envs_zero_is_rejected() {
    let mut config = RunConfig::default()
        .with_slug("reject")
        .with_timestamp("2000-01-04T00-00-01Z")
        .with_steps(2);
    config.train.algo = "tdmpc2".to_string();
    config.run.num_envs = 0;
    assert!(
        oniro::run_training(&config).is_err(),
        "num_envs = 0 must be rejected at validation"
    );
}

// `[train] gamma` is the ONE discount mapped into every algorithm's typed config, and none of
// their own `validate`s bounds it — so `RunConfig::validate` is the only check. Outside `[0, 1)` a
// discounted return has no finite bound: the Dreamer's λ-return magnitude cap is
// `reward_bound/(1-γ)`, which is infinite at γ = 1 and negative above it. All three cases fire
// before any env/backend work, so this stays fast despite naming a model-based algo.
#[cfg(feature = "gymnasium")]
#[test]
fn run_gamma_outside_zero_one_is_rejected() {
    for gamma in [1.0f32, 1.5, -0.1] {
        let mut config = RunConfig::default()
            .with_slug("gammareject")
            .with_timestamp("2000-01-04T00-00-04Z")
            .with_steps(1);
        config.train.algo = "dreamer".to_string();
        config.train.gamma = gamma;
        assert!(
            oniro::run_training(&config).is_err(),
            "train.gamma = {gamma} must be rejected at validation"
        );
    }
}

// Pixel observations (`[train] pixel = Some(n)`) are wired only for tdmpc2 on cartpole;
// requesting them for another algo is rejected at validation.
#[cfg(feature = "gymnasium")]
#[test]
fn run_pixel_rejected_for_non_tdmpc2() {
    let mut config = RunConfig::default()
        .with_slug("pixreject")
        .with_timestamp("2000-01-04T00-00-03Z")
        .with_steps(1);
    config.train.algo = "reinforce".to_string();
    config.train.pixel = Some(16);
    assert!(
        oniro::run_training(&config).is_err(),
        "pixel obs must be rejected for a non-tdmpc2 algo"
    );
}

// The `[train] pixel` knob drives real pixel TD-MPC2 training through the CLI `run`
// path: it renders CartPole to 2x16x16 frames, trains the Conv2d-encoder agent, writes
// the checkpoint, and round-trips the knob in the saved config.
#[cfg(feature = "gymnasium")]
#[test]
fn real_run_pixel_tdmpc2_writes_checkpoint() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("pixel_smoke")
        .with_timestamp("2000-01-04T00-00-02Z")
        .with_steps(1);
    config.train.algo = "tdmpc2".to_string();
    config.train.env = "cartpole".to_string();
    config.train.pixel = Some(16);
    // Pixel TD-MPC2 is a CPU capability (the GPU-resident TD-MPC2 has no pixel encoder), so pin the
    // CPU tier explicitly — otherwise on a `--features wedge` build `Auto` would resolve to GPU.
    config.run.tier = oniro::Tier::Cpu;
    config.train.max_episode_steps = 100;
    config.tdmpc2.latent = 32;
    config.tdmpc2.hidden = 64;
    config.tdmpc2.prefill_episodes = 1;
    config.tdmpc2.episodes_per_round = 1;
    config.tdmpc2.updates_per_round = 1;
    config.tdmpc2.horizon = 2;
    config.tdmpc2.train_horizon = 2;
    config.tdmpc2.batch_size = 16;
    config.tdmpc2.eval_episodes = 1;

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(result.metrics_path().is_file());
    assert!(
        result
            .run_dir()
            .join("checkpoints/latent_model.safetensors")
            .is_file()
    );
    // The pixel knob round-trips through the saved config.
    let reloaded = RunConfig::load(result.config_path()).expect("RunConfig::load succeeds");
    assert_eq!(reloaded.train.pixel, Some(16));
}

// A completed model-based run keeps no actor-only `policy.safetensors`; export refuses it as a
// model-based policy, from its config, instead of failing to read a checkpoint file.
#[cfg(feature = "gymnasium")]
#[test]
fn export_refuses_a_completed_model_based_run_as_such() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("tdmpc2_export")
        .with_timestamp("2000-01-16T00-00-00Z")
        .with_steps(1);
    config.train.algo = "tdmpc2".to_string();
    config.run.tier = oniro::Tier::Cpu;
    config.train.max_episode_steps = 100;
    config.tdmpc2.latent = 32;
    config.tdmpc2.hidden = 64;
    config.tdmpc2.prefill_episodes = 1;
    config.tdmpc2.episodes_per_round = 1;
    config.tdmpc2.updates_per_round = 1;
    config.tdmpc2.horizon = 2;
    config.tdmpc2.train_horizon = 2;
    config.tdmpc2.batch_size = 16;
    config.tdmpc2.eval_episodes = 1;
    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        !result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .exists()
    );

    let out = tmp.path().join("export");
    let error = policy_export::export_policy(result.run_dir(), &out, ExportOptions::default())
        .expect_err("export_policy is refused");
    assert!(
        matches!(
            &error,
            ::oniro::OniroError::PolicyNotExportable { family, reason }
                if family == "tdmpc2" && reason.contains("world model or planner")
        ),
        "{error:?}"
    );
    assert!(!out.exists());
}

// An actor export from an environment with no registered solve threshold needs the caller's bar,
// and the refusal names both the library option and the CLI flag that supply it. The Taxi
// Q-learning export, which has no registered threshold either, refuses the same way.
#[cfg(feature = "gymnasium")]
#[test]
fn export_without_a_registered_solve_threshold_names_the_solve_bar() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("flappy_export")
        .with_timestamp("2000-01-16T00-00-01Z")
        .with_steps(1);
    config.train.algo = "reinforce".to_string();
    config.train.env = "flappy".to_string();
    config.run.tier = oniro::Tier::Cpu;
    config.train.episodes_per_update = 1;
    config.train.max_episode_steps = 20;
    let result = oniro::run_training(&config).expect("run_training succeeds");

    let error = policy_export::export_policy(
        result.run_dir(),
        tmp.path().join("refused"),
        ExportOptions::default(),
    )
    .expect_err("export_policy is refused")
    .to_string();
    assert!(
        error.contains("ExportOptions::solve_bar") && error.contains("--solve-bar"),
        "{error}"
    );
    assert!(!tmp.path().join("refused").exists());
    policy_export::export_policy(
        result.run_dir(),
        tmp.path().join("export"),
        ExportOptions {
            solve_bar: Some(1.0),
            ..ExportOptions::default()
        },
    )
    .expect("export_policy succeeds");

    let mut taxi = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("taxi_q_export")
        .with_timestamp("2000-01-16T00-00-02Z")
        .with_steps(1);
    taxi.train.algo = "q_learning".to_string();
    taxi.train.env = "taxi".to_string();
    taxi.run.tier = oniro::Tier::Cpu;
    taxi.run.num_envs = 1;
    let taxi = oniro::run_training(&taxi).expect("run_training succeeds");
    let error = policy_export::export_policy(
        taxi.run_dir(),
        tmp.path().join("taxi_refused"),
        ExportOptions::default(),
    )
    .expect_err("export_policy is refused");
    assert!(
        matches!(&error, ::oniro::OniroError::InvalidConfig(_)),
        "{error:?}"
    );
    let error = error.to_string();
    assert!(
        error.contains("caller-supplied solve bar")
            && error.contains("no registered solve threshold")
            && error.contains("ExportOptions::solve_bar")
            && error.contains("--solve-bar")
            && !error.contains("registered solve_bar"),
        "{error}"
    );
    assert!(!tmp.path().join("taxi_refused").exists());
}

// The eval path (`evaluate_run`) loads the safetensors policy written by a real
// REINFORCE run and replays it greedily in the env. Exercises the full CLI
// inference flow end-to-end: train → checkpoint → reconstruct from config.toml →
// load weights by name → greedy rollout. Requires `gymnasium`.
#[cfg(feature = "gymnasium")]
#[test]
fn eval_run_loads_reinforce_checkpoint_and_runs_greedy_episodes() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("cartpole_eval")
        .with_timestamp("2000-01-01T09-30-00Z")
        .with_steps(3);

    let result = oniro::run_training(&config).expect("run_training succeeds");
    let report = oniro::evaluate_run(result.run_dir(), 5).expect("evaluate_run succeeds");

    assert_eq!(report.algo(), "reinforce");
    assert_eq!(report.env(), "cartpole");
    assert_eq!(report.episodes(), 5);
    assert_eq!(report.returns().len(), 5);
    for &ret in report.returns() {
        // CartPole gives +1 per step, capped at max_episode_steps (500 default).
        assert!(
            ret.is_finite() && (1.0..=500.0).contains(&ret),
            "greedy episode return out of range: {ret}"
        );
    }
    assert!(report.mean_return().is_finite());

    // Greedy eval draws no randomness, so re-loading the same checkpoint yields
    // byte-identical returns — the inference path is deterministic.
    let again = oniro::evaluate_run(result.run_dir(), 5).expect("evaluate_run succeeds");
    assert_eq!(report, again, "checkpoint eval must be deterministic");
}

// Eval re-validates the on-disk `config.toml` before touching the checkpoint:
// training validates at the source, but `evaluate_run` is a separate entry that trusts a file that
// may have been hand-edited since. A run dir with a PARSEABLE-but-INVALID config (`num_envs = 0`)
// and NO `checkpoints/` must fail at validation — not later reading `meta.json` — proving validate
// fires first. The error names the offending field, not a missing-file surprise.
#[cfg(feature = "gymnasium")]
#[test]
fn eval_rejects_invalid_on_disk_config_before_loading_checkpoint() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let run_dir = tmp.path();
    fs::write(
        run_dir.join("config.toml"),
        "[run]\nnum_envs = 0\n\n[train]\nalgo = \"reinforce\"\nenv = \"cartpole\"\n",
    )
    .expect("write succeeds");

    let err = oniro::evaluate_run(run_dir, 1).expect_err("evaluate_run is refused");
    let msg = err.to_string();
    assert!(
        msg.contains("num_envs"),
        "eval must fail on config validation (num_envs), got: {msg}"
    );
}

// A run NEVER writes into an existing directory. `run.timestamp` is a plain config string that
// nothing regenerates, so the same config always resolves to the same path — while `config.toml`,
// `metrics.jsonl` and every checkpoint file are TRUNCATING writes. Rerunning one config therefore
// has to claim a `-<n>` sibling, and `--resume` (whose config resolves to the dir it resumes FROM
// when unedited) must land in a new dir too — the "continues into a new run dir" the CLI help and
// README promise — recording its ancestor in `meta.json`.
#[cfg(feature = "gymnasium")]
#[test]
fn rerunning_a_config_claims_a_new_run_dir_and_records_resume_provenance() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("rerun")
        .with_timestamp("2000-01-06T00-00-00Z")
        .with_steps(2);
    // Tiny trainer knobs: this test runs the config three times, and only the paths matter.
    config.train.episodes_per_update = 2;
    config.train.max_episode_steps = 50;
    config.train.hidden = 16;

    let first = oniro::run_training(&config).expect("run_training succeeds");
    let first_metrics = fs::read_to_string(first.metrics_path()).expect("read_to_string succeeds");
    assert!(!first_metrics.is_empty());

    let second = oniro::run_training(&config).expect("run_training succeeds");
    assert_ne!(
        second.run_dir(),
        first.run_dir(),
        "a rerun of one config must not reuse the previous run's directory"
    );
    assert!(second.metrics_path().is_file());
    assert_eq!(
        fs::read_to_string(first.metrics_path()).expect("read_to_string succeeds"),
        first_metrics,
        "the first run's metrics.jsonl must survive the rerun untouched"
    );

    // The documented resume: an UNEDITED config resolves to `first.run_dir()`, so without a fresh
    // claim this would truncate the metrics it reads and overwrite the checkpoint it just loaded.
    let resumed =
        oniro::run_training_resume(&config, first.run_dir()).expect("run_training_resume succeeds");
    assert_ne!(resumed.run_dir(), first.run_dir());
    assert_ne!(resumed.run_dir(), second.run_dir());
    assert_eq!(
        fs::read_to_string(first.metrics_path()).expect("read_to_string succeeds"),
        first_metrics,
        "a resume must not truncate the metrics of the run it resumes from"
    );

    // …and the resumed run's meta.json names the ancestor (a cold run records `null`).
    let meta: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(resumed.run_metadata_path()).expect("read_to_string succeeds"),
    )
    .expect("from_str succeeds");
    assert_eq!(
        meta["resumed_from"].as_str(),
        first.run_dir().to_str(),
        "meta.json must record the run directory the resume warm-started from"
    );
    let cold: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(first.run_metadata_path()).expect("read_to_string succeeds"),
    )
    .expect("from_str succeeds");
    assert!(
        cold["resumed_from"].is_null(),
        "a cold run has no resume provenance, got: {}",
        cold["resumed_from"]
    );
}

// Warm-start resume: train a base run, then continue from its checkpoint into a new
// run dir. The resumed run loads the saved policy, trains `run.steps` more
// iterations, and writes its own valid checkpoint + metrics.
#[cfg(feature = "gymnasium")]
#[test]
fn resume_warm_starts_from_a_prior_checkpoint() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let base = RunConfig::default()
        .with_run_root(root.clone())
        .with_slug("base")
        .with_timestamp("2000-01-02T00-00-00Z")
        .with_steps(3);
    let base = oniro::run_training(&base).expect("run_training succeeds");

    let resumed_cfg = RunConfig::default()
        .with_run_root(root.clone())
        .with_slug("resumed")
        .with_timestamp("2000-01-02T00-00-01Z")
        .with_steps(2);
    let resumed = oniro::run_training_resume(&resumed_cfg, base.run_dir())
        .expect("run_training_resume succeeds");

    assert_eq!(resumed.steps(), 2);
    assert_eq!(
        fs::read_to_string(resumed.metrics_path())
            .expect("read_to_string succeeds")
            .lines()
            .count(),
        2,
        "one metric line per resumed iteration"
    );
    assert!(
        resumed
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file()
    );
    // The warm-started policy reloads + evaluates cleanly.
    let report = oniro::evaluate_run(resumed.run_dir(), 3).expect("evaluate_run succeeds");
    assert_eq!(report.episodes(), 3);
    assert!(report.mean_return().is_finite());

    // Full-state resume is deterministic: resuming a SECOND time from the same base
    // (restored policy + optimiser moments, deterministic reseed) yields byte-identical
    // metrics. Also confirms the base run wrote the optimiser record.
    assert!(
        base.run_dir()
            .join("checkpoints/policy_optim.bpk")
            .is_file()
    );
    let second_resume_cfg = RunConfig::default()
        .with_run_root(root)
        .with_slug("resumed2")
        .with_timestamp("2000-01-02T00-00-02Z")
        .with_steps(2);
    let second_resume = oniro::run_training_resume(&second_resume_cfg, base.run_dir())
        .expect("run_training_resume succeeds");
    assert_eq!(
        fs::read_to_string(resumed.metrics_path()).expect("read_to_string succeeds"),
        fs::read_to_string(second_resume.metrics_path()).expect("read_to_string succeeds"),
        "resuming twice from the same base is deterministic"
    );
}

// The negative control the determinism assertions above cannot be.
// `resume_warm_starts_from_a_prior_checkpoint` (and its two continuous siblings) compare one RESUME
// against another resume of the same seeded config: those agree byte-for-byte whether or not the
// resume read the optimiser record at all, and every complementary artefact check is an `is_file()`
// on the BASE dir — proof that the record was WRITTEN, never that it was READ. So a regression that
// dropped `load_reinforce_resume`'s `policy_state` / `policy_optim` loads (leaving only the
// name-keyed `policy.safetensors`) would keep all three tests green while every resumed run
// silently cold-started Adam.
//
// This is the REINFORCE twin of `tdmpc2_resume_actually_restores_optimizer_moments` and it covers
// the whole family: `load_reinforce_resume` is generic over `S: ActionSpace`, so the discrete and
// continuous REINFORCE resumes are the same code. Resume once with the base's own (ParamId-aligned)
// record, then overwrite it with a DIFFERENT-seeded run's record — shape-compatible, but with
// different moments and different ParamId keys, so it cannot apply — and resume again. If the
// moments are genuinely restored the two metric streams MUST differ.
#[cfg(feature = "gymnasium")]
#[test]
fn resume_actually_restores_optimizer_moments() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    // `steps = 3`: iteration 1 of a resumed run collects with the RESTORED policy in both arms, so
    // its metric line is identical either way — the divergence appears from iteration 2, after the
    // first Adam step consumes (or fails to consume) the moments.
    let tiny = |slug: &str, ts: &str, seed: u64| {
        let mut c = RunConfig::default()
            .with_run_root(root.clone())
            .with_slug(slug)
            .with_timestamp(ts)
            .with_steps(3)
            .with_seed(seed);
        c.train.episodes_per_update = 2;
        c.train.max_episode_steps = 50;
        c.train.hidden = 16;
        c
    };

    let base_a = oniro::run_training(&tiny("moments_a", "2000-01-07T00-00-00Z", 0))
        .expect("run_training succeeds");
    let base_b = oniro::run_training(&tiny("moments_b", "2000-01-07T00-00-01Z", 97))
        .expect("run_training succeeds");
    let ck_a = base_a.run_dir().join("checkpoints");
    let ck_b = base_b.run_dir().join("checkpoints");

    let warm = oniro::run_training_resume(
        &tiny("moments_warm", "2000-01-07T00-00-02Z", 0),
        base_a.run_dir(),
    )
    .expect("run_training_resume succeeds");
    let warm_metrics = fs::read_to_string(warm.metrics_path()).expect("read_to_string succeeds");

    // Keep A's weights (`policy.safetensors` + `policy_state.bpk`); swap only the Adam record.
    fs::copy(ck_b.join("policy_optim.bpk"), ck_a.join("policy_optim.bpk")).expect("copy succeeds");
    // This fixture intentionally constructs a different, internally committed generation to test
    // optimizer loading rather than integrity refusal, so bind the swapped bytes explicitly.
    refresh_checkpoint_digest(base_a.run_dir(), "policy_optim.bpk");
    let swapped = oniro::run_training_resume(
        &tiny("moments_swapped", "2000-01-07T00-00-03Z", 0),
        base_a.run_dir(),
    )
    .expect("run_training_resume succeeds");
    let swapped_metrics =
        fs::read_to_string(swapped.metrics_path()).expect("read_to_string succeeds");

    assert_ne!(
        warm_metrics, swapped_metrics,
        "a resumed run's metrics must depend on the optimiser record — else the Adam moments are \
         silently dropped (ParamId mismatch) and every `--resume` cold-starts the optimiser"
    );
}

// A warm-start must FAIL LOUDLY when the resume config's shape doesn't match the
// checkpoint (a smaller hidden layer here) — never silently ignore the mismatch.
#[cfg(feature = "gymnasium")]
#[test]
fn resume_rejects_a_shape_mismatched_checkpoint() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let base = RunConfig::default()
        .with_run_root(root.clone())
        .with_slug("base64")
        .with_timestamp("2000-01-02T00-00-00Z")
        .with_steps(2);
    let base = oniro::run_training(&base).expect("run_training succeeds");

    let mut bad = RunConfig::default()
        .with_run_root(root)
        .with_slug("badhidden")
        .with_timestamp("2000-01-02T00-00-02Z")
        .with_steps(1);
    bad.train.hidden = 16; // != the base run's 64

    let err = oniro::run_training_resume(&bad, base.run_dir())
        .expect_err("run_training_resume is refused");
    let message = err.to_string();
    assert!(
        message.contains("checkpoint identity verification failed")
            && message.contains("architecture_fingerprint"),
        "shape substitution must fail at family-neutral identity verification: {message}"
    );
}

// End-to-end continuous REINFORCE via the CLI/config path: RunConfig -> run_training
// writes the run dir + JSONL metrics (one line per iteration) + a policy checkpoint,
// then evaluate_run reconstructs from config.toml, loads the weights, and greedily
// evaluates. Proves the continuous agents are wired into the run orchestration.
#[cfg(feature = "gymnasium")]
#[test]
fn continuous_reinforce_run_and_eval_end_to_end() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("pendulum_reinforce_smoke")
        .with_timestamp("2000-01-03T00-00-00Z")
        .with_steps(2);
    config.train.algo = "reinforce".to_string();
    config.train.env = "pendulum".to_string();
    config.train.max_episode_steps = 30;
    config.reinforce_continuous.hidden = 16;
    config.reinforce_continuous.episodes_per_update = 2;
    config.reinforce_continuous.eval_every = 2;
    config.reinforce_continuous.eval_episodes = 1;

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(result.metrics_path().is_file());
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file()
    );
    let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
    let lines: Vec<&str> = metrics.lines().collect();
    assert_eq!(lines.len(), 2, "one metric line per iteration");
    assert!(lines[0].contains(r#""name":"reinforce_continuous.update""#));

    let report = oniro::evaluate_run(result.run_dir(), 3).expect("evaluate_run succeeds");
    assert_eq!(report.algo(), "reinforce");
    assert_eq!(report.env(), "pendulum");
    assert_eq!(report.returns().len(), 3);
    for &ret in report.returns() {
        assert!(
            ret.is_finite() && ret <= 0.0,
            "Pendulum return must be <= 0: {ret}"
        );
    }
    // Greedy continuous eval is init-RNG-independent after the load, so re-loading
    // the same checkpoint yields identical returns.
    let again = oniro::evaluate_run(result.run_dir(), 3).expect("evaluate_run succeeds");
    assert_eq!(
        report, again,
        "continuous checkpoint eval must be deterministic"
    );
}

// The second continuous env (MountainCarContinuous) flows through the SAME CLI/config
// path: `env = "mountaincarcontinuous"` parses, builds, trains, checkpoints, and evals.
// (Returns are only asserted finite — MCC can pay +100 on reaching the goal.)
#[cfg(feature = "gymnasium")]
#[test]
fn mountaincarcontinuous_run_and_eval_end_to_end() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("mcc_reinforce_smoke")
        .with_timestamp("2000-01-03T00-00-00Z")
        .with_steps(2);
    config.train.algo = "reinforce".to_string();
    config.train.env = "mountaincarcontinuous".to_string();
    config.train.max_episode_steps = 20;
    config.reinforce_continuous.hidden = 16;
    config.reinforce_continuous.episodes_per_update = 2;
    config.reinforce_continuous.eval_every = 2;
    config.reinforce_continuous.eval_episodes = 1;

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file()
    );

    let report = oniro::evaluate_run(result.run_dir(), 2).expect("evaluate_run succeeds");
    assert_eq!(report.algo(), "reinforce");
    assert_eq!(report.env(), "mountaincarcontinuous");
    assert_eq!(report.returns().len(), 2);
    assert!(report.returns().iter().all(|r| r.is_finite()));
}

// The THIRD continuous env (PointMass, the first with a 2-dim action and per-dimension-differing
// bounds) flows through the SAME CLI/config path: `env = "pointmass"` parses, builds, trains,
// checkpoints, and evals — the CPU-tier end-to-end exerciser. PointMass reward is always
// <= 0, so returns are asserted non-positive (like Pendulum), not just finite.
#[cfg(feature = "gymnasium")]
#[test]
fn pointmass_run_and_eval_end_to_end() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("pointmass_reinforce_smoke")
        .with_timestamp("2000-01-03T00-00-00Z")
        .with_steps(2);
    config.train.algo = "reinforce".to_string();
    config.train.env = "pointmass".to_string();
    config.train.max_episode_steps = 20;
    config.reinforce_continuous.hidden = 16;
    config.reinforce_continuous.episodes_per_update = 2;
    config.reinforce_continuous.eval_every = 2;
    config.reinforce_continuous.eval_episodes = 1;

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file()
    );

    let report = oniro::evaluate_run(result.run_dir(), 2).expect("evaluate_run succeeds");
    assert_eq!(report.algo(), "reinforce");
    assert_eq!(report.env(), "pointmass");
    assert_eq!(report.returns().len(), 2);
    assert!(
        report.returns().iter().all(|r| r.is_finite() && *r <= 0.0),
        "PointMass returns must be finite and <= 0: {:?}",
        report.returns()
    );
}

// End-to-end continuous TD-MPC2 via the CLI/config path (tiny planner config to stay
// fast): writes latent-model + Q + policy safetensors + per-round metrics, then
// evaluate_run reloads and greedily plans.
#[cfg(feature = "gymnasium")]
#[test]
fn continuous_tdmpc2_run_and_eval_end_to_end() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("pendulum_tdmpc2_smoke")
        .with_timestamp("2000-01-03T00-00-00Z")
        .with_steps(2);
    config.train.algo = "tdmpc2".to_string();
    config.train.env = "pendulum".to_string();
    config.train.max_episode_steps = 30;
    config.tdmpc2_continuous.latent = 16;
    config.tdmpc2_continuous.hidden = 32;
    config.tdmpc2_continuous.batch_size = 16;
    config.tdmpc2_continuous.plan_samples = 16;
    config.tdmpc2_continuous.plan_pi_samples = 4;
    config.tdmpc2_continuous.plan_elites = 4;
    config.tdmpc2_continuous.plan_iters = 2;
    config.tdmpc2_continuous.prefill_episodes = 2;
    config.tdmpc2_continuous.episodes_per_round = 1;
    config.tdmpc2_continuous.updates_per_round = 2;
    config.tdmpc2_continuous.eval_every = 2;
    config.tdmpc2_continuous.eval_episodes = 1;

    let result = oniro::run_training(&config).expect("run_training succeeds");
    for f in [
        "latent_model.safetensors",
        "q.safetensors",
        "policy.safetensors",
    ] {
        assert!(
            result.run_dir().join("checkpoints").join(f).is_file(),
            "missing checkpoint {f}"
        );
    }
    let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
    let lines: Vec<&str> = metrics.lines().collect();
    assert_eq!(lines.len(), 2, "one metric line per round");
    assert!(lines[0].contains(r#""name":"tdmpc2_continuous.round""#));

    let report = oniro::evaluate_run(result.run_dir(), 2).expect("evaluate_run succeeds");
    assert_eq!(report.algo(), "tdmpc2");
    assert_eq!(report.env(), "pendulum");
    assert_eq!(report.returns().len(), 2);
    for &ret in report.returns() {
        assert!(
            ret.is_finite() && ret <= 0.0,
            "Pendulum return must be <= 0: {ret}"
        );
    }
    let again = oniro::evaluate_run(result.run_dir(), 2).expect("evaluate_run succeeds");
    assert_eq!(
        report, again,
        "continuous checkpoint eval must be deterministic"
    );
}

// Full-state resume for continuous REINFORCE: a base run's checkpoint (policy +
// id-preserving record + optimiser moments) warm-starts a new run. What is asserted here is
// exactly two things — resuming twice from the same base is byte-identical (the resume path is
// DETERMINISTIC), and the base WROTE its optimiser + id-preserving records. That the resume
// READS them is a separate question this shape cannot answer (two identical seeded runs agree
// either way); the negative control for it is `resume_actually_restores_optimizer_moments`
// above, which covers this path too — `load_reinforce_resume` is generic over `S: ActionSpace`,
// so discrete and continuous REINFORCE resume through the same code.
#[cfg(feature = "gymnasium")]
#[test]
fn continuous_reinforce_full_state_resume_is_deterministic() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let tiny = |slug: &str, ts: &str, steps: u64| {
        let mut c = RunConfig::default()
            .with_run_root(root.clone())
            .with_slug(slug)
            .with_timestamp(ts)
            .with_steps(steps);
        c.train.algo = "reinforce".to_string();
        c.train.env = "pendulum".to_string();
        c.train.max_episode_steps = 30;
        c.reinforce_continuous.hidden = 16;
        c.reinforce_continuous.episodes_per_update = 2;
        c.reinforce_continuous.eval_every = 2;
        c.reinforce_continuous.eval_episodes = 1;
        c
    };

    let base = oniro::run_training(&tiny("rc_base", "2000-01-03T00-00-00Z", 2))
        .expect("run_training succeeds");
    for f in ["policy_state.bpk", "policy_optim.bpk"] {
        assert!(
            base.run_dir().join("checkpoints").join(f).is_file(),
            "base run must write the resume artefact {f}"
        );
    }

    let r1 = oniro::run_training_resume(&tiny("rc_r1", "2000-01-03T00-00-01Z", 2), base.run_dir())
        .expect("run_training_resume succeeds");
    let r2 = oniro::run_training_resume(&tiny("rc_r2", "2000-01-03T00-00-02Z", 2), base.run_dir())
        .expect("run_training_resume succeeds");
    assert_eq!(
        fs::read_to_string(r1.metrics_path()).expect("read_to_string succeeds"),
        fs::read_to_string(r2.metrics_path()).expect("read_to_string succeeds"),
        "resuming twice from the same base is deterministic"
    );
    let report = oniro::evaluate_run(r1.run_dir(), 2).expect("evaluate_run succeeds");
    assert_eq!(report.algo(), "reinforce");
    assert!(report.mean_return().is_finite());
}

// Full-state resume for continuous TD-MPC2: the trainer restores the model + Q, the policy, the
// EMA target, BOTH optimisers' moments, the replay buffer, and the round. This test pins that the
// base WRITES all seven artefacts and that resuming twice from the same base is byte-identical —
// i.e. the resume path is deterministic. It does NOT prove those artefacts are read back (two
// identical seeded runs agree even if a load became a no-op); that is
// `tdmpc2_resume_actually_restores_optimizer_moments` in tests/tdmpc2.rs, which swaps in a foreign
// optimiser record and demands divergence — and it covers this path, because discrete and
// continuous TD-MPC2 share `resume_common`. Tiny planner config to stay fast.
#[cfg(feature = "gymnasium")]
#[test]
fn continuous_tdmpc2_full_state_resume_is_deterministic() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let tiny = |slug: &str, ts: &str, steps: u64| {
        let mut c = RunConfig::default()
            .with_run_root(root.clone())
            .with_slug(slug)
            .with_timestamp(ts)
            .with_steps(steps);
        c.train.algo = "tdmpc2".to_string();
        c.train.env = "pendulum".to_string();
        c.train.max_episode_steps = 30;
        c.tdmpc2_continuous.latent = 16;
        c.tdmpc2_continuous.hidden = 32;
        c.tdmpc2_continuous.batch_size = 16;
        c.tdmpc2_continuous.plan_samples = 16;
        c.tdmpc2_continuous.plan_pi_samples = 4;
        c.tdmpc2_continuous.plan_elites = 4;
        c.tdmpc2_continuous.plan_iters = 2;
        c.tdmpc2_continuous.prefill_episodes = 2;
        c.tdmpc2_continuous.episodes_per_round = 1;
        c.tdmpc2_continuous.updates_per_round = 2;
        c.tdmpc2_continuous.eval_every = 2;
        c.tdmpc2_continuous.eval_episodes = 1;
        c
    };

    let base = oniro::run_training(&tiny("tc_base", "2000-01-03T00-00-00Z", 2))
        .expect("run_training succeeds");
    for f in [
        "nets_state.bpk",
        "policy_state.bpk",
        "optim.bpk",
        "pi_optim.bpk",
        "target_q.safetensors",
        "replay.json",
        "progress.json",
    ] {
        assert!(
            base.run_dir().join("checkpoints").join(f).is_file(),
            "base run must write the resume artefact {f}"
        );
    }

    let r1 = oniro::run_training_resume(&tiny("tc_r1", "2000-01-03T00-00-01Z", 2), base.run_dir())
        .expect("run_training_resume succeeds");
    let r2 = oniro::run_training_resume(&tiny("tc_r2", "2000-01-03T00-00-02Z", 2), base.run_dir())
        .expect("run_training_resume succeeds");
    assert_eq!(
        fs::read_to_string(r1.metrics_path()).expect("read_to_string succeeds"),
        fs::read_to_string(r2.metrics_path()).expect("read_to_string succeeds"),
        "resuming twice from the same base is deterministic"
    );
    let report = oniro::evaluate_run(r1.run_dir(), 1).expect("evaluate_run succeeds");
    assert_eq!(report.algo(), "tdmpc2");
    assert!(report.mean_return().is_finite());
}

// A continuous resume must FAIL LOUDLY on a shape-mismatched checkpoint (a smaller
// hidden layer here) rather than silently training on the wrong weights.
#[cfg(feature = "gymnasium")]
#[test]
fn continuous_resume_rejects_a_shape_mismatch() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let mut base = RunConfig::default()
        .with_run_root(root.clone())
        .with_slug("cr_base")
        .with_timestamp("2000-01-03T00-00-00Z")
        .with_steps(1);
    base.train.algo = "reinforce".to_string();
    base.train.env = "pendulum".to_string();
    base.train.max_episode_steps = 30;
    base.reinforce_continuous.hidden = 32;
    base.reinforce_continuous.episodes_per_update = 2;
    let base = oniro::run_training(&base).expect("run_training succeeds");

    let mut bad = RunConfig::default()
        .with_run_root(root)
        .with_slug("cr_bad")
        .with_timestamp("2000-01-03T00-00-01Z")
        .with_steps(1);
    bad.train.algo = "reinforce".to_string();
    bad.train.env = "pendulum".to_string();
    bad.train.max_episode_steps = 30;
    bad.reinforce_continuous.hidden = 16; // != the base run's 32
    bad.reinforce_continuous.episodes_per_update = 2;

    let err = oniro::run_training_resume(&bad, base.run_dir())
        .expect_err("run_training_resume is refused");
    let message = err.to_string();
    assert!(
        message.contains("checkpoint identity verification failed")
            && message.contains("architecture_fingerprint"),
        "shape substitution must fail at family-neutral identity verification: {message}"
    );
}

#[cfg(feature = "gymnasium")]
#[test]
fn invalid_run_slug_is_rejected_before_creating_artifacts() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("../bad");

    let err = oniro::run_training(&config).expect_err("run_training is refused");

    assert!(err.to_string().contains("slug"));
    assert!(!tmp.path().join("runs").exists());
}

// A slug no filesystem can hold (a NUL byte, or a new run directory name over 250 bytes, whose
// `-1001` collision sibling would exceed the 255-byte file-name limit) is refused like any other
// invalid slug, before `[run] root` is created, rather than by an I/O error when the run claims
// its directory. The longest new name still loads, and so does a 255-byte name, which an
// archived run's config may carry.
#[cfg(feature = "gymnasium")]
#[test]
fn unrepresentable_run_slugs_are_rejected_before_creating_artifacts() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let longest = 255 - "-1001".len() - RunConfig::default().run.timestamp.len() - 1;
    for slug in ["nul\0byte".to_string(), "x".repeat(longest + 1)] {
        let config = RunConfig::default()
            .with_run_root(tmp.path().join("runs"))
            .with_slug(slug);
        let err = oniro::run_training(&config)
            .expect_err("run_training is refused")
            .to_string();
        assert!(err.contains("slug"), "{err}");
        assert!(!tmp.path().join("runs").exists());
    }
    for slug_bytes in [longest, longest + "-1001".len()] {
        let fits = format!("[run]\nslug = \"{}\"\n", "x".repeat(slug_bytes));
        RunConfig::from_toml_str(&fits).expect("RunConfig::from_toml_str succeeds");
    }
}

// ---- `[train] normalize_*` end to end -------------------------------------------------------
//
// The knobs are host-side: the CPU collection lanes are the gymnasium vector stack, and the
// running statistics live on it. What must hold end to end is that a normalizing run (a) trains,
// (b) writes its statistics into the checkpoint set AND lists them in `meta.json`, (c) restores
// them on resume — deterministically — and (d) REFUSES to resume when the blob is gone rather
// than silently restarting the statistics under a policy trained against the old scale.

/// A small normalizing REINFORCE config (`num_envs = 2` — the vectorized path is the one with a
/// lane pool to hang statistics on).
#[cfg(feature = "gymnasium")]
#[must_use]
fn normalizing_config(root: &Path, slug: &str, timestamp: &str) -> RunConfig {
    let mut config = RunConfig::default()
        .with_run_root(root.to_path_buf())
        .with_slug(slug)
        .with_timestamp(timestamp)
        .with_steps(2);
    config.run.tier = oniro::Tier::Cpu;
    config.run.num_envs = 2;
    config.train.hidden = 8;
    config.train.episodes_per_update = 2;
    config.train.max_episode_steps = 20;
    config.train.normalize_obs = true;
    config.train.normalize_reward = true;
    config
}

#[cfg(feature = "gymnasium")]
#[test]
fn normalizing_run_writes_and_lists_the_norm_state_artefact() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = normalizing_config(
        &tmp.path().join("runs"),
        "normalize",
        "2000-01-08T00-00-00Z",
    );
    let result = oniro::run_training(&config).expect("run_training succeeds");

    let blob = result.run_dir().join("checkpoints/norm_state.json");
    assert!(
        blob.is_file(),
        "a normalizing run checkpoints its statistics"
    );
    let state: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&blob).expect("read_to_string succeeds"))
            .expect("from_str succeeds");
    assert_eq!(state["version"].as_u64(), Some(1));
    assert!(
        state["obs"]["count"]
            .as_u64()
            .is_some_and(|count| count > 0),
        "the observation statistics saw batches: {state}"
    );
    assert_eq!(
        state["reward"]["discounted_returns"]
            .as_array()
            .map(Vec::len),
        Some(2),
        "one discounted-return accumulator per lane: {state}"
    );

    // …and the manifest lists it, so a reader of `meta.json` sees the whole set.
    let meta: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(result.run_metadata_path()).expect("read_to_string succeeds"),
    )
    .expect("from_str succeeds");
    let listed: Vec<&str> = meta["checkpoints"]
        .as_array()
        .expect("meta.json lists the checkpoint files")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    assert!(
        listed.contains(&"norm_state.json"),
        "meta.json must list the normalization artefact, got: {listed:?}"
    );

    // Eval reloads the FROZEN statistics and reports raw returns (nothing here should panic
    // or produce a non-finite return).
    let report = oniro::evaluate_run(result.run_dir(), 2).expect("evaluate_run succeeds");
    assert_eq!(report.episodes(), 2);
    assert!(report.mean_return().is_finite());
}

#[cfg(feature = "gymnasium")]
#[test]
fn resuming_a_normalizing_run_is_deterministic() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let base = oniro::run_training(&normalizing_config(
        &root,
        "norm_base",
        "2000-01-08T01-00-00Z",
    ))
    .expect("run_training succeeds");

    // Resume twice from the same base: the restored statistics + weights + optimiser moments make
    // the continuation reproducible, exactly as `resume_warm_starts_from_a_prior_checkpoint` pins
    // for the non-normalizing case. (A resume is deliberately NOT byte-equal to an uninterrupted
    // run — the envs restart from their seeds — so twice-from-the-same-base is the right pin.)
    let resume_once = |slug: &str, timestamp: &str| {
        let resumed =
            oniro::run_training_resume(&normalizing_config(&root, slug, timestamp), base.run_dir())
                .expect("run_training_resume succeeds");
        fs::read_to_string(resumed.metrics_path()).expect("read_to_string succeeds")
    };
    let first = resume_once("norm_r1", "2000-01-08T02-00-00Z");
    let second = resume_once("norm_r2", "2000-01-08T03-00-00Z");
    assert_eq!(
        first, second,
        "resuming a normalizing run twice from one checkpoint must be byte-identical"
    );
}

#[cfg(feature = "gymnasium")]
#[test]
fn resuming_a_normalizing_run_without_its_statistics_is_refused() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let base = oniro::run_training(&normalizing_config(
        &root,
        "norm_gone_base",
        "2000-01-08T04-00-00Z",
    ))
    .expect("run_training succeeds");
    fs::remove_file(base.run_dir().join("checkpoints/norm_state.json"))
        .expect("remove_file succeeds");

    let error = oniro::run_training_resume(
        &normalizing_config(&root, "norm_gone", "2000-01-08T05-00-00Z"),
        base.run_dir(),
    )
    .expect_err("a normalizing run cannot resume without its statistics");
    let message = error.to_string();
    assert!(
        message.contains("checkpoint generation 1 is incomplete")
            && message.contains("norm_state.json"),
        "the refusal must name the missing artefact: {message}"
    );
}

// Resuming with flipped `[train] normalize_obs` or `normalize_reward` relative to
// what the ancestor's `meta.json` recorded is REFUSED outright, not warned-and-applied — a
// silent scale change on resume would train the restored weights against different
// observation/reward units than they were produced under.
#[cfg(feature = "gymnasium")]
#[test]
fn resume_refuses_a_normalization_flag_flip_normalize_on_to_off() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let base = oniro::run_training(&normalizing_config(
        &root,
        "flip_on_base",
        "2000-01-08T06-00-00Z",
    ))
    .expect("run_training succeeds");

    let mut resume_cfg = normalizing_config(&root, "flip_on_resume", "2000-01-08T07-00-00Z");
    resume_cfg.train.normalize_obs = false;
    resume_cfg.train.normalize_reward = false;

    let error = oniro::run_training_resume(&resume_cfg, base.run_dir())
        .expect_err("a normalize-on ancestor must refuse a normalize-off resume request");
    let message = error.to_string();
    assert!(
        message.contains("normalize_obs=true") && message.contains("normalize_reward=true"),
        "the refusal must name the ancestor's recorded flags: {message}"
    );
    assert!(
        message.contains("normalize_obs=false") && message.contains("normalize_reward=false"),
        "the refusal must name the requested config's flags: {message}"
    );
    assert!(
        message.contains("match") && message.contains("cold"),
        "the refusal must offer both remedies (match the flags, or start cold): {message}"
    );
}

#[cfg(feature = "gymnasium")]
#[test]
fn resume_refuses_a_normalization_flag_flip_normalize_off_to_on() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let mut base_cfg = normalizing_config(&root, "flip_off_base", "2000-01-08T08-00-00Z");
    base_cfg.train.normalize_obs = false;
    base_cfg.train.normalize_reward = false;
    let base = oniro::run_training(&base_cfg).expect("run_training succeeds");

    let resume_cfg = normalizing_config(&root, "flip_off_resume", "2000-01-08T09-00-00Z");
    let error = oniro::run_training_resume(&resume_cfg, base.run_dir())
        .expect_err("a normalize-off ancestor must refuse a normalize-on resume request");
    let message = error.to_string();
    assert!(
        message.contains("normalize_obs=false") && message.contains("normalize_reward=false"),
        "the refusal must name the ancestor's recorded flags: {message}"
    );
    assert!(
        message.contains("normalize_obs=true") && message.contains("normalize_reward=true"),
        "the refusal must name the requested config's flags: {message}"
    );
}

// A schema-3 ancestor predates the integrity-manifest contract. Without an external trust
// anchor it is indistinguishable from a downgrade attempt and must be refused.
#[cfg(feature = "gymnasium")]
#[test]
fn resume_from_a_schema_3_ancestor_without_a_manifest_is_refused() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let base = oniro::run_training(
        &RunConfig::default()
            .with_run_root(root.clone())
            .with_slug("schema3_base")
            .with_timestamp("2000-01-08T10-00-00Z")
            .with_steps(1),
    )
    .expect("run_training succeeds");
    // Overwrite the freshly-written (schema-5) meta.json with a literal schema-3 fixture: no
    // `resolved_tier`, `normalize_obs`, `normalize_reward`, or `normalize_epsilon` fields.
    let schema_3_meta = serde_json::json!({
        "schema_version": 3,
        "algo": "reinforce",
        "env": "cartpole",
        "seed": 0,
        "iterations": 1,
        "resumed_from": null,
        "final_metric": 0.0,
        "checkpoints": ["policy.safetensors"],
    });
    fs::write(
        base.run_dir().join("checkpoints/meta.json"),
        serde_json::to_string_pretty(&schema_3_meta).expect("to_string_pretty succeeds"),
    )
    .expect("write succeeds");
    fs::remove_file(base.run_dir().join("checkpoints/manifest.json"))
        .expect("remove_file succeeds");

    let requested = RunConfig::default()
        .with_run_root(root)
        .with_slug("schema3_resume_off")
        .with_timestamp("2000-01-08T11-00-00Z")
        .with_steps(1);
    let error = oniro::run_training_resume(&requested, base.run_dir())
        .expect_err("schema 3 without a manifest cannot verify a resume");
    let message = error.to_string();
    assert!(
        message.contains("unsupported run metadata schema 3"),
        "the refusal must name the unsupported unverified schema: {message}"
    );
}

// `meta.json` must record the RESOLVED tier `resolve_tier` actually picked for `tier = "auto"`,
// not the literal `"auto"` request — otherwise a reader of `meta.json` cannot tell what compute
// tier a run actually used.
#[cfg(feature = "gymnasium")]
#[test]
fn meta_json_records_the_resolved_tier_for_an_auto_request() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_slug("auto_tier")
        .with_timestamp("2000-01-08T13-00-00Z")
        .with_steps(1);
    config.run.tier = oniro::Tier::Auto;

    let result = oniro::run_training(&config).expect("run_training succeeds");
    let meta: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(result.run_metadata_path()).expect("read_to_string succeeds"),
    )
    .expect("from_str succeeds");
    assert_eq!(
        meta["resolved_tier"].as_str(),
        Some("cpu"),
        "an auto-tier request on this build (no `wedge` feature) must record the RESOLVED \
         tier, not the literal \"auto\" it asked for: {meta}"
    );
}
