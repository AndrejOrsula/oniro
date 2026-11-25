//! Short end-to-end tests for the continuous TD-MPC2 MPPI and Gaussian-policy trainer
//! runs end-to-end on Pendulum, produces finite metrics, and is deterministic
//! run-to-run for a fixed seed (process-serial, like every trainer test —
//! burn's Flex init RNG is process-global).
//!
//! The short tests cover single and vectorized collection, seed sensitivity, checkpoint
//! reload parity, and full-state resume. The ignored solve test uses the tuned Pendulum recipe to check learning quality;
//! it is a longer manual or scheduled test.

#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::Pendulum;
use oniro::tdmpc2_continuous::TdMpc2ContinuousConfig;
use oniro::{FamilyRun, tdmpc2_continuous};
use std::fs;
use std::path::Path;

// burn's Flex backend keeps a process-global init RNG; serialize the trainings.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[must_use]
fn tiny_config() -> TdMpc2ContinuousConfig {
    TdMpc2ContinuousConfig {
        seed: 11,
        latent: 16,
        hidden: 32,
        batch_size: 16,
        plan_samples: 32,
        plan_pi_samples: 8,
        plan_elites: 8,
        plan_iters: 2,
        prefill_episodes: 2,
        rounds: 2,
        episodes_per_round: 1,
        updates_per_round: 2,
        max_episode_steps: 50,
        eval_every: 2,
        eval_episodes: 1,
        ..TdMpc2ContinuousConfig::default()
    }
}

#[test]
fn continuous_tdmpc2_trains_on_pendulum_and_is_deterministic() {
    let _guard = train_guard();
    let config = tiny_config();

    let first = tdmpc2_continuous::train_tdmpc2_continuous(&config, &|s| Pendulum::try_new(s))
        .expect("train_tdmpc2_continuous succeeds");
    assert_eq!(first.losses.len(), 2 * 2); // rounds * updates_per_round
    assert!(first.losses.iter().all(|l| l.is_finite()));
    assert!(!first.real_returns.is_empty());
    // Pendulum rewards are always <= 0, so any real return must be too.
    assert!(
        first
            .real_returns
            .iter()
            .all(|r| r.is_finite() && *r <= 0.0)
    );

    let second = tdmpc2_continuous::train_tdmpc2_continuous(&config, &|s| Pendulum::try_new(s))
        .expect("train_tdmpc2_continuous succeeds");
    assert_eq!(first.losses, second.losses);
    assert_eq!(first.real_returns, second.real_returns);
}

// Vectorized collection: the stochastic MPPI planner runs as ONE batched pass over
// N envs' latents per step (env-major `plan_batch`, anchored bit-equal to the
// single-env planner at N=1 by a lib unit test). Same tiny config — the whole
// vectorized path must stay finite, Pendulum-valid (rewards ≤ 0), and reproduce
// bit-for-bit for a fixed (seed, N).
#[test]
fn continuous_tdmpc2_vectorized_is_deterministic() {
    let _guard = train_guard();
    let config = tiny_config();

    let first = tdmpc2_continuous::train_tdmpc2_continuous_vectorized(
        &config,
        &|s| Pendulum::try_new(s),
        3,
    )
    .expect("train_tdmpc2_continuous_vectorized succeeds");
    assert_eq!(first.losses.len(), 2 * 2); // rounds * updates_per_round
    assert!(first.losses.iter().all(|l| l.is_finite()));
    assert!(!first.real_returns.is_empty());
    assert!(
        first
            .real_returns
            .iter()
            .all(|r| r.is_finite() && *r <= 0.0)
    );

    let second = tdmpc2_continuous::train_tdmpc2_continuous_vectorized(
        &config,
        &|s| Pendulum::try_new(s),
        3,
    )
    .expect("train_tdmpc2_continuous_vectorized succeeds");
    assert_eq!(first.losses, second.losses);
    assert_eq!(first.real_returns, second.real_returns);
}

// SOLVE PROOF: the tuned recipe
// (`reward_scale = 1/16` — the loss coefficients were tuned on ±1-scale rewards, so unscaled
// nothing learns; `grad_clip = 1.0` — the decisive stabilizer for the seed-dependent
// solve-then-forget) drives continuous TD-MPC2 (MPPI planner + Gaussian policy) to a real Pendulum
// SOLVE from a fixed seed. Pendulum-v1 optimal ≈ -120..-150, random ≈ -1100..-1400; a solved
// swing-up-and-hold holds ~ -100..-250. Deterministic; ~minutes on CPU (`#[ignore]` — run manually
// / scheduled).
//
// `rounds = 45`: under gymnasium_rs's StdRng classic-control reset stream, seed 0 converges near
// round 36 (best -174.8 by round 45), while seeds 1 and 2 solve inside 30.
#[test]
#[ignore = "minutes-long continuous pendulum solve proof; run manually or on schedule"]
fn continuous_tdmpc2_solves_pendulum() {
    let _guard = train_guard();
    let config = TdMpc2ContinuousConfig {
        seed: 0,
        rounds: 45,
        reward_scale: 1.0 / 16.0,
        grad_clip: Some(1.0),
        ..TdMpc2ContinuousConfig::default()
    };
    let out = tdmpc2_continuous::train_tdmpc2_continuous(&config, &|s| Pendulum::try_new(s))
        .expect("train_tdmpc2_continuous succeeds");
    let best = out
        .real_returns
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let n = out.real_returns.len();
    let tail = &out.real_returns[n.saturating_sub(3)..];
    let tail_mean = tail.iter().sum::<f32>() / tail.len().max(1) as f32;
    println!(
        "TDMPC2_C_SOLVE best={best:.1} tail_mean={tail_mean:.1} curve={:?}",
        out.real_returns
    );
    assert!(
        best > -250.0,
        "continuous TD-MPC2 must SOLVE Pendulum (best > -250); got best={best}, curve={:?}",
        out.real_returns
    );
}

#[test]
fn continuous_tdmpc2_different_seeds_diverge() {
    let _guard = train_guard();
    let base = tiny_config();
    let other = TdMpc2ContinuousConfig { seed: 12, ..base };

    let a = tdmpc2_continuous::train_tdmpc2_continuous(&base, &|s| Pendulum::try_new(s))
        .expect("train_tdmpc2_continuous succeeds");
    let b = tdmpc2_continuous::train_tdmpc2_continuous(&other, &|s| Pendulum::try_new(s))
        .expect("train_tdmpc2_continuous succeeds");
    assert_ne!(a.losses, b.losses);
}

// Checkpoint round-trip: run_ writes latent-model + Q + policy safetensors; a
// FRESH agent reloads all three via eval_ and reproduces the trained run's final
// greedy (plan-mean) metric. Planning is deterministic for the seeded eval rng,
// so with identical weights the greedy return matches exactly (load_module errors
// on a missing/mismatched tensor, so a partial load can't pass silently).
#[test]
fn continuous_tdmpc2_checkpoint_round_trips() {
    let _guard = train_guard();
    let config = tiny_config();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let ckpt = tmp.path();

    let FamilyRun {
        checkpoints: files,
        final_metric,
        ..
    } = tdmpc2_continuous::run_tdmpc2_continuous(&config, &|s| Pendulum::try_new(s), ckpt, None, 1)
        .expect("run_tdmpc2_continuous succeeds");
    for f in [
        "latent_model.safetensors",
        "q.safetensors",
        "policy.safetensors",
    ] {
        assert!(
            files.contains(&f.to_string()),
            "missing checkpoint file {f}"
        );
    }

    let loaded = tdmpc2_continuous::eval_tdmpc2_continuous(
        &config,
        &|s| Pendulum::try_new(s),
        ckpt,
        config.eval_episodes,
    )
    .expect("eval_tdmpc2_continuous succeeds");
    assert_eq!(loaded.len(), config.eval_episodes);
    assert!(loaded.iter().all(|r| r.is_finite() && *r <= 0.0));
    let loaded_mean = loaded.iter().sum::<f32>() / config.eval_episodes as f32;
    assert!(
        (loaded_mean - final_metric as f32).abs() < 1e-3,
        "checkpoint eval {loaded_mean} must reproduce trained final {final_metric}"
    );
}

/// Train `config` into `<root>/checkpoints`, resuming from `resume` when given, and return the run.
fn run_into(config: &TdMpc2ContinuousConfig, root: &Path, resume: Option<&Path>) -> FamilyRun {
    let checkpoints = root.join("checkpoints");
    fs::create_dir_all(&checkpoints).expect("create_dir_all succeeds");
    tdmpc2_continuous::run_tdmpc2_continuous(
        config,
        &|s| Pendulum::try_new(s),
        &checkpoints,
        resume,
        1,
    )
    .expect("run_tdmpc2_continuous succeeds")
}

/// Copy a run root's `checkpoints` directory into `destination`.
fn copy_checkpoints(source: &Path, destination: &Path) {
    let target = destination.join("checkpoints");
    fs::create_dir_all(&target).expect("create_dir_all succeeds");
    for entry in fs::read_dir(source.join("checkpoints")).expect("read_dir succeeds") {
        let path = entry.expect("dir entry").path();
        assert!(
            path.is_file(),
            "flat checkpoint directory expected: {}",
            path.display()
        );
        fs::copy(&path, target.join(path.file_name().expect("file name"))).expect("copy succeeds");
    }
}

/// The loss and health values of a run resumed from `base`, as bits, sorted within each event.
/// Timing and returns are left out: they are not optimiser evidence.
fn resumed_updates(config: &TdMpc2ContinuousConfig, base: &Path) -> Vec<(String, u64)> {
    let out = tempfile::tempdir().expect("tempdir succeeds");
    let FamilyRun { events, .. } = run_into(config, out.path(), Some(base));
    let mut values = Vec::new();
    for event in events {
        let mut fields: Vec<_> = event
            .values()
            .iter()
            .filter(|(name, _)| name.contains("loss") || name.starts_with("health."))
            .map(|(name, &value)| (name.clone(), value.to_bits()))
            .collect();
        fields.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        values.extend(fields);
    }
    assert!(!values.is_empty(), "a resumed run must perform an update");
    values
}

// Full-state resume restores the latent model and Q ensemble, the policy, the EMA target, both
// optimisers' moments, the replay buffer and the round. Two resumes from one base agree bit for
// bit. Replacing either optimiser record with a different seed's, whose parameter ids do not match
// the base model, must change the post-resume updates: each record is read back, not dropped.
#[test]
fn continuous_tdmpc2_resume_restores_both_optimizers() {
    let _guard = train_guard();
    let config = tiny_config();
    let base = tempfile::tempdir().expect("tempdir succeeds");
    run_into(&config, base.path(), None);
    for file in [
        "nets_state.bpk",
        "policy_state.bpk",
        "optim.bpk",
        "pi_optim.bpk",
        "target_q.safetensors",
        "replay.json",
        "progress.json",
    ] {
        assert!(
            base.path().join("checkpoints").join(file).is_file(),
            "missing full-state {file}"
        );
    }
    let warm = resumed_updates(&config, base.path());
    assert_eq!(
        warm,
        resumed_updates(&config, base.path()),
        "a resumed run must be deterministic"
    );

    let foreign = tempfile::tempdir().expect("tempdir succeeds");
    let other = TdMpc2ContinuousConfig {
        seed: config.seed.wrapping_add(97),
        ..tiny_config()
    };
    run_into(&other, foreign.path(), None);
    for record in ["optim.bpk", "pi_optim.bpk"] {
        let swapped = tempfile::tempdir().expect("tempdir succeeds");
        copy_checkpoints(base.path(), swapped.path());
        fs::copy(
            foreign.path().join("checkpoints").join(record),
            swapped.path().join("checkpoints").join(record),
        )
        .expect("copy succeeds");
        assert_ne!(
            warm,
            resumed_updates(&config, swapped.path()),
            "the resumed updates must depend on {record}"
        );
    }
}
