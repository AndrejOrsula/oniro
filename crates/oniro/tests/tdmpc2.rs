//! Discrete TD-MPC2 (oniro's 2nd model-based agent): a fast determinism +
//! checkpoint test on every commit, plus a longer ignored CartPole control
//! proof. Needs the `gymnasium` feature.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::{CartPole, PixelCartPole};
use oniro::tdmpc2::TdMpc2Config;
use oniro::{FamilyRun, tdmpc2};
use std::fs;
use std::path::Path;

// burn's Flex backend keeps a process-global init RNG; serialize the trainings.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[must_use]
fn mean(values: &[f32]) -> f32 {
    values.iter().sum::<f32>() / values.len().max(1) as f32
}

/// A tiny but structurally-complete config (prefill → online collect-with-planner →
/// model+value updates → real eval) for the fast tests.
#[must_use]
fn small() -> TdMpc2Config {
    TdMpc2Config {
        prefill_episodes: 8,
        rounds: 6,
        episodes_per_round: 2,
        updates_per_round: 5,
        horizon: 3,
        batch_size: 32,
        max_episode_steps: 100,
        eval_every: 2,
        eval_episodes: 2,
        ..TdMpc2Config::default()
    }
}

#[test]
fn tdmpc2_is_deterministic() {
    let _guard = train_guard();
    let config = small();
    let first = tdmpc2::train_tdmpc2(&config, &|seed| CartPole::try_new(seed))
        .expect("train_tdmpc2 succeeds");
    let second = tdmpc2::train_tdmpc2(&config, &|seed| CartPole::try_new(seed))
        .expect("train_tdmpc2 succeeds");

    let finite = |xs: &[f32]| xs.iter().all(|v| v.is_finite());
    assert!(!first.losses.is_empty(), "should have run updates");
    assert!(
        finite(&first.losses) && finite(&first.real_returns),
        "metrics must be finite: {first:?}"
    );
    assert_eq!(
        first.real_returns, second.real_returns,
        "real returns reproduce"
    );
    assert_eq!(first.losses, second.losses, "losses reproduce");
}

// Multi-step training (`train_horizon > 1`: the windowed latent rollout + padding
// mask) is deterministic too. The default is 1, so this explicitly covers the
// multi-step path.
#[test]
fn tdmpc2_multistep_training_is_deterministic() {
    let _guard = train_guard();
    let config = TdMpc2Config {
        train_horizon: 3,
        ..small()
    };
    let first = tdmpc2::train_tdmpc2(&config, &|seed| CartPole::try_new(seed))
        .expect("train_tdmpc2 succeeds");
    let second = tdmpc2::train_tdmpc2(&config, &|seed| CartPole::try_new(seed))
        .expect("train_tdmpc2 succeeds");
    assert!(!first.losses.is_empty() && first.losses.iter().all(|v| v.is_finite()));
    assert_eq!(first.real_returns, second.real_returns);
    assert_eq!(first.losses, second.losses);
}

// Vectorized collection: the enumerated planner runs as ONE batched pass over N
// envs' latents per step. Using the same small config as the single-env test, the whole
// vectorized path (batched plan → per-env autoreset → episode submit → update)
// must stay finite and reproduce bit-for-bit.
#[test]
fn tdmpc2_vectorized_is_deterministic() {
    let _guard = train_guard();
    let config = small();
    let first = tdmpc2::train_tdmpc2_vectorized(&config, &|seed| CartPole::try_new(seed), 3)
        .expect("train_tdmpc2_vectorized succeeds");
    let second = tdmpc2::train_tdmpc2_vectorized(&config, &|seed| CartPole::try_new(seed), 3)
        .expect("train_tdmpc2_vectorized succeeds");
    assert!(!first.losses.is_empty(), "should have run updates");
    assert!(
        first.losses.iter().all(|v| v.is_finite())
            && first.real_returns.iter().all(|v| v.is_finite()),
        "vectorized metrics must be finite: {first:?}"
    );
    assert_eq!(
        first.real_returns, second.real_returns,
        "real returns reproduce"
    );
    assert_eq!(first.losses, second.losses, "losses reproduce");
}

// PIXEL observations: TD-MPC2 with a convolutional encoder over a stacked image obs
// (PixelCartPole, 8×8 frames → 128-dim) runs end-to-end, finite, and deterministically.
// Covers the conv-encoder path; a real pixel solve needs many more (CPU-slow) rounds.
#[test]
fn tdmpc2_pixel_encoder_is_deterministic() {
    let _guard = train_guard();
    let config = TdMpc2Config {
        pixel: Some((2, 8, 8)),
        prefill_episodes: 6,
        rounds: 4,
        episodes_per_round: 2,
        updates_per_round: 4,
        horizon: 3,
        batch_size: 16,
        max_episode_steps: 80,
        eval_every: 2,
        eval_episodes: 2,
        ..TdMpc2Config::default()
    };
    let make_env = |seed| PixelCartPole::with_size(seed, 8, 8);
    let first = tdmpc2::train_tdmpc2(&config, &make_env).expect("train_tdmpc2 succeeds");
    let second = tdmpc2::train_tdmpc2(&config, &make_env).expect("train_tdmpc2 succeeds");
    assert!(!first.losses.is_empty() && first.losses.iter().all(|v| v.is_finite()));
    assert!(first.real_returns.iter().all(|v| v.is_finite()));
    assert_eq!(first.real_returns, second.real_returns);
    assert_eq!(first.losses, second.losses);
}

// Exercises the checkpoint path: train, save the latent model + Q-ensemble as
// safetensors, then reload + replay greedily via the enumerated planner.
#[test]
fn run_tdmpc2_writes_safetensors_and_evals() {
    let _guard = train_guard();
    let config = small();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let FamilyRun {
        events,
        checkpoints,
        final_metric,
        ..
    } = tdmpc2::run_tdmpc2(
        &config,
        &|seed| CartPole::try_new(seed),
        tmp.path(),
        None,
        1,
    )
    .expect("run_tdmpc2 succeeds");

    assert_eq!(events.len(), config.rounds, "one metric event per round");
    assert_eq!(
        checkpoints,
        vec![
            "latent_model.safetensors".to_string(),
            "q.safetensors".to_string(),
            "nets_state.bpk".to_string(),
            "target_q.safetensors".to_string(),
            "optim.bpk".to_string(),
            "replay.json".to_string(),
            "progress.json".to_string(),
        ]
    );
    for file in [
        "latent_model.safetensors",
        "q.safetensors",
        "nets_state.bpk",
        "target_q.safetensors",
        "optim.bpk",
        "replay.json",
        "progress.json",
    ] {
        assert!(tmp.path().join(file).is_file(), "missing checkpoint {file}");
    }
    assert!(final_metric.is_finite());

    // Reload + greedily replay (the planner is RNG-free → deterministic on re-load).
    let returns = tdmpc2::eval_tdmpc2(&config, &|seed| CartPole::try_new(seed), tmp.path(), 3)
        .expect("eval_tdmpc2 succeeds");
    assert_eq!(returns.len(), 3);
    assert!(
        returns.iter().all(|r| r.is_finite() && *r >= 1.0),
        "greedy returns must be finite and at least one step: {returns:?}"
    );
    let again = tdmpc2::eval_tdmpc2(&config, &|seed| CartPole::try_new(seed), tmp.path(), 3)
        .expect("eval_tdmpc2 succeeds");
    assert_eq!(returns, again, "checkpoint eval must be deterministic");
}

// Full-state resume: write a checkpoint, then continue from it. The resume restores the
// model + Q, the EMA target Q, the optimiser moments, the replay buffer, and the round —
// so training continues warm (not a cold weight-only restart) and deterministically.
#[test]
fn tdmpc2_resume_is_deterministic_full_state() {
    let _guard = train_guard();
    let config = small();
    let base = tempfile::tempdir().expect("tempdir succeeds");
    let base_ckpts = base.path().join("checkpoints");
    fs::create_dir_all(&base_ckpts).expect("create_dir_all succeeds");
    tdmpc2::run_tdmpc2(
        &config,
        &|seed| CartPole::try_new(seed),
        &base_ckpts,
        None,
        1,
    )
    .expect("run_tdmpc2 succeeds");

    // Full-state artefacts (not just weights) are written.
    for file in [
        "target_q.safetensors",
        "optim.bpk",
        "replay.json",
        "progress.json",
    ] {
        assert!(base_ckpts.join(file).is_file(), "missing full-state {file}");
    }

    // Resume TWICE from the same base checkpoint. Full-state resume is deterministic
    // (restored optimiser + replay + target + round, and a deterministic reseed), so the
    // two continuations must be bit-identical to each other.
    let resume_once = || {
        let out = tempfile::tempdir().expect("tempdir succeeds");
        let ckpts = out.path().join("checkpoints");
        fs::create_dir_all(&ckpts).expect("create_dir_all succeeds");
        let FamilyRun { final_metric, .. } = tdmpc2::run_tdmpc2(
            &config,
            &|seed| CartPole::try_new(seed),
            &ckpts,
            Some(base.path()),
            1,
        )
        .expect("run_tdmpc2 succeeds");
        (final_metric, out) // keep the TempDir alive so the dir isn't deleted
    };
    let (first, first_out) = resume_once();
    let (second, _second_out) = resume_once();
    assert!(first.is_finite());
    assert_eq!(first, second, "a resumed run must be deterministic");
    assert!(first_out.path().join("checkpoints/optim.bpk").is_file());
}

// Resume loads `nets_state.bpk` with the ParamIds used by the optimizer record. The resumed loss
// trajectory must depend on that record, so different shape-compatible moments must produce
// different losses from the checkpoint's own moments.
#[test]
fn tdmpc2_resume_actually_restores_optimizer_moments() {
    let _guard = train_guard();
    let config = small();

    // Base checkpoint A: its own optimiser record's ParamId keys align with its
    // `nets_state.bpk`, so a resume from A can restore A's Adam moments.
    let base_a = tempfile::tempdir().expect("tempdir succeeds");
    let ck_a = base_a.path().join("checkpoints");
    fs::create_dir_all(&ck_a).expect("create_dir_all succeeds");
    tdmpc2::run_tdmpc2(&config, &|seed| CartPole::try_new(seed), &ck_a, None, 1)
        .expect("run_tdmpc2 succeeds");

    // A second training with a DIFFERENT seed → a shape-compatible optimiser record whose
    // moments (and ParamId keys) differ from A's.
    let other = TdMpc2Config {
        seed: config.seed.wrapping_add(97),
        ..small()
    };
    let base_b = tempfile::tempdir().expect("tempdir succeeds");
    let ck_b = base_b.path().join("checkpoints");
    fs::create_dir_all(&ck_b).expect("create_dir_all succeeds");
    tdmpc2::run_tdmpc2(&other, &|seed| CartPole::try_new(seed), &ck_b, None, 1)
        .expect("run_tdmpc2 succeeds");

    let resume_losses = |base: &Path| -> Vec<f64> {
        let out = tempfile::tempdir().expect("tempdir succeeds");
        let ckpts = out.path().join("checkpoints");
        fs::create_dir_all(&ckpts).expect("create_dir_all succeeds");
        let FamilyRun { events, .. } = tdmpc2::run_tdmpc2(
            &config,
            &|seed| CartPole::try_new(seed),
            &ckpts,
            Some(base),
            1,
        )
        .expect("run_tdmpc2 succeeds");
        events
            .iter()
            .map(|e| *e.values().get("loss").expect("loss recorded"))
            .collect()
    };

    // Resume with A's own (aligned) optimiser record → moments applied.
    let warm = resume_losses(base_a.path());
    // Overwrite A's optimiser record with B's, keeping A's `nets_state.bpk`. B's record's
    // ParamId keys do NOT match A's model, so its moments cannot apply (a cold restart).
    fs::copy(ck_b.join("optim.bpk"), ck_a.join("optim.bpk")).expect("copy succeeds");
    let swapped = resume_losses(base_a.path());

    assert_ne!(
        warm, swapped,
        "resumed loss must depend on the optimiser record — else the Adam moments are \
         silently dropped (ParamId mismatch)"
    );
}

// ~1-2 min on CPU/Flex — skipped by the default test run; run with `--ignored`. The
// fast determinism test above covers the same pipeline on every commit.
#[test]
#[ignore = "long (~minutes); run with --ignored in periodic CI"]
fn tdmpc2_learns_to_control_cartpole() {
    let _guard = train_guard();
    let config = TdMpc2Config {
        rounds: 40,
        horizon: 4,
        prefill_episodes: 40,
        max_episode_steps: 300,
        ..TdMpc2Config::default()
    };
    let outcome = tdmpc2::train_tdmpc2(&config, &|seed| CartPole::try_new(seed))
        .expect("train_tdmpc2 succeeds");
    let first = outcome
        .real_returns
        .first()
        .copied()
        .expect("copied succeeds");
    let n = outcome.real_returns.len();
    let tail_mean = mean(&outcome.real_returns[n.saturating_sub(3)..]);
    println!("real returns = {:?}", outcome.real_returns);
    println!("first={first:.1} tail_mean={tail_mean:.1}");

    // Model-predictive control over the learned latent model lifts the real return
    // well above the untrained (~9) / random (~22) baselines.
    assert!(
        tail_mean > first + 30.0,
        "TD-MPC2 real return should climb: first={first:.1} tail_mean={tail_mean:.1}\ncurve={:?}",
        outcome.real_returns
    );
}
