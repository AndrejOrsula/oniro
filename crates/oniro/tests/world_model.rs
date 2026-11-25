//! Behaviour-learning proof: an actor + critic trained PURELY in imagination over
//! the RSSM world model (λ-returns on short prior rollouts, critic bootstrap)
//! makes the REAL CartPole return climb — control learned from a learned model,
//! the model-based niche's payoff. Needs the `gymnasium` feature.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::env::{Acrobot, CartPole, MountainCar, PixelCartPole};
use oniro::reinforce::ReinforceConfig;
use oniro::world_model::{DreamerConfig, PixelShape, WorldModelConfig};
use oniro::{FamilyRun, world_model};
use std::fs;
use std::path::Path;

// Load-bearing for determinism: burn's Flex backend keeps a process-global
// seed RNG, so parallel test threads would clobber it. Serialize.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[must_use]
fn mean(values: &[f32]) -> f32 {
    values.iter().sum::<f32>() / values.len() as f32
}

// ~8.5 min on CPU/Flex — skipped by default; run in periodic CI with
// `--ignored` (or `cargo test -- --ignored`). The fast determinism test below
// covers the same pipeline on every commit. Nonzero replay-prefix imagination roots add batched
// RSSM replay per actor-critic update; the default is `0`, which emits no extra device operation.
#[test]
#[ignore = "long (~8.5 min); run with --ignored in periodic CI"]
fn dreamer_learns_to_control_cartpole() {
    let _guard = train_guard();
    let outcome =
        world_model::train_dreamer(&DreamerConfig::default(), &|seed| CartPole::try_new(seed))
            .expect("train_dreamer succeeds");

    let tail = |v: &[f32]| {
        let n = v.len();
        (v[..4.min(n)].to_vec(), v[n.saturating_sub(4)..].to_vec())
    };
    println!("real_returns   = {:?}", outcome.real_returns);
    println!("imagined head/tail = {:?}", tail(&outcome.imagined_returns));
    println!("actor_loss head/tail = {:?}", tail(&outcome.actor_losses));
    println!("critic_loss head/tail = {:?}", tail(&outcome.critic_losses));
    let first = outcome
        .real_returns
        .first()
        .copied()
        .expect("copied succeeds");
    let best = outcome
        .real_returns
        .iter()
        .copied()
        .fold(f32::MIN, f32::max);
    // Check the mean over a trailing window rather than the final value: behavior
    // learning is REINFORCE-in-imagination and visibly unstable round-to-round, so
    // the last eval can land in a dip — the tail mean is the robust signal.
    let n = outcome.real_returns.len();
    let tail_mean = mean(&outcome.real_returns[n.saturating_sub(3)..]);
    println!("real return: first={first:.1} tail_mean={tail_mean:.1} best={best:.1}");

    // The proof: a policy trained ONLY on imagined returns lifts the REAL return
    // well above the untrained (~9) / random (~22) baselines. Single-seed, partial
    // solve (CartPole's cap is ~500) — see the module docs for scope.
    assert!(
        tail_mean > first + 20.0,
        "real CartPole return should climb with imagination-only training: first={first:.1} tail_mean={tail_mean:.1}\ncurve={:?}",
        outcome.real_returns
    );
}

#[test]
fn dreamer_is_deterministic() {
    let _guard = train_guard();
    // A small but structurally-complete config (curriculum → world model →
    // actor-critic in imagination → real eval) run twice; the whole seeded chain
    // must reproduce bit-for-bit.
    let config = DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let first = world_model::train_dreamer(&config, &|seed| CartPole::try_new(seed))
        .expect("train_dreamer succeeds");
    let second = world_model::train_dreamer(&config, &|seed| CartPole::try_new(seed))
        .expect("train_dreamer succeeds");
    assert_eq!(
        first.actor_losses, second.actor_losses,
        "seeded actor losses must reproduce exactly"
    );
    assert_eq!(first.critic_losses, second.critic_losses);
    assert_eq!(first.imagined_returns, second.imagined_returns);
    assert_eq!(first.real_returns, second.real_returns);
}

// PIXEL observations: Dreamer with a CONVOLUTIONAL RSSM encoder over a stacked image obs
// (PixelCartPole, 2-frame 8×8) runs end-to-end through the world model + imagination, finite and
// deterministic. Covers Dreamer's conv-encoder path; a
// real pixel solve needs many more (CPU-slow) rounds.
#[test]
fn dreamer_pixel_encoder_is_deterministic() {
    let _guard = train_guard();
    let mut config = DreamerConfig {
        pretrain_wm_steps: 4,
        rounds: 3,
        episodes_per_round: 2,
        wm_steps_per_round: 2,
        ac_steps_per_round: 2,
        imag_batch: 8,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 8,
            warmup: 2,
            snapshot_count: 1,
            episodes_per_snapshot: 2,
            reinforce: ReinforceConfig {
                iterations: 4,
                episodes_per_update: 3,
                max_episode_steps: 60,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    // Stacked 2-frame 8×8 image obs → the RSSM's convolutional encoder path.
    config.world_model.rssm.pixel = Some(PixelShape::new(2, 8, 8));
    let make_env = |seed| PixelCartPole::with_size(seed, 8, 8);
    let first = world_model::train_dreamer(&config, &make_env).expect("train_dreamer succeeds");
    let second = world_model::train_dreamer(&config, &make_env).expect("train_dreamer succeeds");
    assert!(
        !first.actor_losses.is_empty() && first.actor_losses.iter().all(|v| v.is_finite()),
        "pixel Dreamer actor losses must be non-empty and finite"
    );
    assert!(first.imagined_returns.iter().all(|v| v.is_finite()));
    assert!(first.real_returns.iter().all(|v| v.is_finite()));
    assert_eq!(
        first.actor_losses, second.actor_losses,
        "pixel Dreamer must reproduce bit-for-bit"
    );
    assert_eq!(first.critic_losses, second.critic_losses);
    assert_eq!(first.imagined_returns, second.imagined_returns);
    assert_eq!(first.real_returns, second.real_returns);
}

// Vectorized collection for the RECURRENT agent: the actor advances all N per-env
// RSSM states in one batched pass per step. Same tiny structurally-complete config —
// the whole vectorized chain (batched act → per-env autoreset → episode submit → WM
// + actor-critic updates) must stay finite and reproduce bit-for-bit.
#[test]
fn dreamer_vectorized_is_deterministic() {
    let _guard = train_guard();
    let config = DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let first = world_model::train_dreamer_vectorized(&config, &|seed| CartPole::try_new(seed), 3)
        .expect("train_dreamer_vectorized succeeds");
    let second = world_model::train_dreamer_vectorized(&config, &|seed| CartPole::try_new(seed), 3)
        .expect("train_dreamer_vectorized succeeds");
    let finite = |xs: &[f32]| xs.iter().all(|v| v.is_finite());
    assert!(!first.actor_losses.is_empty(), "should have run AC updates");
    assert!(
        finite(&first.actor_losses)
            && finite(&first.critic_losses)
            && finite(&first.imagined_returns)
            && finite(&first.real_returns),
        "vectorized Dreamer metrics must be finite: {first:?}"
    );
    assert_eq!(first.actor_losses, second.actor_losses);
    assert_eq!(first.critic_losses, second.critic_losses);
    assert_eq!(first.imagined_returns, second.imagined_returns);
    assert_eq!(first.real_returns, second.real_returns);
}

// The stabilization toggles (DreamerV3 two-hot categorical critic + EMA target
// critic + entropy decay + return-EMA advantage) keep the whole seeded chain
// run-to-run reproducible for a fixed seed. Runs the same tiny structurally-complete
// config twice and asserts bit-identical curves.
#[test]
fn dreamer_stabilized_config_is_deterministic() {
    let _guard = train_guard();
    let config = DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        // full stabilization stack (all toggles on at once):
        value_bins: 41,
        value_symlog_range: 6.0,
        critic_ema_tau: 0.98,
        entropy_coef_end: Some(1e-3),
        adv_return_ema: true,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let first = world_model::train_dreamer(&config, &|seed| CartPole::try_new(seed))
        .expect("train_dreamer succeeds");
    let second = world_model::train_dreamer(&config, &|seed| CartPole::try_new(seed))
        .expect("train_dreamer succeeds");

    let finite = |xs: &[f32]| xs.iter().all(|v| v.is_finite());
    assert!(
        finite(&first.actor_losses)
            && finite(&first.critic_losses)
            && finite(&first.imagined_returns)
            && finite(&first.real_returns),
        "stabilized-config metrics must be finite: {first:?}"
    );
    assert!(!first.actor_losses.is_empty(), "should have run AC updates");
    assert_eq!(first.actor_losses, second.actor_losses);
    assert_eq!(first.critic_losses, second.critic_losses);
    assert_eq!(first.imagined_returns, second.imagined_returns);
    assert_eq!(first.real_returns, second.real_returns);
}

// Generality check: the same generic trainer runs end-to-end on MountainCar
// (obs_dim=2, n_actions=3) — a different observation/action shape than CartPole —
// without panicking, producing finite metrics, deterministically. NOT a learning
// assertion: MountainCar is a hard-exploration task whose termination (the control
// signal) is essentially never reached under exploration, so the return does not
// improve. This proves the toolkit/driver/agent generalise across env shapes.
#[test]
fn dreamer_generalises_to_mountaincar() {
    let _guard = train_guard();
    let config = DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                // MountainCar never truncates and rarely terminates; cap episodes
                // short to keep this test fast; it does not measure learning.
                max_episode_steps: 40,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let make_env = |seed| MountainCar::try_new(seed);
    let first = world_model::train_dreamer(&config, &make_env).expect("train_dreamer succeeds");
    let second = world_model::train_dreamer(&config, &make_env).expect("train_dreamer succeeds");

    let finite = |xs: &[f32]| xs.iter().all(|v| v.is_finite());
    assert!(!first.actor_losses.is_empty(), "should have run AC updates");
    assert!(
        finite(&first.actor_losses)
            && finite(&first.critic_losses)
            && finite(&first.imagined_returns)
            && finite(&first.real_returns),
        "MountainCar metrics must be finite (no NaN/inf): {first:?}"
    );
    // Determinism holds across the obs_dim=2 / n_actions=3 path too.
    assert_eq!(first.actor_losses, second.actor_losses);
    assert_eq!(first.critic_losses, second.critic_losses);
    assert_eq!(first.imagined_returns, second.imagined_returns);
    assert_eq!(first.real_returns, second.real_returns);
}

// Generality check on Acrobot (obs_dim=6, n_actions=3), the harder
// canonical env the model-based agents target. This asserts only that the generic
// Dreamer runs end-to-end across this env shape, producing finite metrics
// deterministically; it is NOT a learning proof (the convergence benchmark across
// all three agents is a separate, heavier run). Acrobot's swing-up IS reachable
// (unlike MountainCar), but not with this small config.
#[test]
fn dreamer_generalises_to_acrobot() {
    let _guard = train_guard();
    let config = DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                // Keep episodes short; this test does not measure learning.
                max_episode_steps: 40,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let make_env = |seed| Acrobot::try_new(seed);
    let first = world_model::train_dreamer(&config, &make_env).expect("train_dreamer succeeds");
    let second = world_model::train_dreamer(&config, &make_env).expect("train_dreamer succeeds");

    let finite = |xs: &[f32]| xs.iter().all(|v| v.is_finite());
    assert!(!first.actor_losses.is_empty(), "should have run AC updates");
    assert!(
        finite(&first.actor_losses)
            && finite(&first.critic_losses)
            && finite(&first.imagined_returns)
            && finite(&first.real_returns),
        "Acrobot metrics must be finite (no NaN/inf): {first:?}"
    );
    // The imagined λ-returns must carry Acrobot's NEGATIVE reward (-1 per non-terminal step), so
    // every entry is strictly negative. An exact 0.0 is the signature of a one-sided
    // `[0, 1/(1-γ)]` return clip collapsing the whole trace (the clipped value is fed forward and
    // the critic is then regressed onto 0, a stable fixed point) — which silently leaves the
    // actor with nothing but its entropy bonus on every negative-reward env. Sign only; the
    // magnitude is a learning question this config does not answer.
    assert!(
        first.imagined_returns.iter().all(|&r| r < 0.0),
        "Acrobot's -1 per-step reward must give negative imagined returns: {:?}",
        first.imagined_returns
    );
    // Determinism holds across the obs_dim=6 / n_actions=3 path too.
    assert_eq!(first.actor_losses, second.actor_losses);
    assert_eq!(first.critic_losses, second.critic_losses);
    assert_eq!(first.imagined_returns, second.imagined_returns);
    assert_eq!(first.real_returns, second.real_returns);
}

// Exercises the Dreamer CHECKPOINT path (`run_dreamer`): it trains, saves the
// world model + actor as safetensors, and returns one metric event per round.
#[test]
fn run_dreamer_writes_safetensors_checkpoint() {
    let _guard = train_guard();
    let config = DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let FamilyRun {
        events,
        checkpoints,
        final_metric,
        ..
    } = world_model::run_dreamer(
        &config,
        &|seed| CartPole::try_new(seed),
        tmp.path(),
        None,
        1,
    )
    .expect("run_dreamer succeeds");

    assert_eq!(events.len(), config.rounds, "one metric event per round");
    assert_eq!(
        checkpoints,
        vec![
            "world_model.safetensors".to_string(),
            "actor.safetensors".to_string(),
            "critic.safetensors".to_string(),
            "target_critic.safetensors".to_string(),
            "world_model_state.bpk".to_string(),
            "actor_state.bpk".to_string(),
            "critic_state.bpk".to_string(),
            "wm_optim.bpk".to_string(),
            "actor_optim.bpk".to_string(),
            "critic_optim.bpk".to_string(),
            "replay.json".to_string(),
            "progress.json".to_string(),
        ]
    );
    for file in &checkpoints {
        assert!(tmp.path().join(file).is_file(), "missing checkpoint {file}");
    }
    assert!(final_metric.is_finite());

    // Reload the checkpoint and replay the actor greedily. Proves the saved world
    // model + actor reconstruct and load by name, and that the loaded agent acts
    // (the RSSM encoder/posterior/GRU advance the per-episode latent each step).
    // Greedy draws no randomness → deterministic returns on re-load.
    let returns =
        world_model::eval_dreamer(&config, &|seed| CartPole::try_new(seed), tmp.path(), 3)
            .expect("eval_dreamer succeeds");
    assert_eq!(returns.len(), 3);
    assert!(
        returns.iter().all(|r| r.is_finite() && *r >= 1.0),
        "greedy dreamer returns must be finite and at least one step: {returns:?}"
    );
    let again = world_model::eval_dreamer(&config, &|seed| CartPole::try_new(seed), tmp.path(), 3)
        .expect("eval_dreamer succeeds");
    assert_eq!(
        returns, again,
        "dreamer checkpoint eval must be deterministic"
    );
}

// Full-state resume: the base run writes the world model + actor + critic + EMA target
// critic + all three optimisers + replay + round; a resumed run restores them and
// continues warm. Resuming twice from the same base must be bit-identical (deterministic).
#[test]
fn dreamer_resume_is_deterministic_full_state() {
    let _guard = train_guard();
    let config = DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let base = tempfile::tempdir().expect("tempdir succeeds");
    let base_ckpts = base.path().join("checkpoints");
    fs::create_dir_all(&base_ckpts).expect("create_dir_all succeeds");
    world_model::run_dreamer(
        &config,
        &|seed| CartPole::try_new(seed),
        &base_ckpts,
        None,
        1,
    )
    .expect("run_dreamer succeeds");
    for file in [
        "critic.safetensors",
        "target_critic.safetensors",
        "wm_optim.bpk",
        "actor_optim.bpk",
        "critic_optim.bpk",
        "replay.json",
        "progress.json",
    ] {
        assert!(base_ckpts.join(file).is_file(), "missing full-state {file}");
    }

    let resume_once = || {
        let out = tempfile::tempdir().expect("tempdir succeeds");
        let ckpts = out.path().join("checkpoints");
        fs::create_dir_all(&ckpts).expect("create_dir_all succeeds");
        let FamilyRun { final_metric, .. } = world_model::run_dreamer(
            &config,
            &|seed| CartPole::try_new(seed),
            &ckpts,
            Some(base.path()),
            1,
        )
        .expect("run_dreamer succeeds");
        (final_metric, out) // keep the TempDir alive
    };
    let (first, _first_out) = resume_once();
    let (second, _second_out) = resume_once();
    assert!(first.is_finite());
    assert_eq!(first, second, "a resumed Dreamer run must be deterministic");
}

// The negative control the determinism test above CANNOT be: two resumes of the same seeded config
// agree with each other whether or not the resume read a single byte of the three Adam records, so
// that assertion has no discriminating power over silently-dropped optimiser moments. This is the
// Dreamer twin of `tdmpc2_resume_actually_restores_optimizer_moments`, guarding the same
// ParamId-mismatch failure mode: the Adam record is a `HashMap<ParamId, _>` keyed by the ORIGINAL
// run's ids, so if the nets were reloaded from the name-keyed safetensors (fresh random ParamIds)
// instead of the id-preserving `*_state.bpk` records, EVERY momentum lookup would miss and all three
// optimisers would cold-start — with no error, and with both resumes still byte-identical.
//
// So: resume from base A with A's own (aligned) records, then overwrite A's three optimiser records
// with a DIFFERENT-seeded run B's (shape-compatible, different moments AND different ParamId keys)
// and resume again. If the moments are really restored, the loss trajectory MUST differ.
#[test]
fn dreamer_resume_actually_restores_optimizer_moments() {
    let _guard = train_guard();
    let config = DreamerConfig {
        pretrain_wm_steps: 8,
        rounds: 4,
        episodes_per_round: 3,
        wm_steps_per_round: 4,
        ac_steps_per_round: 4,
        imag_batch: 16,
        imag_horizon: 4,
        eval_every: 2,
        eval_episodes_real: 2,
        world_model: WorldModelConfig {
            batch_size: 8,
            window: 10,
            warmup: 3,
            snapshot_count: 2,
            episodes_per_snapshot: 3,
            reinforce: ReinforceConfig {
                iterations: 6,
                episodes_per_update: 4,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };

    let base_a = tempfile::tempdir().expect("tempdir succeeds");
    let ck_a = base_a.path().join("checkpoints");
    fs::create_dir_all(&ck_a).expect("create_dir_all succeeds");
    world_model::run_dreamer(&config, &|seed| CartPole::try_new(seed), &ck_a, None, 1)
        .expect("run_dreamer succeeds");

    let other = DreamerConfig {
        seed: config.seed.wrapping_add(97),
        ..config.clone()
    };
    let base_b = tempfile::tempdir().expect("tempdir succeeds");
    let ck_b = base_b.path().join("checkpoints");
    fs::create_dir_all(&ck_b).expect("create_dir_all succeeds");
    world_model::run_dreamer(&other, &|seed| CartPole::try_new(seed), &ck_b, None, 1)
        .expect("run_dreamer succeeds");

    // The whole per-round loss trajectory, not one scalar: a single `final_metric` is the last real
    // eval return, which is a coarse integer-valued episode length and can collide by chance.
    let resume_losses = |base: &Path| -> Vec<(f64, f64)> {
        let out = tempfile::tempdir().expect("tempdir succeeds");
        let ckpts = out.path().join("checkpoints");
        fs::create_dir_all(&ckpts).expect("create_dir_all succeeds");
        let FamilyRun { events, .. } = world_model::run_dreamer(
            &config,
            &|seed| CartPole::try_new(seed),
            &ckpts,
            Some(base),
            1,
        )
        .expect("run_dreamer succeeds");
        events
            .iter()
            .map(|e| {
                (
                    *e.values().get("actor_loss").expect("actor_loss recorded"),
                    *e.values().get("critic_loss").expect("critic_loss recorded"),
                )
            })
            .collect()
    };

    let warm = resume_losses(base_a.path());
    // Keep A's `*_state.bpk` weights; swap only the three Adam records for B's.
    for record in ["wm_optim.bpk", "actor_optim.bpk", "critic_optim.bpk"] {
        fs::copy(ck_b.join(record), ck_a.join(record)).expect("copy succeeds");
    }
    let swapped = resume_losses(base_a.path());

    assert_ne!(
        warm, swapped,
        "resumed Dreamer losses must depend on the world-model/actor/critic optimiser records — \
         else the Adam moments are silently dropped (ParamId mismatch)"
    );
}
