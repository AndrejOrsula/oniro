//! Regression coverage for validation at public training and evaluation entry points.
//!
//! Invalid configuration and malformed environment observations must fail before the runtime
//! claims artifact paths or performs environment, device, or curriculum work. These checks pin
//! that ordering as well as the typed errors returned to callers.

#[path = "support/serial.rs"]
#[cfg(feature = "gymnasium")]
mod serial;

#[cfg(feature = "gymnasium")]
use oniro::{OniroError, RunConfig};
#[cfg(feature = "gymnasium")]
use std::path::Path;

#[cfg(feature = "gymnasium")]
#[must_use]
fn runtime_test_guard() -> serial::SerialGuard {
    static GUARD: serial::SerialLock = serial::SerialLock::new();
    GUARD.lock()
}

#[cfg(feature = "gymnasium")]
#[test]
fn root_rejects_zero_steps_before_claiming_run_directory() {
    let _guard = runtime_test_guard();
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path().join("runs");
    let config = RunConfig::default()
        .with_run_root(&root)
        .with_slug("zero-steps")
        .with_timestamp("20000110T000000Z")
        .with_steps(0);

    let error = oniro::run_training(&config).expect_err("zero steps must be rejected");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("run.steps")),
        "expected a typed run.steps error, got {error:?}"
    );
    assert!(
        !root.exists(),
        "validation must run before the artifact layer creates the run root"
    );
}

#[cfg(feature = "gymnasium")]
#[test]
fn root_rejects_invalid_typed_configs_before_any_artifact_claim() {
    let _guard = runtime_test_guard();
    let mut cases = Vec::new();

    let mut zero_lanes = RunConfig::default();
    zero_lanes.run.num_envs = 0;
    cases.push(("zero-lanes", "run.num_envs", zero_lanes));

    let mut non_finite = RunConfig::default();
    non_finite.train.learning_rate = f64::NAN;
    cases.push(("nan-learning-rate", "train.learning_rate", non_finite));

    let mut replay_relation = RunConfig::default();
    replay_relation.train.algo = "sac".to_string();
    replay_relation.sac.batch_size = replay_relation.sac.replay_cap + 1;
    cases.push(("invalid-replay-relation", "sac.batch_size", replay_relation));

    for (name, field, mut config) in cases {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path().join("runs");
        config.run.root = root.clone();
        config.run.slug = name.to_string();
        config.run.timestamp = "20000110T000000Z".to_string();

        let error = oniro::run_training(&config).expect_err("invalid config must fail");
        assert!(
            matches!(&error, OniroError::InvalidConfig(message) if message.contains(field)),
            "{name}: expected InvalidConfig naming {field}, got {error:?}"
        );
        assert!(!root.exists(), "{name}: validation must precede claiming");
    }
}

#[cfg(feature = "gymnasium")]
#[test]
fn evaluation_rejects_zero_episodes_before_touching_the_run_directory() {
    let _guard = runtime_test_guard();
    let missing = Path::new("target/validation-p0/missing-run");
    let error = oniro::evaluate_run(missing, 0).expect_err("zero episodes must fail");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("episodes")),
        "zero episodes must name the rejected field: {error}"
    );

    let error = oniro::evaluate_run(missing, usize::MAX)
        .expect_err("an unbounded evaluation allocation must fail");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("episodes")),
        "extreme episodes must name the rejected field: {error}"
    );
}

#[cfg(feature = "gymnasium")]
#[test]
fn direct_model_based_ingress_rejects_invalid_work_before_env_or_device_setup() {
    use std::cell::Cell;

    use oniro::env::{CartPole, Pendulum};
    use oniro::tdmpc2_continuous::TdMpc2ContinuousConfig;
    use oniro::world_model::{DreamerConfig, WorldModelConfig};
    use oniro::{tdmpc2_continuous, world_model};

    let _guard = runtime_test_guard();
    let env_builds = Cell::new(0usize);
    let make_cartpole = |seed| {
        env_builds.set(env_builds.get() + 1);
        CartPole::try_new(seed)
    };

    let zero_rounds = DreamerConfig {
        rounds: 0,
        ..DreamerConfig::default()
    };
    let error = world_model::train_dreamer(&zero_rounds, &make_cartpole)
        .expect_err("zero direct Dreamer rounds must fail");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("dreamer.rounds")),
        "direct Dreamer error must name dreamer.rounds: {error}"
    );
    assert_eq!(env_builds.get(), 0, "validation must precede env setup");

    let error = world_model::train_dreamer_vectorized(&DreamerConfig::default(), &make_cartpole, 0)
        .expect_err("zero Dreamer lanes must fail");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("num_envs")),
        "direct vectorized Dreamer error must name num_envs: {error}"
    );
    assert_eq!(
        env_builds.get(),
        0,
        "lane validation must precede env setup"
    );

    let invalid_td = TdMpc2ContinuousConfig {
        rounds: 0,
        ..TdMpc2ContinuousConfig::default()
    };
    let error =
        tdmpc2_continuous::train_tdmpc2_continuous(&invalid_td, &|seed| Pendulum::try_new(seed))
            .expect_err("zero direct TD-MPC2 rounds must fail");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("tdmpc2_continuous:") && message.contains("rounds")),
        "direct TD-MPC2 error must name rounds: {error}"
    );

    let invalid_world_model = WorldModelConfig {
        learning_rate: f64::NAN,
        ..WorldModelConfig::default()
    };
    let error = world_model::train_world_model_cartpole(&invalid_world_model)
        .expect_err("non-finite world-model config must fail");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("world_model.learning_rate")),
        "world-model error must name learning_rate: {error}"
    );
}

#[cfg(feature = "gymnasium")]
#[test]
fn diagnostic_rejects_zero_warmup_before_curriculum_work() {
    use oniro::world_model::{self, WorldModelConfig};

    let _guard = runtime_test_guard();
    // All other fields are valid. Keep this case small enough to check its diagnostic without a
    // full curriculum or world-model gradient updates.
    let mut config = WorldModelConfig {
        warmup: 0,
        iterations: 0,
        batch_size: 1,
        snapshot_count: 1,
        episodes_per_snapshot: 1,
        eval_episodes: 1,
        horizon: 1,
        ..WorldModelConfig::default()
    };
    config.reinforce.iterations = 1;
    config.reinforce.episodes_per_update = 1;
    let error = world_model::train_world_model_cartpole(&config)
        .expect_err("zero observed diagnostic steps must fail before curriculum work");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("world_model.warmup")),
        "diagnostic ingress must reject its zero warmup: {error}"
    );
    oniro::try_acquire_runtime_lease().expect("try_acquire_runtime_lease succeeds");

    let otherwise_valid = WorldModelConfig {
        warmup: 0,
        ..WorldModelConfig::default()
    };
    assert!(matches!(
        world_model::train_world_model_cartpole(&otherwise_valid),
        Err(OniroError::InvalidConfig(message)) if message.contains("world_model.warmup")
    ));
}

#[cfg(feature = "gymnasium")]
#[test]
fn direct_reinforce_rejects_malformed_reset_and_terminal_observations() {
    use oniro::env::{DiscreteEnv, EnvStep};
    use oniro::reinforce;
    use oniro::reinforce::ReinforceConfig;

    struct BadRows {
        reset_width: usize,
        step_width: usize,
    }
    impl DiscreteEnv for BadRows {
        fn obs_dim(&self) -> usize {
            2
        }
        fn n_actions(&self) -> usize {
            2
        }
        fn reset(&mut self) -> oniro::Result<Vec<f32>> {
            Ok(vec![0.0; self.reset_width])
        }
        fn step(&mut self, _action: usize) -> oniro::Result<EnvStep> {
            Ok(EnvStep {
                observation: vec![0.0; self.step_width],
                reward: 1.0,
                terminated: true,
                truncated: false,
            })
        }
    }
    let _guard = runtime_test_guard();
    let config = ReinforceConfig {
        iterations: 1,
        episodes_per_update: 1,
        max_episode_steps: 2,
        hidden: 8,
        ..ReinforceConfig::default()
    };
    for (reset_width, step_width) in [(2, 3), (1, 2)] {
        let error = reinforce::train_reinforce(&config, &|_| {
            Ok(BadRows {
                reset_width,
                step_width,
            })
        })
        .expect_err("malformed observations must return a typed error");
        assert_eq!(error.phase(), Some(oniro::TrainerPhase::Collect));
        assert!(error.to_string().contains("observation"), "{error}");
    }
}
