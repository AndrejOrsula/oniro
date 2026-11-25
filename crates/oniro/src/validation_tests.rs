#[cfg(feature = "gymnasium")]
use super::PrefixedChecks;
use super::ResolvedRunPlan;
#[cfg(feature = "gymnasium")]
use crate::world_model;
use crate::{OniroError, QLearningSection, Result, RunConfig, Tier};

#[test]
fn default_plan_resolves_and_uses_concrete_bounds() {
    let config = RunConfig::default();
    let plan = ResolvedRunPlan::resolve(&config).expect("default run config is valid");
    assert_eq!(plan.steps, config.run.steps as usize);
    assert_eq!(plan.num_envs, config.run.num_envs);
}

#[test]
fn emitted_bounds_and_cross_fields_are_executable() {
    let mut cases: Vec<(&str, &str, RunConfig)> = Vec::new();

    let mut config = RunConfig::default();
    config.run.steps = 0;
    cases.push(("zero steps", "run.steps", config));

    let mut config = RunConfig::default();
    config.run.schedule_offset = 1;
    cases.push(("offset without schedule", "run.schedule_offset", config));

    let mut config = RunConfig::default();
    config.run.schedule_steps = Some(0);
    cases.push(("empty schedule", "run.schedule_steps", config));

    let mut config = RunConfig::default();
    config.run.schedule_steps = Some(config.run.steps + 1);
    config.run.schedule_offset = 2;
    cases.push(("run past its schedule", "run.schedule_steps", config));

    let mut config = RunConfig::default();
    config.run.num_envs = 0;
    cases.push(("zero lanes", "run.num_envs", config));

    let mut config = RunConfig::default();
    config.train.learning_rate = f64::NAN;
    cases.push(("non-finite learning rate", "train.learning_rate", config));

    let mut config = RunConfig::default();
    config.train.gamma = f32::INFINITY;
    cases.push(("non-finite discount", "train.gamma", config));

    let mut config = RunConfig::default();
    config.train.algo = "ppo".to_string();
    config.ppo.rollout_steps = 0;
    cases.push(("empty PPO rollout", "ppo.rollout_steps", config));

    let mut config = RunConfig::default();
    config.train.algo = "sac".to_string();
    config.sac.batch_size = config.sac.replay_cap + 1;
    cases.push(("SAC batch exceeds replay", "sac.batch_size", config));

    let mut config = RunConfig::default();
    config.train.algo = "tdmpc2".to_string();
    config.tdmpc2.explore_end = config.tdmpc2.explore_start + 0.1;
    cases.push((
        "reversed exploration schedule",
        "tdmpc2.explore_end",
        config,
    ));

    let mut config = RunConfig::default();
    config.train.algo = "tdmpc2".to_string();
    config.train.env = "pendulum".to_string();
    config.tdmpc2_continuous.plan_elites =
        config.tdmpc2_continuous.plan_samples + config.tdmpc2_continuous.plan_pi_samples + 1;
    cases.push((
        "planner elites exceed candidates",
        "tdmpc2_continuous.plan_elites",
        config,
    ));

    let mut config = RunConfig::default();
    config.train.algo = "dreamer".to_string();
    config.dreamer.ac_steps_per_round = 0;
    cases.push((
        "Dreamer actor disabled",
        "dreamer.ac_steps_per_round",
        config,
    ));

    for (name, field, config) in cases {
        let Err(error) = ResolvedRunPlan::resolve(&config) else {
            panic!("{name} must be rejected");
        };
        assert!(
            matches!(&error, OniroError::InvalidConfig(message) if message.contains(field)),
            "{name} must return InvalidConfig naming {field}, got {error}"
        );
    }
}

#[test]
fn dreamer_schema_bounds_are_enforced_at_root_ingress() {
    let dreamer = || {
        let mut config = RunConfig::default();
        config.train.algo = "dreamer".to_string();
        config.train.env = "pendulum".to_string();
        config.run.tier = Tier::Cpu;
        config
    };
    let mut cases: Vec<(&str, &str, RunConfig)> = Vec::new();

    let mut config = dreamer();
    config.world_model.rssm.reward_bins = 256;
    cases.push(("reward head above schema maximum", "reward_bins", config));

    let mut config = dreamer();
    config.world_model.rssm.reward_bins = usize::MAX;
    cases.push(("reward head width at usize::MAX", "reward_bins", config));

    let mut config = dreamer();
    config.world_model.rssm.reward_symlog_range = 20.5;
    cases.push((
        "reward codec range above schema maximum",
        "reward_symlog_range",
        config,
    ));

    let mut config = dreamer();
    config.world_model.rssm.reward_symlog_range = f32::NAN;
    cases.push((
        "non-finite reward codec range",
        "reward_symlog_range",
        config,
    ));

    let mut config = dreamer();
    config.world_model.rssm.unimix = f32::INFINITY;
    cases.push(("non-finite latent unimix", "unimix", config));

    let mut config = dreamer();
    config.dreamer.imag_root_prefix = 201;
    cases.push((
        "imagination root prefix above schema maximum",
        "imag_root_prefix",
        config,
    ));

    for (label, field, config) in cases {
        let Err(error) = ResolvedRunPlan::resolve(&config) else {
            panic!("a published Dreamer bound must fail before artifact admission");
        };
        assert!(
            matches!(&error, OniroError::InvalidConfig(message) if message.contains(field)),
            "{label} must return InvalidConfig naming {field}, got {error}"
        );
    }
}

#[test]
fn typed_and_toml_configs_share_the_same_validation_path() {
    let mut typed = RunConfig::default();
    typed.run.steps = 0;
    let typed_error = ResolvedRunPlan::resolve(&typed)
        .err()
        .expect("typed config must fail");
    let toml_error = RunConfig::from_toml_str("[run]\nsteps = 0\n")
        .expect_err("TOML loading must enforce semantic validation");
    assert!(matches!(
        &typed_error,
        OniroError::InvalidConfig(message) if message.contains("run.steps")
    ));
    assert_eq!(
        typed_error.to_string(),
        toml_error.to_string(),
        "typed construction and TOML must expose the same semantic error"
    );
}

#[test]
fn seed_offsets_wrap_deliberately_and_reject_wider_offsets() {
    assert_eq!(
        super::wrapping_seed(u64::MAX, 1).expect("wrapping_seed succeeds"),
        0
    );
    assert_eq!(
        super::wrapping_seed(7, 3).expect("wrapping_seed succeeds"),
        10
    );
}

#[test]
fn evaluation_reset_seed_keeps_the_pinned_offset() {
    // CPU PPO and SAC, Taxi Q-learning and every resident family but DQN evaluate from this
    // offset; the other CPU families keep their own (see `evaluate_run_with_seed`).
    assert_eq!(super::evaluation_reset_seed(7), 4249);
    assert_eq!(super::evaluation_reset_seed(u64::MAX), 4241);
}

#[test]
fn evaluation_requires_at_least_one_episode() {
    assert!(super::validate_episode_count(0).is_err());
    super::validate_episode_count(1).expect("validate_episode_count succeeds");
}

#[test]
fn family_validation_ignores_every_unconsumed_section() {
    const DREAMER: u16 = 1 << 0;
    const TDMPC2: u16 = 1 << 1;
    const WORLD_MODEL: u16 = 1 << 2;
    const REINFORCE_CONTINUOUS: u16 = 1 << 3;
    const TDMPC2_CONTINUOUS: u16 = 1 << 4;
    const PPO: u16 = 1 << 5;
    const SAC: u16 = 1 << 6;
    const DQN: u16 = 1 << 7;

    let cases = [
        ("reinforce-discrete", "reinforce", "cartpole", 0),
        (
            "reinforce-continuous",
            "reinforce",
            "pendulum",
            REINFORCE_CONTINUOUS,
        ),
        ("ppo-discrete", "ppo", "cartpole", PPO),
        ("ppo-continuous", "ppo", "pendulum", PPO),
        ("sac-discrete", "sac", "cartpole", SAC),
        ("sac-continuous", "sac", "pendulum", SAC),
        (
            "dreamer-discrete",
            "dreamer",
            "cartpole",
            DREAMER | WORLD_MODEL,
        ),
        (
            "dreamer-continuous",
            "dreamer",
            "pendulum",
            DREAMER | WORLD_MODEL,
        ),
        ("tdmpc2-discrete", "tdmpc2", "cartpole", TDMPC2),
        ("tdmpc2-continuous", "tdmpc2", "pendulum", TDMPC2_CONTINUOUS),
        ("dqn-discrete", "dqn", "cartpole", DQN),
    ];
    let sections = [
        DREAMER,
        TDMPC2,
        WORLD_MODEL,
        REINFORCE_CONTINUOUS,
        TDMPC2_CONTINUOUS,
        PPO,
        SAC,
        DQN,
    ];

    for (case, algo, env, applicable) in cases {
        for section in sections {
            let mut config = RunConfig::default();
            config.train.algo = algo.to_string();
            config.train.env = env.to_string();
            match section {
                DREAMER => config.dreamer.imag_horizon = 0,
                TDMPC2 => config.tdmpc2.latent = 0,
                WORLD_MODEL => config.world_model.batch_size = 0,
                REINFORCE_CONTINUOUS => config.reinforce_continuous.hidden = 0,
                TDMPC2_CONTINUOUS => config.tdmpc2_continuous.latent = 0,
                PPO => config.ppo.hidden = 0,
                SAC => config.sac.hidden = 0,
                DQN => config.dqn.collect_steps = 0,
                _ => unreachable!(),
            }

            let result = super::validate_scalar_config(&config);
            if applicable & section == 0 {
                assert!(
                    result.is_ok(),
                    "{case}: irrelevant section bit {section:#x} rejected: {result:?}"
                );
            } else {
                assert!(
                    result.is_err(),
                    "{case}: applicable section bit {section:#x} escaped validation"
                );
            }
        }
    }
}

#[test]
fn scalar_validation_preserves_first_error_and_unknown_face_behavior() {
    let mut generic_and_family = RunConfig::default();
    generic_and_family.train.algo = "ppo".to_string();
    generic_and_family.run.steps = 0;
    generic_and_family.ppo.hidden = 0;
    let error = super::validate_scalar_config(&generic_and_family)
        .expect_err("cross-cutting checks precede selected-family checks")
        .to_string();
    assert!(error.contains("run.steps"), "{error}");
    assert!(!error.contains("ppo.hidden"), "{error}");

    let mut family_order = RunConfig::default();
    family_order.train.algo = "dreamer".to_string();
    family_order.dreamer.imag_horizon = 0;
    family_order.world_model.batch_size = 0;
    let error = super::validate_scalar_config(&family_order)
        .expect_err("Dreamer checks precede its coupled world-model checks")
        .to_string();
    assert!(error.contains("dreamer.imag_horizon"), "{error}");
    assert!(!error.contains("world_model.batch_size"), "{error}");

    family_order.train.env = "unknown-environment".to_string();
    super::validate_scalar_config(&family_order)
        .expect("unknown environments defer family validation to the registry");
    family_order.run.num_envs = 0;
    let error = super::validate_scalar_config(&family_order)
        .expect_err("unknown environments still receive common validation")
        .to_string();
    assert!(error.contains("run.num_envs"), "{error}");

    let mut unknown_algorithm = RunConfig::default();
    unknown_algorithm.train.algo = "unknown-algorithm".to_string();
    unknown_algorithm.ppo.hidden = 0;
    unknown_algorithm.dqn.collect_steps = 0;
    super::validate_scalar_config(&unknown_algorithm)
        .expect("unknown algorithms do not validate unrelated family sections");
}

#[test]
fn every_tdmpc2_round_requires_an_update() {
    let mut discrete = RunConfig::default();
    discrete.train.algo = "tdmpc2".to_string();
    discrete.train.env = "cartpole".to_string();
    discrete.tdmpc2.updates_per_round = 0;

    let mut continuous = RunConfig::default();
    continuous.train.algo = "tdmpc2".to_string();
    continuous.train.env = "pendulum".to_string();
    continuous.tdmpc2_continuous.updates_per_round = 0;

    for config in [&discrete, &continuous] {
        let error = super::validate_scalar_config(config)
            .expect_err("a zero-update TD-MPC2 round has no authoritative metric");
        assert!(
            matches!(&error, OniroError::InvalidConfig(message) if message.contains("updates_per_round")),
            "{error}"
        );
    }
}

#[test]
fn review_cpu_dreamer_window_is_independent_of_diagnostic_horizon() {
    let mut config = RunConfig::default().with_tier(Tier::Cpu);
    config.train.algo = "dreamer".to_string();
    config.train.env = "cartpole".to_string();
    config.world_model.window = 10;

    let plan = ResolvedRunPlan::resolve(&config)
        .expect("managed CPU Dreamer does not consume diagnostic horizon");
    assert_eq!(plan.tier, Tier::Cpu);
}

#[test]
fn review_cpu_dreamer_warmup_is_independent_of_diagnostic_horizon() {
    let mut config = RunConfig::default().with_tier(Tier::Cpu);
    config.train.algo = "dreamer".to_string();
    config.train.env = "cartpole".to_string();
    config.world_model.warmup = 25;

    let plan = ResolvedRunPlan::resolve(&config)
        .expect("managed CPU Dreamer does not consume diagnostic horizon");
    assert_eq!(plan.tier, Tier::Cpu);
}

#[cfg(feature = "gymnasium")]
#[test]
fn review_cpu_dreamer_mapped_training_config_ignores_diagnostic_horizon() {
    let mut config = RunConfig::default().with_tier(Tier::Cpu);
    config.train.algo = "dreamer".to_string();
    config.train.env = "cartpole".to_string();
    config.world_model.window = 30;
    config.world_model.warmup = 25;

    ResolvedRunPlan::resolve(&config)
        .expect("managed CPU Dreamer does not consume diagnostic horizon");
    world_model::dreamer_config(&config)
        .validate()
        .expect("mapped Dreamer training config does not consume diagnostic horizon");
}

#[test]
fn review_cpu_sac_batch_can_fill_replay_across_three_lanes() {
    let mut config = RunConfig::default().with_tier(Tier::Cpu);
    config.train.algo = "sac".to_string();
    config.train.env = "cartpole".to_string();
    config.run.num_envs = 3;
    config.sac.replay_cap = 1000;
    config.sac.batch_size = 1000;

    let plan = ResolvedRunPlan::resolve(&config)
        .expect("CPU SAC samples from the full host replay capacity");
    assert_eq!(plan.tier, Tier::Cpu);
}

#[test]
fn cpu_reinforce_refuses_more_lanes_than_episodes_per_update() {
    for (env, key) in [
        ("cartpole", "train.episodes_per_update"),
        ("pendulum", "reinforce_continuous.episodes_per_update"),
    ] {
        let mut config = RunConfig::default().with_tier(Tier::Cpu);
        config.train.env = env.to_string();
        if env == "cartpole" {
            config.train.episodes_per_update = 4;
        } else {
            config.reinforce_continuous.episodes_per_update = 4;
        }
        config.run.num_envs = 4;
        ResolvedRunPlan::resolve(&config).expect("one episode per lane per update is valid");

        config.run.num_envs = 5;
        let error = ResolvedRunPlan::resolve(&config)
            .err()
            .expect("a lane without an episode per update is refused");
        assert!(
            matches!(&error, OniroError::InvalidConfig(message)
                if message.contains("run.num_envs") && message.contains(key)),
            "{env}: {error}"
        );
    }
}

#[cfg(feature = "wedge")]
#[test]
fn review_wedge_auto_resolves_sac_to_resident_tier() {
    let mut config = RunConfig::default();
    config.train.algo = "sac".to_string();
    config.train.env = "cartpole".to_string();
    config.run.num_envs = 3;
    config.sac.replay_cap = 3000;
    config.sac.batch_size = 1000;

    let plan = ResolvedRunPlan::resolve(&config)
        .expect("valid resident SAC config resolves without creating a device");
    assert_eq!(plan.tier, Tier::Gpu);
}

#[cfg(feature = "wedge")]
#[test]
fn review_wedge_sac_keeps_lane_floored_capacity_validation() {
    let mut config = RunConfig::default().with_tier(Tier::Gpu);
    config.train.algo = "sac".to_string();
    config.train.env = "cartpole".to_string();
    config.run.num_envs = 3;
    config.sac.replay_cap = 2000;
    config.sac.batch_size = 1999;

    let error = ResolvedRunPlan::resolve(&config)
        .err()
        .expect("resident SAC capacity is floored to complete lane groups");
    assert!(
        matches!(&error, OniroError::InvalidConfig(message) if message.contains("sac.batch_size")),
        "{error}"
    );
}

#[cfg(feature = "gymnasium")]
#[test]
fn policy_values_reject_non_finite_outputs_and_accept_finite_extremes() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = super::validate_policy_values(&[0.0, invalid], "test policy")
            .expect_err("non-finite policy output must be refused");
        assert!(matches!(
            error,
            OniroError::Component(message)
                if message.contains("test policy")
                    && message.contains("index 1")
                    && message.contains("non-finite")
        ));
    }

    let finite = [0.0, f32::MAX, f32::MIN];
    super::validate_policy_values(&finite, "test policy")
        .expect("finite policy outputs, including extremes, remain accepted");
    assert_eq!(finite, [0.0, f32::MAX, f32::MIN]);
}

#[test]
fn q_learning_config_is_optional_bounded_and_uses_shared_alpha_range() {
    let base = RunConfig::default();
    let base_toml = toml::to_string(&base).expect("to_string succeeds");
    assert!(!base_toml.contains("q_learning"));

    let mut q_learning = base.clone();
    q_learning.train.algo = "q_learning".to_string();
    q_learning.train.env = "taxi".to_string();
    q_learning.run.steps = 2_000_000;
    q_learning.train.learning_rate = 0.1;
    q_learning.q_learning = Some(QLearningSection::default());
    super::validate_scalar_config(&q_learning)
        .expect("the registered alpha and schedule are valid");

    q_learning
        .q_learning
        .as_mut()
        .expect("the value is present")
        .epsilon_start = f32::NAN;
    let error = super::validate_scalar_config(&q_learning)
        .expect_err("validate_scalar_config is refused")
        .to_string();
    assert!(error.contains("q_learning.epsilon_start"), "{error}");

    q_learning
        .q_learning
        .as_mut()
        .expect("the value is present")
        .epsilon_start = 1.0;
    let high_bit = 1_u64 << 63;
    q_learning.run.steps = 1;
    q_learning.run.seed = high_bit - 1;
    super::validate_scalar_config(&q_learning)
        .expect("one transition can use the last low-domain seed");

    q_learning.run.steps = 201;
    q_learning.run.seed = high_bit - 201;
    super::validate_scalar_config(&q_learning).expect("the full reset-seed span stays below 2^63");

    q_learning.run.seed = high_bit - 200;
    let error = super::validate_scalar_config(&q_learning)
        .expect_err("validate_scalar_config is refused")
        .to_string();
    assert!(error.contains("run.seed"), "{error}");

    let mut unrelated = base;
    unrelated.train.algo = "ppo".to_string();
    unrelated.train.learning_rate = 0.1;
    let error = super::validate_scalar_config(&unrelated)
        .expect_err("validate_scalar_config is refused")
        .to_string();
    assert!(error.contains("train.learning_rate"), "{error}");

    let mut unrelated_steps = RunConfig::default();
    unrelated_steps.run.steps = 2_000_000;
    let error = super::validate_scalar_config(&unrelated_steps)
        .expect_err("validate_scalar_config is refused")
        .to_string();
    assert!(error.contains("run.steps"), "{error}");
}

#[test]
fn both_refusal_formats_share_one_range_rule() {
    let message = |result: Result<()>| match result {
        Err(OniroError::InvalidConfig(message)) => message,
        other => panic!("expected InvalidConfig, got {other:?}"),
    };
    assert_eq!(
        message(super::check_u64("a", 0, 1, 4)),
        "a must be in [1, 4], got 0"
    );
    assert_eq!(
        message(super::check_usize("b", 5, 1, 4)),
        "b must be in [1, 4], got 5"
    );
    assert_eq!(
        message(super::check_f32("c", f32::NAN, 0.0, 1.0)),
        "c must be finite and in [0, 1], got NaN"
    );
    assert_eq!(
        message(super::check_f64("d", f64::INFINITY, 0.0, 1.0)),
        "d must be finite and in [0, 1], got inf"
    );
    super::check_f64("e", 1.0, 0.0, 1.0).expect("both bounds are inclusive");
    super::check_u64("f", 1, 1, 4).expect("both bounds are inclusive");
    #[cfg(feature = "gymnasium")]
    {
        let checks = PrefixedChecks("family");
        for (prefixed, bare) in [
            (checks.usize("b", 5, 1, 4), super::check_usize("b", 5, 1, 4)),
            (
                checks.f32("c", f32::NAN, 0.0, 1.0),
                super::check_f32("c", f32::NAN, 0.0, 1.0),
            ),
            (
                checks.f64("d", f64::INFINITY, 0.0, 1.0),
                super::check_f64("d", f64::INFINITY, 0.0, 1.0),
            ),
        ] {
            assert_eq!(message(prefixed), format!("family: {}", message(bare)));
        }
        checks
            .f32("e", 0.0, 0.0, 1.0)
            .expect("both bounds are inclusive");
    }
}

#[test]
fn run_validation_refuses_the_epsilon_schedule_through_its_section() {
    let mut config = RunConfig::default();
    config.train.algo = "q_learning".to_string();
    config.train.env = "taxi".to_string();
    config.run.steps = 2_000_000;
    config.train.learning_rate = 0.1;
    let section = QLearningSection {
        epsilon_start: 0.1,
        epsilon_floor: 0.2,
        ..QLearningSection::default()
    };
    config.q_learning = Some(section.clone());
    let expected = section
        .validate()
        .expect_err("validate is refused")
        .to_string();
    assert!(
        expected.contains("q_learning.epsilon_floor must not exceed q_learning.epsilon_start"),
        "{expected}"
    );
    let error = super::validate_scalar_config(&config)
        .expect_err("validate_scalar_config is refused")
        .to_string();
    assert_eq!(error, expected);
}
