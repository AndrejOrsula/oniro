use crate::config::{
    DQN_REPLAY_PER_LANE, DqnSection, DreamerSection, PpoSection, QLearningSection,
    ReinforceContinuousSection, RunSection, SacSection, TdMpc2ContinuousSection, TdMpc2Section,
    TrainSection, WorldModelSection,
};
#[cfg(feature = "gymnasium")]
use crate::registry;
use crate::{OniroError, Result, RunConfig, Tier, environment_metadata};
#[cfg(feature = "gymnasium")]
use std::fmt::Arguments;
use std::fmt::Display;

const MAX_STEPS: u64 = 1_000_000;
const MAX_Q_LEARNING_TRANSITIONS: u64 = 2_000_000;
pub(crate) const MAX_NUM_ENVS: usize = 1024;
const MAX_EVAL_EPISODES: usize = 100_000;

/// The small, allocation-free portion of a run that must be settled before
/// the artifact layer, devices, or model constructors are entered.
#[cfg_attr(
    all(not(feature = "gymnasium"), not(test)),
    expect(
        dead_code,
        reason = "only the `gymnasium` feature and tests use this item"
    )
)]
pub(crate) struct ResolvedRunPlan {
    pub(crate) steps: usize,
    pub(crate) num_envs: usize,
    pub(crate) tier: Tier,
}

impl ResolvedRunPlan {
    pub(crate) fn resolve(config: &RunConfig) -> Result<Self> {
        validate_scalar_config(config)?;

        #[cfg(feature = "gymnasium")]
        let tier = {
            registry::validate_algo(config)?;
            let algo = config.train.algo.as_str();
            let env_id = config.train.env.as_str();
            let algo_impl = registry::find_algo(algo)
                .ok_or_else(|| invalid("train.algo", "is not registered"))?;
            let spec = registry::env_spec(env_id)
                .ok_or_else(|| invalid("train.env", "is not registered"))?;
            check_train_keys_are_read(config, spec.kind)?;
            registry::resolve_tier(config.run.tier, &algo_impl.caps(), spec, config.train.pixel)
        };

        #[cfg(not(feature = "gymnasium"))]
        let tier = config.run.tier;

        validate_resolved_tier_config(config, tier)?;

        Ok(Self {
            steps: usize::try_from(config.run.steps)
                .map_err(|_| invalid("run.steps", "does not fit in usize"))?,
            num_envs: config.run.num_envs,
            tier,
        })
    }
}

/// Refuse a non-default value of a `[train]` key that the selected family never reads, on any
/// tier, so the setting cannot be silently ignored. PPO, SAC, continuous REINFORCE, TD-MPC2 and
/// Dreamer carry their own copies in their sections. Keys inert on one tier only stay accepted.
#[cfg(feature = "gymnasium")]
fn check_train_keys_are_read(
    config: &RunConfig,
    kind: environment_metadata::EnvKind,
) -> Result<()> {
    let train = &config.train;
    let default = TrainSection::default();
    let algo = train.algo.as_str();
    let discrete_reinforce = algo == "reinforce" && kind == environment_metadata::EnvKind::Discrete;
    let keys = [
        (
            "hidden",
            train.hidden != default.hidden,
            discrete_reinforce || algo == "dqn",
        ),
        (
            "learning_rate",
            train.learning_rate.to_bits() != default.learning_rate.to_bits(),
            discrete_reinforce || matches!(algo, "dqn" | "q_learning"),
        ),
        (
            "episodes_per_update",
            train.episodes_per_update != default.episodes_per_update,
            discrete_reinforce,
        ),
        (
            "max_episode_steps",
            train.max_episode_steps != default.max_episode_steps,
            matches!(algo, "reinforce" | "dreamer" | "tdmpc2"),
        ),
    ];
    for (key, set, read) in keys {
        if set && !read {
            return Err(OniroError::InvalidConfig(format!(
                "train.{key} is not read by algo {algo:?} on env {:?}; remove it or set the \
                 family section's own key",
                train.env
            )));
        }
    }
    Ok(())
}

/// Check an individual environment row before flattening or model use. Formatting the location
/// allocates only on failure; valid observations and their numerical order remain untouched.
#[cfg(feature = "gymnasium")]
pub(crate) fn validate_observation_width(
    observation: &[f32],
    expected: usize,
    location: Arguments<'_>,
) -> Result<()> {
    if observation.len() != expected {
        return Err(OniroError::Component(format!(
            "{location} observation width {}, expected {expected}",
            observation.len()
        )));
    }
    Ok(())
}

/// Fail collection/evaluation when a policy forward produces a NaN or infinity. The output is
/// logits for discrete spaces and mean/std parameters for continuous spaces; callers validate it
/// before either sampling or greedy action selection.
#[cfg(feature = "gymnasium")]
pub(crate) fn validate_policy_values(values: &[f32], family: &str) -> Result<()> {
    if let Some((index, value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(OniroError::Component(format!(
            "{family} policy output at index {index} is non-finite: {value}"
        )));
    }
    Ok(())
}

#[cfg_attr(
    all(not(feature = "gymnasium"), not(test)),
    expect(
        dead_code,
        reason = "only the `gymnasium` feature and tests use this item"
    )
)]
pub(crate) fn validate_episode_count(episodes: usize) -> Result<()> {
    check_usize("episodes", episodes, 1, MAX_EVAL_EPISODES)
}

#[cfg_attr(
    not(feature = "gymnasium"),
    expect(dead_code, reason = "only the `gymnasium` feature uses this item")
)]
pub(crate) fn validate_num_envs(num_envs: usize) -> Result<()> {
    check_usize("num_envs", num_envs, 1, MAX_NUM_ENVS)
}

/// Offset from a run's seed to the environment seed that CPU PPO and SAC checkpoint evaluation and
/// every resident evaluation except DQN's (`seed + 9973`) reset from; Taxi Q-learning adds it,
/// checked, before its per-episode index. Other evaluations keep their own pinned offsets.
pub(crate) const EVALUATION_SEED_OFFSET: u64 = 4242;

/// The environment seed those evaluations reset from: the run seed plus `EVALUATION_SEED_OFFSET`,
/// wrapping.
#[cfg_attr(
    all(not(feature = "gymnasium"), not(test)),
    expect(
        dead_code,
        reason = "only the `gymnasium` feature and tests use this item"
    )
)]
#[must_use]
pub(crate) const fn evaluation_reset_seed(seed: u64) -> u64 {
    seed.wrapping_add(EVALUATION_SEED_OFFSET)
}

/// Derive a lane/episode seed without debug-build overflow and without a
/// truncating `usize as u64` conversion on wider targets.
#[cfg_attr(
    all(not(feature = "gymnasium"), not(test)),
    expect(
        dead_code,
        reason = "only the `gymnasium` feature and tests use this item"
    )
)]
pub(crate) fn wrapping_seed(base: u64, offset: usize) -> Result<u64> {
    let offset =
        u64::try_from(offset).map_err(|_| invalid("seed offset", "does not fit in u64"))?;
    Ok(base.wrapping_add(offset))
}

/// Validate cross-cutting values plus only the family sections consumed by the selected
/// `(train.algo, train.env action kind)` face. Unknown family/env values are left for the runtime
/// registry's richer capability error; their unrelated sections cannot take precedence over it.
pub(crate) fn validate_scalar_config(config: &RunConfig) -> Result<()> {
    use crate::environment_metadata::EnvKind::{Continuous, Discrete};

    let default_dreamer = DreamerSection::default();
    let default_tdmpc2 = TdMpc2Section::default();
    let default_world_model = WorldModelSection::default();
    let default_reinforce_continuous = ReinforceContinuousSection::default();
    let default_tdmpc2_continuous = TdMpc2ContinuousSection::default();
    let default_ppo = PpoSection::default();
    let default_sac = SacSection::default();
    let default_dqn = DqnSection::default();
    let common = ScalarConfigView {
        run: &config.run,
        train: &config.train,
        dreamer: &default_dreamer,
        tdmpc2: &default_tdmpc2,
        world_model: &default_world_model,
        reinforce_continuous: &default_reinforce_continuous,
        tdmpc2_continuous: &default_tdmpc2_continuous,
        ppo: &default_ppo,
        sac: &default_sac,
        dqn: &default_dqn,
        q_learning: None,
    };
    validate_all_scalar_config(&common)?;

    let Some(spec) = environment_metadata::env_spec(&config.train.env) else {
        return Ok(());
    };
    let mut applicable = common;
    match (config.train.algo.as_str(), spec.kind) {
        ("dreamer", _) => {
            applicable.dreamer = &config.dreamer;
            applicable.world_model = &config.world_model;
        }
        ("tdmpc2", Discrete) => applicable.tdmpc2 = &config.tdmpc2,
        ("tdmpc2", Continuous) => applicable.tdmpc2_continuous = &config.tdmpc2_continuous,
        ("reinforce", Continuous) => {
            applicable.reinforce_continuous = &config.reinforce_continuous;
        }
        ("ppo", _) => applicable.ppo = &config.ppo,
        ("sac", _) => applicable.sac = &config.sac,
        ("dqn", Discrete) => applicable.dqn = &config.dqn,
        ("q_learning", Discrete) => applicable.q_learning = config.q_learning.as_ref(),
        _ => {}
    }
    validate_all_scalar_config(&applicable)
}

/// Validate cross-field constraints that depend on the concrete training tier. Keep this after
/// resolution: `Auto` can select the resident trainer only when the compiled registry and env
/// support it, while config-only callers such as checkpoint evaluation have no replay geometry to
/// admit.
fn validate_resolved_tier_config(config: &RunConfig, tier: Tier) -> Result<()> {
    use crate::environment_metadata::EnvKind::{Continuous, Discrete};

    if config.train.algo == "sac" && tier == Tier::Gpu {
        let resident_capacity = config
            .sac
            .replay_cap
            .checked_div(config.run.num_envs)
            .unwrap_or(0)
            .max(1)
            .checked_mul(config.run.num_envs)
            .ok_or_else(|| invalid("sac.replay_cap", "resident capacity overflows"))?;
        if config.sac.batch_size > resident_capacity {
            return Err(invalid(
                "sac.batch_size",
                "must not exceed per-lane resident replay capacity",
            ));
        }
    }
    // CPU REINFORCE splits each update's episodes across the lanes, so every lane needs at least
    // one. The resident trainer collects a fixed step schedule instead and reads neither key.
    if config.train.algo == "reinforce"
        && tier == Tier::Cpu
        && let Some(spec) = environment_metadata::env_spec(&config.train.env)
    {
        let (key, episodes) = match spec.kind {
            Discrete => (
                "train.episodes_per_update",
                config.train.episodes_per_update,
            ),
            Continuous => (
                "reinforce_continuous.episodes_per_update",
                config.reinforce_continuous.episodes_per_update,
            ),
        };
        if config.run.num_envs > episodes {
            return Err(invalid(
                "run.num_envs",
                &format!(
                    "must not exceed {key} for CPU reinforce (one episode per lane per update)"
                ),
            ));
        }
    }
    Ok(())
}

struct ScalarConfigView<'a> {
    run: &'a RunSection,
    train: &'a TrainSection,
    dreamer: &'a DreamerSection,
    tdmpc2: &'a TdMpc2Section,
    world_model: &'a WorldModelSection,
    reinforce_continuous: &'a ReinforceContinuousSection,
    tdmpc2_continuous: &'a TdMpc2ContinuousSection,
    ppo: &'a PpoSection,
    sac: &'a SacSection,
    dqn: &'a DqnSection,
    q_learning: Option<&'a QLearningSection>,
}

#[expect(
    clippy::too_many_lines,
    reason = "validates scalar settings across all training families"
)]
fn validate_all_scalar_config(config: &ScalarConfigView<'_>) -> Result<()> {
    check_u64(
        "run.steps",
        config.run.steps,
        1,
        if config.train.algo == "q_learning" {
            MAX_Q_LEARNING_TRANSITIONS
        } else {
            MAX_STEPS
        },
    )?;
    validate_schedule_span(config.run)?;
    if config.train.algo == "q_learning" {
        let last_training_seed = config.run.seed.checked_add(config.run.steps - 1);
        if last_training_seed.is_none_or(|seed| seed >= (1_u64 << 63)) {
            return Err(invalid(
                "run.seed",
                "run.seed + run.steps - 1 must be below 2^63 for q_learning reset-seed derivation",
            ));
        }
    }
    check_usize("run.num_envs", config.run.num_envs, 1, MAX_NUM_ENVS)?;
    check_usize("train.hidden", config.train.hidden, 8, 512)?;
    let max_learning_rate = if config.train.algo == "q_learning" {
        0.1
    } else {
        0.01
    };
    check_f64(
        "train.learning_rate",
        config.train.learning_rate,
        0.00001,
        max_learning_rate,
    )?;
    check_f32("train.gamma", config.train.gamma, 0.0, 0.999)?;
    check_usize(
        "train.episodes_per_update",
        config.train.episodes_per_update,
        1,
        1000,
    )?;
    check_usize(
        "train.max_episode_steps",
        config.train.max_episode_steps,
        1,
        100_000,
    )?;
    if let Some(pixel) = config.train.pixel {
        check_usize("train.pixel", pixel, 1, 256)?;
    }
    check_f64(
        "train.normalize_epsilon",
        config.train.normalize_epsilon,
        1.0e-12,
        1.0e-2,
    )?;

    check_usize("dreamer.imag_horizon", config.dreamer.imag_horizon, 1, 30)?;
    check_usize(
        "dreamer.imag_root_prefix",
        config.dreamer.imag_root_prefix,
        0,
        200,
    )?;
    check_usize("dreamer.imag_batch", config.dreamer.imag_batch, 1, 1024)?;
    check_f64("dreamer.actor_lr", config.dreamer.actor_lr, 1.0e-6, 1.0e-2)?;
    check_f64(
        "dreamer.critic_lr",
        config.dreamer.critic_lr,
        1.0e-6,
        1.0e-2,
    )?;
    check_f32("dreamer.lambda", config.dreamer.lambda, 0.0, 1.0)?;
    check_f32(
        "dreamer.entropy_coef",
        config.dreamer.entropy_coef,
        0.0,
        0.1,
    )?;
    check_usize(
        "dreamer.episodes_per_round",
        config.dreamer.episodes_per_round,
        1,
        100,
    )?;
    check_usize(
        "dreamer.wm_steps_per_round",
        config.dreamer.wm_steps_per_round,
        0,
        500,
    )?;
    check_usize(
        "dreamer.ac_steps_per_round",
        config.dreamer.ac_steps_per_round,
        1,
        500,
    )?;
    check_usize(
        "dreamer.pretrain_wm_steps",
        config.dreamer.pretrain_wm_steps,
        0,
        2000,
    )?;
    check_usize("dreamer.eval_every", config.dreamer.eval_every, 1, 100)?;
    check_usize(
        "dreamer.eval_episodes_real",
        config.dreamer.eval_episodes_real,
        1,
        100,
    )?;
    check_f32(
        "dreamer.critic_ema_tau",
        config.dreamer.critic_ema_tau,
        0.0,
        0.999,
    )?;
    check_usize("dreamer.value_bins", config.dreamer.value_bins, 0, 255)?;
    check_f32(
        "dreamer.value_symlog_range",
        config.dreamer.value_symlog_range,
        1.0,
        20.0,
    )?;
    if let Some(value) = config.dreamer.entropy_coef_end {
        check_f32("dreamer.entropy_coef_end", value, 0.0, 0.1)?;
    }
    check_f32(
        "dreamer.return_ema_decay",
        config.dreamer.return_ema_decay,
        0.0,
        0.9999,
    )?;
    if let Some(value) = config.dreamer.actor_grad_clip {
        check_f32("dreamer.actor_grad_clip", value, 0.1, 100.0)?;
    }
    if let Some(value) = config.dreamer.replay_capacity_episodes {
        check_usize("dreamer.replay_capacity_episodes", value, 1, 100_000)?;
    }

    check_usize("tdmpc2.latent", config.tdmpc2.latent, 8, 512)?;
    check_usize("tdmpc2.hidden", config.tdmpc2.hidden, 16, 1024)?;
    check_usize("tdmpc2.num_q", config.tdmpc2.num_q, 1, 8)?;
    check_usize("tdmpc2.horizon", config.tdmpc2.horizon, 1, 20)?;
    check_usize("tdmpc2.train_horizon", config.tdmpc2.train_horizon, 1, 10)?;
    check_f64(
        "tdmpc2.learning_rate",
        config.tdmpc2.learning_rate,
        1.0e-5,
        0.01,
    )?;
    check_usize("tdmpc2.batch_size", config.tdmpc2.batch_size, 1, 1024)?;
    check_f32("tdmpc2.q_ema_tau", config.tdmpc2.q_ema_tau, 0.9, 0.9999)?;
    if let Some(value) = config.tdmpc2.grad_clip {
        check_f32("tdmpc2.grad_clip", value, 0.1, 10.0)?;
    }
    check_f32(
        "tdmpc2.consistency_coef",
        config.tdmpc2.consistency_coef,
        0.0,
        10.0,
    )?;
    check_f32("tdmpc2.reward_coef", config.tdmpc2.reward_coef, 0.0, 10.0)?;
    check_f32(
        "tdmpc2.continue_coef",
        config.tdmpc2.continue_coef,
        0.0,
        10.0,
    )?;
    check_f32("tdmpc2.value_coef", config.tdmpc2.value_coef, 0.0, 10.0)?;
    check_f64(
        "tdmpc2.continue_pos_weight",
        config.tdmpc2.continue_pos_weight,
        1.0,
        50.0,
    )?;
    check_usize(
        "tdmpc2.prefill_episodes",
        config.tdmpc2.prefill_episodes,
        0,
        500,
    )?;
    check_usize(
        "tdmpc2.episodes_per_round",
        config.tdmpc2.episodes_per_round,
        0,
        64,
    )?;
    check_usize(
        "tdmpc2.updates_per_round",
        config.tdmpc2.updates_per_round,
        1,
        500,
    )?;
    check_f64(
        "tdmpc2.explore_start",
        config.tdmpc2.explore_start,
        0.0,
        1.0,
    )?;
    check_f64("tdmpc2.explore_end", config.tdmpc2.explore_end, 0.0, 1.0)?;
    check_usize("tdmpc2.eval_every", config.tdmpc2.eval_every, 1, 100)?;
    check_usize("tdmpc2.eval_episodes", config.tdmpc2.eval_episodes, 1, 100)?;
    if let Some(value) = config.tdmpc2.replay_capacity_episodes {
        check_usize("tdmpc2.replay_capacity_episodes", value, 1, 100_000)?;
    }
    if config.tdmpc2.explore_end > config.tdmpc2.explore_start {
        return Err(invalid(
            "tdmpc2.explore_end",
            "must not exceed explore_start",
        ));
    }

    check_usize(
        "tdmpc2_continuous.latent",
        config.tdmpc2_continuous.latent,
        8,
        512,
    )?;
    check_usize(
        "tdmpc2_continuous.hidden",
        config.tdmpc2_continuous.hidden,
        16,
        1024,
    )?;
    check_usize(
        "tdmpc2_continuous.num_q",
        config.tdmpc2_continuous.num_q,
        1,
        8,
    )?;
    check_usize(
        "tdmpc2_continuous.horizon",
        config.tdmpc2_continuous.horizon,
        1,
        20,
    )?;
    check_f64(
        "tdmpc2_continuous.learning_rate",
        config.tdmpc2_continuous.learning_rate,
        1.0e-5,
        0.01,
    )?;
    check_f64(
        "tdmpc2_continuous.policy_lr",
        config.tdmpc2_continuous.policy_lr,
        1.0e-5,
        0.01,
    )?;
    check_usize(
        "tdmpc2_continuous.batch_size",
        config.tdmpc2_continuous.batch_size,
        1,
        1024,
    )?;
    if let Some(value) = config.tdmpc2_continuous.grad_clip_norm() {
        check_f32("tdmpc2_continuous.grad_clip", value, 0.1, 10.0)?;
    }
    check_f32(
        "tdmpc2_continuous.q_ema_tau",
        config.tdmpc2_continuous.q_ema_tau,
        0.9,
        0.9999,
    )?;
    check_f32(
        "tdmpc2_continuous.consistency_coef",
        config.tdmpc2_continuous.consistency_coef,
        0.0,
        10.0,
    )?;
    check_f32(
        "tdmpc2_continuous.reward_coef",
        config.tdmpc2_continuous.reward_coef,
        0.0,
        10.0,
    )?;
    check_f32(
        "tdmpc2_continuous.continue_coef",
        config.tdmpc2_continuous.continue_coef,
        0.0,
        10.0,
    )?;
    check_f32(
        "tdmpc2_continuous.value_coef",
        config.tdmpc2_continuous.value_coef,
        0.0,
        10.0,
    )?;
    check_f32(
        "tdmpc2_continuous.entropy_coef",
        config.tdmpc2_continuous.entropy_coef,
        0.0,
        0.1,
    )?;
    check_f32(
        "tdmpc2_continuous.reward_scale",
        config.tdmpc2_continuous.reward_scale,
        0.01,
        1.0,
    )?;
    check_f64(
        "tdmpc2_continuous.continue_pos_weight",
        config.tdmpc2_continuous.continue_pos_weight,
        1.0,
        50.0,
    )?;
    check_usize(
        "tdmpc2_continuous.plan_samples",
        config.tdmpc2_continuous.plan_samples,
        1,
        2048,
    )?;
    check_usize(
        "tdmpc2_continuous.plan_pi_samples",
        config.tdmpc2_continuous.plan_pi_samples,
        0,
        256,
    )?;
    check_usize(
        "tdmpc2_continuous.plan_elites",
        config.tdmpc2_continuous.plan_elites,
        1,
        256,
    )?;
    check_usize(
        "tdmpc2_continuous.plan_iters",
        config.tdmpc2_continuous.plan_iters,
        1,
        16,
    )?;
    check_f32(
        "tdmpc2_continuous.plan_temperature",
        config.tdmpc2_continuous.plan_temperature,
        0.01,
        5.0,
    )?;
    check_f32(
        "tdmpc2_continuous.plan_init_std",
        config.tdmpc2_continuous.plan_init_std,
        0.01,
        1.0,
    )?;
    check_f32(
        "tdmpc2_continuous.plan_min_std",
        config.tdmpc2_continuous.plan_min_std,
        0.001,
        0.5,
    )?;
    check_f32(
        "tdmpc2_continuous.explore_std",
        config.tdmpc2_continuous.explore_std,
        0.0,
        1.0,
    )?;
    check_usize(
        "tdmpc2_continuous.prefill_episodes",
        config.tdmpc2_continuous.prefill_episodes,
        0,
        500,
    )?;
    check_usize(
        "tdmpc2_continuous.episodes_per_round",
        config.tdmpc2_continuous.episodes_per_round,
        0,
        64,
    )?;
    check_usize(
        "tdmpc2_continuous.updates_per_round",
        config.tdmpc2_continuous.updates_per_round,
        1,
        500,
    )?;
    check_usize(
        "tdmpc2_continuous.eval_every",
        config.tdmpc2_continuous.eval_every,
        1,
        100,
    )?;
    check_usize(
        "tdmpc2_continuous.eval_episodes",
        config.tdmpc2_continuous.eval_episodes,
        1,
        100,
    )?;
    if let Some(value) = config.tdmpc2_continuous.replay_capacity_episodes {
        check_usize(
            "tdmpc2_continuous.replay_capacity_episodes",
            value,
            1,
            100_000,
        )?;
    }
    if config.tdmpc2_continuous.plan_min_std > config.tdmpc2_continuous.plan_init_std {
        return Err(invalid(
            "tdmpc2_continuous.plan_min_std",
            "must not exceed init_std",
        ));
    }
    let planner_samples = config
        .tdmpc2_continuous
        .plan_samples
        .checked_add(config.tdmpc2_continuous.plan_pi_samples)
        .ok_or_else(|| invalid("tdmpc2_continuous", "planner sample count overflows"))?;
    if config.tdmpc2_continuous.plan_elites > planner_samples {
        return Err(invalid(
            "tdmpc2_continuous.plan_elites",
            "must not exceed total planner samples",
        ));
    }

    if config.dreamer.wm_steps_per_round == 0 && config.dreamer.pretrain_wm_steps == 0 {
        return Err(invalid(
            "dreamer",
            "wm_steps_per_round or pretrain_wm_steps must be greater than zero",
        ));
    }

    check_usize("ppo.hidden", config.ppo.hidden, 8, 512)?;
    check_f64("ppo.learning_rate", config.ppo.learning_rate, 1.0e-5, 0.01)?;
    check_f32("ppo.gae_lambda", config.ppo.gae_lambda, 0.0, 1.0)?;
    check_f32("ppo.clip", config.ppo.clip, 0.05, 0.5)?;
    check_f32("ppo.value_coef", config.ppo.value_coef, 0.0, 1.0)?;
    check_f32("ppo.entropy_coef", config.ppo.entropy_coef, 0.0, 0.1)?;
    check_usize("ppo.epochs", config.ppo.epochs, 1, 20)?;
    check_usize("ppo.minibatches", config.ppo.minibatches, 1, 64)?;
    check_usize("ppo.rollout_steps", config.ppo.rollout_steps, 1, 2048)?;
    check_usize(
        "ppo.max_episode_steps",
        config.ppo.max_episode_steps,
        1,
        5000,
    )?;
    check_usize("ppo.eval_every", config.ppo.eval_every, 1, 1000)?;
    check_usize("ppo.eval_episodes", config.ppo.eval_episodes, 1, 100)?;
    check_usize("ppo.eval_max_steps", config.ppo.eval_max_steps, 1, 5000)?;
    if let Some(target) = config.ppo.kl_target {
        check_f32("ppo.kl_target", target, 1.0e-4, 1.0)?;
    }
    config.ppo.lr_schedule().validate("ppo.lr")?;
    config.ppo.entropy_schedule().validate("ppo.entropy")?;
    if config.ppo.kl_target.is_some() && !config.ppo.lr_schedule().is_constant() {
        return Err(OniroError::InvalidConfig(
            "ppo.kl_target and a learning-rate schedule (ppo.lr_shape/lr_warmup) both set the \
             learning rate; use one"
                .to_string(),
        ));
    }
    let rollout_capacity = config
        .ppo
        .rollout_steps
        .checked_mul(config.run.num_envs)
        .ok_or_else(|| invalid("ppo.rollout_steps", "rollout capacity overflows"))?;
    if config.ppo.minibatches > rollout_capacity {
        return Err(invalid(
            "ppo.minibatches",
            "must not exceed rollout capacity",
        ));
    }

    check_usize(
        "reinforce_continuous.hidden",
        config.reinforce_continuous.hidden,
        8,
        1024,
    )?;
    check_f64(
        "reinforce_continuous.learning_rate",
        config.reinforce_continuous.learning_rate,
        1.0e-5,
        1.0,
    )?;
    check_f32(
        "reinforce_continuous.entropy_coef",
        config.reinforce_continuous.entropy_coef,
        0.0,
        0.1,
    )?;
    check_usize(
        "reinforce_continuous.episodes_per_update",
        config.reinforce_continuous.episodes_per_update,
        1,
        256,
    )?;
    check_usize(
        "reinforce_continuous.eval_every",
        config.reinforce_continuous.eval_every,
        1,
        100,
    )?;
    check_usize(
        "reinforce_continuous.eval_episodes",
        config.reinforce_continuous.eval_episodes,
        1,
        100,
    )?;

    check_usize("sac.hidden", config.sac.hidden, 8, 1024)?;
    check_f64("sac.learning_rate", config.sac.learning_rate, 1.0e-5, 0.01)?;
    check_f32("sac.alpha_lr", config.sac.alpha_lr, 0.0, 0.01)?;
    check_f32("sac.reward_scale", config.sac.reward_scale, 0.001, 10.0)?;
    check_f32("sac.tau", config.sac.tau, 0.0001, 1.0)?;
    config.sac.lr_schedule().validate("sac.lr")?;
    check_usize("sac.replay_cap", config.sac.replay_cap, 1, 1_000_000)?;
    check_usize("sac.batch_size", config.sac.batch_size, 1, 2048)?;
    check_usize("sac.warmup_steps", config.sac.warmup_steps, 0, 100_000)?;
    check_usize("sac.updates_per_iter", config.sac.updates_per_iter, 0, 64)?;
    check_f32("sac.init_alpha", config.sac.init_alpha, 0.001, 2.0)?;
    if let Some(value) = config.sac.target_entropy {
        check_f32("sac.target_entropy", value, -20.0, 5.0)?;
    }
    check_usize("sac.eval_every", config.sac.eval_every, 1, 100_000)?;
    check_usize("sac.eval_episodes", config.sac.eval_episodes, 1, 100)?;
    check_usize(
        "sac.max_episode_steps",
        config.sac.max_episode_steps,
        1,
        5000,
    )?;
    check_usize("sac.eval_max_steps", config.sac.eval_max_steps, 1, 5000)?;
    if config.sac.batch_size > config.sac.replay_cap {
        return Err(invalid("sac.batch_size", "must not exceed replay_cap"));
    }
    // `[dqn]`: bounds mirror the resident trainers' own validators (`wedge/dqn/dqn_config.rs`,
    // `wedge/pixel.rs`) so a config the schema admits is one the trainer admits. The runtime
    // validators stay — the derive emits schema only, this enforces the TOML path, and the struct
    // check guards the direct typed API.
    check_usize("dqn.collect_steps", config.dqn.collect_steps, 1, 2048)?;
    check_usize("dqn.batch_size", config.dqn.batch_size, 1, 2048)?;
    check_usize("dqn.updates_per_iter", config.dqn.updates_per_iter, 1, 64)?;
    if let Some(value) = config.dqn.replay_cap {
        check_usize("dqn.replay_cap", value, 1, 1_000_000)?;
        // The resident DQN push path has a HARD multiple-of-lanes invariant (one row per lane per
        // step), enforced by the trainer as a typed error rather than a silent floor — refuse the
        // same way here, before any device work.
        if !value.is_multiple_of(config.run.num_envs) {
            return Err(invalid(
                "dqn.replay_cap",
                "must be a multiple of run.num_envs",
            ));
        }
    }
    check_usize(
        "dqn.target_update_every",
        config.dqn.target_update_every,
        1,
        1_000_000,
    )?;
    check_f32("dqn.epsilon", config.dqn.epsilon, 0.0, 1.0)?;
    check_usize("dqn.eval_every", config.dqn.eval_every, 1, 1_000_000)?;
    check_usize("dqn.eval_steps", config.dqn.eval_steps, 1, 100_000)?;
    check_usize("dqn.eval_num_envs", config.dqn.eval_num_envs, 1, 1024)?;

    if let Some(section) = &config.q_learning {
        section.validate()?;
    }
    let dqn_replay_cap = match config.dqn.replay_cap {
        Some(value) => value,
        // The auto default the mapper applies: `run.num_envs × DQN_REPLAY_PER_LANE` (num_envs
        // is already validated ≤ 1024 above, so the product cannot overflow; keep it checked).
        None => config
            .run
            .num_envs
            .checked_mul(DQN_REPLAY_PER_LANE)
            .ok_or_else(|| invalid("dqn.replay_cap", "auto capacity overflows"))?,
    };
    if config.dqn.batch_size > dqn_replay_cap {
        return Err(invalid("dqn.batch_size", "must not exceed replay_cap"));
    }

    check_usize(
        "world_model.batch_size",
        config.world_model.batch_size,
        1,
        512,
    )?;
    check_usize("world_model.window", config.world_model.window, 2, 200)?;
    config
        .dreamer
        .validate_world_model_window(config.world_model.window)?;
    check_usize("world_model.warmup", config.world_model.warmup, 0, 100)?;
    check_f64(
        "world_model.learning_rate",
        config.world_model.learning_rate,
        1.0e-6,
        0.01,
    )?;
    check_usize(
        "world_model.snapshot_count",
        config.world_model.snapshot_count,
        1,
        50,
    )?;
    check_usize(
        "world_model.episodes_per_snapshot",
        config.world_model.episodes_per_snapshot,
        1,
        100,
    )?;
    check_f64(
        "world_model.overshoot_scale",
        config.world_model.overshoot_scale,
        0.0,
        10.0,
    )?;
    check_f64(
        "world_model.continue_scale",
        config.world_model.continue_scale,
        0.0,
        10.0,
    )?;
    check_usize(
        "world_model.rssm.hidden",
        config.world_model.rssm.hidden,
        8,
        1024,
    )?;
    check_usize(
        "world_model.rssm.groups",
        config.world_model.rssm.groups,
        1,
        64,
    )?;
    check_usize(
        "world_model.rssm.classes",
        config.world_model.rssm.classes,
        1,
        64,
    )?;
    check_usize(
        "world_model.rssm.feature",
        config.world_model.rssm.feature,
        8,
        1024,
    )?;
    check_f64(
        "world_model.rssm.free_bits",
        config.world_model.rssm.free_bits,
        0.0,
        3.0,
    )?;
    check_f64(
        "world_model.rssm.kl_balance",
        config.world_model.rssm.kl_balance,
        0.0,
        1.0,
    )?;
    check_f64(
        "world_model.rssm.kl_scale",
        config.world_model.rssm.kl_scale,
        0.0,
        5.0,
    )?;
    check_f32(
        "world_model.rssm.unimix",
        config.world_model.rssm.unimix,
        0.0,
        1.0,
    )?;
    check_usize(
        "world_model.rssm.reward_bins",
        config.world_model.rssm.reward_bins,
        0,
        255,
    )?;
    check_f32(
        "world_model.rssm.reward_symlog_range",
        config.world_model.rssm.reward_symlog_range,
        1.0,
        20.0,
    )?;
    Ok(())
}

#[must_use]
pub(crate) fn invalid(field: &str, message: &str) -> OniroError {
    OniroError::InvalidConfig(format!("{field} {message}"))
}

/// A run is one slice of its schedule: `schedule_offset + steps <= schedule_steps`, and an offset
/// only positions a run on an explicit `schedule_steps`.
fn validate_schedule_span(run: &RunSection) -> Result<()> {
    check_u64("run.schedule_offset", run.schedule_offset, 0, MAX_STEPS)?;
    let Some(horizon) = run.schedule_steps else {
        if run.schedule_offset != 0 {
            return Err(invalid(
                "run.schedule_offset",
                "requires run.schedule_steps, the schedule it positions the run on",
            ));
        }
        return Ok(());
    };
    check_u64("run.schedule_steps", horizon, 1, MAX_STEPS)?;
    let end = run.schedule_offset.saturating_add(run.steps);
    if end > horizon {
        return Err(OniroError::InvalidConfig(format!(
            "run.schedule_offset + run.steps ({end}) must not exceed run.schedule_steps ({horizon})"
        )));
    }
    Ok(())
}

/// A bounded config value: an integer always passes the finiteness half of the range rule, a float
/// must also be finite, and the refusal says so.
trait RangeValue: Copy + PartialOrd + Display {
    const FLOAT: bool;
    fn finite(self) -> bool {
        true
    }
}

impl RangeValue for u64 {
    const FLOAT: bool = false;
}

impl RangeValue for usize {
    const FLOAT: bool = false;
}

impl RangeValue for f32 {
    const FLOAT: bool = true;
    fn finite(self) -> bool {
        self.is_finite()
    }
}

impl RangeValue for f64 {
    const FLOAT: bool = true;
    fn finite(self) -> bool {
        self.is_finite()
    }
}

/// The one inclusive range rule behind both refusal formats, the bare `check_*` helpers and
/// `PrefixedChecks`: `None` when `value` is finite and in `[min, max]`, else the message.
#[must_use]
fn range_violation<T: RangeValue>(field: &str, value: T, min: T, max: T) -> Option<String> {
    if value.finite() && value >= min && value <= max {
        return None;
    }
    let finite = if T::FLOAT { "finite and " } else { "" };
    Some(format!(
        "{field} must be {finite}in [{min}, {max}], got {value}"
    ))
}

fn check_range<T: RangeValue>(field: &str, value: T, min: T, max: T) -> Result<()> {
    range_violation(field, value, min, max)
        .map_or(Ok(()), |message| Err(OniroError::InvalidConfig(message)))
}

pub(crate) fn check_u64(field: &str, value: u64, min: u64, max: u64) -> Result<()> {
    check_range(field, value, min, max)
}

/// Refuse a posterior warmup that covers the whole training window: `run_sequence` predicts steps
/// `warmup..window` open-loop, so with `warmup >= window` there is none and the overshoot term
/// silently becomes zero. Training paths call this; evaluation, which never trains the world
/// model, does not, so archived configs stay evaluable.
#[cfg(feature = "gymnasium")]
pub(crate) fn check_overshoot_warmup(prefix: &str, warmup: usize, window: usize) -> Result<()> {
    if warmup >= window {
        return Err(OniroError::InvalidConfig(format!(
            "{prefix}.warmup ({warmup}) must be less than {prefix}.window ({window}): the \
             overshoot term needs at least one open-loop step"
        )));
    }
    Ok(())
}

pub(crate) fn check_usize(field: &str, value: usize, min: usize, max: usize) -> Result<()> {
    check_range(field, value, min, max)
}

pub(crate) fn check_f32(field: &str, value: f32, min: f32, max: f32) -> Result<()> {
    check_range(field, value, min, max)
}

pub(crate) fn check_f64(field: &str, value: f64, min: f64, max: f64) -> Result<()> {
    check_range(field, value, min, max)
}

/// A family validator's checks under one error prefix: every refusal is
/// `InvalidConfig("<prefix>: <message>")`, and the range checks share `range_violation` with
/// [`check_usize`] / [`check_f32`] / [`check_f64`].
#[cfg(feature = "gymnasium")]
#[derive(Clone, Copy)]
pub(crate) struct PrefixedChecks(pub(crate) &'static str);

#[cfg(feature = "gymnasium")]
impl PrefixedChecks {
    pub(crate) fn ensure(self, cond: bool, msg: &str) -> Result<()> {
        if cond {
            Ok(())
        } else {
            Err(OniroError::InvalidConfig(format!("{}: {msg}", self.0)))
        }
    }

    /// The shared range rule (`range_violation`) under this prefix.
    fn range<T: RangeValue>(self, name: &str, value: T, min: T, max: T) -> Result<()> {
        range_violation(name, value, min, max)
            .map_or(Ok(()), |message| self.ensure(false, &message))
    }

    pub(crate) fn usize(self, name: &str, value: usize, min: usize, max: usize) -> Result<()> {
        self.range(name, value, min, max)
    }

    pub(crate) fn f32(self, name: &str, value: f32, min: f32, max: f32) -> Result<()> {
        self.range(name, value, min, max)
    }

    pub(crate) fn f64(self, name: &str, value: f64, min: f64, max: f64) -> Result<()> {
        self.range(name, value, min, max)
    }
}

#[cfg(test)]
#[path = "validation_tests.rs"]
mod tests;
