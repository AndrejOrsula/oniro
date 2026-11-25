//! Admission of a resident Dreamer config: dimensions, schedule, replay and tensor sizes, checked
//! against the env type's own metadata before anything is allocated.

use super::DreamerResidentConfig;
use crate::wedge::exec::ResidentDiscreteExt;
use crate::wedge_algo::{RESIDENT_EVAL_LANES, ReplayCapacityPolicy};
use crate::{validation, wedge_algo};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::wedge) enum ResidentValidationMode {
    Training,
    Evaluation,
}

/// The config guard, generalized over the typed discrete env surface: the replay width and
/// the imagination/action shape come from the ENV TYPE's own validated metadata, not from
/// module-level CartPole constants.
pub(super) fn validate_resident_config<Env: ResidentDiscreteExt>(
    config: &DreamerResidentConfig,
    num_envs: usize,
    eval_steps: usize,
) -> crate::Result<usize> {
    validate_resident_config_inner::<Env>(
        config,
        num_envs,
        eval_steps,
        ResidentValidationMode::Training,
    )
}

/// Checkpoint-evaluation admission seam. Kept separate from training validation because its lane
/// count is an evaluator detail, independent of the checkpoint's replay geometry: a run trained on
/// fewer lanes must not be refused by a 256-lane replay floor evaluation never allocates.
pub(super) fn validate_resident_eval_config<Env: ResidentDiscreteExt>(
    config: &DreamerResidentConfig,
    eval_steps: usize,
) -> crate::Result<()> {
    validate_resident_config_inner::<Env>(
        config,
        RESIDENT_EVAL_LANES,
        eval_steps,
        ResidentValidationMode::Evaluation,
    )
    .map(|_| ())
}

#[expect(
    clippy::too_many_lines,
    reason = "checks dreamer dimensions, schedule, replay, and tensor sizes"
)]
fn validate_resident_config_inner<Env: ResidentDiscreteExt>(
    config: &DreamerResidentConfig,
    num_envs: usize,
    eval_steps: usize,
    validation_mode: ResidentValidationMode,
) -> crate::Result<usize> {
    let validate_training_replay = validation_mode == ResidentValidationMode::Training;
    wedge_algo::validate_resident_schedule(
        "dreamer",
        config.iterations,
        num_envs,
        config.rollout_steps,
    )?;
    wedge_algo::validate_resident_eval_steps("dreamer", eval_steps)?;
    validation::check_usize("resident.dreamer.rssm.hidden", config.rssm.hidden, 8, 1024)?;
    validation::check_usize("resident.dreamer.rssm.groups", config.rssm.groups, 1, 128)?;
    validation::check_usize("resident.dreamer.rssm.classes", config.rssm.classes, 2, 128)?;
    validation::check_usize(
        "resident.dreamer.rssm.feature",
        config.rssm.feature,
        8,
        1024,
    )?;
    validation::check_f64(
        "resident.dreamer.rssm.free_bits",
        config.rssm.free_bits,
        0.0,
        100.0,
    )?;
    validation::check_f64(
        "resident.dreamer.rssm.kl_balance",
        config.rssm.kl_balance,
        0.0,
        1.0,
    )?;
    validation::check_f64(
        "resident.dreamer.rssm.kl_scale",
        config.rssm.kl_scale,
        0.0,
        10.0,
    )?;
    validation::check_f32("resident.dreamer.rssm.unimix", config.rssm.unimix, 0.0, 1.0)?;
    // This tier reuses the CPU DISCRETE imagination (`behaviour_losses`), whose reward
    // decode is a single scalar column, so a two-hot reward head is refused by name here.
    config
        .rssm
        .require_scalar_reward_head("resident.dreamer (discrete, GPU tier)")?;
    validation::check_usize("resident.dreamer.batch_size", config.batch_size, 1, 1024)?;
    validation::check_usize("resident.dreamer.window", config.window, 1, 2048)?;
    validation::check_usize("resident.dreamer.warmup", config.warmup, 0, 2048)?;
    if validate_training_replay {
        validation::check_overshoot_warmup("resident.dreamer", config.warmup, config.window)?;
    }
    validation::check_f64("resident.dreamer.wm_lr", config.wm_lr, 1.0e-5, 1.0e-2)?;
    validation::check_f64(
        "resident.dreamer.overshoot_scale",
        config.overshoot_scale,
        0.0,
        10.0,
    )?;
    validation::check_f64(
        "resident.dreamer.continue_scale",
        config.continue_scale,
        0.0,
        10.0,
    )?;
    config.dreamer.validate()?;
    // Training only: evaluation never reads the entropy coefficient, so a checkpoint whose saved
    // run config carries a ramp stays evaluable.
    if validate_training_replay {
        config
            .dreamer
            .require_constant_entropy("resident.dreamer (discrete, GPU tier)")?;
    }
    validation::check_usize(
        "resident.dreamer.eval_every",
        config.eval_every,
        0,
        1_000_000,
    )?;
    wedge_algo::validate_resident_update_count(
        "dreamer",
        "wm_steps_per_round",
        config.wm_steps_per_round,
        500,
        config.update,
    )?;
    wedge_algo::validate_resident_update_count(
        "dreamer",
        "ac_steps_per_round",
        config.ac_steps_per_round,
        500,
        config.update,
    )?;
    let cap = if validate_training_replay {
        wedge_algo::validate_resident_replay(
            "dreamer",
            config.replay_cap,
            num_envs,
            config.batch_size,
            ReplayCapacityPolicy::FloorToLaneMultiple,
        )?
    } else {
        0
    };
    let latent = wedge_algo::checked_resident_product(
        "dreamer",
        "rssm.groups × rssm.classes",
        config.rssm.groups,
        config.rssm.classes,
    )?;
    let state_dim = wedge_algo::checked_resident_sum(
        "dreamer",
        "rssm.hidden + latent",
        config.rssm.hidden,
        latent,
    )?;
    let window_width = wedge_algo::checked_resident_sum("dreamer", "window + 1", config.window, 1)?;
    wedge_algo::checked_resident_product(
        "dreamer",
        "batch_size × window",
        config.batch_size,
        window_width,
    )?;
    wedge_algo::checked_resident_product(
        "dreamer",
        "num_envs × rssm.hidden",
        num_envs,
        config.rssm.hidden,
    )?;
    wedge_algo::checked_resident_product(
        "dreamer",
        "batch_size × latent",
        config.batch_size,
        latent,
    )?;
    wedge_algo::checked_resident_product(
        "dreamer",
        "eval_steps × eval_num_envs",
        eval_steps,
        num_envs.min(RESIDENT_EVAL_LANES),
    )?;
    if validate_training_replay {
        wedge_algo::checked_resident_product(
            "dreamer",
            "replay_cap × observation_dim",
            cap,
            Env::OBS_DIM,
        )?;
    }
    wedge_algo::validate_resident_discrete_shape(
        "dreamer",
        state_dim,
        config.rssm.hidden,
        Env::N_ACTIONS,
    )?;
    Ok(cap)
}
