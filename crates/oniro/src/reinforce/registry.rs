//! REINFORCE algorithm mapping and registry entry.

use std::path::Path;

use crate::MetricEvent;
use crate::driver::StepTrainer;

use super::trainer::ReinforceConfig;
use super::{managed, reinforce_step_trainer};
use crate::algo_env::EnvSelected;
use crate::registry::{
    Algo, BrowserCaps, CONTINUOUS, Caps, DISCRETE, EnvKind, Normalizes, TrainOutcome,
};
use crate::run_metadata::WriteDirectory;
use crate::{RunConfig, Tier, algo_env, registry, reinforce_continuous, validation, wedge_algo};

/// Map the `[run]`/`[train]` sections onto REINFORCE's typed config. The number of
/// training iterations is `run.steps`. Single source of truth shared by training
/// and evaluation.
#[must_use]
const fn reinforce_config(config: &RunConfig) -> ReinforceConfig {
    ReinforceConfig {
        seed: config.run.seed,
        iterations: config.run.steps as usize,
        episodes_per_update: config.train.episodes_per_update,
        max_episode_steps: config.train.max_episode_steps,
        hidden: config.train.hidden,
        learning_rate: config.train.learning_rate,
        gamma: config.train.gamma,
    }
}

pub(crate) struct ReinforceAlgo;
impl Algo for ReinforceAlgo {
    fn name(&self) -> &'static str {
        "reinforce"
    }
    fn caps(&self) -> Caps {
        // The reinforce FAMILY: CPU discrete + CPU continuous, plus the GPU-resident discrete wedge.
        // Pixel obs are GPU-only here (the conv variant lives in the resident trainer —
        // `reinforce_train_resident_discrete` -> pixel trainer; the CPU path has no encoder).
        Caps {
            supports: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
            ],
            pixel_supports: &[(DISCRETE, Tier::Gpu)],
            // `num_envs > 1` collects from the persistent lane pool; `num_envs == 1` is the
            // single-env episodic loop, which has no lane set to hang statistics on.
            normalizes: Normalizes::Vectorized,
            // Managed collection measures executed actions on both CPU faces and the resident
            // discrete trainer.
            measures: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
            ],
        }
    }
    fn config_schema(&self) -> Vec<(&'static str, serde_json::Value)> {
        vec![(
            "reinforce_continuous",
            crate::ReinforceContinuousSection::json_schema(),
        )]
    }
    fn config_section_for(&self, kind: EnvKind) -> Option<&'static str> {
        match kind {
            EnvKind::Discrete => None,
            EnvKind::Continuous => Some("reinforce_continuous"),
        }
    }

    fn train(
        &self,
        config: &RunConfig,
        write_directory: &WriteDirectory,
        resume: Option<&Path>,
    ) -> crate::Result<TrainOutcome> {
        validation::validate_num_envs(config.run.num_envs)?;
        match registry::resolved_cell(config, &self.caps()) {
            // The CLI path collects from the GYMNASIUM vector stack whenever it collects from a
            // lane pool at all (`num_envs > 1`); the single-env loop below the fold is unchanged.
            // With both normalize flags off the stack is a bare `SyncVectorEnv`, pinned
            // bit-identical to the native backend by `tests/lanes_conformance.rs`.
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = algo_env::discrete_make_env(config)?;
                algo_env::with_discrete_lanes(config, |lanes| {
                    managed::run_reinforce_from(
                        &reinforce_config(config),
                        &make_env,
                        Some(lanes),
                        write_directory,
                        resume,
                        config.run.num_envs,
                        config.smoothing.measure,
                    )
                })
                .map(TrainOutcome::from)
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = algo_env::continuous_make_env(config)?;
                algo_env::with_continuous_lanes(config, |lanes| {
                    reinforce_continuous::run_reinforce_continuous_from(
                        &reinforce_continuous::reinforce_continuous_config(config),
                        &make_env,
                        Some(lanes),
                        write_directory,
                        resume,
                        config.run.num_envs,
                        config.smoothing.measure,
                    )
                })
                .map(TrainOutcome::from)
            }
            (EnvKind::Discrete, Tier::Gpu) => {
                wedge_algo::reinforce_train_resident_discrete(config, write_directory, resume)
            }
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"reinforce\"".into(),
            )),
        }
    }
    fn eval(
        &self,
        config: &RunConfig,
        ckpt_dir: &Path,
        episodes: usize,
        measurement_events: Option<&mut Vec<MetricEvent>>,
    ) -> crate::Result<Vec<f32>> {
        validation::validate_episode_count(episodes)?;
        match registry::resolved_cell(config, &self.caps()) {
            // Eval envs carry the FROZEN observation transform (identity for a non-normalizing
            // run); rewards are never transformed at eval.
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = algo_env::discrete_eval_env(config, ckpt_dir)?;
                managed::eval_reinforce_admitted(
                    &reinforce_config(config),
                    &make_env,
                    &ckpt_dir.join("policy.safetensors"),
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = algo_env::continuous_eval_env(config, ckpt_dir)?;
                reinforce_continuous::eval_reinforce_continuous_admitted(
                    &reinforce_continuous::reinforce_continuous_config(config),
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Discrete, Tier::Gpu) => wedge_algo::reinforce_eval_resident_discrete(
                config,
                ckpt_dir,
                episodes,
                measurement_events,
            ),
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"reinforce\"".into(),
            )),
        }
    }
    fn browser_caps(&self) -> BrowserCaps {
        BrowserCaps {
            // Only the DISCRETE reinforce path has a browser stepper (see `step_trainer` below).
            cpu_spaces: &[DISCRETE],
            cpu_default_iterations: 200,
            // One lane keeps the shipped default as a single-env run; a wider pick trains the
            // managed vectorized run of the same config.
            cpu_default_num_envs: 1,
            // Validation needs one episode per lane, so lanes stop at the default episode count.
            cpu_max_num_envs: crate::TrainSection::DEFAULT_EPISODES_PER_UPDATE,
            resident_default_iterations: 200,
            // The discrete resident REINFORCE browser trainer is CartPole-only; large-N
            // on-device collection is the resident tier's point, hence the wide default fleet.
            resident_cells: &[("cartpole", 256)],
            cpu_recipes: &[],
            resident_recipes: &[],
        }
    }
    fn step_trainer(&self, config: &RunConfig) -> crate::Result<Box<dyn StepTrainer>> {
        Self::step_trainer_with_optional_policy(config, None)
    }
    fn step_trainer_with_policy(
        &self,
        config: &RunConfig,
        policy_weights: &[u8],
    ) -> crate::Result<Box<dyn StepTrainer>> {
        Self::step_trainer_with_optional_policy(config, Some(policy_weights))
    }
}

impl ReinforceAlgo {
    fn step_trainer_with_optional_policy(
        config: &RunConfig,
        policy_weights: Option<&[u8]>,
    ) -> crate::Result<Box<dyn StepTrainer>> {
        validation::validate_num_envs(config.run.num_envs)?;
        let train_config = reinforce_config(config);
        train_config.validate()?;
        algo_env::refuse_browser_normalization(config, "reinforce")?;
        // Only the DISCRETE reinforce path has a browser stepper; a continuous env gets the
        // trait-default "not available in the browser" error rather than a discrete-env-kind
        // mismatch deep inside.
        let spec = registry::env_spec(&config.train.env)
            .expect("environment was resolved during run configuration validation");
        if spec.kind != EnvKind::Discrete {
            return Err(crate::OniroError::InvalidConfig(format!(
                "algorithm \"reinforce\" is not yet available in the browser for a {:?} env",
                spec.kind
            )));
        }
        // Mirror the managed run's setup for `run.num_envs`. Build the env factory ONCE as a
        // owned `Box`: the stepper builds its collection envs from it and keeps it to lazily
        // build the decoupled DISPLAY envs.
        let make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> =
            Box::new(algo_env::discrete_make_env(config)?);
        let trainer = reinforce_step_trainer::ReinforceStepTrainer::try_new_with_policy(
            &train_config,
            make_env,
            config.run.num_envs,
            config.smoothing.measure,
            policy_weights,
        )?;
        Ok(Box::new(trainer))
    }
}
