//! PPO configuration mapping and algorithm registry adapter.

use super::ppo_step_trainer::PpoStepTrainer;
use super::{PpoConfig, PpoRunOptions};
use crate::algo_env::EnvSelected;
use crate::registry::{
    Algo, BrowserCaps, CONTINUOUS, Caps, DISCRETE, EnvKind, Normalizes, PopulationHosting,
    TrainOutcome,
};
use crate::run_metadata::WriteDirectory;
use crate::space::{Continuous, Discrete};
use crate::{
    MetricEvent, RunConfig, StepTrainer, Tier, algo_env, registry, validation, wedge_algo,
};
use std::path::Path;

/// The `[ppo]` keys a managed CPU PPO run accepts as live updates, re-read by
/// [`super::learner::PpoLearner::apply_live`]. A learning-rate update also restarts a `kl_target` adaptation from
/// the new rate.
pub(super) const PPO_LIVE_CONFIG_KEYS: &[&str] = &[
    "ppo.learning_rate",
    "ppo.clip",
    "ppo.entropy_coef",
    "ppo.value_coef",
    "ppo.gae_lambda",
];

/// Map `[run]`/`[train]`/`[ppo]` onto PPO's typed config: `seed` from `[run]`, `iterations` from
/// `run.steps`, `gamma` from `[train]`, the rest from `[ppo]`. Shared by the discrete and
/// continuous PPO algos + the resident PPO wedge (`num_envs` is passed separately from `[run]`).
#[must_use]
pub(crate) fn ppo_config(config: &RunConfig) -> PpoConfig {
    let p = &config.ppo;
    PpoConfig {
        seed: config.run.seed,
        hidden: p.hidden,
        learning_rate: p.learning_rate,
        gamma: config.train.gamma,
        gae_lambda: p.gae_lambda,
        clip: p.clip,
        value_coef: p.value_coef,
        entropy_coef: p.entropy_coef,
        epochs: p.epochs,
        minibatches: p.minibatches,
        rollout_steps: p.rollout_steps,
        iterations: config.run.steps as usize,
        max_episode_steps: p.max_episode_steps,
        eval_every: p.eval_every,
        eval_episodes: p.eval_episodes,
        eval_max_steps: p.eval_max_steps,
        kl_target: p.kl_target,
        lr_schedule: p.lr_schedule(),
        entropy_schedule: p.entropy_schedule(),
        schedule: config.run.schedule_span(),
    }
}

pub(crate) struct PpoAlgo;
impl Algo for PpoAlgo {
    fn name(&self) -> &'static str {
        "ppo"
    }
    fn caps(&self) -> Caps {
        // The ppo FAMILY: CPU + GPU-resident, discrete + continuous.
        Caps {
            supports: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
                (CONTINUOUS, Tier::Gpu),
            ],
            pixel_supports: &[], // no pixel encoder (state-only)
            // The CPU PPO pool runs through `Lanes` at every width, including 1.
            normalizes: Normalizes::Always,
            // Managed collection measures executed actions on CPU and resident surfaces.
            measures: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
                (CONTINUOUS, Tier::Gpu),
            ],
        }
    }
    fn config_schema(&self) -> Vec<(&'static str, serde_json::Value)> {
        vec![("ppo", crate::PpoSection::json_schema())]
    }
    fn config_section_for(&self, _kind: EnvKind) -> Option<&'static str> {
        Some("ppo")
    }
    fn live_config_keys(&self, _kind: EnvKind, tier: Tier) -> &'static [&'static str] {
        match tier {
            Tier::Cpu => PPO_LIVE_CONFIG_KEYS,
            _ => &[],
        }
    }
    fn hosts_population(&self, _kind: EnvKind, tier: Tier) -> PopulationHosting {
        match tier {
            Tier::Cpu => PopulationHosting::Yes,
            _ => PopulationHosting::No,
        }
    }

    fn train(
        &self,
        config: &RunConfig,
        write_directory: &WriteDirectory,
        resume: Option<&Path>,
    ) -> crate::Result<TrainOutcome> {
        validation::validate_num_envs(config.run.num_envs)?;
        let typed_config = ppo_config(config);
        typed_config.validate()?;
        match registry::resolved_cell(config, &self.caps()) {
            // The CLI path collects from the GYMNASIUM vector stack (`discrete_lane_builder` /
            // `continuous_lane_builder`) — the one backend that can carry the `[train] normalize_*`
            // wrappers. With both off, the bare `SyncVectorEnv` matches the native backend and
            // reference per-lane loop (`tests/lanes_conformance.rs`); `tests/ppo_golden.rs` checks
            // training traces. `make_env` remains for the probe and single-env eval episodes.
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = algo_env::discrete_make_env(config)?;
                algo_env::with_discrete_lanes(config, |lanes| {
                    super::run_ppo_generic::<Discrete, _, _>(
                        PpoRunOptions {
                            config: &typed_config,
                            lane_source: Some(lanes),
                            ckpt_dir: write_directory,
                            resume,
                            num_envs: config.run.num_envs,
                            event_metric: "ppo.update",
                            measure: config.smoothing.measure,
                        },
                        &make_env,
                    )
                })
                .map(TrainOutcome::from)
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = algo_env::continuous_make_env(config)?;
                algo_env::with_continuous_lanes(config, |lanes| {
                    super::run_ppo_generic::<Continuous, _, _>(
                        PpoRunOptions {
                            config: &typed_config,
                            lane_source: Some(lanes),
                            ckpt_dir: write_directory,
                            resume,
                            num_envs: config.run.num_envs,
                            event_metric: "ppo_continuous.update",
                            measure: config.smoothing.measure,
                        },
                        &make_env,
                    )
                })
                .map(TrainOutcome::from)
            }
            (EnvKind::Discrete, Tier::Gpu) => {
                wedge_algo::ppo_train_resident_discrete(config, write_directory, resume)
            }
            (EnvKind::Continuous, Tier::Gpu) => {
                wedge_algo::ppo_train_resident_continuous(config, write_directory, resume)
            }
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"ppo\"".into(),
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
        let typed_config = ppo_config(config);
        typed_config.validate()?;
        match registry::resolved_cell(config, &self.caps()) {
            // Eval envs are wrapped in the FROZEN observation transform (the identity for a run
            // that did not normalize), so a normalized checkpoint is evaluated on the scale it was
            // trained on. Rewards are never transformed at eval.
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = algo_env::discrete_eval_env(config, ckpt_dir)?;
                super::eval_ppo_generic::<Discrete, _, _>(
                    &typed_config,
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = algo_env::continuous_eval_env(config, ckpt_dir)?;
                super::eval_ppo_generic::<Continuous, _, _>(
                    &typed_config,
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Discrete, Tier::Gpu) => wedge_algo::ppo_eval_resident_discrete(
                config,
                ckpt_dir,
                episodes,
                measurement_events,
            ),
            (EnvKind::Continuous, Tier::Gpu) => wedge_algo::ppo_eval_resident_continuous(
                config,
                ckpt_dir,
                episodes,
                measurement_events,
            ),
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"ppo\"".into(),
            )),
        }
    }
    fn browser_caps(&self) -> BrowserCaps {
        BrowserCaps {
            // Only the DISCRETE PPO path has a browser stepper (see `step_trainer` below).
            cpu_spaces: &[DISCRETE],
            // With the browser's `[ppo]` preset this solves CartPole and Acrobot in native browser runs.
            cpu_default_iterations: 300,
            cpu_default_num_envs: 4,
            cpu_max_num_envs: validation::MAX_NUM_ENVS,
            resident_default_iterations: 120,
            // Discrete resident PPO is CartPole-only; the continuous resident browser variant is
            // checked against Pendulum only; MountainCarContinuous has no matching browser run,
            // so it is not offered. Both cells declare the 256
            // lanes the picker seeds from the first cell.
            resident_cells: &[("cartpole", 256), ("pendulum", 256)],
            // The library's 3e-4 ends solved on two of ten probed CartPole seeds in the browser
            // budget; 1e-3 ends solved on all ten, and on nine of ten Acrobot seeds.
            cpu_recipes: &[("*", "[ppo]\nlearning_rate = 0.001\n")],
            // Four epochs per rollout over 256 lanes overfit and collapse late; two hold a return
            // near 300, below the solved bar, to the end of the budget on ten probed seeds.
            resident_recipes: &[("cartpole", "[ppo]\nepochs = 2\n")],
        }
    }
    fn resident_browser_phase_timing_supported(&self, env: &str) -> bool {
        env == "cartpole"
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

impl PpoAlgo {
    fn step_trainer_with_optional_policy(
        config: &RunConfig,
        policy_weights: Option<&[u8]>,
    ) -> crate::Result<Box<dyn StepTrainer>> {
        validation::validate_num_envs(config.run.num_envs)?;
        let typed_config = ppo_config(config);
        typed_config.validate()?;
        algo_env::refuse_browser_normalization(config, "ppo")?;
        // Only the DISCRETE PPO path has a browser stepper; a continuous env gets a friendly
        // "not in the browser" error.
        let spec = registry::env_spec(&config.train.env)
            .expect("environment was resolved during run configuration validation");
        if spec.kind != EnvKind::Discrete {
            return Err(crate::OniroError::InvalidConfig(format!(
                "algorithm \"ppo\" is not yet available in the browser for a {:?} env",
                spec.kind
            )));
        }
        // Mirror `ppo_run`'s setup: the same typed config, the same env-generic factory, and
        // `run.num_envs` collection envs. Unlike REINFORCE/SAC the PPO web path is natively
        // vectorised (num_envs > 1 is the intended mode), so pass it straight through.
        // Build the env factory ONCE as a single-owner `Box`: `PpoStepTrainer::try_new_with_policy`
        // builds its N collection envs from it, and the stepper keeps the same factory to lazily
        // build its decoupled DISPLAY envs (mirrors REINFORCE's `step_trainer`).
        let make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> =
            Box::new(algo_env::discrete_make_env(config)?);
        let trainer = PpoStepTrainer::try_new_with_policy(
            &typed_config,
            make_env,
            config.run.num_envs,
            config.smoothing.measure,
            policy_weights,
        )?;
        Ok(Box::new(trainer))
    }
}
