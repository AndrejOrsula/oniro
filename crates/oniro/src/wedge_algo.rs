//! GPU-resident trainer dispatch. Each algorithm's `Algo` implementation stays with its CPU
//! trainer; its `Gpu` arm calls the matching function here.
//!
//! Registry dispatch also compiles without `wedge`; GPU runs then return an error asking to rebuild
//! with `--features wedge`. Config mappers and trainers compile only with that feature.
//!
//! Pixel and continuous environment selectors use the typed tables in `crate::wedge::exec`. Add a
//! table row for each resident environment.

#[cfg(feature = "wedge")]
use crate::wedge::ResidentRun;
use std::path::Path;

use crate::registry::{Algo, BrowserCaps, Caps, DISCRETE, EnvKind, Normalizes, TrainOutcome};
use crate::{RunConfig, Tier};

#[cfg(all(test, feature = "wedge"))]
#[path = "wedge_algo/browser_recipe_tests.rs"]
mod browser_recipe_tests;
#[cfg(feature = "wedge")]
#[path = "wedge_algo/config.rs"]
mod config;
#[cfg(all(test, feature = "wedge"))]
mod tests;
mod validation;

#[cfg(feature = "wedge")]
pub(crate) use validation::ReplayCapacityPolicy;
// By name: the child `validation` module shadows `crate::validation` here.
#[cfg(feature = "wedge")]
use crate::validation::check_usize;
#[cfg(all(test, feature = "wedge"))]
pub(crate) use validation::lane_rounded_capacity;
pub(crate) use validation::validate_root_resident_config;
#[cfg(feature = "wedge")]
pub(crate) use validation::{
    MAX_RESIDENT_EVAL_EPISODES, RESIDENT_EVAL_LANES, validate_resident_eval_steps,
};
#[cfg(not(feature = "wedge"))]
#[expect(
    unused_imports,
    reason = "retain the crate-visible resident validation paths without the optional trainer"
)]
pub(crate) use validation::{MAX_RESIDENT_EVAL_EPISODES, validate_resident_eval_steps};
#[cfg(feature = "wedge")]
use validation::{MAX_RESIDENT_NUM_ENVS, resident_invalid};
#[cfg(feature = "wedge")]
pub(crate) use validation::{
    checked_resident_product, checked_resident_sum, validate_resident_continuous_shape,
    validate_resident_discrete_shape, validate_resident_plan_budget, validate_resident_replay,
    validate_resident_replay_capacity, validate_resident_schedule, validate_resident_update_count,
    validate_resident_window_capacity,
};

#[cfg(feature = "wedge")]
use crate::ppo::PpoConfig;
use crate::registry;
use crate::run_metadata::WriteDirectory;
#[cfg(feature = "wedge")]
use crate::sac_continuous::SacConfig;
#[cfg(feature = "wedge")]
use crate::toolkit::smoothness;
/// The two typed resident env tables this module dispatches through. The discrete tier's table is
/// reached inside `crate::wedge` itself, by the families whose discrete entry points take no env
/// argument.
#[cfg(feature = "wedge")]
use crate::wedge::exec;
#[cfg(feature = "wedge")]
use crate::wedge::{
    DqnConfig, DreamerResidentConfig, OptimizerStepCounts, ResidentConfig, TdMpc2ResidentConfig,
    TdMpc2ResidentContinuousConfig,
};
#[cfg(feature = "wedge")]
use crate::{ppo, sac_continuous, wedge};

#[cfg(not(feature = "wedge"))]
#[must_use]
fn wedge_needs_feature(algo: &str) -> crate::OniroError {
    crate::OniroError::InvalidConfig(format!(
        "algo {algo:?} is a GPU-resident wedge trainer and needs the \"wedge\" cargo feature, \
         which this build does not include"
    ))
}

// ---- The `dqn` FAMILY (`impl Algo`). DQN is GPU-resident-only (no CPU trainer): it supports the
// single `(Discrete, Gpu)` combination, is not browser-buildable (no `step_trainer`), and lives
// here (rather than a `dqn.rs`) because its ONLY trainer is the resident wedge one. Its train/eval
// dispatch onto the extracted resident fns below.
pub(crate) struct DqnAlgo;
impl Algo for DqnAlgo {
    fn name(&self) -> &'static str {
        "dqn"
    }
    fn caps(&self) -> Caps {
        Caps {
            supports: &[(DISCRETE, Tier::Gpu)],
            // GPU-resident discrete conv (`dqn_train_resident_discrete` -> the pixel trainer).
            pixel_supports: &[(DISCRETE, Tier::Gpu)],
            // GPU-resident: nothing this family collects ever touches the host lane substrate.
            normalizes: Normalizes::No(
                "it is GPU-resident, and observation normalization runs only on the CPU tier",
            ),
            // Managed state runs measure their ε-greedy collection actions per evaluation
            // interval; pixel runs are refused by the shared pixel rule.
            measures: &[(DISCRETE, Tier::Gpu)],
        }
    }
    fn browser_caps(&self) -> BrowserCaps {
        BrowserCaps {
            // No CPU browser stepper (the family has no CPU trainer at all) — but the discrete
            // resident DQN has a parity-locked async browser variant on the resident CartPole.
            cpu_spaces: &[],
            cpu_default_iterations: 0,
            cpu_default_num_envs: 0,
            cpu_max_num_envs: 0,
            resident_default_iterations: 200,
            resident_cells: &[("cartpole", 256)],
            cpu_recipes: &[],
            // The resident trainer's learning rate, and its full replay ring at every lane count
            // that divides it (the `[dqn]` default scales the ring with the lanes).
            resident_recipes: &[(
                "cartpole",
                "[train]\nlearning_rate = 0.001\n\n[dqn]\nreplay_cap = 65536\n",
            )],
        }
    }
    fn resident_browser_phase_timing_supported(&self, env: &str) -> bool {
        env == "cartpole"
    }
    // The family's `[dqn]` section. Registered here — NOT behind `wedge` — so `config_schemas()`
    // describes the section on any registry build; only running the family needs the feature.
    fn config_schema(&self) -> Vec<(&'static str, serde_json::Value)> {
        vec![("dqn", crate::DqnSection::json_schema())]
    }
    fn config_section_for(&self, kind: EnvKind) -> Option<&'static str> {
        match kind {
            EnvKind::Discrete => Some("dqn"),
            EnvKind::Continuous => None,
        }
    }
    fn train(
        &self,
        config: &RunConfig,
        ckpt_dir: &WriteDirectory,
        resume: Option<&Path>,
    ) -> crate::Result<TrainOutcome> {
        match registry::resolved_cell(config, &self.caps()) {
            (EnvKind::Discrete, Tier::Gpu) => dqn_train_resident_discrete(config, ckpt_dir, resume),
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"dqn\"".into(),
            )),
        }
    }
    fn eval(
        &self,
        config: &RunConfig,
        ckpt_dir: &Path,
        episodes: usize,
        measurement_events: Option<&mut Vec<crate::MetricEvent>>,
    ) -> crate::Result<Vec<f32>> {
        match registry::resolved_cell(config, &self.caps()) {
            (EnvKind::Discrete, Tier::Gpu) => {
                dqn_eval_resident_discrete(config, ckpt_dir, episodes, measurement_events)
            }
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"dqn\"".into(),
            )),
        }
    }
}

// ---- GPU-resident (wedge) trainer dispatch. Each family's `Gpu` arm (co-located with its CPU
// trainer's single `impl Algo`) calls its `<family>_{train,eval}_resident_<space>` fn here; those
// supply only the family's own config mapper and trainer/evaluator as a `wedge`-only closure, and
// `resident_train` / `resident_eval` own the managed wrapper around it: root validation, the
// measurement sink, the provenance-bound eval horizon, the outcome shape and, without the
// `wedge` feature, the friendly `wedge_needs_feature(...)` refusal.

/// The managed train adapter every resident family shares. After root validation, `run` trains
/// with the managed opt-in sink (one `action.smoothness` event per iteration, `None` unless
/// `[smoothing] measure`) and returns its curve as `wedge_outcome` shapes it; the measured
/// interval events are then placed among the curve's.
fn resident_train(
    config: &RunConfig,
    family: &str,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
    #[cfg(feature = "wedge")] run: impl FnOnce(
        &WriteDirectory,
        Option<&Path>,
        Option<&mut Vec<crate::MetricEvent>>,
    ) -> crate::Result<TrainOutcome>,
) -> crate::Result<TrainOutcome> {
    validate_root_resident_config(config, None)?;
    #[cfg(feature = "wedge")]
    {
        let _ = family;
        let mut measured = Vec::new();
        let outcome = run(
            ckpt_dir,
            resume,
            config.smoothing.measure.then_some(&mut measured),
        )?;
        Ok(measured_outcome(outcome, measured))
    }
    #[cfg(not(feature = "wedge"))]
    {
        let _ = (ckpt_dir, resume);
        Err(wedge_needs_feature(family))
    }
}

/// The managed eval adapter every resident family shares. After root validation, `eval` runs the
/// family's evaluator from the checkpoint directory over the provenance-bound horizon, and its
/// lane-major stream (with any measured records) is reduced to the requested episodes by
/// `exact_resident_eval_returns`.
fn resident_eval(
    config: &RunConfig,
    family: &str,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
    #[cfg(feature = "wedge")] eval: impl FnOnce(
        &Path,
        usize,
        Option<&mut Vec<crate::MetricEvent>>,
    ) -> crate::Result<Vec<f32>>,
) -> crate::Result<Vec<f32>> {
    validate_root_resident_config(config, Some(episodes))?;
    #[cfg(feature = "wedge")]
    {
        let _ = family;
        let mut measurement_events = measurement_events;
        let eval_steps = validation::resident_managed_eval_steps(config, episodes)?;
        let returns = eval(ckpt_dir, eval_steps, measurement_events.as_deref_mut())?;
        validation::exact_resident_eval_returns(
            &config.train.algo,
            episodes,
            returns,
            measurement_events,
        )
    }
    #[cfg(not(feature = "wedge"))]
    {
        let _ = (ckpt_dir, episodes, measurement_events);
        Err(wedge_needs_feature(family))
    }
}

// reinforce_resident + dqn_resident share the eval (both checkpoint a PolicyNet, or a PixelNet
// under `[train] pixel`). The pixel flag selects the conv variant inside each.

/// The GPU-resident REINFORCE train body.
pub(crate) fn reinforce_train_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "reinforce",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = config::resident_config(config);
            // The pixel row has no tap and refuses the sink; validation already refuses pixel
            // measurement.
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = if config.train.pixel.is_some() {
                (exec::resident_pixel_env(&config.train.env)?.reinforce_run)(
                    &cfg,
                    Some(ckpt_dir),
                    resume,
                    sink,
                )?
            } else {
                wedge::run_reinforce_resident_admitted(&cfg, Some(ckpt_dir), resume, sink)?
            };
            // Both resident REINFORCE paths push one curve point per iteration.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, 1))
        },
    )
}

/// The GPU-resident REINFORCE eval body.
pub(crate) fn reinforce_eval_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "reinforce",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| policy_eval(config, ckpt_dir, episodes, eval_steps, events),
    )
}

/// The GPU-resident (discrete) PPO train body.
pub(crate) fn ppo_train_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "ppo",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = ppo::ppo_config(config);
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = wedge::run_ppo_resident_admitted(
                &cfg,
                config.run.num_envs,
                Some(ckpt_dir),
                resume,
                sink,
            )?;
            // Resident PPO pushes the collection mean once per iteration.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, 1))
        },
    )
}

/// The GPU-resident (discrete) PPO eval body.
pub(crate) fn ppo_eval_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "ppo",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| {
            wedge::eval_ppo_resident_admitted(
                &ppo::ppo_config(config),
                &ckpt_dir.join("policy.safetensors"),
                eval_steps,
                events,
            )
        },
    )
}

/// The GPU-resident CONTINUOUS PPO train body.
pub(crate) fn ppo_train_resident_continuous(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "ppo",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = ppo::ppo_config(config);
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = (exec::resident_continuous_env(&config.train.env)?.ppo_run)(
                &cfg,
                config.run.num_envs,
                Some(ckpt_dir),
                resume,
                sink,
            )?;
            // Resident continuous PPO pushes the collection mean once per iteration.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, 1))
        },
    )
}

/// The GPU-resident CONTINUOUS PPO eval body.
pub(crate) fn ppo_eval_resident_continuous(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "ppo",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| {
            let cfg = ppo::ppo_config(config);
            (exec::resident_continuous_env(&config.train.env)?.ppo_eval)(
                &cfg,
                &ckpt_dir.join("policy.safetensors"),
                eval_steps,
                events,
            )
        },
    )
}

/// The GPU-resident (discrete) SAC train body.
pub(crate) fn sac_train_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "sac",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = sac_continuous::sac_config(config);
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = wedge::run_sac_resident_admitted(
                &cfg,
                config.run.num_envs,
                Some(ckpt_dir),
                resume,
                sink,
            )?;
            // Resident SAC returns an EVAL curve — one point per `[sac] eval_every` iterations.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, cfg.eval_every))
        },
    )
}

/// The GPU-resident (discrete) SAC eval body.
pub(crate) fn sac_eval_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "sac",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| {
            wedge::eval_sac_resident_admitted(
                &sac_continuous::sac_config(config),
                &ckpt_dir.join("policy.safetensors"),
                eval_steps,
                events,
            )
        },
    )
}

/// The GPU-resident CONTINUOUS SAC train body.
pub(crate) fn sac_train_resident_continuous(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "sac",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = sac_continuous::sac_config(config);
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = (exec::resident_continuous_env(&config.train.env)?.sac_run)(
                &cfg,
                config.run.num_envs,
                Some(ckpt_dir),
                resume,
                sink,
            )?;
            // Resident continuous SAC returns an EVAL curve — one point per `[sac] eval_every`.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, cfg.eval_every))
        },
    )
}

/// The GPU-resident CONTINUOUS SAC eval body.
pub(crate) fn sac_eval_resident_continuous(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "sac",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| {
            let cfg = sac_continuous::sac_config(config);
            (exec::resident_continuous_env(&config.train.env)?.sac_eval)(
                &cfg,
                &ckpt_dir.join("policy.safetensors"),
                eval_steps,
                events,
            )
        },
    )
}

/// The GPU-resident DQN train body.
pub(crate) fn dqn_train_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "dqn",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = config::dqn_config(config)?;
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = if config.train.pixel.is_some() {
                (exec::resident_pixel_env(&config.train.env)?.dqn_run)(
                    &cfg,
                    Some(ckpt_dir),
                    resume,
                    sink,
                )?
            } else {
                wedge::run_dqn_resident_admitted(&cfg, Some(ckpt_dir), resume, sink)?
            };
            // Both resident DQN paths return an EVAL curve — one point per `eval_every` iterations.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, cfg.eval_every))
        },
    )
}

/// The GPU-resident DQN eval body.
pub(crate) fn dqn_eval_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "dqn",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| policy_eval(config, ckpt_dir, episodes, eval_steps, events),
    )
}

/// The GPU-resident (discrete) TD-MPC2 train body.
pub(crate) fn tdmpc2_train_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "tdmpc2",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = config::tdmpc2_resident_config(config)?;
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = wedge::run_tdmpc2_resident_admitted(
                &cfg,
                cfg.num_envs,
                Some(ckpt_dir),
                resume,
                sink,
            )?;
            // Resident TD-MPC2 returns an EVAL curve — one point per `[tdmpc2] eval_every`
            // iterations.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, cfg.eval_every))
        },
    )
}

/// The GPU-resident (discrete) TD-MPC2 eval body.
pub(crate) fn tdmpc2_eval_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "tdmpc2",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| {
            wedge::eval_tdmpc2_resident_admitted(
                &config::tdmpc2_resident_config(config)?,
                &ckpt_dir.join("policy.safetensors"),
                eval_steps,
                events,
            )
        },
    )
}

/// The GPU-resident CONTINUOUS TD-MPC2 train body.
pub(crate) fn tdmpc2_train_resident_continuous(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "tdmpc2",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = config::tdmpc2_resident_continuous_config(config)?;
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = (exec::resident_continuous_env(&config.train.env)?.tdmpc2_run)(
                &cfg,
                cfg.num_envs,
                Some(ckpt_dir),
                resume,
                sink,
            )?;
            // Resident continuous TD-MPC2 returns an EVAL curve — one point per `eval_every`
            // iterations.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, cfg.eval_every))
        },
    )
}

/// The GPU-resident CONTINUOUS TD-MPC2 eval body.
pub(crate) fn tdmpc2_eval_resident_continuous(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "tdmpc2",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| {
            let cfg = config::tdmpc2_resident_continuous_config(config)?;
            // This family's eval takes the checkpoint DIRECTORY, not a `policy.safetensors` path.
            (exec::resident_continuous_env(&config.train.env)?.tdmpc2_eval)(
                &cfg, ckpt_dir, eval_steps, events,
            )
        },
    )
}

/// The GPU-resident Dreamer train body.
pub(crate) fn dreamer_train_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "dreamer",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = config::dreamer_resident_config(config)?;
            let ResidentRun {
                curve,
                checkpoints: saved,
            } = wedge::run_dreamer_resident_admitted(
                &cfg,
                cfg.num_envs,
                Some(ckpt_dir),
                resume,
                sink,
            )?;
            // Resident Dreamer returns an EVAL curve — one point per `eval_every` iterations.
            Ok(wedge_outcome(&curve, saved, cfg.iterations, cfg.eval_every))
        },
    )
}

/// The GPU-resident Dreamer eval body.
pub(crate) fn dreamer_eval_resident_discrete(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "dreamer",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| {
            wedge::eval_dreamer_resident_admitted(
                &config::dreamer_resident_config(config)?,
                &ckpt_dir.join("policy.safetensors"),
                eval_steps,
                events,
            )
        },
    )
}

/// The GPU-resident CONTINUOUS Dreamer train body — the continuous sibling of
/// [`dreamer_train_resident_discrete`], picking the `ResidentContinuousEnv` by env name.
pub(crate) fn dreamer_train_resident_continuous(
    config: &RunConfig,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
) -> crate::Result<TrainOutcome> {
    resident_train(
        config,
        "dreamer",
        ckpt_dir,
        resume,
        #[cfg(feature = "wedge")]
        |ckpt_dir, resume, sink| {
            let cfg = config::dreamer_resident_config(config)?;
            let (curve, saved, optimizer_steps) =
                (exec::resident_continuous_env(&config.train.env)?.dreamer_run)(
                    &cfg,
                    cfg.num_envs,
                    Some(ckpt_dir),
                    resume,
                    sink,
                )?;
            // Resident continuous Dreamer returns an EVAL curve — one point per `eval_every`
            // iterations.
            with_optimizer_counts(
                wedge_outcome(&curve, saved, cfg.iterations, cfg.eval_every),
                &optimizer_steps,
            )
        },
    )
}

/// The GPU-resident CONTINUOUS Dreamer eval body.
pub(crate) fn dreamer_eval_resident_continuous(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    resident_eval(
        config,
        "dreamer",
        ckpt_dir,
        episodes,
        measurement_events,
        #[cfg(feature = "wedge")]
        |ckpt_dir, eval_steps, events| {
            let cfg = config::dreamer_resident_config(config)?;
            (exec::resident_continuous_env(&config.train.env)?.dreamer_eval)(
                &cfg,
                &ckpt_dir.join("policy.safetensors"),
                eval_steps,
                events,
            )
        },
    )
}

/// One resident family's training config for the GPU-resident browser page, as
/// [`resident_browser_config`] maps it.
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-recipes`).
#[cfg(feature = "wedge")]
#[doc(hidden)]
#[derive(Debug)]
#[non_exhaustive]
pub enum ResidentBrowserConfig {
    Reinforce(Box<ResidentConfig>),
    Ppo(Box<PpoConfig>),
    Sac(Box<SacConfig>),
    Dqn(Box<DqnConfig>),
    TdMpc2(Box<TdMpc2ResidentConfig>),
    TdMpc2Continuous(Box<TdMpc2ResidentContinuousConfig>),
    Dreamer(Box<DreamerResidentConfig>),
}

/// Map `config` onto its resident family's config through the mappers native resident training
/// uses, so a browser recipe ([`crate::browser_recipe`]) and a native resident run share one
/// config surface. The family comes from `[train] algo` and the env's action space.
///
/// # Errors
///
/// [`crate::OniroError::InvalidConfig`] for an `(algo, env)` pair outside the resident browser
/// families' action spaces.
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-recipes`).
#[cfg(feature = "wedge")]
#[doc(hidden)]
pub fn resident_browser_config(config: &RunConfig) -> crate::Result<ResidentBrowserConfig> {
    use ResidentBrowserConfig as Mapped;
    check_usize(
        "run.num_envs",
        config.run.num_envs,
        1,
        MAX_RESIDENT_NUM_ENVS,
    )?;
    let family = registry::find_algo(&config.train.algo).map(Algo::name);
    let kind = registry::env_spec(&config.train.env).map(|spec| spec.kind);
    Ok(match (family, kind) {
        (Some("reinforce"), Some(EnvKind::Discrete)) => {
            Mapped::Reinforce(Box::new(config::resident_config(config)))
        }
        (Some("ppo"), Some(_)) => Mapped::Ppo(Box::new(ppo::ppo_config(config))),
        (Some("sac"), Some(_)) => Mapped::Sac(Box::new(sac_continuous::sac_config(config))),
        (Some("dqn"), Some(EnvKind::Discrete)) => {
            Mapped::Dqn(Box::new(config::dqn_config(config)?))
        }
        (Some("tdmpc2"), Some(EnvKind::Discrete)) => {
            Mapped::TdMpc2(Box::new(config::tdmpc2_resident_config(config)?))
        }
        (Some("tdmpc2"), Some(EnvKind::Continuous)) => {
            Mapped::TdMpc2Continuous(Box::new(config::tdmpc2_resident_continuous_config(config)?))
        }
        (Some("dreamer"), Some(EnvKind::Discrete)) => {
            Mapped::Dreamer(Box::new(config::dreamer_resident_config(config)?))
        }
        _ => {
            return Err(crate::OniroError::InvalidConfig(format!(
                "no resident browser config maps algorithm {:?} with environment {:?}",
                config.train.algo, config.train.env
            )));
        }
    })
}

/// Return the training iteration for each learning-curve point.
///
/// REINFORCE, PPO and reinforce-pixel emit one point per iteration. DQN, SAC, TD-MPC2, Dreamer and
/// dqn-pixel emit points when `iteration % eval_every == 0 || iteration + 1 == iterations`. For
/// 100 iterations with `eval_every = 10`, points correspond to iterations 0, 10, …, 90, 99.
/// `run.rs` uses these iterations as metric `step` values. If the rebuilt schedule length differs
/// from the curve (for example, after an early stop), use curve indices instead of inventing steps.
#[cfg(feature = "wedge")]
#[must_use]
fn curve_iterations(points: usize, iterations: usize, eval_every: usize) -> Vec<u64> {
    let scheduled: Vec<u64> = if eval_every == 0 {
        Vec::new() // the trainers' guard is `eval_every > 0 && …`, so no point is ever pushed
    } else {
        (0..iterations)
            .filter(|it| it % eval_every == 0 || it + 1 == iterations)
            .map(|it| it as u64)
            .collect()
    };
    if scheduled.len() == points {
        scheduled
    } else {
        (0..points as u64).collect()
    }
}

/// Turn a wedge trainer's learning curve into the uniform [`TrainOutcome`]. `iterations` /
/// `eval_every` are the trainer's own, and describe WHEN each point was measured — see
/// [`curve_iterations`]; a per-iteration curve passes `eval_every = 1`.
#[cfg(feature = "wedge")]
#[must_use]
fn wedge_outcome(
    curve: &[f32],
    saved: Vec<String>,
    iterations: usize,
    eval_every: usize,
) -> TrainOutcome {
    let steps = curve_iterations(curve.len(), iterations, eval_every);
    let events = curve
        .iter()
        .zip(&steps)
        .map(|(&v, &step)| {
            crate::MetricEvent::new(step, "train", "resident.update")
                .with_value("return", f64::from(v))
        })
        .collect();
    let final_metric = f64::from(curve.last().copied().unwrap_or(0.0));
    TrainOutcome {
        events,
        checkpoints: saved,
        final_metric,
    }
}

/// Add a resident run's cumulative optimizer-step counts to its `resident.update` events as additive
/// values; each event keeps its name, phase, step and `return` value.
#[cfg(feature = "wedge")]
fn with_optimizer_counts(
    mut outcome: TrainOutcome,
    counts: &[OptimizerStepCounts],
) -> crate::Result<TrainOutcome> {
    for event in &mut outcome.events {
        let count = usize::try_from(event.step())
            .ok()
            .and_then(|step| counts.get(step))
            .ok_or_else(|| {
                crate::OniroError::Component(format!(
                    "resident run has no optimizer counts for iteration {}",
                    event.step()
                ))
            })?;
        *event = event
            .clone()
            .with_value("world_model_optimizer_steps", count.world_model as f64)
            .with_value("actor_optimizer_steps", count.actor as f64)
            .with_value("critic_optimizer_steps", count.critic as f64);
    }
    Ok(outcome)
}

/// Place a managed run's interval events after the resident family events of the same step.
#[cfg(feature = "wedge")]
#[must_use]
fn measured_outcome(mut outcome: TrainOutcome, measured: Vec<crate::MetricEvent>) -> TrainOutcome {
    outcome.events = smoothness::merge_interval_events(outcome.events, measured);
    outcome
}

/// Greedy eval shared by resident REINFORCE and DQN over the managed `eval_steps` horizon. Enough
/// fresh lanes are launched to guarantee at least one return per requested episode even when no
/// lane terminates. The pixel flag selects the conv net. The sink reaches the state evaluator's
/// action tap; pixel evaluation has none.
#[cfg(feature = "wedge")]
fn policy_eval(
    config: &RunConfig,
    ckpt_dir: &Path,
    episodes: usize,
    eval_steps: usize,
    events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    let mut cfg = config::resident_config(config);
    cfg.num_envs = cfg.num_envs.max(episodes);
    let ckpt = ckpt_dir.join("policy.safetensors");
    if config.train.pixel.is_some() {
        // The pixel tier has ONE evaluator for both `reinforce` and `dqn` — see
        // `exec::ResidentPixelEnvEntry::eval`.
        (exec::resident_pixel_env(&config.train.env)?.eval)(&cfg, &ckpt, eval_steps, events)
    } else {
        wedge::eval_resident_admitted(&cfg, &ckpt, eval_steps, events)
    }
}
