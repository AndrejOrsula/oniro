//! Registry and root-config adapter for the `tdmpc2` family.
//!
//! The discrete and continuous trainers keep their separate execution state and objectives. This
//! module owns only the family-level [`crate::registry::Algo`] projection, the `[run]`/`[train]` /
//! `[tdmpc2]` mapper for the discrete face.

use super::td_mpc2::TdMpc2;
use super::trainer::TdMpc2StepTrainer;
use super::{TdMpc2Config, trainer};
use rand::rngs::StdRng;
use std::path::Path;

use crate::algo_env::EnvSelected;
use crate::driver::{StepTrainer, StepTrainerState};
use crate::registry::{
    Algo, BrowserCaps, CONTINUOUS, Caps, DISCRETE, EnvKind, Normalizes, PopulationHosting,
    TrainOutcome,
};
use crate::run_metadata::WriteDirectory;
use crate::toolkit::backend;
use crate::toolkit::env::{ContinuousEnv, DiscreteEnv};
use crate::toolkit::replay::EpisodicReplayEstimate;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::{RunConfig, Tier, algo_env, registry, tdmpc2_continuous, validation, wedge_algo};

/// Map the `[run]`/`[train]`/`[tdmpc2]` sections onto TD-MPC2's typed config
/// (`run.steps` online rounds; `gamma`/`max_episode_steps` from `[train]`; the rest from
/// `[tdmpc2]`). Shared by training and evaluation so the reconstructed shapes match.
#[must_use]
pub(super) fn tdmpc2_config(config: &RunConfig) -> TdMpc2Config {
    let t = &config.tdmpc2;
    TdMpc2Config {
        seed: config.run.seed,
        rounds: config.run.steps as usize,
        gamma: config.train.gamma,
        max_episode_steps: config.train.max_episode_steps,
        replay_capacity_episodes: t.replay_capacity_episodes,
        // `[train] pixel = Some(n)` trains on 2xn×n rendered CartPole frames through the
        // Conv2d encoder (validate() ensures algo=tdmpc2 + env=cartpole). None = vector.
        pixel: config.train.pixel.map(|n| (2, n, n)),
        latent: t.latent,
        hidden: t.hidden,
        num_q: t.num_q,
        horizon: t.horizon,
        train_horizon: t.train_horizon,
        learning_rate: t.learning_rate,
        batch_size: t.batch_size,
        q_ema_tau: t.q_ema_tau,
        grad_clip: t.grad_clip,
        lr_decay: t.lr_decay,
        length_weighted_replay: t.length_weighted_replay,
        consistency_coef: t.consistency_coef,
        reward_coef: t.reward_coef,
        continue_coef: t.continue_coef,
        value_coef: t.value_coef,
        continue_pos_weight: t.continue_pos_weight,
        prefill_episodes: t.prefill_episodes,
        episodes_per_round: t.episodes_per_round,
        updates_per_round: t.updates_per_round,
        explore_start: t.explore_start,
        explore_end: t.explore_end,
        eval_every: t.eval_every,
        eval_episodes: t.eval_episodes,
        schedule: config.run.schedule_span(),
    }
}

pub(crate) struct Tdmpc2Algo;

impl Algo for Tdmpc2Algo {
    fn name(&self) -> &'static str {
        "tdmpc2"
    }

    fn caps(&self) -> Caps {
        // The tdmpc2 FAMILY: CPU + GPU-resident, discrete + continuous.
        Caps {
            supports: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
                (CONTINUOUS, Tier::Gpu),
            ],
            // Pixel obs are CPU-only for TD-MPC2 (a host Conv2d encoder — see `tdmpc2_config`'s
            // `pixel` map + the `tdmpc2_pixel` example); the GPU-resident trainer has no pixel
            // path.
            pixel_supports: &[(DISCRETE, Tier::Cpu)],
            // The random PREFILL and the whole `num_envs == 1` path step a single persistent env
            // outside the lane substrate (covered by `tests/model_based_golden.rs`), so a
            // normalized run would fill ONE replay with two observation scales.
            normalizes: Normalizes::No(
                "its random prefill and single-environment collection bypass the normalizer, \
                 so the replay would mix normalized and raw observations",
            ),
            // Managed CPU runs measure each online round's collection actions; both
            // resident trainers measure their online collection per evaluation interval.
            measures: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
                (CONTINUOUS, Tier::Gpu),
            ],
        }
    }

    // Everything a TD-MPC2 run learns is shared, so its live keys are the planner and
    // exploration settings alone; an in-run population searches over them and
    // is an unmeasured experiment.
    fn live_config_keys(&self, kind: EnvKind, tier: Tier) -> &'static [&'static str] {
        match (kind, tier) {
            (EnvKind::Discrete, Tier::Cpu) => &[
                "tdmpc2.horizon",
                "tdmpc2.explore_start",
                "tdmpc2.explore_end",
            ],
            (EnvKind::Continuous, Tier::Cpu) => &[
                "tdmpc2_continuous.horizon",
                "tdmpc2_continuous.plan_samples",
                "tdmpc2_continuous.plan_pi_samples",
                "tdmpc2_continuous.plan_elites",
                "tdmpc2_continuous.plan_iters",
                "tdmpc2_continuous.plan_temperature",
                "tdmpc2_continuous.plan_init_std",
                "tdmpc2_continuous.plan_min_std",
                "tdmpc2_continuous.explore_std",
            ],
            _ => &[],
        }
    }
    fn hosts_population(&self, _kind: EnvKind, tier: Tier) -> PopulationHosting {
        match tier {
            Tier::Cpu => PopulationHosting::Experimental,
            _ => PopulationHosting::No,
        }
    }

    fn config_schema(&self) -> Vec<(&'static str, serde_json::Value)> {
        vec![
            ("tdmpc2", crate::TdMpc2Section::json_schema()),
            (
                "tdmpc2_continuous",
                crate::TdMpc2ContinuousSection::json_schema(),
            ),
        ]
    }

    fn config_section_for(&self, kind: EnvKind) -> Option<&'static str> {
        Some(match kind {
            EnvKind::Discrete => "tdmpc2",
            EnvKind::Continuous => "tdmpc2_continuous",
        })
    }

    /// Applies the checks used by `train` and CPU trainers before training or allocation: build the
    /// environment, validate config and lane count, then probe its dimensions and validate planner,
    /// shape, and replay limits. GPU-resident trainers store data in a device ring, not
    /// `EpisodeData`, so this estimate does not apply.
    fn episodic_replay_estimate(
        &self,
        config: &RunConfig,
    ) -> crate::Result<Option<EpisodicReplayEstimate>> {
        let num_envs = config.run.num_envs;
        match registry::resolved_cell(config, &self.caps()) {
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = algo_env::discrete_make_env(config)?;
                let cfg = tdmpc2_config(config);
                cfg.validate()?;
                validation::validate_num_envs(num_envs)?;
                let env = make_env(cfg.seed)?;
                let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
                cfg.validate_planner(n_actions, num_envs)?;
                cfg.validate_env_shape_contract(obs_dim, n_actions)?;
                let replay = cfg.validate_replay_budget(obs_dim, n_actions, num_envs)?;
                EpisodicReplayEstimate::with_lane_buffers(
                    replay,
                    num_envs,
                    cfg.max_episode_steps,
                    obs_dim,
                    n_actions,
                    "tdmpc2",
                )
                .map(Some)
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = algo_env::continuous_make_env(config)?;
                let cfg = tdmpc2_continuous::tdmpc2_continuous_config(config);
                validation::validate_num_envs(num_envs)?;
                cfg.validate()?;
                let env = make_env(cfg.seed)?;
                let (obs_dim, act_dim) = (env.obs_dim(), env.act_dim());
                let (low, high) = (env.action_low(), env.action_high());
                cfg.validate_env_shape_contract(obs_dim, act_dim, &low, &high)?;
                let replay = cfg.validate_replay_budget(obs_dim, act_dim, num_envs)?;
                EpisodicReplayEstimate::with_lane_buffers(
                    replay,
                    num_envs,
                    cfg.max_episode_steps,
                    obs_dim,
                    act_dim,
                    "tdmpc2_continuous",
                )
                .map(Some)
            }
            _ => Ok(None),
        }
    }

    fn advisory_hidden(&self, config: &RunConfig) -> usize {
        // The advisory keys on the world-model hidden width. Continuous + discrete TD-MPC2 have
        // separate `[tdmpc2*]` sections; pick the one matching the configured env's action space.
        match registry::env_spec(&config.train.env).map(|s| s.kind) {
            Some(EnvKind::Continuous) => config.tdmpc2_continuous.hidden,
            _ => config.tdmpc2.hidden,
        }
    }

    fn train(
        &self,
        config: &RunConfig,
        write_directory: &WriteDirectory,
        resume: Option<&Path>,
    ) -> crate::Result<TrainOutcome> {
        match registry::resolved_cell(config, &self.caps()) {
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = algo_env::discrete_make_env(config)?;
                algo_env::with_discrete_lanes(config, |lanes| {
                    trainer::run_tdmpc2_from(
                        &tdmpc2_config(config),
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
                    tdmpc2_continuous::run_tdmpc2_continuous_from(
                        &tdmpc2_continuous::tdmpc2_continuous_config(config),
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
                // Validate `[tdmpc2]` here as on CPU. The resident trainer returns `Vec<f32>` and
                // relies on assertions for invalid config; `horizon = 0` can still reach an
                // out-of-bounds panic (`enumerate_sequences(0) == vec![vec![]]`). Validation keeps
                // config acceptance consistent when `Tier::Auto` selects a tier. The resident mapper
                // ignores `prefill_episodes`, `max_episode_steps`, and `eval_episodes`, but still
                // validates them to preserve that shared behavior.
                tdmpc2_config(config).validate()?;
                wedge_algo::tdmpc2_train_resident_discrete(config, write_directory, resume)
            }
            (EnvKind::Continuous, Tier::Gpu) => {
                // Validate continuous resident config here as `run_tdmpc2_continuous` does on CPU.
                tdmpc2_continuous::tdmpc2_continuous_config(config).validate()?;
                wedge_algo::tdmpc2_train_resident_continuous(config, write_directory, resume)
            }
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"tdmpc2\"".into(),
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
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = algo_env::discrete_make_env(config)?;
                trainer::eval_tdmpc2_admitted(
                    &tdmpc2_config(config),
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = algo_env::continuous_make_env(config)?;
                tdmpc2_continuous::eval_tdmpc2_continuous_admitted(
                    &tdmpc2_continuous::tdmpc2_continuous_config(config),
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Discrete, Tier::Gpu) => {
                // Validate the same `[tdmpc2] horizon` used to build resident planner tables, as
                // `eval_tdmpc2` does on CPU.
                tdmpc2_config(config).validate()?;
                wedge_algo::tdmpc2_eval_resident_discrete(
                    config,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Continuous, Tier::Gpu) => {
                tdmpc2_continuous::tdmpc2_continuous_config(config).validate()?;
                wedge_algo::tdmpc2_eval_resident_continuous(
                    config,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"tdmpc2\"".into(),
            )),
        }
    }

    fn browser_caps(&self) -> BrowserCaps {
        BrowserCaps {
            // BOTH action spaces ship a browser stepper (continuous TD-MPC2 gained one on the
            // `round_loop::RoundLoop` seam).
            cpu_spaces: &[DISCRETE, CONTINUOUS],
            cpu_default_iterations: 100,
            // Every stepper of this family replicates the managed run's single-env (`num_envs == 1`)
            // setup, so the picker seeds one lane and `build_step_trainer` refuses more.
            cpu_default_num_envs: 1,
            cpu_max_num_envs: 1,
            // Model-based residents are heavy per iteration: a modest budget and a smaller fleet.
            resident_default_iterations: 60,
            // `pointmass` (the third continuous resident env) is DELIBERATELY
            // absent: browser adoption is deferred — the browser roster is data-driven from these
            // cells; add pointmass after checking a browser variant there.
            resident_cells: &[
                ("cartpole", 64),
                ("pendulum", 64),
                ("mountaincarcontinuous", 64),
            ],
            // The library recipe ends the browser budget near a return of 130 on CartPole; a slower
            // learning rate, a shorter planning horizon and length-weighted replay end higher
            // (median 240 over ten probed seeds) but at the solved bar on one. CartPole only: on
            // Acrobot neither recipe ends solved reliably, and the other cells are unprobed.
            cpu_recipes: &[(
                "cartpole",
                "[tdmpc2]\nlearning_rate = 0.0001\nhorizon = 3\nlength_weighted_replay = true\n",
            )],
            // The resident trainers' own update-to-data ratios and evaluation cadence, which the
            // shared `[tdmpc2]`/`[tdmpc2_continuous]` defaults (the CPU agent's) do not match.
            resident_recipes: &[
                (
                    "cartpole",
                    "[tdmpc2]\nupdates_per_round = 16\neval_every = 10\n",
                ),
                (
                    "*",
                    "[tdmpc2_continuous]\nupdates_per_round = 40\neval_every = 10\n",
                ),
            ],
        }
    }

    fn step_trainer(&self, config: &RunConfig) -> crate::Result<Box<dyn StepTrainer>> {
        use rand::SeedableRng;
        let spec = registry::env_spec(&config.train.env)
            .expect("environment was resolved during run configuration validation");
        if spec.kind == EnvKind::Continuous {
            return tdmpc2_continuous::tdmpc2_continuous_step_trainer(config);
        }
        // Replicate `tdmpc2_run`'s cold-start (`num_envs == 1`, `resume = None`) setup EXACTLY so
        // Stepping this trainer reproduces `tdmpc2_run`'s per-round curve bit for bit, checked by
        // `tdmpc2_stepper_matches_run`. A reordered seed, prefill, or eval-env seed changes the curve.
        let tdmpc2_cfg = tdmpc2_config(config);
        // Same up-front rejection of degenerate `[tdmpc2]` values `tdmpc2_run` does (a browser
        // stepper must not panic mid-loop on a config the CLI path would have refused).
        tdmpc2_cfg.validate()?;
        // Build the env factory ONCE as a single-owner `Box`: the stepper borrows it for its collection
        // + eval envs, and keeps the same factory to lazily build its decoupled DISPLAY envs.
        let make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> =
            Box::new(algo_env::discrete_make_env(config)?);
        let device = backend::device();
        // Seed weight init BEFORE constructing the agent — EXACTLY as `tdmpc2_run`.
        device.seed(tdmpc2_cfg.seed);
        let mut rng = StdRng::seed_from_u64(tdmpc2_cfg.seed);
        let mut env = make_env(tdmpc2_cfg.seed)?;
        let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
        tdmpc2_cfg.validate_planner(n_actions, 1)?;
        tdmpc2_cfg.validate_env_shapes(obs_dim, n_actions)?;
        let mut agent = TdMpc2::new(&tdmpc2_cfg, obs_dim, n_actions, &device);
        // Random-action prefill on the SAME env + rng the online loop then continues with, so the
        // online-loop RNG stream stays continuous — mirrors `tdmpc2_run`'s cold-start branch
        // exactly.
        agent
            .prefill(&mut env, &mut rng, tdmpc2_cfg.prefill_episodes)
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        if config.smoothing.measure {
            agent.action_measurements = Some(ActionMeasurements::try_new(1, None)?);
        }
        // A FRESH reset starts the online loop's first episode after prefill.
        let observation = env.reset()?;
        // The SAME eval env seed `tdmpc2_run` builds — the stepper's curve IS this greedy eval
        // trace, matching the run's.
        let eval_env = make_env(validation::wrapping_seed(tdmpc2_cfg.seed, 7)?)?;
        Ok(Box::new(TdMpc2StepTrainer {
            agent,
            env,
            eval_env,
            rng,
            observation,
            episode_steps: 0,
            max_episode_steps: tdmpc2_cfg.max_episode_steps,
            eval_episodes: tdmpc2_cfg.eval_episodes,
            progress: StepTrainerState::new(tdmpc2_cfg.rounds),
            display_envs: Vec::new(),
            display_obs: Vec::new(),
            make_env,
        }))
    }
}

#[cfg(test)]
mod resource_estimate_tests {
    use super::*;
    use crate::toolkit::replay;

    #[must_use]
    fn tdmpc2(env: &str, num_envs: usize) -> RunConfig {
        let mut config = RunConfig::default();
        config.train.algo = "tdmpc2".to_string();
        config.train.env = env.to_string();
        config.run.tier = Tier::Cpu;
        config.run.num_envs = num_envs;
        config
    }

    #[must_use]
    fn lanes(num_envs: usize, max_episode_steps: usize, obs: usize, act: usize) -> u64 {
        replay::replay_budget(num_envs, max_episode_steps, obs, act)
            .expect("replay_budget succeeds")
            .bytes
    }

    /// The published estimate is exactly the replay budget the trainer admits, on both faces and
    /// at more than one lane count, plus one maximum-length episode per lane priced the same way.
    #[test]
    fn the_tdmpc2_resource_estimate_is_the_admitted_replay_budget() {
        for num_envs in [1, 3] {
            let discrete = tdmpc2("cartpole", num_envs);
            let cfg = tdmpc2_config(&discrete);
            let admitted = cfg
                .validate_replay_budget(4, 2, num_envs)
                .expect("validate_replay_budget succeeds");
            let estimate =
                crate::estimate_resources(&discrete).expect("estimate_resources succeeds");
            assert_eq!(estimate.replay_episodes(), Some(admitted.episodes));
            assert_eq!(estimate.replay_bytes(), Some(admitted.bytes));
            let lane_bytes = lanes(num_envs, cfg.max_episode_steps, 4, 2);
            assert_eq!(estimate.lane_buffer_bytes(), Some(lane_bytes));
            assert_eq!(
                estimate.episodic_data_bytes(),
                Some(admitted.bytes + lane_bytes)
            );

            let continuous = tdmpc2("pendulum", num_envs);
            let cfg = tdmpc2_continuous::tdmpc2_continuous_config(&continuous);
            let admitted = cfg
                .validate_replay_budget(3, 1, num_envs)
                .expect("validate_replay_budget succeeds");
            let estimate =
                crate::estimate_resources(&continuous).expect("estimate_resources succeeds");
            assert_eq!(estimate.replay_episodes(), Some(admitted.episodes));
            assert_eq!(estimate.replay_bytes(), Some(admitted.bytes));
            let lane_bytes = lanes(num_envs, cfg.max_episode_steps, 3, 1);
            assert_eq!(estimate.lane_buffer_bytes(), Some(lane_bytes));
        }
    }

    /// An over-budget TD-MPC2 configuration is refused with the trainer's own budget error.
    #[test]
    fn an_over_budget_tdmpc2_estimate_reports_the_training_error() {
        let mut config = tdmpc2("cartpole", 1);
        config.train.max_episode_steps = 100_000;
        config.run.steps = 1_000_000;
        let training = tdmpc2_config(&config)
            .validate_replay_budget(4, 2, 1)
            .expect_err("validate_replay_budget is refused")
            .to_string();
        assert!(training.contains("above the"), "{training}");
        let estimate = crate::estimate_resources(&config)
            .expect_err("estimate_resources is refused")
            .to_string();
        assert_eq!(estimate, training);
    }
}
