//! Registry block for the `dreamer` family: the `[run]`/`[train]` to
//! `DreamerConfig` mapper and `DreamerAlgo`.

use super::{
    DiscreteStepFace, Dreamer, DreamerConfig, DreamerStepper, WorldModelConfig, continuous, entry,
};
use rand::rngs::StdRng;

use crate::reinforce::{self, ReinforceConfig};
use crate::toolkit::backend;
use crate::toolkit::env::{ContinuousEnv, DiscreteEnv};
use crate::toolkit::nets::PixelShape;
use crate::toolkit::replay::EpisodicReplayEstimate;
use crate::toolkit::rssm::RssmConfig;

// ---- Registry block (co-located with the trainer; see `crate::registry::Algo`). ---------------

use crate::algo_env::{EnvSelected, continuous_make_env, discrete_make_env};
use crate::driver::StepTrainer;
use crate::registry::{
    Algo, BrowserCaps, CONTINUOUS, Caps, DISCRETE, EnvKind, Normalizes, PopulationHosting,
    TrainOutcome,
};
use crate::run_metadata::WriteDirectory;
use crate::space::ActionSpec;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::{RunConfig, Tier, algo_env, registry, validation, wedge_algo};
use std::path::Path;

/// Map the `[run]`/`[train]` sections onto Dreamer's typed config (`run.steps`
/// online rounds; the rest of the rich Dreamer config keeps its defaults). Shared
/// by training and evaluation so the reconstructed net shapes match the checkpoint.
#[must_use]
pub(crate) fn dreamer_config(config: &RunConfig) -> DreamerConfig {
    let d = &config.dreamer;
    let w = &config.world_model;
    let defaults = WorldModelConfig::default();
    DreamerConfig {
        seed: config.run.seed,
        rounds: config.run.steps as usize,
        replay_capacity_episodes: d.replay_capacity_episodes,
        world_model: WorldModelConfig {
            seed: config.run.seed,
            // Dreamer reads none of the diagnostic's iteration count, rollout horizon or held-out
            // episode count, so they keep their typed defaults.
            iterations: defaults.iterations,
            batch_size: w.batch_size,
            window: w.window,
            warmup: w.warmup,
            horizon: defaults.horizon,
            learning_rate: w.learning_rate,
            snapshot_count: w.snapshot_count,
            episodes_per_snapshot: w.episodes_per_snapshot,
            eval_episodes: defaults.eval_episodes,
            overshoot_scale: w.overshoot_scale,
            continue_scale: w.continue_scale,
            // The curriculum's REINFORCE keeps its defaults; only its episode cap
            // follows `[train]`.
            reinforce: ReinforceConfig {
                max_episode_steps: config.train.max_episode_steps,
                ..defaults.reinforce
            },
            // obs_dim / n_actions are ENV-derived at runtime (set in `Dreamer::new`).
            rssm: RssmConfig {
                hidden: w.rssm.hidden,
                groups: w.rssm.groups,
                classes: w.rssm.classes,
                feature: w.rssm.feature,
                free_bits: w.rssm.free_bits,
                kl_balance: w.rssm.kl_balance,
                kl_scale: w.rssm.kl_scale,
                // The DreamerV3 recipe is reachable from `[world_model.rssm]` on both CPU
                // Dreamers. `reward_bins >= 2` is CPU-CONTINUOUS-only and is rejected at the
                // entry points that cannot decode a wide reward head (see
                // `RssmConfig::require_scalar_reward_head`), never silently downgraded here.
                unimix: w.rssm.unimix,
                reward_bins: w.rssm.reward_bins,
                reward_symlog_range: w.rssm.reward_symlog_range,
                // Pixel obs (`[train] pixel = n`) → a Conv2d RSSM encoder over 2×n×n
                // frames; obs_dim (= 2*n*n) is env-derived in `Dreamer`/`build_world_model`.
                pixel: config.train.pixel.map(|n| PixelShape::new(2, n, n)),
                ..RssmConfig::default()
            },
        },
        pretrain_wm_steps: d.pretrain_wm_steps,
        episodes_per_round: d.episodes_per_round,
        wm_steps_per_round: d.wm_steps_per_round,
        ac_steps_per_round: d.ac_steps_per_round,
        imag_batch: d.imag_batch,
        imag_horizon: d.imag_horizon,
        imag_root_prefix: d.imag_root_prefix,
        actor_lr: d.actor_lr,
        critic_lr: d.critic_lr,
        gamma: config.train.gamma,
        lambda: d.lambda,
        entropy_coef: d.entropy_coef,
        eval_every: d.eval_every,
        eval_episodes_real: d.eval_episodes_real,
        value_bins: d.value_bins,
        value_symlog_range: d.value_symlog_range,
        critic_ema_tau: d.critic_ema_tau,
        entropy_coef_end: d.entropy_coef_end,
        adv_return_ema: d.adv_return_ema,
        return_ema_decay: d.return_ema_decay,
        pathwise: d.pathwise,
        imagine_hard_latent: d.imagine_hard_latent,
        actor_grad_clip: d.actor_grad_clip,
        // Logging-only; not surfaced in the `[dreamer]` TOML section (no repro impact).
        verbose: false,
        schedule: config.run.schedule_span(),
        continuation_weighted: true,
    }
}

pub(crate) struct DreamerAlgo;
impl Algo for DreamerAlgo {
    fn name(&self) -> &'static str {
        "dreamer"
    }
    fn caps(&self) -> Caps {
        // The dreamer FAMILY covers BOTH spaces on BOTH tiers: discrete/continuous × CPU
        // (host `world_model` / `world_model::continuous`) + GPU-resident (`wedge::dreamer` /
        // `wedge::dreamer_continuous`, on-device collection).
        Caps {
            supports: &[
                (DISCRETE, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
                (CONTINUOUS, Tier::Cpu),
                (CONTINUOUS, Tier::Gpu),
            ],
            // Pixel obs are CPU-only for Dreamer (a host Conv2d RSSM encoder — see `DreamerConfig`'s
            // `pixel` map); the GPU-resident Dreamer trainer has no pixel path.
            pixel_supports: &[(DISCRETE, Tier::Cpu)],
            // Same as TD-MPC2 (prefill + single-env path outside the substrate) and, for the
            // continuous variant, one more: it deliberately REBUILDS its lane set every round, so a
            // gym-backed pool would mint a fresh normalizer — and discard the run's statistics —
            // once per round.
            normalizes: Normalizes::No(
                "its random prefill and single-environment collection bypass the normalizer \
                 (and the continuous variant rebuilds its environments every round, which would \
                 restart the statistics)",
            ),
            // Managed runs measure collection actions (each online CPU round, each resident
            // evaluation interval) and checkpoint evaluation actions.
            measures: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
                (CONTINUOUS, Tier::Gpu),
            ],
        }
    }
    fn config_schema(&self) -> Vec<(&'static str, serde_json::Value)> {
        vec![
            ("dreamer", crate::DreamerSection::json_schema()),
            ("world_model", crate::WorldModelSection::json_schema()),
        ]
    }
    fn config_section_for(&self, _kind: EnvKind) -> Option<&'static str> {
        Some("dreamer")
    }
    // The world model and its optimiser are shared, so the live keys are the per-member
    // actor-critic knobs alone; an in-run population searches over them and is
    // an unmeasured experiment.
    fn live_config_keys(&self, _kind: EnvKind, tier: Tier) -> &'static [&'static str] {
        match tier {
            Tier::Cpu => &[
                "dreamer.actor_lr",
                "dreamer.critic_lr",
                "dreamer.entropy_coef",
                "dreamer.lambda",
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
    fn advisory_hidden(&self, config: &RunConfig) -> usize {
        config.world_model.rssm.hidden
    }

    /// Applies, in order, the same checks as `train` and the CPU trainers before training or
    /// allocating: the env factory, the config validators, the lane count, then — after probing one
    /// env for its dimensions exactly as the trainer does — the action spec and the replay budget.
    /// Only the discrete face's REINFORCE curriculum (training) is skipped. The GPU-resident
    /// trainers keep their data in a device ring rather than `EpisodeData`, so they estimate none.
    fn episodic_replay_estimate(
        &self,
        config: &RunConfig,
    ) -> crate::Result<Option<EpisodicReplayEstimate>> {
        let num_envs = config.run.num_envs;
        let (replay, max_episode_steps, obs_dim, action_width) =
            match registry::resolved_cell(config, &self.caps()) {
                (EnvKind::Discrete, Tier::Cpu) => {
                    let make_env = discrete_make_env(config)?;
                    let cfg = dreamer_config(config);
                    cfg.validate()?;
                    cfg.validate_curriculum()?;
                    cfg.world_model
                        .rssm
                        .require_scalar_reward_head("dreamer (discrete, CPU tier)")?;
                    validation::validate_num_envs(num_envs)?;
                    let env = make_env(cfg.seed)?;
                    let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
                    ActionSpec::discrete(obs_dim, cfg.world_model.rssm.hidden, n_actions)?;
                    let replay = cfg.validate_replay_budget(obs_dim, n_actions, num_envs)?;
                    let steps = cfg.world_model.reinforce.max_episode_steps;
                    (replay, steps, obs_dim, n_actions)
                }
                (EnvKind::Continuous, Tier::Cpu) => {
                    let make_env = continuous_make_env(config)?;
                    let cfg = continuous::dreamer_continuous_config(config);
                    cfg.validate()?;
                    validation::validate_num_envs(num_envs)?;
                    let probe = make_env(cfg.seed)?;
                    let (obs_dim, act_dim) = (probe.obs_dim(), probe.act_dim());
                    let (low, high) = (probe.action_low(), probe.action_high());
                    ActionSpec::continuous(
                        obs_dim,
                        cfg.world_model.rssm.hidden,
                        act_dim,
                        &low,
                        &high,
                    )?;
                    let replay = cfg.validate_replay_budget(obs_dim, act_dim, num_envs)?;
                    let steps = cfg.world_model.reinforce.max_episode_steps;
                    (replay, steps, obs_dim, act_dim)
                }
                _ => return Ok(None),
            };
        EpisodicReplayEstimate::with_lane_buffers(
            replay,
            num_envs,
            max_episode_steps,
            obs_dim,
            action_width,
            "dreamer",
        )
        .map(Some)
    }

    fn train(
        &self,
        config: &RunConfig,
        write_directory: &WriteDirectory,
        resume: Option<&Path>,
    ) -> crate::Result<TrainOutcome> {
        match registry::resolved_cell(config, &self.caps()) {
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = discrete_make_env(config)?;
                algo_env::with_discrete_lanes(config, |lanes| {
                    super::run_dreamer_from(
                        &dreamer_config(config),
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
                wedge_algo::dreamer_train_resident_discrete(config, write_directory, resume)
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = continuous_make_env(config)?;
                algo_env::with_continuous_lanes(config, |lanes| {
                    continuous::run_dreamer_continuous(
                        &continuous::dreamer_continuous_config(config),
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
            (EnvKind::Continuous, Tier::Gpu) => {
                wedge_algo::dreamer_train_resident_continuous(config, write_directory, resume)
            }
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"dreamer\"".into(),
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
                let make_env = discrete_make_env(config)?;
                entry::eval_dreamer_admitted(
                    &dreamer_config(config),
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Discrete, Tier::Gpu) => wedge_algo::dreamer_eval_resident_discrete(
                config,
                ckpt_dir,
                episodes,
                measurement_events,
            ),
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = continuous_make_env(config)?;
                continuous::eval_dreamer_continuous_admitted(
                    &continuous::dreamer_continuous_config(config),
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Continuous, Tier::Gpu) => wedge_algo::dreamer_eval_resident_continuous(
                config,
                ckpt_dir,
                episodes,
                measurement_events,
            ),
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"dreamer\"".into(),
            )),
        }
    }
    fn browser_caps(&self) -> BrowserCaps {
        BrowserCaps {
            // BOTH action spaces ship a browser stepper (`DreamerStepper` over each face's
            // collection; see `step_trainer` below).
            cpu_spaces: &[DISCRETE, CONTINUOUS],
            cpu_default_iterations: 60,
            // Every stepper of this family replicates the managed run's single-env (`num_envs == 1`)
            // setup, so the picker seeds one lane and `build_step_trainer` refuses more.
            cpu_default_num_envs: 1,
            cpu_max_num_envs: 1,
            // The heaviest model-based resident. 80 rounds end above CartPole's solved bar on one
            // of ten probed seeds (median return 218), while 120 overtrain and fall back.
            resident_default_iterations: 80,
            // Discrete resident Dreamer is CartPole-only, and the CONTINUOUS resident Dreamer has
            // no parity-locked async browser variant yet, so it is deliberately not offered.
            resident_cells: &[("cartpole", 64)],
            cpu_recipes: &[],
            // The resident trainer's own round shape, replay batch and evaluation cadence; the
            // shared `[dreamer]`/`[world_model]` defaults are the CPU agent's.
            resident_recipes: &[(
                "cartpole",
                "[dreamer]\nwm_steps_per_round = 8\nac_steps_per_round = 8\neval_every = 10\n\n\
                 [world_model]\nbatch_size = 64\n",
            )],
        }
    }
    fn step_trainer(&self, config: &RunConfig) -> crate::Result<Box<dyn StepTrainer>> {
        use rand::SeedableRng;
        // Both action spaces ship the generic `DreamerStepper`: continuous Dreamer builds it over
        // its `ContinuousStepFace`, the discrete path below over `DiscreteStepFace`.
        let spec = registry::env_spec(&config.train.env)
            .expect("environment was resolved during run configuration validation");
        if spec.kind == EnvKind::Continuous {
            return continuous::dreamer_continuous_step_trainer(config);
        }
        // Replicate `dreamer_run`'s cold-start (`num_envs == 1`, `resume = None`) setup EXACTLY so
        // stepping this trainer reproduces `dreamer_run`'s per-round imagined curve bit for bit — the
        // parity anchor (`dreamer_stepper_matches_run`). Any divergence (a reordered seed or a
        // different bootstrap) desyncs the two paths and fails that test.
        let dreamer_cfg = dreamer_config(config);
        // Same up-front rejection of degenerate `[dreamer]`/`[world_model]` values `dreamer_run`
        // does (a browser stepper must not abort mid-loop on a config the CLI path would refuse).
        dreamer_cfg.validate()?;
        // Browser collection is single-env. Admit the replay estimate from registry metadata
        // before curriculum sampling, device setup, or model construction. Pixel observations keep
        // the trainer's full two-frame shape in that estimate.
        let (base_obs_dim, action_width) = spec.dims;
        let obs_dim = match config.train.pixel {
            Some(resolution) => resolution
                .checked_mul(resolution)
                .and_then(|pixels| pixels.checked_mul(2))
                .ok_or_else(|| {
                    crate::OniroError::InvalidConfig(
                        "dreamer browser pixel observation dimension overflows".into(),
                    )
                })?,
            None => base_obs_dim,
        };
        dreamer_cfg.validate_replay_budget(obs_dim, action_width, 1)?;
        dreamer_cfg.validate_curriculum()?;
        // Apply the same reward-head check as `dreamer_run`: the browser stepper
        // drives the identical discrete imagination, so it must refuse the same configs up front.
        dreamer_cfg
            .world_model
            .rssm
            .require_scalar_reward_head("dreamer (discrete, browser step trainer)")?;
        let wm_config = &dreamer_cfg.world_model;
        // Build the env factory ONCE as a single-owner `Box`: the stepper's collection env is built from
        // it, and the same factory is kept to lazily build the decoupled DISPLAY envs.
        let make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> =
            Box::new(discrete_make_env(config)?);
        let device = backend::device();
        // A SIZED closure over the `Box` factory (`collect_policy_snapshots`/the env build below take a
        // `Fn` with an implicit `Sized` bound that `&*make_env` — a `&dyn Fn` — can't satisfy).
        let build_env = |seed| make_env(seed);
        // 1. Behavioural curriculum (its own internal RNG; churns the global init RNG) — EXACTLY as
        //    `dreamer_run`: this advances the process-global Flex RNG before the reseed.
        let mut rng = StdRng::seed_from_u64(dreamer_cfg.seed);
        let snapshots = reinforce::collect_policy_snapshots_admitted(
            &wm_config.reinforce,
            wm_config.snapshot_count,
            &build_env,
            None,
        )?;
        // 2. Deterministic model init: reset the global init RNG, then build the nets.
        device.seed(dreamer_cfg.seed);
        let mut collect_env = build_env(dreamer_cfg.seed)?;
        let (obs_dim, n_actions) = (collect_env.obs_dim(), collect_env.n_actions());
        ActionSpec::discrete(obs_dim, dreamer_cfg.world_model.rssm.hidden, n_actions)?;
        let mut dreamer = Dreamer::new(
            &dreamer_cfg,
            obs_dim,
            n_actions,
            collect_env.reward_bound(),
            &device,
        );
        // 3. Cold bootstrap: prefill the replay + pretrain the world model on the same env + rng the
        //    online loop then continues with (the RNG stream stays continuous).
        dreamer.bootstrap(&snapshots, &mut collect_env, &mut rng)?;
        if config.smoothing.measure {
            dreamer.action_measurements = Some(ActionMeasurements::try_new(1, None)?);
        }
        // 4. Start the online loop's first episode: reset the collection env + begin a fresh GRU state
        //    (mirrors `dreamer_run`'s single-env `RoundLoop::collect_round`, which resets the env at
        //    each episode's start — every episode runs to done, so this reset sequence is identical).
        let observation = collect_env.reset()?;
        let episode = dreamer.begin_episode();
        Ok(Box::new(DreamerStepper::new(
            DiscreteStepFace {
                agent: dreamer,
                env: collect_env,
                observation,
                episode,
                episode_steps: 0,
                max_episode_steps: wm_config.reinforce.max_episode_steps,
                episodes_per_round: dreamer_cfg.episodes_per_round,
                display_envs: Vec::new(),
                display_obs: Vec::new(),
                display_states: Vec::new(),
                display_rng: StdRng::seed_from_u64(dreamer_cfg.seed),
                make_env,
            },
            rng,
            dreamer_cfg.rounds,
        )))
    }
}

#[cfg(test)]
mod review_admission_tests {
    use super::*;

    #[test]
    fn review_cpu_dreamer_browser_registry_rejects_over_budget_replay() {
        let _guard = crate::test_rng_guard();
        let mut config = RunConfig::default();
        config.train.algo = "dreamer".to_string();
        config.train.env = "cartpole".to_string();
        config.run.tier = Tier::Cpu;
        config.train.max_episode_steps = 1;
        config.run.steps = 1_000_000;
        config.dreamer.episodes_per_round = 100;
        config.dreamer.pretrain_wm_steps = 0;
        config.world_model.snapshot_count = 1;
        config.world_model.episodes_per_snapshot = 1;
        config.world_model.batch_size = 1;
        config.world_model.window = 2;
        config.world_model.warmup = 1;
        config.world_model.rssm.hidden = 8;
        config.world_model.rssm.groups = 1;
        config.world_model.rssm.classes = 2;

        let dreamer = dreamer_config(&config);
        dreamer.validate().expect("validate succeeds");
        dreamer
            .validate_curriculum()
            .expect("validate_curriculum succeeds");
        assert!(
            dreamer.validate_replay_budget(4, 2, 1).is_err(),
            "fixture must exceed the replay budget before browser construction"
        );

        let Err(error) = crate::build_step_trainer(&config) else {
            panic!("public browser construction must refuse its impossible replay estimate");
        };
        assert!(error.to_string().contains("replay"), "{error}");
    }
}

#[cfg(test)]
mod resource_estimate_tests {
    use super::*;
    use crate::toolkit::replay;

    #[must_use]
    fn dreamer(env: &str, num_envs: usize) -> RunConfig {
        let mut config = RunConfig::default();
        config.train.algo = "dreamer".to_string();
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
    fn the_dreamer_resource_estimate_is_the_admitted_replay_budget() {
        for num_envs in [1, 3] {
            let discrete = dreamer("cartpole", num_envs);
            let cfg = dreamer_config(&discrete);
            let admitted = cfg
                .validate_replay_budget(4, 2, num_envs)
                .expect("validate_replay_budget succeeds");
            let estimate =
                crate::estimate_resources(&discrete).expect("estimate_resources succeeds");
            assert_eq!(estimate.replay_episodes(), Some(admitted.episodes));
            assert_eq!(estimate.replay_bytes(), Some(admitted.bytes));
            let lane_bytes = lanes(num_envs, cfg.world_model.reinforce.max_episode_steps, 4, 2);
            assert_eq!(estimate.lane_buffer_bytes(), Some(lane_bytes));
            assert_eq!(
                estimate.episodic_data_bytes(),
                Some(admitted.bytes + lane_bytes)
            );

            let continuous = dreamer("pendulum", num_envs);
            let cfg = continuous::dreamer_continuous_config(&continuous);
            let admitted = cfg
                .validate_replay_budget(3, 1, num_envs)
                .expect("validate_replay_budget succeeds");
            let estimate =
                crate::estimate_resources(&continuous).expect("estimate_resources succeeds");
            assert_eq!(estimate.replay_episodes(), Some(admitted.episodes));
            assert_eq!(estimate.replay_bytes(), Some(admitted.bytes));
            let lane_bytes = lanes(num_envs, cfg.world_model.reinforce.max_episode_steps, 3, 1);
            assert_eq!(estimate.lane_buffer_bytes(), Some(lane_bytes));
        }
    }

    /// An over-budget Dreamer configuration is refused with the trainer's own budget error.
    #[test]
    fn an_over_budget_dreamer_estimate_reports_the_training_error() {
        let mut config = dreamer("cartpole", 1);
        config.train.max_episode_steps = 100_000;
        config.run.steps = 1_000_000;
        let training = dreamer_config(&config)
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
