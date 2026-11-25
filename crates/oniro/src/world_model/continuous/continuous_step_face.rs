use crate::world_model::RoundMetric;
use burn::tensor::Tensor;
use rand::rngs::StdRng;

use super::super::{DreamerStepFace, DreamerStepper};
use super::{DreamerContinuous, dreamer_continuous};
use crate::algo_env::ContinuousEnvSelected;
use crate::driver::StepTrainer;
use crate::round_loop::RoundUpdate;
use crate::space::Continuous;
use crate::toolkit::env::ContinuousEnv;
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, replay};
use crate::{algo_env, driver, environment_metadata};
use std::{mem, slice};

/// The CONTINUOUS face of the browser [`DreamerStepper`]: its online loop mirrors
/// `dreamer_continuous_run`'s `num_envs == 1` branch exactly, so the stepper's curve is
/// parity-locked to it (`dreamer_continuous_stepper_matches_run`).
///
/// The cold bootstrap (random-action prefill → world-model pretrain) runs ONCE at construction in
/// [`dreamer_continuous_step_trainer`], replicating `dreamer_continuous_run`'s 3-env cold start
/// byte for byte (probe env dropped after reading dims → prefill builds its own env → the
/// persistent `single_env`).
///
/// Like the collection loop, observations are SYMLOGGED for acting + stored (the RSSM's ingestion
/// convention) but RAW for display; the recurrent GRU state `h` persists across `step` calls and
/// resets on episode done.
pub(crate) struct ContinuousStepFace {
    pub(super) agent: DreamerContinuous,
    pub(super) env: ContinuousEnvSelected,
    /// The live training observation, RAW (symlogged only at act time + when stored in replay).
    pub(super) observation: Vec<f32>,
    /// The training rollout's per-episode recurrent GRU state (`[1, hidden]`), reset on episode
    /// done.
    pub(super) h: Tensor<2>,
    pub(super) episode_steps: usize,
    /// Per-episode transition buffer (`collect_episode` builds a whole episode in one call; the
    /// stepper needs single-step increments). Observations are stored SYMLOGGED, rewards RAW — the
    /// exact shape `collect_episode` pushes into the replay.
    pub(super) cur: EpisodeData,
    /// Episodes collected so far this round, carried across `step` calls (`DreamerContinuous`
    /// counts a round's episodes with a plain `for` and has no such field).
    pub(super) episodes_this_round: usize,
    pub(super) max_episode_steps: usize,
    pub(super) episodes_per_round: usize,
    /// Decoupled real-time DISPLAY envs (RAW obs for rendering), run GREEDILY (policy-mean, draws
    /// no RNG); each carries its own recurrent GRU state, reset alongside its env at episode end.
    pub(super) display_envs: Vec<ContinuousEnvSelected>,
    pub(super) display_obs: Vec<Vec<f32>>,
    pub(super) display_states: Vec<Tensor<2>>,
    /// RNG for display acting. Greedy (policy-mean) draws no RNG, but `act_batch` takes a `&mut
    /// StdRng`, so the field is real (and read) even though nothing samples from it.
    pub(super) display_rng: StdRng,
    pub(super) make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>>,
}

impl DreamerStepFace for ContinuousStepFace {
    /// Act on the symlogged observation, step the env and buffer the transition.
    fn collect_step(&mut self, rng: &mut StdRng) -> crate::Result<bool> {
        self.agent.advance_one(
            &mut self.env,
            &mut self.observation,
            &mut self.h,
            &mut self.cur,
            &mut self.episode_steps,
            rng,
            self.max_episode_steps,
        )
    }

    fn finish_episode(&mut self) -> f32 {
        let episode_return = self.cur.rewards.iter().sum();
        replay::push_replay_capped(
            &mut self.agent.replay,
            mem::replace(&mut self.cur, dreamer_continuous::empty_episode()),
            self.agent.replay_capacity_episodes,
        );
        self.episodes_this_round += 1;
        episode_return
    }

    fn restart_episode(&mut self) -> crate::Result<()> {
        self.observation = self.env.reset()?;
        self.h = self.agent.begin_state(1);
        self.episode_steps = 0;
        Ok(())
    }

    fn round_collected(&self) -> bool {
        self.episodes_this_round >= self.episodes_per_round
    }

    fn before_update(&mut self) -> crate::Result<()> {
        self.episodes_this_round = 0;
        self.agent.flush_measurement_lane(0)
    }

    fn update_round(&mut self, rng: &mut StdRng) -> crate::Result<f32> {
        self.agent.update_round(rng)
    }

    fn action_measurements(&mut self) -> &mut Option<ActionMeasurements> {
        &mut self.agent.action_measurements
    }

    fn last_round_metric(&self) -> RoundMetric {
        *self
            .agent
            .round_metrics
            .last()
            .expect("update_round records a round metric")
    }

    fn observation(&self) -> &[f32] {
        &self.observation
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        let obs_dim = self.agent.rssm().obs_dim;
        driver::step_display_fleet::<Continuous, _, _>(
            &mut driver::DisplayFleetState {
                envs: &mut self.display_envs,
                obs: &mut self.display_obs,
                lanes: &mut self.display_states,
            },
            (m, steps),
            |observation| {
                observation.len() == obs_dim && observation.iter().all(|value| value.is_finite())
            },
            &*self.make_env,
            // Each display env carries a FRESH recurrent GRU state, restarted with its episode.
            || self.agent.begin_state(1),
            // GREEDY (policy-mean; draws no RNG). Act on SYMLOGGED obs, render RAW.
            |observation, state| {
                let sym = dreamer_continuous::symlog_obs(observation);
                let (mut actions, h_next) = self.agent.act_batch(
                    slice::from_ref(&sym),
                    state,
                    false,
                    &mut self.display_rng,
                )?;
                *state = h_next;
                Ok(actions.swap_remove(0))
            },
        )?;
        Ok(&self.display_obs)
    }
}

/// Build the continuous [`DreamerStepper`] for a browser event loop, replicating
/// `dreamer_continuous_run`'s cold start (`num_envs == 1`, `resume = None`) EXACTLY — the parity
/// anchor `dreamer_continuous_stepper_matches_run`. The 3-env order (probe → prefill's own env →
/// persistent `single_env`) and the `WmBackend::seed` → prefill → online-env sequence match
/// `dreamer_continuous_run` byte for byte, so the online-loop RNG stream stays continuous.
pub(crate) fn dreamer_continuous_step_trainer(
    config: &crate::RunConfig,
) -> crate::Result<Box<dyn StepTrainer>> {
    use rand::SeedableRng;
    let cfg = super::dreamer_continuous_config(config);
    // Same up-front rejection `dreamer_continuous_run` does (a browser stepper must not abort
    // mid-loop on a config the CLI path would refuse); no curriculum here, so the agnostic half
    // only.
    cfg.validate()?;
    // A browser stepper keeps one online env. Admit its replay from registry dimensions before
    // creating the env factory, device, model, or prefill episode.
    let (obs_dim, action_width) = environment_metadata::env_spec(&config.train.env)
        .map(|spec| spec.dims)
        .ok_or_else(|| {
            crate::OniroError::InvalidConfig(format!("unknown train.env {:?}", config.train.env))
        })?;
    cfg.validate_replay_budget(obs_dim, action_width, 1)?;
    let wm_config = &cfg.world_model;
    let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> =
        Box::new(algo_env::continuous_make_env(config)?);
    let device = backend::device();
    // Cold-start order, matching `dreamer_continuous_run`: master rng, backend seed, probe env
    // (dims/bounds only, then dropped), agent build.
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    device.seed(cfg.seed);
    let probe = make_env(cfg.seed)?;
    let (obs_dim, act_dim) = (probe.obs_dim(), probe.act_dim());
    let (low, high) = (probe.action_low(), probe.action_high());
    let measurement_bounds = config.smoothing.measure.then(|| {
        low.iter()
            .copied()
            .zip(high.iter().copied())
            .collect::<Vec<_>>()
    });
    drop(probe);
    let mut agent = DreamerContinuous::new(&cfg, obs_dim, act_dim, low, high, &device);
    // Cold bootstrap: random-action prefill (its OWN env from `make_env`) + world-model pretrain,
    // on the SAME `rng` the online loop continues with — mirrors `dreamer_continuous_run`'s
    // prefill.
    let prefill = (wm_config.snapshot_count.max(1) * wm_config.episodes_per_snapshot.max(1))
        .max(cfg.episodes_per_round);
    agent.prefill(&|seed| make_env(seed), cfg.seed, prefill, &mut rng)?;
    if let Some(bounds) = measurement_bounds.as_deref() {
        agent.action_measurements = Some(ActionMeasurements::try_new(1, Some(bounds))?);
    }
    // The persistent online env, built ONCE (as `dreamer_continuous_run`'s `single_env`); reset now
    // starts the first episode — `collect_episode` resets at its start, so this first reset is that
    // same reset (env RNG, not the master rng, so the online stream is unperturbed).
    let mut env = make_env(cfg.seed)?;
    let observation = env.reset()?;
    let h = agent.begin_state(1);
    Ok(Box::new(DreamerStepper::new(
        ContinuousStepFace {
            agent,
            env,
            observation,
            h,
            episode_steps: 0,
            cur: dreamer_continuous::empty_episode(),
            episodes_this_round: 0,
            max_episode_steps: wm_config.reinforce.max_episode_steps,
            episodes_per_round: cfg.episodes_per_round,
            display_envs: Vec::new(),
            display_obs: Vec::new(),
            display_states: Vec::new(),
            display_rng: StdRng::seed_from_u64(cfg.seed),
            make_env,
        },
        rng,
        cfg.rounds,
    )))
}
