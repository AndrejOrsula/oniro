use crate::round_loop::{self, LaneSet, RoundUpdate};
use crate::space::Continuous;
use crate::toolkit::backend;
use crate::toolkit::env::ContinuousEnv;
use crate::toolkit::lanes::Lanes;
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::{FamilyRun, MetricEvent, RunConfig};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::path::Path;

use super::TdMpc2ContinuousConfig;
use super::td_mpc2_continuous::TdMpc2Continuous;
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::checkpoint::PopulationRecord;
use crate::toolkit::lanes::LaneSource;
use crate::toolkit::{checkpoint, progress, replay, smoothness};
use crate::{algo_env, driver, validation};
use std::mem;

/// Per-eval / per-update traces from a continuous TD-MPC2 run.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TdMpc2ContinuousOutcome {
    /// Greedy (plan-mean) real-env return at each evaluation point.
    pub real_returns: Vec<f32>,
    /// Total combined model+value loss per gradient update.
    pub losses: Vec<f32>,
}

/// Run continuous TD-MPC2 (prefill → online rounds) and return both the learning
/// curve AND the trained agent (so a caller can checkpoint). Single source of
/// truth for the loop — [`train_tdmpc2_continuous`] drops the agent,
/// [`run_tdmpc2_continuous`] saves its nets.
pub(super) fn tdmpc2_continuous_run<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, Continuous>>,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<(TdMpc2ContinuousOutcome, TdMpc2Continuous)>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    tdmpc2_continuous_run_measured(config, make_env, lane_source, resume, num_envs, None)
        .map(|(outcome, agent, _population)| (outcome, agent))
}

/// [`tdmpc2_continuous_run`], optionally measuring the executed online collection actions:
/// the tap is armed after prefill (or resume), so `Some` receives one `action.smoothness` event per
/// round, stepped by the round index. `None` allocates no measurement state and uses the unmeasured
/// path.
#[expect(
    clippy::too_many_lines,
    reason = "keeps resume collection updates and evaluation sequencing together"
)]
fn tdmpc2_continuous_run_measured<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
    // `lane_source`: the CLI/registry path's lane construction (the gymnasium vector stack);
    // `None` is the generic entry points' native construction, unchanged. Only consulted at
    // `num_envs > 1` — the single-env path (and the random prefill) step one persistent env by
    // design, which is also why `[train] normalize_*` is registry-refused for this family.
    lane_source: Option<&LaneSource<'_, Continuous>>,
    resume: Option<&Path>,
    num_envs: usize,
    measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<(
    TdMpc2ContinuousOutcome,
    TdMpc2Continuous,
    Option<PopulationRecord>,
)>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    validation::validate_num_envs(num_envs)?;
    config.validate()?;
    let device = backend::device();
    device.seed(config.seed);
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut env = make_env(config.seed)?;
    let (obs_dim, act_dim) = (env.obs_dim(), env.act_dim());
    let (low, high) = (env.action_low(), env.action_high());
    config.validate_env_shape_contract(obs_dim, act_dim, &low, &high)?;
    config.validate_replay_budget(obs_dim, act_dim, num_envs)?;
    let mut agent = TdMpc2Continuous::new(config, obs_dim, act_dim, low, high, &device);

    // Full-state resume: restore the model + Q, the policy, the EMA target Q, BOTH
    // optimisers' moments, the replay buffer, and the cumulative round — so training
    // continues warm rather than cold-restarting. (Not bit-identical to an
    // uninterrupted run: the env owns its RNG and restarts from `seed`.) Deterministic:
    // resuming twice is identical.
    if let Some(dir) = resume {
        let ck = dir.join("checkpoints");
        // ONE call on the model's own interface: shape-guarded model + q + policy safetensors →
        // id-preserving nets_state / policy_state → EMA target_q → BOTH optimisers' moments →
        // replay → round. The block this replaces borrowed four of the trainer's fields, spelled
        // the ten-artefact layout by hand and carried a nested closure to keep the borrows disjoint.
        agent
            .model
            .resume(&ck, &device, &mut agent.replay, &mut agent.round)?;
        replay::validate_replay(&agent.replay, obs_dim, act_dim)?;
        replay::apply_replay_cap(&mut agent.replay, config.replay_capacity_episodes);
        // The loaded replay replaces the prefill the cold budget priced above.
        config.validate_replay_budget_from(obs_dim, act_dim, num_envs, agent.replay.len())?;
        // Deterministic-but-distinct continuation stream.
        rng = StdRng::seed_from_u64(config.seed.wrapping_add(agent.round as u64));
    } else {
        agent
            .prefill(&mut env, &mut rng, config.prefill_episodes)
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
    }

    // `num_envs > 1` collects each round's episodes from N envs in parallel — the MPPI
    // planner runs as ONE batched pass over all N latents per step (`plan_batch` via
    // `collect_episodes_vectorized`); the N envs are built fresh (`seed + i`) since the
    // prefill above consumed `env`. `num_envs == 1` is the unchanged single-env path.
    let build_lanes = |base_seed: u64| -> crate::Result<Lanes<Continuous>> {
        let seeds: Vec<u64> = (0..num_envs)
            .map(|i| validation::wrapping_seed(base_seed, i))
            .collect::<crate::Result<_>>()?;
        if let Some(source) = lane_source {
            (source.builder)(&seeds)
        } else {
            let envs: Vec<E> = seeds
                .iter()
                .map(|seed| make_env(*seed))
                .collect::<crate::Result<_>>()?;
            Lanes::<Continuous>::native(envs, None)
        }
    };
    let mut collect_lanes = if num_envs > 1 {
        Some(build_lanes(config.seed)?)
    } else {
        None
    };
    let lanes = collect_lanes.as_mut().map(|lanes| LaneSet {
        lanes,
        rebuild: &build_lanes,
    });

    // Armed after prefill (or resume), so intervals cover online collection only.
    if measurement_events.is_some() {
        let bounds: Vec<(f32, f32)> = agent
            .model
            .action_low()
            .iter()
            .zip(agent.model.action_high().iter())
            .map(|(&lo, &hi)| (lo, hi))
            .collect();
        agent.action_measurements =
            Some(ActionMeasurements::try_new(num_envs.max(1), Some(&bounds))?);
    }
    // An in-run population shares everything learned; its members
    // plan and explore with their own settings and act in turn, one per round. A resumed
    // population restores its controller before the members take their settings.
    let resumed_population =
        progress::population_resume(resume.map(|dir| dir.join("checkpoints")).as_deref())?;
    let mut population = match progress::population_start()? {
        Some(configs) => {
            agent.members = vec![agent.config.clone(); configs.len()];
            for (member, member_config) in configs.iter().enumerate() {
                agent.configure_member(member, member_config)?;
            }
            Some(round_loop::RoundPopulation::start(
                configs.len(),
                resumed_population.as_ref(),
            )?)
        }
        None => None,
    };
    // `run_rounds`'s returned losses mirror what the flat `losses` vector always was
    // (one entry per `update_round` call, `updates_per_round` per round, in order).
    let (losses, real_returns) = round_loop::run_rounds(
        &mut agent,
        Some(&mut env),
        lanes,
        make_env,
        round_loop::RoundRunOptions {
            eval_seed: config.seed.wrapping_add(7),
            num_envs,
            rounds: config.rounds,
            episodes_per_round: config.episodes_per_round,
            updates_per_round: config.updates_per_round,
            eval_episodes: config.eval_episodes,
            measurement_events,
            population: population.as_mut(),
        },
        &mut rng,
    )?;
    // A population deploys the controller's best member's settings.
    let record = population
        .map(|population| population.record())
        .transpose()?;
    if let Some(record) = &record {
        agent.activate_member(record.deployed);
    }

    Ok((
        TdMpc2ContinuousOutcome {
            real_returns,
            losses,
        },
        agent,
        record,
    ))
}

/// Train continuous TD-MPC2 on any [`crate::env::ContinuousEnv`] and return the learning
/// curve. Deterministic for a fixed seed (run serially — the Flex init RNG
/// is process-global).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` fails validation (including its shape, action-box and
/// replay-budget bounds against the environment), and any error from constructing, resetting or
/// stepping an environment during training.
pub fn train_tdmpc2_continuous<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
) -> crate::Result<TdMpc2ContinuousOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The private runtime context holds the process-wide runtime lease — a second run is refused
    // with `Busy` before any env or backend work, and the context owns the family seed at this
    // boundary; the terminal result maps through the shared typed outcome losslessly. See
    // `crate::tdmpc2::train_tdmpc2` for the full rationale.
    RuntimeContext::admit_family_training(config.seed, || {
        train_tdmpc2_continuous_admitted(config, make_env)
    })
}

pub(crate) fn train_tdmpc2_continuous_admitted<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
) -> crate::Result<TdMpc2ContinuousOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    Ok(tdmpc2_continuous_run(config, make_env, None, None, 1)?.0)
}

/// Train continuous TD-MPC2 collecting the ONLINE rollouts from `num_envs` envs IN PARALLEL.
///
/// The MPPI planner runs as ONE batched pass over all N envs' latents per step (via `plan_batch`)
/// instead of N separate plans. Random prefill stays single-env (it has no planner to batch). Same
/// learning rule as [`train_tdmpc2_continuous`]; deterministic for a fixed `(seed, num_envs)`,
/// though the parallel collection reorders samples vs single-env.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `num_envs` or `config` fails validation (including its shape, action-box
/// and replay-budget bounds against the environment), and any error from constructing, resetting
/// or stepping an environment during training.
pub fn train_tdmpc2_continuous_vectorized<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<TdMpc2ContinuousOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context admits this entry — see `train_tdmpc2_continuous`.
    RuntimeContext::admit_family_training(config.seed, || {
        train_tdmpc2_continuous_vectorized_admitted(config, make_env, num_envs)
    })
}

pub(crate) fn train_tdmpc2_continuous_vectorized_admitted<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<TdMpc2ContinuousOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The vectorized collection lives in `tdmpc2_continuous_run`'s `num_envs > 1`
    // branch (shared with the CLI `run_tdmpc2_continuous` path); this is the curve-only
    // entry point.
    Ok(tdmpc2_continuous_run(config, make_env, None, None, num_envs)?.0)
}

/// Train continuous TD-MPC2 (optionally warm-starting from `resume`), save the full training state,
/// and return per-round [`MetricEvent`]s, the checkpoint filenames, and the final greedy-eval
/// return.
///
/// Portable name-keyed safetensors (latent model + Q + policy) are the inference artefacts
/// [`eval_tdmpc2_continuous`] reloads; the id-preserving `.bpk` records + optimiser records +
/// `target_q` + `replay.json` + `progress.json` are the full-state resume artefacts (see
/// `checkpoint`).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `num_envs` or `config` fails validation (including the shape, action-box
/// and replay-budget bounds against the environment), if `ckpt_dir` cannot be opened for
/// writing, if the `resume` checkpoint cannot be loaded or does not match, if an environment
/// fails to construct, reset or step, or if writing the checkpoint fails.
pub fn run_tdmpc2_continuous<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context admits this entry — see `train_tdmpc2_continuous`.
    // `run_tdmpc2_continuous_from` is this entry's admitted seam under a name of its own (the
    // registry path calls it directly, already holding the lease), so the context sits exactly
    // where the lease did.
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validation::validate_num_envs(num_envs)?;
    config.validate()?;
    let write_directory = WriteDirectory::open(ckpt_dir, "TD-MPC2 checkpoint")?;
    RunOutcome::from_result(run_tdmpc2_continuous_from(
        config,
        make_env,
        None,
        &write_directory,
        resume,
        num_envs,
        false,
    ))
    .into_result()
}

/// [`run_tdmpc2_continuous`] with an explicit lane source — the CLI/registry path's gymnasium-vector
/// construction. `None` is the public entry point's native construction, unchanged. Consulted
/// only at `num_envs > 1` (see the run function's own note).
pub(crate) fn run_tdmpc2_continuous_from<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, Continuous>>,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
    num_envs: usize,
    measure: bool,
) -> crate::Result<FamilyRun>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    let mut measured = Vec::new();
    let (outcome, mut agent, population) = tdmpc2_continuous_run_measured(
        config,
        make_env,
        lane_source,
        resume,
        num_envs,
        measure.then_some(&mut measured),
    )?;
    // One event per round, carrying the round's mean update loss (the flat `losses` are
    // `updates_per_round` per round, in order) plus, on eval rounds, the greedy real-env return.
    let per_round = config.updates_per_round.max(1);
    let events = round_loop::attach_eval_returns(
        outcome
            .losses
            .chunks(per_round)
            .enumerate()
            .map(|(round, chunk)| {
                let mean = chunk.iter().sum::<f32>() / chunk.len().max(1) as f32;
                let event = MetricEvent::new(round as u64, "train", "tdmpc2_continuous.round")
                    .with_value("loss", f64::from(mean));
                match agent.round_health.get(round) {
                    Some(health) => health.annotate(event),
                    None => event,
                }
            }),
        |round| agent.should_evaluate(round, config.rounds),
        &outcome.real_returns,
    );
    let events = smoothness::merge_interval_events(events, measured);
    // ONE call on the model's own interface (model + q safetensors, id-preserving nets_state, EMA
    // target_q, optim record, the policy trio, replay, progress). The shared boundary finalizes the
    // authoritative events before this fallible write sequence. An in-run population adds its
    // record; its members share every other artefact.
    let replay_saved = progress::checkpoint_after_events(&events, || {
        let replay_saved = agent.model.save(ckpt_dir, &agent.replay, agent.round)?;
        if let Some(record) = &population {
            checkpoint::save_population_to(record, ckpt_dir)?;
        }
        Ok(replay_saved)
    })?;

    let final_metric = f64::from(outcome.real_returns.last().copied().unwrap_or(0.0));
    Ok(FamilyRun {
        events,
        checkpoints: [
            "latent_model.safetensors",
            "q.safetensors",
            "policy.safetensors",
            "target_q.safetensors",
            "nets_state.bpk",
            "policy_state.bpk",
            "optim.bpk",
            "pi_optim.bpk",
            "replay.json",
            "progress.json",
        ]
        .into_iter()
        .filter(|&file| replay_saved || file != "replay.json")
        .chain(population.is_some().then_some(checkpoint::POPULATION_FILE))
        .map(String::from)
        .collect(),
        final_metric,
    })
}

/// Load a continuous TD-MPC2 checkpoint (latent model + Q + policy) and run `episodes` GREEDY
/// (plan-mean) real-env episodes, returning the per-episode returns.
///
/// `config` must match the checkpoint's shape (`load_module` errors otherwise). Planning consumes a
/// seeded RNG, so the result is deterministic for a fixed seed. Inference only: no optimiser /
/// replay state is touched.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` or `episodes` fails validation (including the shape and
/// action-box bounds against the environment), if the checkpoint in `ckpt_dir` cannot be loaded,
/// or if an environment fails to construct, reset or step.
pub fn eval_tdmpc2_continuous<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: ContinuousEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_tdmpc2_continuous_admitted(config, make_env, ckpt_dir, episodes, None)
    })
}

pub(crate) fn eval_tdmpc2_continuous_admitted<E, F>(
    config: &TdMpc2ContinuousConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<Vec<f32>>
where
    E: ContinuousEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    config.validate()?;
    validation::validate_episode_count(episodes)?;
    let device = backend::device();
    let env = make_env(config.seed)?;
    let (obs_dim, act_dim) = (env.obs_dim(), env.act_dim());
    let (low, high) = (env.action_low(), env.action_high());
    config.validate_env_shape_contract(obs_dim, act_dim, &low, &high)?;
    // A `Some` sink measures every greedy planned evaluation action as one sequential lane
    // over the env's own box.
    let mut measurements = ActionMeasurements::for_evaluation(
        measurement_events.as_deref().map(Vec::as_slice),
        episodes,
        || {
            Ok(Some(
                low.iter().copied().zip(high.iter().copied()).collect(),
            ))
        },
    )?;
    let mut agent = TdMpc2Continuous::new(config, obs_dim, act_dim, low, high, &device);
    // Load portable inference artefacts through the model's interface.
    agent.model.load_inference(ckpt_dir)?;
    let returns = agent.evaluate_episodes(
        make_env,
        validation::wrapping_seed(config.seed, 7)?,
        episodes,
        measurements.as_mut(),
    )?;
    ActionMeasurements::finish_evaluation(measurements, measurement_events)?;
    Ok(returns)
}

// ---- Browser stepper (co-located with the trainer). ---------------------------------

use crate::algo_env::ContinuousEnvSelected;
use crate::driver::{StepTrainer, StepTrainerState, StepUpdate, delegate_step_trainer_state};

/// A bespoke, step-at-a-time [`StepTrainer`] for continuous TD-MPC2 (browser event loop,
/// see [`crate::web::build_step_trainer`]) — owns all loop-carried state directly. Each
/// [`Self::step`] advances training by ONE ENV STEP (not one round), matching discrete
/// TD-MPC2's stepper granularity: continuous's MPPI planner is compute-heavy (`plan_iters`
/// refit passes over `plan_samples + plan_pi_samples` candidates each), so a coarser
/// one-round-per-call granularity (PPO's convention) would block a browser event loop for
/// a full `episodes_per_round`-episode collection plus `updates_per_round` gradient
/// updates per call — TD-MPC2 (both variants) keeps the finer granularity instead.
///
/// The random-action replay PREFILL runs ONCE at construction in
/// [`tdmpc2_continuous_step_trainer`], matching `tdmpc2_continuous_run`'s cold-start setup
/// byte for byte.
pub(super) struct TdMpc2ContinuousStepTrainer {
    pub(super) agent: TdMpc2Continuous,
    pub(super) env: ContinuousEnvSelected,
    pub(super) rng: StdRng,
    pub(super) observation: Vec<f32>,
    pub(super) episode_steps: usize,
    /// Per-episode transition buffer: `collect_episode`/`rollout` builds a whole episode
    /// in one call, but the stepper needs single-step increments, so this buffer — mirroring
    /// discrete TD-MPC2's `cur_obs`/`cur_act`/`cur_rew` fields — lives on the stepper rather
    /// than on [`TdMpc2Continuous`] itself.
    pub(super) cur_obs: Vec<f32>,
    pub(super) cur_act: Vec<f32>,
    pub(super) cur_rew: Vec<f32>,
    pub(super) cur_len: usize,
    /// Episodes collected so far this round (the orchestration loop counts this via a
    /// plain `for` loop, not a struct field — the stepper needs it as state across `step`
    /// calls).
    pub(super) episodes_this_round: usize,
    pub(super) max_episode_steps: usize,
    pub(super) eval_episodes: usize,
    pub(super) eval_seed: u64,
    /// Rounds (learning updates) against `TdMpc2ContinuousConfig::rounds`. The curve is the mean
    /// greedy (plan-mean) real-env return at each eval point, matching
    /// `tdmpc2_continuous_run` by `tdmpc2_continuous_stepper_matches_run`.
    pub(super) progress: StepTrainerState,
    /// Decoupled real-time DISPLAY envs: lazily grown to `m` on the first `display_step`,
    /// run the CURRENT policy GREEDILY (the plan-mean action) and auto-reset at episode end.
    pub(super) display_envs: Vec<ContinuousEnvSelected>,
    pub(super) display_obs: Vec<Vec<f32>>,
    /// RNG for display acting — a stream OF ITS OWN so the display fleet never perturbs training's
    /// `rng`. Unlike the discrete stepper (whose enumerated planner is RNG-free, so it has no such
    /// field), greedy planning here still DRAWS: `act` runs the MPPI plan on both branches and only
    /// post-plan execution noise is added when `explore` is true, so each display action consumes
    /// `plan_iters·horizon·plan_samples·act_dim` MPPI normals plus `horizon·plan_pi_samples·act_dim`
    /// policy-prior normals (5240 at the defaults). The display rollout is therefore deterministic as
    /// a WHOLE STREAM for a fixed seed, not per-observation reproducible — matching the module
    /// header's "planning consumes host RNG".
    pub(super) display_rng: StdRng,
    /// Builder for display envs (the SAME `make_env` closure the training env was
    /// built from), seeded from a high offset so display envs never collide with training
    /// seeds.
    pub(super) make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>>,
}

impl StepTrainer for TdMpc2ContinuousStepTrainer {
    #[expect(
        clippy::too_many_lines,
        reason = "keeps collection, update, evaluation, and progress bookkeeping in one step"
    )]
    fn step(&mut self) -> crate::Result<Option<StepUpdate>> {
        if self.progress.pending_smoothness_event.is_some() {
            return Err(crate::OniroError::InvalidConfig(
                "browser smoothness event must be drained before the next step".into(),
            ));
        }
        if self.finished() {
            return Ok(None);
        }
        let result = (|| {
            if self.agent.config.episodes_per_round > 0 {
                // Per-step collection body — deliberately NOT factored into a shared `advance_one` the way the
                // other three model-based families are. This family's per-EPISODE collection is already shared
                // via `rollout` (a whole-episode roller generic over a `pick` closure, reused by BOTH
                // `collect_episode` and random-action `prefill`), so a per-STEP seam here would need a
                // closure-threaded, multi-buffer method heavier than the ~12 lines it removes. Mirrors
                // `rollout`'s body: MPPI plan-sample action → step → buffer (RAW obs, reward × reward_scale).
                let action = self
                    .agent
                    .act(&self.observation, true, &mut self.rng)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
                let step = self
                    .env
                    .step(&action)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
                self.episode_steps += 1;
                let capped = self.episode_steps >= self.max_episode_steps;
                let done = step.terminated || step.truncated || capped;
                if let Some(measurements) = &mut self.agent.action_measurements {
                    measurements
                        .record(0, &action, done)
                        .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
                }
                self.cur_obs.extend_from_slice(&self.observation);
                self.cur_act.extend_from_slice(&action);
                self.cur_rew
                    .push(step.reward * self.agent.config.reward_scale);
                self.cur_len += 1;
                if done {
                    replay::push_replay_capped(
                        &mut self.agent.replay,
                        EpisodeData {
                            observations: mem::take(&mut self.cur_obs),
                            actions: mem::take(&mut self.cur_act),
                            rewards: mem::take(&mut self.cur_rew),
                            len: self.cur_len,
                            terminated: step.terminated,
                        },
                        self.agent.config.replay_capacity_episodes,
                    );
                    self.cur_len = 0;
                    self.episodes_this_round += 1;
                    self.observation = self
                        .env
                        .reset()
                        .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
                    self.episode_steps = 0;
                } else {
                    self.observation = step.observation;
                }
            }

            if self.episodes_this_round < self.agent.config.episodes_per_round {
                return Ok(None);
            }
            self.episodes_this_round = 0;
            let updates_per_round = self.agent.config.updates_per_round;
            let mut loss_sum = 0.0f32;
            for update in 0..updates_per_round {
                let loss = self.agent.update(&mut self.rng).map_err(|error| {
                    error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner)
                })?;
                if !loss.is_finite() {
                    return Err(crate::OniroError::Component(format!(
                        "training diverged: round {}, update {update} returned a non-finite loss \
                         ({loss}) — the model's own predictions have gone NaN/±inf, so every later \
                         round would train on NaN weights",
                        self.progress.updates
                    ))
                    .at_phase(crate::TrainerPhase::UpdateActorValuePlanner));
                }
                loss_sum += loss;
            }
            let mean_loss = loss_sum / updates_per_round.max(1) as f32;
            self.agent
                .round_completed()
                .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
            self.progress.updates += 1;
            if self
                .agent
                .should_evaluate(self.progress.updates - 1, self.progress.target)
            {
                let make_env_fn = |seed: u64| (self.make_env)(seed);
                let ret = self
                    .agent
                    .evaluate(&make_env_fn, self.eval_seed, self.eval_episodes)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
                self.progress.mean_returns.push(ret);
            }
            if let Some(measurements) = self.agent.action_measurements.as_mut() {
                self.progress.pending_smoothness_event =
                    Some(measurements.finish_interval((self.progress.updates - 1) as u64)?);
            }
            Ok(Some(StepUpdate {
                update_index: self.progress.updates - 1,
                mean_return: self.progress.mean_returns.last().copied().unwrap_or(0.0),
                loss: mean_loss,
                aux: Vec::new(),
            }))
        })();
        if result.is_err() {
            self.agent.action_measurements = None;
        }
        result
    }

    delegate_step_trainer_state!(progress);

    fn observation(&self) -> &[f32] {
        &self.observation
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        let obs_dim = self.agent.obs_dim;
        let mut stateless = vec![(); self.display_envs.len()];
        driver::step_display_fleet::<Continuous, _, _>(
            &mut driver::DisplayFleetState {
                envs: &mut self.display_envs,
                obs: &mut self.display_obs,
                lanes: &mut stateless,
            },
            (m, steps),
            |observation| {
                observation.len() == obs_dim && observation.iter().all(|value| value.is_finite())
            },
            &*self.make_env,
            || (),
            // GREEDY (the plan-mean action — no execution noise, but the MPPI plan itself still
            // draws from `display_rng`; see the field's doc).
            |observation, ()| self.agent.act(observation, false, &mut self.display_rng),
        )?;
        Ok(&self.display_obs)
    }
}

/// Build a [`TdMpc2ContinuousStepTrainer`] for a browser event loop, replicating
/// `tdmpc2_continuous_run`'s cold-start (`num_envs == 1`, `resume = None`) setup exactly —
/// the parity anchor `tdmpc2_continuous_stepper_matches_run`.
pub(crate) fn tdmpc2_continuous_step_trainer(
    config: &RunConfig,
) -> crate::Result<Box<dyn StepTrainer>> {
    let cfg = super::tdmpc2_continuous_config(config);
    // The same up-front refusal of degenerate `[tdmpc2_continuous]` values `tdmpc2_continuous_run`
    // performs, before the env factory, as the discrete stepper does: an empty replay (no prefill
    // and no online episodes) would otherwise panic at the first update, aborting a wasm page.
    cfg.validate()?;
    let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> =
        Box::new(algo_env::continuous_make_env(config)?);
    let device = backend::device();
    device.seed(cfg.seed);
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut env = make_env(cfg.seed)?;
    let (obs_dim, act_dim) = (env.obs_dim(), env.act_dim());
    let (low, high) = (env.action_low(), env.action_high());
    cfg.validate_env_shapes(obs_dim, act_dim, &low, &high)?;
    let measurement_bounds = config.smoothing.measure.then(|| {
        low.iter()
            .copied()
            .zip(high.iter().copied())
            .collect::<Vec<_>>()
    });
    let mut agent = TdMpc2Continuous::new(&cfg, obs_dim, act_dim, low, high, &device);
    agent
        .prefill(&mut env, &mut rng, cfg.prefill_episodes)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
    if let Some(bounds) = measurement_bounds.as_deref() {
        agent.action_measurements = Some(ActionMeasurements::try_new(1, Some(bounds))?);
    }
    let observation = env.reset()?;
    Ok(Box::new(TdMpc2ContinuousStepTrainer {
        agent,
        env,
        rng,
        observation,
        episode_steps: 0,
        cur_obs: Vec::new(),
        cur_act: Vec::new(),
        cur_rew: Vec::new(),
        cur_len: 0,
        episodes_this_round: 0,
        max_episode_steps: cfg.max_episode_steps,
        eval_episodes: cfg.eval_episodes,
        eval_seed: cfg.seed.wrapping_add(7),
        progress: StepTrainerState::new(cfg.rounds),
        display_envs: Vec::new(),
        display_obs: Vec::new(),
        display_rng: StdRng::seed_from_u64(cfg.seed),
        make_env,
    }))
}
