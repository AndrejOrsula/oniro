use crate::round_loop::{self, LaneSet, RoundUpdate};
use crate::space::Discrete;
use crate::toolkit::backend;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::lanes::Lanes;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::{FamilyRun, MetricEvent};
use rand::rngs::StdRng;
use std::path::Path;

use super::TdMpc2Config;
use super::td_mpc2::TdMpc2;
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::checkpoint::PopulationRecord;
use crate::toolkit::lanes::LaneSource;
use crate::toolkit::{checkpoint, progress, replay, smoothness};
use crate::{driver, validation};

/// Per-update / per-eval traces from a TD-MPC2 run.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TdMpc2Outcome {
    /// Greedy real-env return at each evaluation point (the learning curve).
    pub real_returns: Vec<f32>,
    /// Total combined loss per gradient update.
    pub losses: Vec<f32>,
}

pub(super) fn tdmpc2_run<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, Discrete>>,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<(TdMpc2Outcome, TdMpc2)>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    tdmpc2_run_measured(config, make_env, lane_source, resume, num_envs, None)
        .map(|(outcome, agent, _population)| (outcome, agent))
}

/// [`tdmpc2_run`], optionally measuring the executed online collection actions: the tap is
/// armed after prefill (or resume), so `Some` receives one `action.smoothness` event per round,
/// stepped by the round index. `None` allocates no measurement state and uses the unmeasured
/// path.
fn tdmpc2_run_measured<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
    // `lane_source`: the CLI/registry path's lane construction (the gymnasium vector stack);
    // `None` is the generic entry points' native construction, unchanged. Only consulted at
    // `num_envs > 1` — the single-env path (and the random prefill) step one persistent env by
    // design, which is also why `[train] normalize_*` is registry-refused for this family.
    lane_source: Option<&LaneSource<'_, Discrete>>,
    resume: Option<&Path>,
    num_envs: usize,
    measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<(TdMpc2Outcome, TdMpc2, Option<PopulationRecord>)>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    use rand::SeedableRng;
    config.validate()?;
    validation::validate_num_envs(num_envs)?;
    let device = backend::device();
    device.seed(config.seed); // seed weight init BEFORE constructing the agent
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut collect_env = make_env(config.seed)?;
    let (obs_dim, n_actions) = (collect_env.obs_dim(), collect_env.n_actions());
    // The enumeration bound needs the env's action count, so it is checked here rather than in
    // `validate()` — before `TdMpc2::new` builds the `n_actions ^ horizon` table.
    config.validate_planner(n_actions, num_envs)?;
    config.validate_env_shape_contract(obs_dim, n_actions)?;
    config.validate_replay_budget(obs_dim, n_actions, num_envs)?;
    let mut agent = TdMpc2::new(config, obs_dim, n_actions, &device);
    agent.num_envs = num_envs;

    // Full-state resume: restore the model + Q, the EMA target, the optimiser moments,
    // the replay buffer, and the cumulative round — so training CONTINUES rather than
    // cold-restarting. (Not bit-identical to an uninterrupted run: the env owns its own
    // RNG and restarts from `seed`.) Deterministic: resuming twice is identical.
    if let Some(dir) = resume {
        let ck = dir.join("checkpoints");
        // ONE call on the model's own interface: shape-guarded model + q safetensors →
        // id-preserving nets_state → EMA target_q → optimiser moments → replay → round. The block
        // this replaces spelled the artefact layout, the two submodule accessors and the optimiser
        // rebuild out by hand while borrowing three of the trainer's fields.
        agent
            .model
            .resume(&ck, &device, &mut agent.replay, &mut agent.round)?;
        replay::validate_replay(&agent.replay, obs_dim, n_actions)?;
        replay::apply_replay_cap(&mut agent.replay, config.replay_capacity_episodes);
        // The loaded replay replaces the prefill the cold budget priced above.
        config.validate_replay_budget_from(obs_dim, n_actions, num_envs, agent.replay.len())?;
        // Deterministic-but-distinct continuation stream.
        rng = StdRng::seed_from_u64(validation::wrapping_seed(config.seed, agent.round)?);
    } else {
        agent
            .prefill(&mut collect_env, &mut rng, config.prefill_episodes)
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
    }

    // `num_envs > 1` collects the online rollouts from N lanes stepped as one sweep (the
    // enumerated planner runs as ONE batched pass over all N latents per step);
    // `num_envs == 1` is the unchanged single-env path. Prefill stays single-env above
    // (no forward to batch); the N collection envs are built fresh (`seed + i` — the frozen
    // derivation, unchanged) since `collect_env` was consumed by prefill.
    //
    // The generic entry points accept ANY caller env, which only the native backend can hold; the
    // CLI/registry path passes a gym-backed `LaneSource` (which additionally can normalize) via
    // `Algo::train` — these generic entry points stay native, and are already pinned bit-identical
    // to that backend by `tests/lanes_conformance.rs`.
    let build_lanes = |base_seed: u64| -> crate::Result<Lanes<Discrete>> {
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
            Lanes::<Discrete>::native(envs, None)
        }
    };
    let mut vec_lanes = if num_envs > 1 {
        Some(build_lanes(config.seed)?)
    } else {
        None
    };
    let lanes = vec_lanes.as_mut().map(|lanes| LaneSet {
        lanes,
        rebuild: &build_lanes,
    });
    // Armed after prefill (or resume), so the intervals cover online collection only.
    if measurement_events.is_some() {
        agent.action_measurements = Some(ActionMeasurements::try_new(num_envs.max(1), None)?);
    }
    // An in-run population shares everything learned.
    let mut population = agent.start_population(resume)?;
    // `run_rounds`'s returned losses mirror `agent.losses` exactly (`update_round` pushes
    // into both); `agent.losses` is the one downstream callers read.
    let (_, real_returns) = round_loop::run_rounds(
        &mut agent,
        Some(&mut collect_env),
        lanes,
        make_env,
        round_loop::RoundRunOptions {
            eval_seed: validation::wrapping_seed(config.seed, 7)?,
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
        TdMpc2Outcome {
            real_returns,
            losses: agent.losses.clone(),
        },
        agent,
        record,
    ))
}

/// Train discrete TD-MPC2 on any [`crate::env::DiscreteEnv`] and return the learning curve.
/// Deterministic for a fixed [`TdMpc2Config::seed`] (run serially — the Flex init
/// RNG is process-global).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the runtime lease, or an error if
/// `config` fails validation against the environment or an environment fails to build or step.
pub fn train_tdmpc2<E, F>(config: &TdMpc2Config, make_env: &F) -> crate::Result<TdMpc2Outcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The private runtime context guards every direct entry of this family. A
    // second run is refused with `Busy` before any env or backend work, and it owns the family seed
    // at this boundary; the terminal result is classified through the shared typed
    // `crate::runtime::RunOutcome` and mapped back onto the `Result` surface losslessly.
    // Tick delivery stays on the ambient transport; a direct entry installs no observer, so its
    // ticks remain no-ops. Mirrors `crate::world_model::entry::train_dreamer`.
    RuntimeContext::admit_family_training(config.seed, || train_tdmpc2_admitted(config, make_env))
}

pub(crate) fn train_tdmpc2_admitted<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
) -> crate::Result<TdMpc2Outcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    Ok(tdmpc2_run(config, make_env, None, None, 1)?.0)
}

/// Train discrete TD-MPC2 collecting the ONLINE rollouts from `num_envs` envs in parallel via the
/// `round_loop` seam.
///
/// The enumerated planner runs as ONE batched pass over all N envs' latents per step (vs N separate
/// plans). Random prefill stays single-env (it has no forward pass to batch). Same learning rule as
/// [`train_tdmpc2`]; deterministic for a fixed `(seed, num_envs)`, though the parallel collection
/// reorders samples so the curve differs from single-env.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the runtime lease, or an error if
/// `num_envs` or `config` fails validation or an environment fails to build or step.
pub fn train_tdmpc2_vectorized<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<TdMpc2Outcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context manages the lease — see `train_tdmpc2`.
    RuntimeContext::admit_family_training(config.seed, || {
        train_tdmpc2_vectorized_admitted(config, make_env, num_envs)
    })
}

pub(crate) fn train_tdmpc2_vectorized_admitted<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<TdMpc2Outcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    validation::validate_num_envs(num_envs)?;
    // The vectorized collection lives in `tdmpc2_run`'s `num_envs > 1` branch (shared
    // with the CLI `run_tdmpc2` path); this is the curve-only entry point.
    Ok(tdmpc2_run(config, make_env, None, None, num_envs)?.0)
}

/// Train TD-MPC2, save the latent model + Q-ensemble as safetensors, and return per-round
/// [`MetricEvent`]s, the checkpoint filenames, and the final real-eval return.
///
/// Optionally warm-starts from `resume`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the runtime lease, or an error if
/// `config` or `num_envs` fails validation, `ckpt_dir` cannot be opened, the `resume` checkpoint
/// cannot be loaded, an environment fails to build or step, or writing the checkpoint fails.
pub fn run_tdmpc2<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context manages the lease — see `train_tdmpc2`. `run_tdmpc2_from` is this
    // entry's admitted seam under a name of its own (the registry path calls it directly,
    // already holding the lease), so the context sits exactly where the lease did.
    let _context = RuntimeContext::for_family_training(config.seed)?;
    config.validate()?;
    validation::validate_num_envs(num_envs)?;
    let write_directory = WriteDirectory::open(ckpt_dir, "TD-MPC2 checkpoint")?;
    RunOutcome::from_result(run_tdmpc2_from(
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

/// [`run_tdmpc2`] with an explicit lane source — the CLI/registry path's gymnasium-vector
/// construction. `None` is the public entry point's native construction, unchanged. Consulted
/// only at `num_envs > 1` (see the run function's own note).
pub(crate) fn run_tdmpc2_from<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, Discrete>>,
    ckpt_dir: &WriteDirectory,
    resume: Option<&Path>,
    num_envs: usize,
    measure: bool,
) -> crate::Result<FamilyRun>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    let mut measured = Vec::new();
    let (outcome, mut agent, population) = tdmpc2_run_measured(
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
                let event = MetricEvent::new(round as u64, "train", "tdmpc2.round")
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
    // target_q, optim record, replay, progress). The shared boundary finalizes the authoritative
    // events before this fallible write sequence. An in-run population adds its record; its
    // members share every other artefact.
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
            "nets_state.bpk",
            "target_q.safetensors",
            "optim.bpk",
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

/// Load a TD-MPC2 checkpoint (`latent_model.safetensors` + `q.safetensors`) and run `episodes`
/// GREEDY real-env episodes, returning the per-episode returns.
///
/// The enumerated planner is RNG-free, so the episodes are deterministic. `config` must match the
/// checkpoint's shape.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the runtime lease, or an error if
/// `config` or `episodes` fails validation, the checkpoint in `ckpt_dir` cannot be loaded, or
/// an environment fails to build or step.
pub fn eval_tdmpc2<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary, as root's archived-config evaluation does) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_tdmpc2_admitted(config, make_env, ckpt_dir, episodes, None)
    })
}

pub(crate) fn eval_tdmpc2_admitted<E, F>(
    config: &TdMpc2Config,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<Vec<f32>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    config.validate()?;
    validation::validate_episode_count(episodes)?;
    let device = backend::device();
    let env = make_env(config.seed)?;
    let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
    config.validate_planner(n_actions, 1)?;
    config.validate_env_shape_contract(obs_dim, n_actions)?;
    let mut agent = TdMpc2::new(config, obs_dim, n_actions, &device);
    // Load inference artefacts through the model API; keep its submodules private.
    agent.model.load_inference(ckpt_dir)?;
    // A `Some` sink measures every greedy planned evaluation action as one sequential lane.
    let mut measurements = ActionMeasurements::for_evaluation(
        measurement_events.as_deref().map(Vec::as_slice),
        episodes,
        || Ok(None),
    )?;
    let returns = agent.greedy_episode_returns(
        make_env,
        validation::wrapping_seed(config.seed, 7)?,
        episodes,
        config.max_episode_steps,
        measurements.as_mut(),
    )?;
    ActionMeasurements::finish_evaluation(measurements, measurement_events)?;
    Ok(returns)
}

use crate::algo_env::EnvSelected;
use crate::driver::{StepTrainer, StepTrainerState, StepUpdate, delegate_step_trainer_state};

/// A bespoke, step-at-a-time [`StepTrainer`] for a browser event loop (see
/// [`crate::web::build_step_trainer`]) — owns all loop-carried state directly. Each
/// [`Self::step`] advances training by ONE ENV STEP (not one round), so a browser event
/// loop never blocks for a full round of episodes and updates. The learning curve is the
/// GREEDY-eval trace (`eval_returns` — the real episode return of the enumerated MPC planner,
/// evaluated on the eval schedule), NOT a loss: TD-MPC2 has no per-update return scalar,
/// so the eval return is the only meaningful "return" to plot — a genuine climbing curve,
/// and one the "SOLVED" check can read. The single-env path only — `build_step_trainer`
/// refuses a wider `num_envs` (`BrowserCaps::cpu_max_num_envs`), and the online loop mirrors
/// `tdmpc2_run`'s `num_envs == 1` branch exactly. See
/// `tdmpc2_stepper_matches_run`.
///
/// The random-action replay PREFILL runs ONCE at construction in
/// `registry::Tdmpc2Algo::step_trainer`, matching `tdmpc2_run`'s cold-start setup byte for byte
/// (same env + rng, so the online-loop RNG stream stays continuous).
///
/// TD-MPC2 is STATELESS: the greedy MPC planner carries no recurrent state and draws no
/// RNG, so there is NO `display_states` vector (unlike the recurrent Dreamer stepper).
pub(super) struct TdMpc2StepTrainer {
    pub(super) agent: TdMpc2,
    pub(super) env: EnvSelected,
    pub(super) eval_env: EnvSelected,
    pub(super) rng: StdRng,
    pub(super) observation: Vec<f32>,
    pub(super) episode_steps: usize,
    pub(super) max_episode_steps: usize,
    pub(super) eval_episodes: usize,
    /// Rounds (learning updates) against `TdMpc2Config::rounds`. The curve is the GREEDY-eval
    /// return trace (mirrors `tdmpc2_run`'s `real_returns`): TD-MPC2 has no per-update return
    /// scalar, so this eval trace is its learning curve. `tdmpc2_run` is checked by
    /// `tdmpc2_stepper_matches_run`.
    pub(super) progress: StepTrainerState,
    /// Decoupled real-time DISPLAY envs: lazily grown to `m` on the first `display_step`, run the
    /// CURRENT policy GREEDILY (the deterministic enumerated MPC planner) and auto-reset at episode
    /// end. Separate from the training env, so a frontend can watch the improving policy at
    /// real-time cadence while `step` trains full-speed.
    pub(super) display_envs: Vec<EnvSelected>,
    /// Latest observation per display env (one row per env; returned to the frontend for
    /// rendering).
    pub(super) display_obs: Vec<Vec<f32>>,
    /// Builder for display envs (the SAME `make_env` closure the training/eval envs were
    /// built from), seeded from a high offset so display envs never collide with training seeds.
    pub(super) make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>>,
}

impl StepTrainer for TdMpc2StepTrainer {
    /// One env-step iteration of TD-MPC2 training: explore-act → step
    /// env → observe → fire a round's updates when
    /// `episodes_this_round` is met, as `RoundLoop::update_round` does → maybe eval.
    fn step(&mut self) -> crate::Result<Option<StepUpdate>> {
        if self.progress.pending_smoothness_event.is_some() {
            return Err(crate::OniroError::InvalidConfig(
                "browser smoothness event must be drained before the next step".into(),
            ));
        }
        if self.finished() {
            return Ok(None);
        }
        if self.agent.config.episodes_per_round > 0 {
            let done = match self.agent.advance_one(
                &mut self.env,
                &mut self.observation,
                &mut self.episode_steps,
                &mut self.rng,
                self.max_episode_steps,
            ) {
                Ok(done) => done,
                Err(error) => {
                    self.agent.action_measurements = None;
                    return Err(error.at_phase(crate::TrainerPhase::Collect));
                }
            };
            if done {
                self.observation = match self.env.reset() {
                    Ok(observation) => observation,
                    Err(error) => {
                        self.agent.action_measurements = None;
                        return Err(error.at_phase(crate::TrainerPhase::Collect));
                    }
                };
                self.episode_steps = 0;
            }
        }

        if self.agent.episodes_this_round < self.agent.config.episodes_per_round {
            return Ok(None);
        }
        self.agent.episodes_this_round = 0;
        let mut loss_sum = 0.0f32;
        let updates_per_round = self.agent.config.updates_per_round;
        for update in 0..updates_per_round {
            let loss = self
                .agent
                .update(&mut self.rng)
                .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
            if !loss.is_finite() {
                self.agent.action_measurements = None;
                return Err(crate::OniroError::Component(format!(
                    "training diverged: round {}, update {update} returned a non-finite loss \
                     ({loss}) — the model's own predictions have gone NaN/±inf, so every later \
                     round would train on NaN weights",
                    self.progress.updates
                ))
                .at_phase(crate::TrainerPhase::UpdateActorValuePlanner));
            }
            self.agent.losses.push(loss);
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
            let ret = match self.agent.evaluate_on(
                &mut self.eval_env,
                self.eval_episodes,
                self.max_episode_steps,
            ) {
                Ok(ret) => ret,
                Err(error) => {
                    self.agent.action_measurements = None;
                    return Err(error.at_phase(crate::TrainerPhase::Evaluate));
                }
            };
            self.progress.mean_returns.push(ret);
        }
        self.progress.pending_smoothness_event = self
            .agent
            .action_measurements
            .as_mut()
            .map(|measurements| measurements.finish_interval((self.progress.updates - 1) as u64))
            .transpose()
            .inspect_err(|_| {
                self.agent.action_measurements = None;
            })?;
        Ok(Some(StepUpdate {
            update_index: self.progress.updates - 1,
            mean_return: self.progress.mean_returns.last().copied().unwrap_or(0.0),
            loss: mean_loss,
            aux: Vec::new(),
        }))
    }

    delegate_step_trainer_state!(progress);

    fn observation(&self) -> &[f32] {
        &self.observation
    }

    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        let obs_dim = self.agent.obs_dim;
        let mut stateless = vec![(); self.display_envs.len()];
        driver::step_display_fleet::<Discrete, _, _>(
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
            // GREEDY (the deterministic enumerated MPC plan; draws no RNG). TD-MPC2 is STATELESS,
            // so each act is independent of the previous (unlike the recurrent Dreamer stepper).
            |observation, ()| self.agent.greedy_action(observation),
        )?;
        Ok(&self.display_obs)
    }
}
