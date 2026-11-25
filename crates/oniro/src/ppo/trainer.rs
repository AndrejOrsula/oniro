//! Shared generic PPO collection, evaluation, and native run orchestration.

use crate::{FamilyRun, SchedulePoint};
use rand::rngs::StdRng;

use super::learner::PpoLearner;
use super::registry::PPO_LIVE_CONFIG_KEYS;
use super::{PpoConfig, PpoOutcome, learner};
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::space::{ActionSpace, Discrete, EnvFor};
use crate::toolkit::backend::{self, Device};
use crate::toolkit::env::{DiscreteEnv, EvalNormalizedEnv};
use crate::toolkit::health::Health;
use crate::toolkit::lanes::{LaneSource, Lanes, NormState};
use crate::toolkit::returns::Boundary;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{checkpoint, progress, smoothness};
use crate::{MetricEvent, validation};
use std::path::Path;
use std::{iter, slice};

/// One fixed-length vectorised rollout: flat `[T·N]` samples for the update, plus the `[T][N]`
/// reward/value/boundary arrays and `[N]` bootstrap for GAE. Row order is step-major then env
/// (`j = t·N + i`), matching how the update flattens GAE's `[T][N]` output.
pub(super) struct Rollout<S: ActionSpace> {
    pub(super) obs: Vec<f32>,                // [T·N · obs_dim]
    pub(super) action: Vec<S::Stored>,       // [T·N · act_width]
    pub(super) act_width: usize, // stored elements per row (1 discrete, act_dim continuous)
    pub(super) old_logprob: Vec<f32>, // [T·N]
    pub(super) reward: Vec<Vec<f32>>, // [T][N]
    pub(super) value: Vec<Vec<f32>>, // [T][N]
    pub(super) boundary: Vec<Vec<Boundary>>, // [T][N] — how (and whether) each step ended its episode
    pub(super) bootstrap: Vec<f32>,          // [N]
}

/// The PPO collection-and-evaluation trainer, generic over the action space `S`. Discrete
/// (`Ppo<Discrete>`) and continuous (`Ppo<Continuous>`) are the SAME loop; the space supplies the
/// net, the collection sampling, the greedy-eval action, and the minibatch tensor via the
/// [`ActionSpace`] seam.
///
/// Learner parameters and Adam moments are behind `learner`'s narrow interface. This type owns the
/// collector, evaluator, and their three configuration knobs.
pub(crate) struct Ppo<S: ActionSpace> {
    /// The mutable learner state and the immutable knobs its update rule reads.
    pub(super) learner: PpoLearner<S>,
    /// Rollout horizon `T`: steps collected per lane per iteration. A COLLECTION knob.
    pub(super) rollout_steps: usize,
    /// The collector's per-episode step cap — a boundary the env never reports, so the collector
    /// applies (and resets on) it itself. Not a learner knob.
    pub(super) max_episode_steps: usize,
    /// Per-episode step cap for greedy eval. An EVALUATION knob.
    eval_max_steps: usize,
}

impl<S: ActionSpace> Ppo<S> {
    #[cfg(test)]
    pub(super) fn new(
        config: &PpoConfig,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> Self {
        Self::try_new(config, obs_dim, meta, device)
            .expect("PPO action metadata must be preflighted before construction")
    }

    /// Build the collector/evaluator and, inside it, the learner — the one place the family config
    /// is split into the learner's knob record and the collection/evaluation knobs kept here.
    pub(super) fn try_new(
        config: &PpoConfig,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> crate::Result<Self> {
        Ok(Self {
            learner: PpoLearner::try_new(&config.hyper(), obs_dim, meta, device)?,
            rollout_steps: config.rollout_steps,
            max_episode_steps: config.max_episode_steps,
            eval_max_steps: config.eval_max_steps,
        })
    }

    // The rollout collector lives in [`crate::ppo::collection`]; this file keeps construction,
    // evaluation and the run driver. Registry mapping lives in `registry`.

    /// Greedy per-episode returns over fresh envs; deterministic for a fixed seed (greedy action
    /// selection — argmax logit / clipped mean — draws no RNG).
    fn evaluate<E, F>(
        &self,
        make_env: &F,
        seed: u64,
        episodes: usize,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<Vec<f32>>
    where
        E: EnvFor<S>,
        F: Fn(u64) -> crate::Result<E>,
    {
        validation::validate_episode_count(episodes)?;
        let mut returns = Vec::with_capacity(episodes);
        for e in 0..episodes {
            let episode_seed = validation::wrapping_seed(seed, e)?;
            let mut env = make_env(episode_seed)?;
            let mut obs = env.reset()?;
            let mut ret = 0.0f32;
            for _ in 0..self.eval_max_steps {
                let (params, width) = self.learner.forward_policy(slice::from_ref(&obs))?;
                let action = S::greedy(self.learner.cfg(), &params[0..width]);
                let step = env.step(&action)?;
                validation::validate_observation_width(
                    &step.observation,
                    S::obs_dim(self.learner.cfg()),
                    format_args!("PPO evaluation step"),
                )?;
                if let Some(measurements) = measurements.as_deref_mut() {
                    measurements.record_executed(
                        0,
                        &S::measurement_values(&action)?,
                        step.terminated || step.truncated,
                    )?;
                }
                ret += step.reward;
                obs = step.observation;
                if step.terminated || step.truncated {
                    break;
                }
            }
            if let Some(measurements) = measurements.as_deref_mut() {
                measurements.end_episode(0)?;
            }
            returns.push(ret);
        }
        Ok(returns)
    }
}

/// Run PPO and return the learning curve AND the trained agent (so a caller can checkpoint).
/// Unmeasured; see [`ppo_run_measured`], the single source of truth for the loop.
pub(crate) fn ppo_run<S, E, F>(
    config: &PpoConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, S>>,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<(PpoOutcome, Ppo<S>, Option<NormState>)>
where
    S: ActionSpace,
    E: EnvFor<S> + 'static,
    EvalNormalizedEnv<E>: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    let (outcome, agent, norm_state, ..) =
        ppo_run_measured(config, make_env, lane_source, resume, num_envs, None)?;
    Ok((outcome, agent, norm_state))
}

/// [`ppo_run`], optionally measuring every executed collection action: one
/// `action.smoothness` event per iteration, stepped by the iteration index. `None` allocates no
/// measurement state and follows the unmeasured path. Also returns update-health diagnostics for
/// each iteration.
#[expect(
    clippy::type_complexity,
    reason = "Return related values together because callers consume them as one result."
)]
#[expect(
    clippy::too_many_lines,
    reason = "runs measured ppo training evaluation and checkpoint lifecycle"
)]
pub(crate) fn ppo_run_measured<S, E, F>(
    config: &PpoConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, S>>,
    resume: Option<&Path>,
    num_envs: usize,
    mut measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<(
    PpoOutcome,
    Ppo<S>,
    Option<NormState>,
    Vec<Health>,
    Option<PpoPopulationState<S>>,
)>
where
    S: ActionSpace,
    // `'static` is what the erased lane substrate needs (`Lanes` boxes its backend); every caller
    // env — the registry's `EnvSelected`, the public entry points' owned envs, the test stubs —
    // already satisfies it, since the seam has never allowed a borrowing env.
    E: EnvFor<S> + 'static,
    // The periodic eval wraps the eval envs in the FROZEN normalization transform (identity when
    // the run does not normalize). At a GENERIC `S` the blanket `EnvFor` impls cannot be applied
    // for the caller, so the bound is spelled here; every concrete caller satisfies it through
    // `EvalNormalizedEnv`'s own `DiscreteEnv` / `ContinuousEnv` impls.
    EvalNormalizedEnv<E>: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    use rand::SeedableRng;
    validation::validate_num_envs(num_envs)?;
    config.validate()?;
    let eval_seed = validation::wrapping_seed(config.seed, 7)?;
    let device = backend::device();
    device.seed(config.seed);
    let mut rng = StdRng::seed_from_u64(config.seed);
    let probe = make_env(config.seed)?;
    let obs_dim = probe.obs_dim();

    // An in-run population splits the lanes into equal blocks, one per member, each with its own
    // learner and normalization statistics; every other run is a population of one, whose single
    // member owns every lane. A resumed population restores its controller before the members
    // take their parameters.
    if let Some(requested) = progress::population_members()?.filter(|members| *members > 1) {
        if !num_envs.is_multiple_of(requested) {
            return Err(crate::OniroError::InvalidConfig(format!(
                "a PPO population of {requested} members needs run.num_envs divisible by it, \
                 not {num_envs}"
            )));
        }
        if measurement_events.is_some() {
            return Err(crate::OniroError::InvalidConfig(
                "a PPO population does not measure action smoothness".into(),
            ));
        }
    }
    let resumed_population =
        progress::population_resume(resume.map(|dir| dir.join("checkpoints")).as_deref())?;
    let member_configs = progress::population_start()?;
    let population = member_configs.as_ref().map_or(1, Vec::len);
    let mut members = Vec::with_capacity(population);
    for member in 0..population {
        let mut agent = Ppo::<S>::try_new(config, obs_dim, probe.space_meta(), &device)?;
        if let Some(configs) = &member_configs {
            agent.learner.apply_live(
                &super::ppo_config(&configs[member]).hyper(),
                &PPO_LIVE_CONFIG_KEYS.iter().copied().collect(),
            );
        }
        members.push(agent);
    }

    // Full-state resume of the learner's own parameters and moments: every member of a resumed
    // population from its prefixed artefacts; otherwise the top-level learner, which for a plain
    // resume of a population checkpoint is its deployed member.
    let checkpoints = resume.map(|dir| dir.join("checkpoints"));
    match (&resumed_population, &checkpoints) {
        (Some(_), Some(ck)) => {
            for (member, agent) in members.iter_mut().enumerate() {
                learner::load_ppo_state(
                    &mut agent.learner,
                    ck,
                    &checkpoint::member_prefix(member),
                )?;
            }
        }
        _ => learner::load_ppo_resume(&mut members[0].learner, resume)?,
    }

    // N persistent lanes stepped as one sweep (one batched forward per step), seeded `seed + 1 + i`
    // — the shared PPO/SAC derivation. The generic entry points accept ANY caller env,
    // which only the native backend can hold; the CLI/registry path passes a gym-backed
    // `LaneSource` (`algo_env::discrete_lanes`/`continuous_lanes`, which additionally can
    // normalize) via `Algo::train` — these generic entry points stay native, and are already
    // pinned bit-identical to that backend by `tests/lanes_conformance.rs`. A population member's
    // block is lanes `[m·b, (m+1)·b)` of the same seeds.
    let seeds: Vec<u64> = (0..num_envs)
        .map(|i| {
            let offset = 1usize.checked_add(i).ok_or_else(|| {
                crate::OniroError::InvalidConfig("ppo seed offset overflows usize".into())
            })?;
            validation::wrapping_seed(config.seed, offset)
        })
        .collect::<crate::Result<_>>()?;
    let mut blocks = Vec::with_capacity(population);
    for (member, block_seeds) in seeds.chunks(num_envs / population).enumerate() {
        let mut lanes = if let Some(source) = lane_source {
            (source.builder)(block_seeds)?
        } else {
            let envs: Vec<E> = block_seeds
                .iter()
                .map(|seed| make_env(*seed))
                .collect::<crate::Result<_>>()?;
            Lanes::<S>::native(envs, None)?
        };
        // Resume ordering is construct -> set_norm_state -> reset_all: the statistics must be in
        // place BEFORE the first observation is drawn, or the first sweep would be normalized by
        // (and fold into) fresh statistics. A normalizing run whose checkpoint has no
        // `norm_state.json` refuses here rather than restarting the statistics under a policy
        // trained against the old scale.
        if lanes.norm_state().is_some()
            && let Some(ck) = &checkpoints
        {
            let prefix = match resumed_population {
                Some(_) => checkpoint::member_prefix(member),
                None => String::new(),
            };
            lanes.set_norm_state(checkpoint::load_norm_state_prefixed(ck, &prefix)?)?;
        }
        let obs_state: Vec<Vec<f32>> = lanes
            .reset_all()
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        // Per-env episode step counter + accumulating return, persisting ACROSS rollouts (an
        // episode may span several fixed-length rollouts).
        let lane_count = block_seeds.len();
        blocks.push(LaneBlock {
            lanes,
            obs_state,
            steps: vec![0usize; lane_count],
            ep_ret: vec![0.0f32; lane_count],
        });
    }
    let normalize_epsilon = lane_source.map_or(1e-8, |source| source.epsilon);
    // Environment transitions before this run, which a population reports its progress from.
    let transitions_before = resumed_population
        .as_ref()
        .map_or(0, |record| record.transitions);
    let transitions_per_iteration = (config.rollout_steps * num_envs) as u64;

    let (mut real_returns, mut mean_returns, mut losses) = (Vec::new(), Vec::new(), Vec::new());
    let mut health = Vec::with_capacity(config.iterations);
    // The member whose loss and health the run reports: the controller's best (a resumed
    // controller may already name one), else member 0.
    let mut lead = progress::population_best()?.unwrap_or(0);
    for iter in 0..config.iterations {
        // Members collect and update in index order from the one RNG.
        let SchedulePoint { position, horizon } = config.schedule_point(iter);
        let mut member_losses = Vec::with_capacity(population);
        let mut member_mean_returns = Vec::with_capacity(population);
        for (agent, block) in members.iter_mut().zip(&mut blocks) {
            let (roll, mean_ret, action_metrics) = agent
                .collect(
                    &mut block.lanes,
                    &mut block.obs_state,
                    &mut block.steps,
                    &mut block.ep_ret,
                    &mut rng,
                    measurement_events.as_ref().map(|_| iter as u64),
                )
                .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
            if let (Some(event), Some(events)) = (action_metrics, measurement_events.as_mut()) {
                events.push(event);
            }
            member_mean_returns.push(mean_ret);
            agent.learner.schedule_at(position, horizon);
            member_losses.push(
                agent.learner.update(&roll, &mut rng).map_err(|error| {
                    error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner)
                })?,
            );
        }
        // Kept alongside the push so the tick below can report THIS iteration's eval without
        // re-deriving which iterations evaluated (as `round_loop::run_rounds` does for rounds).
        let mut evaluated = None;
        let mut member_returns = Vec::new();
        if (iter + 1) % config.eval_every.max(1) == 0 || iter + 1 == config.iterations {
            // Periodic eval sees the LIVE statistics, frozen at this point: a snapshot taken
            // here, applied by `EvalNormalizedEnv` (the wrapper with statistic updates
            // off), so the eval episodes neither update the trainer's statistics nor run on a
            // different observation scale than the policy just trained on. `None` (no layers)
            // makes the wrapper the identity, which is why this is one code path rather than two.
            // Every member meets the same evaluation episodes under its own statistics.
            for (agent, block) in members.iter().zip(&blocks) {
                let eval_stats = block.lanes.norm_state().and_then(|state| state.obs);
                let rets = agent
                    .evaluate(
                        &|seed: u64| {
                            EvalNormalizedEnv::try_new(
                                make_env(seed)?,
                                eval_stats.as_ref(),
                                normalize_epsilon,
                                obs_dim,
                            )
                        },
                        eval_seed,
                        config.eval_episodes,
                        None,
                    )
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
                member_returns.push(rets.iter().sum::<f32>() / rets.len().max(1) as f32);
            }
            if member_configs.is_some() {
                let progress =
                    (transitions_before + (iter as u64 + 1) * transitions_per_iteration) as f64;
                let reports: Vec<crate::MemberReport> = member_returns
                    .iter()
                    .zip(&member_losses)
                    .enumerate()
                    .map(|(member, (fitness, loss))| crate::MemberReport {
                        member,
                        progress,
                        fitness: f64::from(*fitness),
                        healthy: fitness.is_finite() && loss.is_finite(),
                    })
                    .collect();
                for progress::PopulationExploit {
                    recipient,
                    donor,
                    config: member_config,
                } in progress::population_decide(iter as u64, &reports)?
                {
                    let (copy, from) = pair_mut(&mut members, recipient, donor);
                    copy.learner.copy_learning_state_from(&from.learner);
                    copy.learner.apply_live(
                        &super::ppo_config(&member_config).hyper(),
                        &PPO_LIVE_CONFIG_KEYS.iter().copied().collect(),
                    );
                    let (copy, from) = pair_mut(&mut blocks, recipient, donor);
                    copy.copy_statistics_from(from)?;
                }
                lead = progress::population_best()?.unwrap_or(lead);
            }
            let mean_return = member_returns[lead];
            evaluated = Some(mean_return);
            real_returns.push(mean_return);
        }
        mean_returns.push(member_mean_returns[lead]);
        let loss = member_losses[lead];
        losses.push(loss);
        let population_values: Vec<(String, f64)> = if population > 1 {
            member_returns
                .iter()
                .enumerate()
                .map(|(member, ret)| (format!("member.{member}.return"), f64::from(*ret)))
                .chain(iter::once(("population.lead".to_string(), lead as f64)))
                .collect()
        } else {
            Vec::new()
        };
        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe partial
        // curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and how a run
        // killed mid-training still leaves the iterations it finished. No-op when nobody observes.
        // A population adds each member's evaluation return and the lead member.
        progress::iteration_tick_with_values(
            iter as u64,
            loss,
            evaluated,
            members[lead].learner.health(),
            &population_values,
        )?;
        health.push(members[lead].learner.health().clone());
        // Live config updates take effect from the next iteration; a
        // population run refuses them.
        if let Some(progress::LiveUpdate { config: live, keys }) = progress::take_live_update() {
            members[0]
                .learner
                .apply_live(&super::ppo_config(&live).hyper(), &keys);
        }
    }

    let deployed = progress::population_best()?.unwrap_or(lead);
    let controller = progress::population_snapshot()?;
    let mut members: Vec<(usize, Ppo<S>, Option<NormState>)> = members
        .into_iter()
        .zip(&blocks)
        .enumerate()
        .map(|(member, (agent, block))| (member, agent, block.lanes.norm_state()))
        .collect();
    let (_, agent, mut norm_state) = members.remove(deployed);
    let population_state = controller.map(|controller| PpoPopulationState {
        others: members,
        deployed_norm_state: norm_state.clone(),
        record: checkpoint::PopulationRecord::new(
            population,
            deployed,
            0,
            transitions_before + config.iterations as u64 * transitions_per_iteration,
            controller,
        ),
    });
    // The top-level statistics of a population checkpoint serve a plain resume on all `num_envs`
    // lanes, so their per-lane return accumulators are that many zeros (the deployed block's are
    // narrower); every lane's resets to zero at the resume's first reset anyway.
    if population_state.is_some()
        && let Some(reward) = norm_state.as_mut().and_then(|state| state.reward.as_mut())
    {
        reward.discounted_returns = vec![0.0; num_envs];
    }
    Ok((
        PpoOutcome {
            real_returns,
            mean_returns,
            losses,
        },
        agent,
        norm_state,
        health,
        population_state,
    ))
}

/// One population member's lanes and the per-lane episode state that persists across rollouts.
struct LaneBlock<S: ActionSpace> {
    lanes: Lanes<S>,
    obs_state: Vec<Vec<f32>>,
    steps: Vec<usize>,
    ep_ret: Vec<f32>,
}

impl<S: ActionSpace> LaneBlock<S> {
    /// Take `donor`'s normalization statistics. The per-lane discounted-return
    /// accumulators stay this block's: they belong to its lanes' episodes in progress. The
    /// observations this block already holds were normalized under its old statistics; only its
    /// next step's are under the donor's.
    fn copy_statistics_from(&mut self, donor: &Self) -> crate::Result<()> {
        let Some(mut state) = donor.lanes.norm_state() else {
            return Ok(());
        };
        if let (Some(reward), Some(own)) = (
            state.reward.as_mut(),
            self.lanes.norm_state().and_then(|own| own.reward),
        ) {
            reward.discounted_returns = own.discounted_returns;
        }
        self.lanes.set_norm_state(state)
    }
}

/// `(&mut items[recipient], &items[donor])` for two distinct indices.
fn pair_mut<T>(items: &mut [T], recipient: usize, donor: usize) -> (&mut T, &T) {
    if recipient < donor {
        let (left, right) = items.split_at_mut(donor);
        (&mut left[recipient], &right[0])
    } else {
        let (left, right) = items.split_at_mut(recipient);
        (&mut right[0], &left[donor])
    }
}

/// An in-run population at the end of its run: every member except the
/// deployed one, which the run returns as its agent, with its normalization state, and the record
/// its checkpoint stores.
pub(crate) struct PpoPopulationState<S: ActionSpace> {
    /// `(member index, member, its normalization state)` for every member but the deployed one.
    others: Vec<(usize, Ppo<S>, Option<NormState>)>,
    /// The deployed member's normalization state, with its block's return accumulators.
    deployed_norm_state: Option<NormState>,
    record: checkpoint::PopulationRecord,
}

/// Train PPO on any [`crate::env::DiscreteEnv`], collecting from `num_envs` envs in parallel, and
/// return the learning curve.
///
/// Deterministic for a fixed `(seed, num_envs)` (run serially — the Flex init RNG is
/// process-global).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if an environment,
/// the learner or a training step fails.
pub fn train_ppo<E, F>(
    config: &PpoConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<PpoOutcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // Acquire the runtime lease and seed context before environment or backend work.
    RuntimeContext::admit_family_training(config.seed, || {
        Ok(ppo_run::<Discrete, E, F>(config, make_env, None, None, num_envs)?.0)
    })
}

/// The shared checkpointing PPO run: train via [`ppo_run`], save the full training state (portable
/// weights + module record + Adam moments), and return per-iteration [`MetricEvent`]s tagged
/// `event_metric`, the checkpoint filenames, and the final greedy-eval return. Discrete and
/// continuous PPO differ only in `S` and the metric tag.
pub(crate) struct PpoRunOptions<'a, 'lane, S: ActionSpace> {
    pub(crate) config: &'a PpoConfig,
    pub(crate) lane_source: Option<&'a LaneSource<'lane, S>>,
    pub(crate) ckpt_dir: &'a WriteDirectory,
    pub(crate) resume: Option<&'a Path>,
    pub(crate) num_envs: usize,
    pub(crate) event_metric: &'a str,
    pub(crate) measure: bool,
}

impl<S: ActionSpace> Copy for PpoRunOptions<'_, '_, S> {}

impl<S: ActionSpace> Clone for PpoRunOptions<'_, '_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) fn run_ppo_generic<S, E, F>(
    options: PpoRunOptions<'_, '_, S>,
    make_env: &F,
) -> crate::Result<FamilyRun>
where
    S: ActionSpace,
    E: EnvFor<S> + 'static,
    EvalNormalizedEnv<E>: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    let PpoRunOptions {
        config,
        lane_source,
        ckpt_dir,
        resume,
        num_envs,
        event_metric,
        measure,
    } = options;
    let mut measured = Vec::new();
    let (outcome, agent, norm_state, health, population) = ppo_run_measured::<S, E, F>(
        config,
        make_env,
        lane_source,
        resume,
        num_envs,
        measure.then_some(&mut measured),
    )?;
    let events: Vec<MetricEvent> = outcome
        .losses
        .iter()
        .zip(&outcome.mean_returns)
        .zip(&health)
        .enumerate()
        .map(|(i, ((loss, ret), health))| {
            health.annotate(
                MetricEvent::new(i as u64, "train", event_metric)
                    .with_value("loss", f64::from(*loss))
                    .with_value("return", f64::from(*ret)),
            )
        })
        .collect();
    let events = smoothness::merge_interval_events(events, measured);
    // The learner writes its own three artefacts (portable weights + id-preserving record + Adam
    // moments) and reports their filenames; the shared boundary first finalizes the authoritative
    // events, then this adapter adds normalization state in the existing order.
    let checkpoints = progress::checkpoint_after_events(&events, || {
        let mut checkpoints = agent.learner.save_checkpoint(ckpt_dir)?;
        // The normalization statistics are part of the training state, so they are written with it
        // and listed in the manifest — `Some` exactly when the run carries a normalization layer.
        if let Some(state) = &norm_state {
            checkpoint::save_norm_state_to(ckpt_dir, state)?;
            checkpoints.push(checkpoint::NORM_STATE_FILE.to_string());
        }
        // An in-run population also saves every member (the deployed one included) under its
        // prefix, with its statistics, and its record.
        if let Some(population) = &population {
            let mut members: Vec<(usize, &Ppo<S>, Option<&NormState>)> = population
                .others
                .iter()
                .map(|(member, ppo, state)| (*member, ppo, state.as_ref()))
                .chain(iter::once((
                    population.record.deployed,
                    &agent,
                    population.deployed_norm_state.as_ref(),
                )))
                .collect();
            members.sort_by_key(|(member, ..)| *member);
            for (member, ppo, state) in members {
                let prefix = checkpoint::member_prefix(member);
                checkpoints.extend(ppo.learner.save_checkpoint_prefixed(ckpt_dir, &prefix)?);
                if let Some(state) = state {
                    checkpoint::save_norm_state_prefixed_to(ckpt_dir, state, &prefix)?;
                    checkpoints.push(format!("{prefix}{}", checkpoint::NORM_STATE_FILE));
                }
            }
            checkpoint::save_population_to(&population.record, ckpt_dir)?;
            checkpoints.push(checkpoint::POPULATION_FILE.to_string());
        }
        Ok(checkpoints)
    })?;

    let final_metric = f64::from(outcome.real_returns.last().copied().unwrap_or(0.0));
    Ok(FamilyRun {
        events,
        checkpoints,
        final_metric,
    })
}

/// Train PPO (optionally warm-starting from `resume`) and save the full training state.
///
/// Returns the per-iteration [`MetricEvent`]s (loss + collection return), the checkpoint filenames,
/// and the final greedy-eval return.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if an environment, a
/// training step, the greedy evaluation or a checkpoint write fails.
pub fn run_ppo<E, F>(
    config: &PpoConfig,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context admits this direct entry — see [`train_ppo`].
    RuntimeContext::admit_family_training(config.seed, || {
        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        let write_directory = WriteDirectory::open(ckpt_dir, "PPO checkpoint")?;
        run_ppo_generic::<Discrete, E, F>(
            PpoRunOptions {
                config,
                lane_source: None,
                ckpt_dir: &write_directory,
                resume,
                num_envs,
                event_metric: "ppo.update",
                measure: false,
            },
            make_env,
        )
    })
}

/// The shared checkpoint-eval PPO run: warm-load a fresh [`Ppo<S>`]'s learner from `ckpt_dir` and
/// run `episodes` greedy real-env episodes.
pub(crate) fn eval_ppo_generic<S, E, F>(
    config: &PpoConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<Vec<f32>>
where
    S: ActionSpace,
    E: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    config.validate()?;
    validation::validate_episode_count(episodes)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let device = backend::device();
    let probe = make_env(config.seed)?;
    let (obs_dim, meta) = (probe.obs_dim(), probe.space_meta());
    let mut agent = Ppo::<S>::try_new(config, obs_dim, meta, &device)?;
    agent.learner.load_policy(ckpt_dir)?;
    // A `Some` sink measures every greedy evaluation action as one sequential lane.
    let mut measurements = ActionMeasurements::for_evaluation(
        measurement_events.as_deref().map(Vec::as_slice),
        episodes,
        || S::measurement_bounds(agent.learner.cfg()),
    )?;
    let returns = agent.evaluate(make_env, eval_seed, episodes, measurements.as_mut())?;
    ActionMeasurements::finish_evaluation(measurements, measurement_events)?;
    Ok(returns)
}

/// Load a PPO checkpoint (`policy.safetensors`) and run `episodes` GREEDY real-env episodes,
/// returning the per-episode returns. `config` must match the checkpoint's shape.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `episodes` fails validation, and an error if an environment
/// or an evaluation episode fails, or if the checkpoint in `ckpt_dir` cannot be loaded or does not
/// match `config`.
pub fn eval_ppo<E, F>(
    config: &PpoConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary, as root's archived-config evaluation does) handles the runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_ppo_generic::<Discrete, E, F>(config, make_env, ckpt_dir, episodes, None)
    })
}

// --- step-at-a-time (browser/front-end) trainer ---------------------------
