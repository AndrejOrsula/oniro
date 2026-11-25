use crate::{FamilyRun, SchedulePoint};
use rand::rngs::StdRng;

use crate::MetricEvent;
use crate::space::{Continuous, SacSpace};
use crate::toolkit::backend::{self, Device};
use crate::toolkit::checkpoint;
use crate::toolkit::env::{ContinuousEnv, EvalNormalizedEnv};
use crate::toolkit::health::Health;
use crate::toolkit::lanes::{LaneSource, Lanes, NormState};
use crate::toolkit::replay::TransitionReplay;
use crate::toolkit::smoothness::ActionMeasurements;
use std::path::Path;

use super::SacLearner;
use super::collection::CollectionState;
use super::sac_config::SacConfig;
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::space::EnvFor;
use crate::toolkit::{progress, smoothness};
use crate::validation;
use std::{iter, mem};

/// Per-evaluation / per-iteration traces from a SAC run.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SacOutcome {
    /// Greedy real-env return at each evaluation point.
    pub real_returns: Vec<f32>,
    /// Mean completed-episode return per iteration (the on-policy collection curve).
    pub mean_returns: Vec<f32>,
    /// Critic loss per iteration (last update).
    pub losses: Vec<f32>,
    /// Final auto-tuned temperature α (diagnostic).
    pub final_alpha: f32,
}

/// The unified SAC collection-and-evaluation trainer, generic over the [`SacSpace`] `S` — ONE
/// implementation serving both discrete ([`crate::sac`], `S = Discrete`) and continuous
/// (`S = Continuous`) SAC. The space supplies the action-kind-specific collection pieces (through
/// [`SacSpace`]); the collect-one-step-per-env loop and the greedy eval are shared here.
///
/// Everything that reads or writes the nets, the Adam moments and the entropy temperature is behind
/// [`SacLearner`]'s narrow interface. This type owns the collector, evaluator, and their four
/// configuration knobs.
pub(crate) struct Sac<S: SacSpace> {
    /// The mutable learner state and the immutable knobs its update rule reads.
    pub(super) learner: SacLearner<S>,
    /// Random-action environment steps before the on-policy actor takes over. A COLLECTION knob (the
    /// run loop uses it to decide when learning starts).
    pub(super) warmup_steps: usize,
    /// The collector's per-episode step cap — a boundary the env never reports, so the collector
    /// applies (and resets on) it itself. Not a learner knob.
    pub(super) max_episode_steps: usize,
    /// Multiplier on env rewards on their way INTO the replay. A COLLECTION knob: it shapes what is
    /// stored, never how a stored batch is consumed.
    pub(super) reward_scale: f32,
    /// Per-episode step cap for greedy eval. An EVALUATION knob.
    eval_max_steps: usize,
}

impl<S: SacSpace> Sac<S> {
    #[cfg(test)]
    pub(super) fn new(
        config: &SacConfig,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> Self {
        Self::try_new(config, obs_dim, meta, device)
            .expect("SAC action metadata must be preflighted before construction")
    }

    /// Build the collector/evaluator and, inside it, the learner — the one place the family config
    /// is split into the learner's knob record and the collection/evaluation knobs kept here.
    pub(crate) fn try_new(
        config: &SacConfig,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> crate::Result<Self> {
        Ok(Self {
            learner: SacLearner::try_new(&config.hyper(), obs_dim, meta, device)?,
            warmup_steps: config.warmup_steps,
            max_episode_steps: config.max_episode_steps,
            reward_scale: config.reward_scale,
            eval_max_steps: config.eval_max_steps,
        })
    }

    // The shared per-iteration collection body lives in [`collection`]; this module keeps
    // construction, evaluation and the run driver, while the stepper lives in its own leaf.

    pub(super) fn evaluate<E, F>(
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
                let action = self.learner.greedy_action(&obs)?;
                let step = env.step(&action)?;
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

/// The shared SAC training run, generic over the [`SacSpace`] `S`: seed the backend + RNG, build the
/// agent from the probe env, optionally warm-start from `resume`, then collect + learn for
/// `config.iterations` iterations, returning the learning curve and the trained agent. Discrete
/// (`crate::sac`) and continuous SAC differ only in `S`. Deterministic for a fixed
/// `(seed, num_envs)`.
pub(crate) fn sac_run<S, E, F>(
    config: &SacConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, S>>,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<(SacOutcome, Sac<S>, Option<NormState>)>
where
    S: SacSpace,
    E: EnvFor<S> + 'static,
    EvalNormalizedEnv<E>: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    sac_run_measured(config, make_env, lane_source, resume, num_envs, None).map(
        |(outcome, agent, norm_state, _replay, _health, _population)| (outcome, agent, norm_state),
    )
}

/// The collection state a SAC checkpoint persists beside the learner: the transition ring and the
/// collector step count used to decide when warmup ends and learning starts.
pub(crate) struct SacReplay {
    pub(crate) replay: TransitionReplay,
    pub(crate) collected_steps: usize,
}

/// [`sac_run`], optionally measuring every executed collection action. SAC collects one decision
/// per lane per iteration, so a measurement interval spans the iterations up to each evaluation point (`eval_every`, plus the
/// last iteration) and its `action.smoothness` event is stepped by that iteration's index. `None`
/// `measurement_events` allocates no measurement state and is the unmeasured path. Also returns
/// update health for each iteration; entries stay empty until warmup completes.
#[expect(
    clippy::type_complexity,
    reason = "Returns training and checkpoint state together."
)]
#[expect(
    clippy::too_many_lines,
    reason = "Owns the SAC training and checkpoint lifecycle."
)]
pub(crate) fn sac_run_measured<S, E, F>(
    config: &SacConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, S>>,
    resume: Option<&Path>,
    num_envs: usize,
    mut measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<(
    SacOutcome,
    Sac<S>,
    Option<NormState>,
    SacReplay,
    Vec<Health>,
    Option<SacPopulationState<S>>,
)>
where
    S: SacSpace,
    // `'static` is what the erased lane substrate needs (`Lanes` boxes its backend); every caller
    // env — the registry's `EnvSelected`, the public entry points' owned envs, the test stubs —
    // already satisfies it, since the seam does not allow a borrowing env.
    E: EnvFor<S> + 'static,
    // The periodic eval wraps its envs in the FROZEN normalization transform (identity when the
    // run does not normalize); at a GENERIC `S` the blanket `EnvFor` impls cannot be applied for
    // the caller, so the bound is spelled here (see `crate::ppo::ppo_run`).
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

    // An in-run population shares this run's lanes, replay and step count; every other run is a
    // population of one. A resumed population restores its controller before the members take
    // their parameters.
    let resumed_population =
        progress::population_resume(resume.map(|dir| dir.join("checkpoints")).as_deref())?;
    let member_configs = progress::population_start()?;
    let population = member_configs.as_ref().map_or(1, Vec::len);
    let mut members = Vec::with_capacity(population);
    for member in 0..population {
        let mut agent = Sac::<S>::try_new(config, obs_dim, probe.space_meta(), &device)?;
        if let Some(configs) = &member_configs {
            agent
                .learner
                .apply_live(&super::sac_config(&configs[member]).hyper());
        }
        members.push(agent);
    }

    // Resume the whole LEARNER, not just the actor: SAC's actor loss is backprop THROUGH Q, so a
    // restored actor paired with a fresh critic gets dragged toward a random value function on its
    // first gradient steps. `SacLearner::load_state` lists the artefacts; the replay is restored
    // below, once the ring is allocated. A population restores every member from its prefixed
    // artefacts; a plain resume of a population checkpoint continues its deployed member alone.
    if let Some(dir) = resume {
        let checkpoints = dir.join("checkpoints");
        if resumed_population.is_some() {
            for (member, agent) in members.iter_mut().enumerate() {
                agent
                    .learner
                    .load_state_prefixed(&checkpoints, &checkpoint::member_prefix(member))?;
            }
        } else {
            members[0].learner.load_state(&checkpoints)?;
        }
    }

    // N persistent lanes stepped as one sweep, seeded `seed + 1 + i` — the shared PPO/SAC
    // derivation. The generic entry points accept ANY caller env, which only the native
    // backend can hold; the CLI/registry path passes a gym-backed `LaneSource` (which additionally
    // can normalize) via `Algo::train` — these generic entry points stay native, and are already
    // pinned bit-identical to that backend by `tests/lanes_conformance.rs`.
    let seeds: Vec<u64> = (0..num_envs)
        .map(|i| {
            let offset = 1usize.checked_add(i).ok_or_else(|| {
                crate::OniroError::InvalidConfig("sac seed offset overflows usize".into())
            })?;
            validation::wrapping_seed(config.seed, offset)
        })
        .collect::<crate::Result<_>>()?;
    let mut lanes = if let Some(source) = lane_source {
        (source.builder)(&seeds)?
    } else {
        let envs: Vec<E> = seeds
            .iter()
            .map(|seed| make_env(*seed))
            .collect::<crate::Result<_>>()?;
        Lanes::<S>::native(envs, None)?
    };
    // construct -> set_norm_state -> reset_all (see `crate::ppo::ppo_run`): the statistics are in
    // place before the first observation, and a normalizing run whose checkpoint carries none
    // refuses to resume rather than restarting them.
    if lanes.norm_state().is_some()
        && let Some(dir) = resume
    {
        lanes.set_norm_state(checkpoint::load_norm_state(&dir.join("checkpoints"))?)?;
    }
    let normalize_epsilon = lane_source.map_or(1e-8, |source| source.epsilon);
    let mut obs_state: Vec<Vec<f32>> = lanes
        .reset_all()
        .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
    let mut steps = vec![0usize; num_envs];
    let mut ep_ret = vec![0.0f32; num_envs];
    let mut replay = TransitionReplay::try_new(
        config.replay_cap,
        obs_dim,
        S::stored_width(members[0].learner.cfg()),
    )?;
    // The ring and its step count come back together, so a resumed run neither repeats warmup
    // nor waits for its learning threshold. A checkpoint without `replay.json` (written before SAC
    // persisted it, or whose replay exceeded the JSON limit) resumes with an empty ring that the
    // warmup refills.
    let mut total_steps = if let Some(dir) = resume
        && let Some(record) =
            checkpoint::load_transition_replay(&dir.join("checkpoints").join("replay.json"))?
    {
        replay.restore(&record)?;
        usize::try_from(record.collected_steps).map_err(|_| {
            crate::OniroError::ArtifactCompatibility(
                "SAC replay.json step count does not fit usize".to_string(),
            )
        })?
    } else {
        0
    };
    // Each lane's episode is acted by one member; a completed episode passes its lane to the next
    // member in turn, so members share the data round-robin by episode.
    let mut next_member = resumed_population
        .as_ref()
        .map_or(0, |record| record.next_member);
    let mut lane_member: Vec<usize> = (0..num_envs)
        .map(|lane| (next_member + lane) % population)
        .collect();
    next_member = (next_member + num_envs) % population;
    // Environment transitions before this run, which a population reports its progress from.
    let transitions_before = resumed_population
        .as_ref()
        .map_or(0, |record| record.transitions);

    let measurement_bounds = if measurement_events.is_some() {
        S::measurement_bounds(members[0].learner.cfg())
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?
    } else {
        None
    };
    let new_measurements = || {
        ActionMeasurements::try_new(num_envs, measurement_bounds.as_deref())
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))
    };
    let mut measurements = measurement_events
        .as_ref()
        .map(|_| new_measurements())
        .transpose()?;

    let (mut real_returns, mut mean_returns, mut losses) = (Vec::new(), Vec::new(), Vec::new());
    let mut health = Vec::with_capacity(config.iterations);
    // The member whose loss and health the run reports: the controller's best (a resumed
    // controller may already name one), else member 0.
    let mut lead = progress::population_best()?.unwrap_or(0);
    for iter in 0..config.iterations {
        let mean_ret = members[0]
            .collect_iter_by(
                |lane| &members[lane_member[lane]].learner,
                CollectionState {
                    lanes: &mut lanes,
                    obs_state: &mut obs_state,
                    steps: &mut steps,
                    ep_ret: &mut ep_ret,
                    total_steps: &mut total_steps,
                    replay: &mut replay,
                    rng: &mut rng,
                    measurements: measurements.as_mut(),
                },
            )
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        if population > 1 {
            // A lane whose episode just ended (its step count reset) passes to the next member.
            for (lane, member) in lane_member.iter_mut().enumerate() {
                if steps[lane] == 0 {
                    *member = next_member;
                    next_member = (next_member + 1) % population;
                }
            }
        }
        let interval_end =
            (iter + 1) % config.eval_every.max(1) == 0 || iter + 1 == config.iterations;
        if interval_end
            && let (Some(finished), Some(events)) =
                (measurements.take(), measurement_events.as_mut())
        {
            events.push(
                finished
                    .finish(iter as u64)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?,
            );
            if iter + 1 < config.iterations {
                measurements = Some(new_measurements()?);
            }
        }
        mean_returns.push(mean_ret);

        // ---- Learn (after warmup; `total_steps ≥ batch_size` guarantees the replay can fill a
        // minibatch, since `batch_size ≤ replay_cap`). Members update in index order from the one
        // replay and RNG. ----
        let learning = total_steps >= config.warmup_steps.max(config.batch_size);
        if learning {
            let SchedulePoint { position, horizon } = config.schedule_point(iter);
            for agent in &mut members {
                agent.learner.schedule_at(position, horizon);
                for _ in 0..config.updates_per_iter {
                    agent.learner.try_update(&replay, &mut rng)?;
                }
            }
        }
        let mut member_losses = Vec::with_capacity(population);
        let mut member_health = Vec::with_capacity(population);
        for agent in &mut members {
            let (last_loss, health) = agent.learner.take_health()?;
            member_losses.push(last_loss.unwrap_or(0.0));
            member_health.push(health);
        }

        // Kept alongside the push so the tick below can report THIS iteration's eval without
        // re-deriving which iterations evaluated (as `round_loop::run_rounds` does for rounds).
        let mut evaluated = None;
        let mut member_returns = Vec::new();
        if interval_end {
            // Periodic eval on the LIVE statistics, frozen at this point — identity when the
            // run carries no observation layer, so this is one code path, not two. Every member
            // meets the same evaluation episodes.
            let eval_stats = lanes.norm_state().and_then(|state| state.obs);
            for agent in &members {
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
            // Members exploit and explore only once each has run an update, so every parameter a
            // copy reads is initialized.
            if member_configs.is_some() && learning {
                let reports: Vec<crate::MemberReport> = member_returns
                    .iter()
                    .zip(&member_losses)
                    .enumerate()
                    .map(|(member, (fitness, loss))| crate::MemberReport {
                        member,
                        progress: (transitions_before + (iter as u64 + 1) * num_envs as u64) as f64,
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
                    let (copy, from) = if recipient < donor {
                        let (left, right) = members.split_at_mut(donor);
                        (&mut left[recipient], &right[0])
                    } else {
                        let (left, right) = members.split_at_mut(recipient);
                        (&mut right[0], &left[donor])
                    };
                    copy.learner.copy_learning_state_from(&from.learner);
                    copy.learner
                        .apply_live(&super::sac_config(&member_config).hyper());
                }
                lead = progress::population_best()?.unwrap_or(lead);
            }
            let mean_return = member_returns[lead];
            evaluated = Some(mean_return);
            real_returns.push(mean_return);
        }
        let last_loss = member_losses[lead];
        losses.push(last_loss);
        let iteration_health = mem::take(&mut member_health[lead]);
        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe partial
        // curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and how a run
        // killed mid-training still leaves the iterations it finished. No-op when nobody observes.
        // `last_loss` is the iteration's critic loss (0.0 before warmup ends),
        // streamed under the generic `loss` key the partial curve uses for every family. A
        // population adds each member's evaluation return and the lead member.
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
        progress::iteration_tick_with_values(
            iter as u64,
            last_loss,
            evaluated,
            &iteration_health,
            &population_values,
        )?;
        health.push(iteration_health);
        // Live config updates take effect from the next iteration; a
        // population run refuses them.
        if let Some(progress::LiveUpdate { config: live, .. }) = progress::take_live_update() {
            members[0]
                .learner
                .apply_live(&super::sac_config(&live).hyper());
        }
    }

    let deployed = progress::population_best()?.unwrap_or(lead);
    let controller = progress::population_snapshot()?;
    let mut members: Vec<(usize, Sac<S>)> = members.into_iter().enumerate().collect();
    let (_, agent) = members.remove(deployed);
    let population_state = controller.map(|controller| SacPopulationState {
        others: members,
        record: checkpoint::PopulationRecord::new(
            population,
            deployed,
            next_member,
            transitions_before + (config.iterations * num_envs) as u64,
            controller,
        ),
    });
    let final_alpha = agent.learner.alpha();
    let norm_state = lanes.norm_state();
    Ok((
        SacOutcome {
            real_returns,
            mean_returns,
            losses,
            final_alpha,
        },
        agent,
        norm_state,
        SacReplay {
            replay,
            collected_steps: total_steps,
        },
        health,
        population_state,
    ))
}

/// An in-run population at the end of its run: every member except the
/// deployed one, which the run returns as its agent, and the record its checkpoint stores.
pub(crate) struct SacPopulationState<S: SacSpace> {
    /// `(member index, member)` for every member but the deployed one.
    pub(crate) others: Vec<(usize, Sac<S>)>,
    pub(crate) record: checkpoint::PopulationRecord,
}

/// The shared checkpointing SAC run: train via [`sac_run`], save the agent's training state (actor +
/// critics + Polyak target + both optimisers' moments + the tuned temperature — see
/// [`SacLearner::save_state`]), and return per-iteration [`MetricEvent`]s tagged `event_metric`, the
/// checkpoint filenames, and the final greedy-eval return. Discrete and continuous SAC differ only in
/// `S` and the metric tag.
pub(crate) struct SacRunOptions<'a, 'lane, S: SacSpace> {
    pub(crate) config: &'a SacConfig,
    pub(crate) lane_source: Option<&'a LaneSource<'lane, S>>,
    pub(crate) ckpt_dir: &'a WriteDirectory,
    pub(crate) resume: Option<&'a Path>,
    pub(crate) num_envs: usize,
    pub(crate) event_metric: &'a str,
    pub(crate) measure: bool,
}

impl<S: SacSpace> Copy for SacRunOptions<'_, '_, S> {}

impl<S: SacSpace> Clone for SacRunOptions<'_, '_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) fn run_sac_generic<S, E, F>(
    options: SacRunOptions<'_, '_, S>,
    make_env: &F,
) -> crate::Result<FamilyRun>
where
    S: SacSpace,
    E: EnvFor<S> + 'static,
    EvalNormalizedEnv<E>: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    let SacRunOptions {
        config,
        lane_source,
        ckpt_dir,
        resume,
        num_envs,
        event_metric,
        measure,
    } = options;
    let mut measured = Vec::new();
    let (outcome, agent, norm_state, replay, health, population) = sac_run_measured::<S, E, F>(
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
                    .with_value("critic_loss", f64::from(*loss))
                    .with_value("return", f64::from(*ret)),
            )
        })
        .collect();
    let events = smoothness::merge_interval_events(events, measured);
    // `policy.safetensors` (the actor) is all inference/eval reloads; the rest is what a `--resume`
    // needs to continue training instead of half-restarting. The shared boundary finalizes the
    // authoritative events before the first fallible write.
    let checkpoints = progress::checkpoint_after_events(&events, || {
        let mut checkpoints = agent.learner.save_state(ckpt_dir)?;
        // An in-run population also saves every member (the deployed one included) under its
        // prefix, and its record.
        if let Some(population) = &population {
            let mut members: Vec<(usize, &Sac<S>)> = population
                .others
                .iter()
                .map(|(member, sac)| (*member, sac))
                .chain(iter::once((population.record.deployed, &agent)))
                .collect();
            members.sort_by_key(|(member, _)| *member);
            for (member, sac) in members {
                checkpoints.extend(
                    sac.learner
                        .save_state_prefixed(ckpt_dir, &checkpoint::member_prefix(member))?,
                );
            }
            checkpoint::save_population_to(&population.record, ckpt_dir)?;
            checkpoints.push(checkpoint::POPULATION_FILE.to_string());
        }
        let snapshot = replay
            .replay
            .snapshot(u64::try_from(replay.collected_steps).unwrap_or(u64::MAX));
        if checkpoint::save_transition_replay_if_within_limit(
            &snapshot,
            &ckpt_dir.file("replay.json")?,
        )? {
            checkpoints.push("replay.json".to_string());
        }
        // The normalization statistics are training state: written with the rest, listed in the
        // manifest, and present exactly when the run carries a normalization layer.
        if let Some(state) = &norm_state {
            checkpoint::save_norm_state_to(ckpt_dir, state)?;
            checkpoints.push(checkpoint::NORM_STATE_FILE.to_string());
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

/// The shared checkpoint-eval SAC run: load `policy.safetensors` into a fresh [`Sac<S>`] and run
/// `episodes` GREEDY real-env episodes, returning the per-episode returns.
pub(crate) fn eval_sac_generic<S, E, F>(
    config: &SacConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<MetricEvent>>,
) -> crate::Result<Vec<f32>>
where
    S: SacSpace,
    E: EnvFor<S>,
    F: Fn(u64) -> crate::Result<E>,
{
    config.validate()?;
    validation::validate_episode_count(episodes)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let device = backend::device();
    let probe = make_env(config.seed)?;
    let (obs_dim, meta) = (probe.obs_dim(), probe.space_meta());
    let mut agent = Sac::<S>::try_new(config, obs_dim, meta, &device)?;
    agent.learner.load_policy(ckpt_dir)?;
    // When `measurement_events` is `Some`, measures every greedy evaluation action as one
    // sequential lane.
    let mut measurements = ActionMeasurements::for_evaluation(
        measurement_events.as_deref().map(Vec::as_slice),
        episodes,
        || S::measurement_bounds(agent.learner.cfg()),
    )?;
    let returns = agent.evaluate(make_env, eval_seed, episodes, measurements.as_mut())?;
    ActionMeasurements::finish_evaluation(measurements, measurement_events)?;
    Ok(returns)
}

/// Train continuous SAC on any [`crate::env::ContinuousEnv`] and return the learning curve. Deterministic for a
/// fixed `(seed, num_envs)` (run serially — the Flex init RNG is process-global).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if an environment,
/// the learner or a training step fails.
pub fn train_sac_continuous<E, F>(
    config: &SacConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<SacOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context guards every direct entry of this family — a second run is refused with
    // `Busy` before any env work, and it owns the family seed here; the terminal result maps
    // through the shared typed outcome losslessly. See [`crate::sac::train_sac`] for the full
    // rationale.
    RuntimeContext::admit_family_training(config.seed, || {
        Ok(sac_run::<Continuous, E, F>(config, make_env, None, None, num_envs)?.0)
    })
}

/// Train continuous SAC (optionally resuming from `resume`), save the agent's training state, and
/// return per-iteration [`MetricEvent`]s, the checkpoint filenames, and the final greedy-eval return.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if an environment, a
/// training step, the greedy evaluation or a checkpoint write fails.
pub fn run_sac_continuous<E, F>(
    config: &SacConfig,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context handles the lease — see [`train_sac_continuous`].
    RuntimeContext::admit_family_training(config.seed, || {
        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        let write_directory = WriteDirectory::open(ckpt_dir, "SAC checkpoint")?;
        run_sac_generic::<Continuous, E, F>(
            SacRunOptions {
                config,
                lane_source: None,
                ckpt_dir: &write_directory,
                resume,
                num_envs,
                event_metric: "sac_continuous.update",
                measure: false,
            },
            make_env,
        )
    })
}

/// Load a continuous SAC checkpoint (the actor `policy.safetensors`) and run `episodes` GREEDY
/// (deterministic-mean) real-env episodes, returning the per-episode returns.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `episodes` fails validation, and an error if an environment
/// or an evaluation episode fails, or if the checkpoint in `ckpt_dir` cannot be loaded or does not
/// match `config`.
pub fn eval_sac_continuous<E, F>(
    config: &SacConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: ContinuousEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) handles the runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_sac_generic::<Continuous, E, F>(config, make_env, ckpt_dir, episodes, None)
    })
}

#[cfg(test)]
#[path = "trainer/tests.rs"]
mod tests;
