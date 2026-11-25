use crate::FamilyRun;
use crate::world_model::RoundMetric;
use rand::rngs::StdRng;

use super::super::DreamerConfig;
use super::super::learner::LEARNER_ARTEFACTS;
use super::DreamerContinuous;
use crate::round_loop::{LaneSet, RoundPopulation, RoundUpdate};
use crate::run_metadata::WriteDirectory;
#[cfg(test)]
use crate::runtime::RuntimeContext;
use crate::space::{ActionSpec, Continuous};
use crate::toolkit::env::ContinuousEnv;
use crate::toolkit::lanes::{LaneSource, Lanes};
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, checkpoint, progress, replay, smoothness};
use crate::{MetricEvent, round_loop, validation};
use std::path::Path;

/// Run the full online continuous-Dreamer loop and return the eval curve AND the trained
/// agent, without measurement: the test and diagnostic entry over
/// [`dreamer_continuous_run_measured`].
#[cfg(test)]
pub(super) fn dreamer_continuous_run<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, Continuous>>,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<(Vec<f32>, DreamerContinuous)>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    dreamer_continuous_run_measured(config, make_env, lane_source, resume, num_envs, None)
        .map(|(real_returns, dreamer, _population)| (real_returns, dreamer))
}

/// Run the full online continuous-Dreamer loop (the single source of truth for the continuous
/// trainers), optionally measuring the executed online collection actions:
/// the tap is armed after prefill (or resume), so `Some` receives one `action.smoothness` event per
/// round, stepped by the round index. `None` allocates no measurement state and is the byte-pinned
/// saved-value path.
#[expect(
    clippy::too_many_lines,
    reason = "runs continuous dreamer training with optional action measurements"
)]
pub(super) fn dreamer_continuous_run_measured<E, F>(
    config: &DreamerConfig,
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
    Vec<f32>,
    DreamerContinuous,
    Option<checkpoint::PopulationRecord>,
)>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    use rand::SeedableRng;
    // The action-space-agnostic half only: this path has no behavioural curriculum, and it clamps
    // `snapshot_count`/`episodes_per_snapshot` with `.max(1)` when sizing its prefill below, so
    // `validate_curriculum` (the check used by discrete bootstrap) does not apply here.
    config.validate()?;
    validation::validate_num_envs(num_envs)?;
    let device = backend::device();
    let wm_config = &config.world_model;
    let mut rng = StdRng::seed_from_u64(config.seed);

    // Deterministic model init: reset the global init RNG, then build the nets.
    device.seed(config.seed);
    let probe = make_env(config.seed)?;
    let (obs_dim, act_dim) = (probe.obs_dim(), probe.act_dim());
    let (low, high) = (probe.action_low(), probe.action_high());
    drop(probe);
    ActionSpec::continuous(
        obs_dim,
        config.world_model.rssm.hidden,
        act_dim,
        &low,
        &high,
    )?;
    // Refuse an over-budget replay before `DreamerContinuous::new` allocates. The action
    // width here is `act_dim` (continuous actions are `act_dim` f32s per step), not `n_actions`.
    // Only the TRAINING entry takes this check — `eval_dreamer_continuous_admitted` builds the same
    // trainer but collects no episodes, so budgeting it would refuse evaluating a legitimately
    // large trained run for a growth that evaluation never causes.
    config.validate_replay_budget(obs_dim, act_dim, num_envs)?;
    let mut dreamer = DreamerContinuous::new(config, obs_dim, act_dim, low, high, &device);

    if let Some(dir) = resume {
        restore_full_state(&mut dreamer, dir)?;
        // The loaded replay replaces the prefill the cold budget priced above.
        config.validate_replay_budget_from(obs_dim, act_dim, num_envs, dreamer.replay.len())?;
        rng = StdRng::seed_from_u64(config.seed.wrapping_add(dreamer.learner.round() as u64));
    } else {
        // Prefill data budget mirrors the discrete curriculum's (snapshots × episodes each).
        let prefill = (wm_config.snapshot_count.max(1) * wm_config.episodes_per_snapshot.max(1))
            .max(config.episodes_per_round);
        dreamer.prefill(&|seed| make_env(seed), config.seed, prefill, &mut rng)?;
    }

    let eval_seed = config.seed.wrapping_add(7);
    // Single collection env, built ONCE and reused across rounds so its internal RNG continues
    // (each `reset()` draws a fresh start state — diverse coverage), rather than rebuilding per
    // round from the same seed. `None` at `num_envs > 1`: the vectorized path rebuilds fresh
    // per-round envs itself (see `RoundLoop::collect_round_vectorized`).
    let mut single_env = if num_envs > 1 {
        None
    } else {
        Some(make_env(config.seed)?)
    };
    // The persistent lane pool only carries `num_envs` here (the collector rebuilds fresh lanes
    // each round from `LaneSet::rebuild`); lane `i` is seeded `seed + i`.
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
    dreamer.vec_round = 0;
    // Armed after prefill (or resume), so the intervals cover online collection only.
    if measurement_events.is_some() {
        let bounds: Vec<(f32, f32)> = dreamer
            .action_low
            .iter()
            .zip(&dreamer.action_high)
            .map(|(&lo, &hi)| (lo, hi))
            .collect();
        dreamer.action_measurements =
            Some(ActionMeasurements::try_new(num_envs.max(1), Some(&bounds))?);
    }
    // An in-run population shares the world model, its optimiser and the replay; each member owns
    // its actor-critic and acts in turn, one per round. A resumed population restores every
    // member's behaviour; a plain resume of a population checkpoint continues its deployed member
    // alone.
    let resumed_population =
        progress::population_resume(resume.map(|dir| dir.join("checkpoints")).as_deref())?;
    let mut population = match progress::population_start()? {
        Some(configs) => {
            dreamer.learner.start_population(configs.len());
            if let (Some(dir), Some(_)) = (resume, &resumed_population) {
                dreamer.learner.load_members(&dir.join("checkpoints"))?;
            }
            for (member, member_config) in configs.iter().enumerate() {
                dreamer.configure_member(member, member_config)?;
            }
            Some(RoundPopulation::start(
                configs.len(),
                resumed_population.as_ref(),
            )?)
        }
        None => None,
    };
    let (_losses, real_returns) = round_loop::run_rounds(
        &mut dreamer,
        single_env.as_mut(),
        lanes,
        make_env,
        round_loop::RoundRunOptions {
            eval_seed,
            num_envs,
            rounds: config.rounds,
            episodes_per_round: config.episodes_per_round,
            updates_per_round: 1,
            eval_episodes: config.eval_episodes_real,
            measurement_events,
            population: population.as_mut(),
        },
        &mut rng,
    )?;
    // A population deploys the controller's best member's behaviour.
    let record = population
        .map(|population| population.record())
        .transpose()?;
    if let Some(record) = &record {
        dreamer.activate_member(record.deployed);
    }
    Ok((real_returns, dreamer, record))
}

/// Full-state restore for a resumed continuous-Dreamer run: the learner's own ten artefacts
/// (mirrors the discrete `dreamer_run` resume, and IS the same implementation — the learner is
/// generic over the `GaussianPolicy` actor), then the two the family checkpoint adapter owns.
pub(super) fn restore_full_state(dreamer: &mut DreamerContinuous, dir: &Path) -> crate::Result<()> {
    let ck = dir.join("checkpoints");
    dreamer.learner.load_state(&ck)?;
    dreamer.replay = checkpoint::load_replay(&ck.join("replay.json"))?;
    replay::validate_replay(&dreamer.replay, dreamer.rssm().obs_dim, dreamer.act_dim)?;
    // A capped config resuming a larger persisted replay trims to its newest `cap` episodes BEFORE
    // training continues — same FIFO rule as live collection. No-op when uncapped or within cap.
    replay::apply_replay_cap(&mut dreamer.replay, dreamer.replay_capacity_episodes);
    dreamer
        .learner
        .restore_progress(&checkpoint::load_progress(&ck.join("progress.json"))?);
    Ok(())
}

/// Train continuous Dreamer (optionally resuming), save the full training state under
/// `ckpt_dir`, and return per-round [`MetricEvent`]s, the checkpoint filenames, and the
/// final greedy-eval return. The safetensors are the portable inference artefacts
/// [`eval_dreamer_continuous_admitted`] reloads; the id-preserving records + replay + progress are
/// the full-state resume artefacts. Mirrors [`super::super::run_dreamer`].
pub(crate) fn run_dreamer_continuous<E, F>(
    config: &DreamerConfig,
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
    let (real_returns, mut dreamer, population) = dreamer_continuous_run_measured(
        config,
        make_env,
        lane_source,
        resume,
        num_envs,
        measure.then_some(&mut measured),
    )?;
    // One event per round plus, on eval rounds, the greedy real-env return (as the discrete
    // Dreamer's `run_dreamer` attaches it).
    let events = round_loop::attach_eval_returns(
        dreamer
            .round_metrics
            .iter()
            .zip(&dreamer.round_health)
            .enumerate()
            .map(
                |(
                    round,
                    (
                        &RoundMetric {
                            actor,
                            critic,
                            imagined,
                        },
                        health,
                    ),
                )| {
                    health.annotate(
                        MetricEvent::new(round as u64, "train", "dreamer.round")
                            .with_value("actor_loss", f64::from(actor))
                            .with_value("critic_loss", f64::from(critic))
                            .with_value("imagined_return", f64::from(imagined)),
                    )
                },
            ),
        |round| dreamer.should_evaluate(round, config.rounds),
        &real_returns,
    );
    let events = smoothness::merge_interval_events(events, measured);
    // The learner writes its own ten artefacts; the two below are the family checkpoint adapter's
    // (collection data and run progress). The shared boundary finalizes the authoritative events
    // before all twelve fallible writes; the ledger remains assembled here.
    // An in-run population also saves every member's behaviour under its prefix (before the
    // learner's own save spends the deployed one), and its record.
    let (replay_saved, member_artefacts) = progress::checkpoint_after_events(&events, || {
        let mut member_artefacts = Vec::new();
        if let Some(record) = &population {
            member_artefacts = dreamer.learner.save_members(ckpt_dir)?;
            checkpoint::save_population_to(record, ckpt_dir)?;
            member_artefacts.push(checkpoint::POPULATION_FILE.to_string());
        }
        dreamer.learner.save_state(ckpt_dir)?;
        let replay_saved = checkpoint::save_replay_if_within_limit(
            &dreamer.replay,
            &ckpt_dir.file("replay.json")?,
        )?;
        checkpoint::save_progress_to(dreamer.learner.progress(), &ckpt_dir.file("progress.json")?)?;
        Ok((replay_saved, member_artefacts))
    })?;

    let final_metric = f64::from(real_returns.last().copied().unwrap_or(0.0));
    Ok(FamilyRun {
        events,
        checkpoints: LEARNER_ARTEFACTS
            .into_iter()
            .chain(replay_saved.then_some("replay.json"))
            .chain(["progress.json"])
            .map(str::to_string)
            .chain(member_artefacts)
            .collect(),
        final_metric,
    })
}

/// Load a continuous-Dreamer checkpoint (`world_model.safetensors` + `actor.safetensors`)
/// and run `episodes` greedy (policy-mean) real-env episodes under an evaluation context: the
/// test entry over [`eval_dreamer_continuous_admitted`], which the registry dispatches.
/// `config` must match the checkpoint shape. Inference only. Mirrors
/// [`super::super::eval_dreamer`].
#[cfg(test)]
pub(crate) fn eval_dreamer_continuous<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: ContinuousEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // An evaluation context (no owned seed — the caller's config carries it into the
    // family boundary) adopts the process-wide lease, so `Busy` is unchanged and
    // still precedes validation. See [`super::super::train_dreamer`].
    RuntimeContext::admit_evaluation(|| {
        eval_dreamer_continuous_admitted(config, make_env, ckpt_dir, episodes, None)
    })
}

pub(crate) fn eval_dreamer_continuous_admitted<E, F>(
    config: &DreamerConfig,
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
    drop(env);
    // A `Some` sink measures every greedy evaluation action as one sequential lane over
    // the env's own box.
    let mut measurements = ActionMeasurements::for_evaluation(
        measurement_events.as_deref().map(Vec::as_slice),
        episodes,
        || {
            Ok(Some(
                low.iter().copied().zip(high.iter().copied()).collect(),
            ))
        },
    )?;
    ActionSpec::continuous(
        obs_dim,
        config.world_model.rssm.hidden,
        act_dim,
        &low,
        &high,
    )?;
    let mut dreamer = DreamerContinuous::new(config, obs_dim, act_dim, low, high, &device);
    dreamer.learner.load_inference(ckpt_dir)?;
    let returns = dreamer.eval_greedy(
        make_env,
        validation::wrapping_seed(config.seed, 7)?,
        episodes,
        measurements.as_mut(),
    )?;
    ActionMeasurements::finish_evaluation(measurements, measurement_events)?;
    Ok(returns)
}

/// Continuous-Dreamer training curve (no checkpointing) under a family-training context: the
/// curve-only test entry (the registry dispatches the checkpointing `run_dreamer_continuous`).
#[cfg(test)]
pub(crate) fn train_dreamer_continuous<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<super::super::DreamerOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context manages the process-wide lease — see [`super::super::train_dreamer`].
    RuntimeContext::admit_family_training(config.seed, || {
        train_dreamer_continuous_admitted(config, make_env, num_envs)
    })
}

#[cfg(test)]
fn train_dreamer_continuous_admitted<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<super::super::DreamerOutcome>
where
    E: ContinuousEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    let (real_returns, dreamer) = dreamer_continuous_run(config, make_env, None, None, num_envs)?;
    Ok(super::super::DreamerOutcome {
        real_returns,
        imagined_returns: dreamer.imagined_returns,
        actor_losses: dreamer.actor_losses,
        critic_losses: dreamer.critic_losses,
    })
}

/// Config mapper for the continuous arm — reuses the discrete [`super::super::dreamer_config`]
/// verbatim (the `DreamerConfig` is action-space-agnostic; `act_dim` is env-derived at
/// runtime inside [`DreamerContinuous::new`], exactly as `n_actions` is for the discrete path).
#[must_use]
pub(crate) fn dreamer_continuous_config(config: &crate::RunConfig) -> DreamerConfig {
    super::super::dreamer_config(config)
}
