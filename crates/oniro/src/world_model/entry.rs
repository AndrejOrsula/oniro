//! Public training/run/eval entry points (`train_dreamer`, `train_dreamer_vectorized`,
//! `run_dreamer`, `run_dreamer_from`, `eval_dreamer`) and their shared `dreamer_run` helper.

use super::{Dreamer, DreamerConfig, DreamerOutcome, LEARNER_ARTEFACTS};
use crate::FamilyRun;
use crate::world_model::RoundMetric;
use rand::rngs::StdRng;

use crate::round_loop::{LaneSet, RoundPopulation, RoundUpdate};
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::space::{ActionSpec, Discrete};
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::lanes::{LaneSource, Lanes};
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{self, backend, checkpoint, progress, replay, smoothness};
use crate::{reinforce, round_loop, validation};
use std::path::Path;

/// Load the Dreamer's world-model weights, turning a checkpoint/config SHAPE disagreement into a
/// typed, legible refusal. Shared by every Dreamer resume/eval load — discrete and
/// continuous — because the shape hazard is the RSSM's, not one space's.
///
/// The generic loader reports a shape mismatch as an untyped
/// `Component("checkpoint load failed: ValidationFailed(\"Import errors: [ShapeMismatch { path:
/// \"reward.fc2.weight\", expected: Shape { dims: [16, 41] }, found: Shape { dims: [16, 1] } }, …")`,
/// which is accurate but leaves the reader to work out that a CONFIG KEY moved a tensor. That
/// mattered little while every RSSM shape knob was one of the four architecture-fingerprinted
/// widths (`hidden`/`groups`/`classes`/`feature`), which are refused earlier and by name.
/// The configurable `world_model.rssm.reward_bins` adds a fifth shape choice: a `1`-wide scalar-MSE
/// reward head or a `reward_bins`-wide symlog two-hot one, and the run-identity fingerprint does
/// NOT cover it — so this is the boundary that has to name it.
///
/// Only a SHAPE mismatch is reclassified. A missing, unreadable, or corrupt checkpoint keeps its
/// original error: those are not compatibility statements about the config.
pub(crate) fn load_world_model_checkpoint(
    model: &mut Rssm,
    path: &Path,
    rssm: &RssmConfig,
) -> crate::Result<()> {
    toolkit::load_module::<_>(model, path).map_err(|error| {
        let detail = error.to_string();
        if !detail.contains("ShapeMismatch") {
            return error;
        }
        // `reward.` is the `Rssm` field name this crate owns, so the branch keys off our own
        // module layout rather than on how the store words the rest of the message.
        let cause = if detail.contains("reward.") {
            format!(
                "world_model.rssm.reward_bins = {} selects a {}-wide reward head, and the \
                 checkpoint was written with a different one. That field is a SHAPE, not a \
                 tuning knob, and it is not covered by the run-identity architecture \
                 fingerprint, so it has to be caught here. Resume with the value the checkpoint \
                 was trained at, or start a fresh run.",
                rssm.reward_bins,
                rssm.reward_out_dim()
            )
        } else {
            format!(
                "this config's RSSM shape (world_model.rssm hidden = {}, groups = {}, classes = \
                 {}, feature = {}, reward_bins = {}) does not match the checkpoint's.",
                rssm.hidden, rssm.groups, rssm.classes, rssm.feature, rssm.reward_bins
            )
        };
        crate::OniroError::ArtifactCompatibility(format!(
            "Dreamer world-model checkpoint {} cannot be loaded into this configuration: {cause} \
             Underlying load failure: {detail}",
            path.display()
        ))
    })
}

/// Online Dreamer-style behaviour learning on any [`DiscreteEnv`] (built per-seed by `make_env`).
///
/// Prefill the replay buffer with the REINFORCE snapshot curriculum (state coverage), pretrain the
/// world model, then drive the online loop: collect with the CURRENT actor → update the world model
/// on the grown buffer → train actor + critic PURELY in imagination → evaluate in the real env.
/// Deterministic for a fixed seed (run serially).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation (including its curriculum, scalar reward
/// head, action space and replay budget), and an error if environment construction, the
/// curriculum bootstrap, collection, a round update or the real-env evaluation fails.
pub fn train_dreamer<E, F>(config: &DreamerConfig, make_env: &F) -> crate::Result<DreamerOutcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The DREAMER family: the private runtime context guards every direct entry of this family. A
    // second run is refused with `Busy` before any env or backend work, and it owns the family seed
    // at this boundary; the terminal result is classified through the shared typed
    // [`crate::runtime::RunOutcome`] and mapped back onto the `Result` surface losslessly.
    // Tick delivery stays on the ambient transport; a direct entry installs no observer, so its
    // ticks remain no-ops. Mirrors [`crate::sac::train_sac`].
    RuntimeContext::admit_family_training(config.seed, || train_dreamer_admitted(config, make_env))
}

pub(crate) fn train_dreamer_admitted<E, F>(
    config: &DreamerConfig,
    make_env: &F,
) -> crate::Result<DreamerOutcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    let (real_returns, dreamer) = dreamer_run(config, make_env, None, None, 1)?;
    Ok(DreamerOutcome {
        real_returns,
        imagined_returns: dreamer.imagined_returns,
        actor_losses: dreamer.actor_losses,
        critic_losses: dreamer.critic_losses,
    })
}

/// Train Dreamer collecting the ONLINE rollouts from `num_envs` envs in parallel via the
/// `round_loop` seam (`run_rounds` → `RoundLoop::collect_round_vectorized`).
///
/// The recurrent actor advances all N per-env RSSM states in ONE batched pass per step (encode +
/// posterior + actor + GRU), vs N. Each round rebuilds its collection bookkeeping FRESH (the
/// round-loop convention: in-progress episodes do not carry across round boundaries;
/// no saved expected values cover `num_envs > 1`). The behavioural-curriculum bootstrap
/// (REINFORCE snapshots → world-model pretrain) stays single-env. Same learning rule as
/// [`train_dreamer`]; deterministic for a fixed `(seed, num_envs)`, though the parallel streams
/// reorder collection vs single-env.
///
/// # Errors
///
/// Returns the same errors as [`train_dreamer`], plus an invalid-config error if `num_envs` is
/// outside its accepted range.
pub fn train_dreamer_vectorized<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<DreamerOutcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context holds the process-wide runtime lease — see [`train_dreamer`].
    RuntimeContext::admit_family_training(config.seed, || {
        train_dreamer_vectorized_admitted(config, make_env, num_envs)
    })
}

pub(crate) fn train_dreamer_vectorized_admitted<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<DreamerOutcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The vectorized collection lives in `dreamer_run`'s `num_envs > 1` branch (shared
    // with the CLI `run_dreamer` path); this is the curve-only entry point.
    let (real_returns, dreamer) = dreamer_run(config, make_env, None, None, num_envs)?;
    Ok(DreamerOutcome {
        real_returns,
        imagined_returns: dreamer.imagined_returns,
        actor_losses: dreamer.actor_losses,
        critic_losses: dreamer.critic_losses,
    })
}

/// Run the full online Dreamer loop and return the driver outcome (per-round
/// metrics + eval returns) AND the trained agent (so a caller can checkpoint the
/// world model + actor). Single source of truth — [`train_dreamer`] keeps the
/// curves, [`run_dreamer`] additionally saves the models.
pub(crate) fn dreamer_run<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    lane_source: Option<&LaneSource<'_, Discrete>>,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<(Vec<f32>, Dreamer)>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    dreamer_run_measured(config, make_env, lane_source, resume, num_envs, None)
        .map(|(real_returns, dreamer, _population)| (real_returns, dreamer))
}

/// [`dreamer_run`], optionally measuring the executed online collection actions: the tap is
/// armed after prefill (or resume), so `Some` receives one `action.smoothness` event per round,
/// stepped by the round index. `None` allocates no measurement state and follows the byte-pinned
/// reference path.
#[expect(
    clippy::too_many_lines,
    reason = "coordinates discrete dreamer setup, resume, collection, and evaluation"
)]
fn dreamer_run_measured<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    // `lane_source`: the CLI/registry path's lane construction (the gymnasium vector stack);
    // `None` is the generic entry points' native construction. Only consulted at
    // `num_envs > 1` — the single-env path (and the random prefill) step one persistent env by
    // design, which is also why `[train] normalize_*` is registry-refused for this family.
    lane_source: Option<&LaneSource<'_, Discrete>>,
    resume: Option<&Path>,
    num_envs: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<(Vec<f32>, Dreamer, Option<checkpoint::PopulationRecord>)>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    use rand::SeedableRng;
    config.validate()?;
    config.validate_curriculum()?;
    // the discrete imagination decodes the reward head as ONE scalar column, so the
    // now-TOML-reachable two-hot reward head is an applicability error here rather than a silent
    // misread of a `[batch, bins]` head (see `RssmConfig::require_scalar_reward_head`).
    config
        .world_model
        .rssm
        .require_scalar_reward_head("dreamer (discrete, CPU tier)")?;
    validation::validate_num_envs(num_envs)?;
    let device = backend::device();
    let wm_config = &config.world_model;
    let mut rng = StdRng::seed_from_u64(config.seed);

    // 1. Behavioural curriculum (its own internal RNG; churns the global init RNG).
    //    Skipped on resume: the world model is already trained, and the curriculum only
    //    seeds the bootstrap that resume replaces.
    let snapshots = if resume.is_none() {
        reinforce::collect_policy_snapshots_admitted(
            &wm_config.reinforce,
            wm_config.snapshot_count,
            make_env,
            None,
        )?
    } else {
        Vec::new()
    };

    // 2. Deterministic model init (reset the global init RNG, then build the nets).
    device.seed(config.seed);
    let mut collect_env = make_env(config.seed)?;
    let (obs_dim, n_actions) = (collect_env.obs_dim(), collect_env.n_actions());
    ActionSpec::discrete(obs_dim, config.world_model.rssm.hidden, n_actions)?;
    // refuse a replay that would grow past the byte budget BEFORE `Dreamer::new` allocates.
    // Placed here rather than in `DreamerConfig::validate` because the estimate needs `obs_dim` and
    // `n_actions`, which only the concrete env supplies.
    config.validate_replay_budget(obs_dim, n_actions, num_envs)?;
    let mut dreamer = Dreamer::new(
        config,
        obs_dim,
        n_actions,
        collect_env.reward_bound(),
        &device,
    );

    // 3. Either full-state resume — restore the world model + actor + critic + EMA target
    //    critic + all three optimisers + replay + round (so training continues warm and
    //    the bootstrap is skipped) — or the cold bootstrap (prefill replay + pretrain the
    //    world model). Full-state resume is deterministic (resume-twice identical); it is
    //    NOT bit-identical to an uninterrupted run (the env owns its own RNG, reset from
    //    `seed`). `load_module` errors if a checkpoint's shape does not match this config.
    if let Some(dir) = resume {
        let ck = dir.join("checkpoints");
        // The learner restores its own ten artefacts — the world model, the actor, the critic and
        // its EMA target, the three id-preserving records that realign the `ParamId` keys, and the
        // three Adam moment records — behind one call, shared verbatim with the continuous face.
        dreamer.learner.load_state(&ck)?;
        // …and the family checkpoint adapter restores the two that are NOT learner state: the
        // collected replay, and the round + advantage-scale EMA carried in `progress.json`.
        dreamer.replay = checkpoint::load_replay(&ck.join("replay.json"))?;
        replay::validate_replay(&dreamer.replay, obs_dim, n_actions)?;
        // A capped config resuming a larger persisted replay trims to its newest `cap` episodes
        // BEFORE training continues — same FIFO rule as live collection, applied at the same seam
        // that admitted the buffer. No-op when uncapped or already within the cap.
        replay::apply_replay_cap(&mut dreamer.replay, config.replay_capacity_episodes);
        // The loaded replay replaces the prefill the cold budget priced above.
        config.validate_replay_budget_from(obs_dim, n_actions, num_envs, dreamer.replay.len())?;
        dreamer
            .learner
            .restore_progress(&checkpoint::load_progress(&ck.join("progress.json"))?);
        rng = StdRng::seed_from_u64(config.seed.wrapping_add(dreamer.round() as u64));
    } else {
        dreamer.bootstrap(&snapshots, &mut collect_env, &mut rng)?;
    }

    // 4. Online loop via the `round_loop` seam (collect → WM update → AC update → eval), ONE full
    // learn_step (world-model + actor/critic) per round. `num_envs > 1` collects each round's
    // episodes from N envs in parallel (one batched recurrent actor pass over all N RSSM states per
    // step) through the vectorized `RoundLoop` path; `num_envs == 1` is the single-env path. The N
    // collection envs are built once (`seed + i`) and reused across rounds; the single `collect_env`
    // (built above, unused by the bootstrap which only borrows it) feeds the single-env path.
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
    // armed after prefill (or resume), so the intervals cover online collection only.
    if measurement_events.is_some() {
        dreamer.action_measurements = Some(ActionMeasurements::try_new(num_envs.max(1), None)?);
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
        Some(&mut collect_env),
        lanes,
        make_env,
        round_loop::RoundRunOptions {
            eval_seed: config.seed.wrapping_add(7),
            num_envs,
            rounds: config.rounds,
            episodes_per_round: config.episodes_per_round,
            updates_per_round: 1, // one full learn_step (world-model + actor/critic) per round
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

/// Train Dreamer and save the world model + actor to `<ckpt_dir>/{world_model,actor}.safetensors`.
///
/// Returns the per-round [`crate::MetricEvent`]s, the checkpoint filenames, and the final real-env
/// eval return (for the run orchestrator's metadata).
///
/// # Errors
///
/// Returns the same errors as [`train_dreamer_vectorized`], plus an error if `ckpt_dir` cannot
/// be opened for writing, the `resume` checkpoint cannot be loaded or fails replay validation, or
/// the checkpoint files cannot be saved.
pub fn run_dreamer<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context holds the process-wide runtime lease — see [`train_dreamer`].
    // `run_dreamer_from` is this entry's admitted seam under a name of its own (the registry path
    // calls it directly, already holding the lease), so the context sits exactly where the lease
    // did.
    let _context = RuntimeContext::for_family_training(config.seed)?;
    config.validate()?;
    config.validate_curriculum()?;
    config
        .world_model
        .rssm
        .require_scalar_reward_head("dreamer (discrete, CPU tier)")?;
    validation::validate_num_envs(num_envs)?;
    let write_directory = WriteDirectory::open(ckpt_dir, "Dreamer checkpoint")?;
    RunOutcome::from_result(run_dreamer_from(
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

/// [`run_dreamer`] with an explicit lane source — the CLI/registry path's gymnasium-vector
/// construction. `None` is the public entry point's native construction. Consulted
/// only at `num_envs > 1` (see the run function's own note).
pub(crate) fn run_dreamer_from<E, F>(
    config: &DreamerConfig,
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
    let (real_returns, mut dreamer, population) = dreamer_run_measured(
        config,
        make_env,
        lane_source,
        resume,
        num_envs,
        measure.then_some(&mut measured),
    )?;
    // One event per round (`round_metrics` gets exactly one push per round, in order) plus, on
    // eval rounds, the greedy real-env return.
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
                        crate::MetricEvent::new(round as u64, "train", "dreamer.round")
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
    // The learner writes its own ten artefacts (portable safetensors first, then the id-preserving
    // records and the three optimiser moment records); the two below are the family checkpoint
    // adapter's. The shared boundary finalizes the authoritative events before all twelve fallible
    // writes; the artefact ledger remains assembled here rather than in the learner.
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

/// Load a Dreamer checkpoint and run `episodes` GREEDY real-env episodes, returning the per-episode
/// returns.
///
/// The checkpoint is `world_model.safetensors` + `actor.safetensors` under `ckpt_dir`, written by
/// [`run_dreamer`].
///
/// Acting needs the world model (the RSSM encoder/posterior/GRU advance the per-episode latent
/// state) and the actor; the critic is reconstructed fresh but never used by greedy `act`, so its
/// untrained weights are irrelevant. `config` MUST match the one that produced the checkpoint (it
/// fixes the net shapes the name-keyed load applies into).
///
/// The eval env is seeded with `seed + 7` to match the training driver's evaluation
/// distribution. Inference only: no training, no RNG draw (greedy is argmax).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation or `episodes` is outside its accepted range,
/// and an error if the
/// environment cannot be built, the checkpoint cannot be loaded into this configuration, or an
/// evaluation episode fails.
pub fn eval_dreamer<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // an evaluation context (no owned seed — the caller's config carries it into the family
    // boundary, as root's archived-config evaluation does) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_dreamer_admitted(config, make_env, ckpt_dir, episodes, None)
    })
}

pub(crate) fn eval_dreamer_admitted<E, F>(
    config: &DreamerConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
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
    ActionSpec::discrete(obs_dim, config.world_model.rssm.hidden, n_actions)?;
    // Random init is overwritten by the loads below (which error on any uncovered
    // tensor); the critic stays at its init but greedy `act` never reads it.
    let mut dreamer = Dreamer::new(config, obs_dim, n_actions, env.reward_bound(), &device);
    dreamer.learner.load_inference(ckpt_dir)?;
    // a `Some` sink measures every greedy evaluation action as one sequential lane.
    let mut measurements = ActionMeasurements::for_evaluation(
        measurement_events.as_deref().map(Vec::as_slice),
        episodes,
        || Ok(None),
    )?;
    let returns = dreamer.evaluate_episodes(
        make_env,
        validation::wrapping_seed(config.seed, 7)?,
        episodes,
        config.world_model.reinforce.max_episode_steps,
        measurements.as_mut(),
    )?;
    ActionMeasurements::finish_evaluation(measurements, measurement_events)?;
    Ok(returns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::RuntimeContext;
    use crate::toolkit::env::{CartPole, Pendulum};
    use crate::world_model;
    use crate::world_model::WorldModelConfig;
    use std::cell::Cell;
    use std::path::Path;
    use std::time::Duration;
    use std::{fs, thread};

    #[must_use]
    fn tiny_resume_config() -> DreamerConfig {
        let mut config = DreamerConfig {
            seed: 17,
            rounds: 1,
            episodes_per_round: 1,
            pretrain_wm_steps: 1,
            wm_steps_per_round: 1,
            ac_steps_per_round: 1,
            imag_batch: 4,
            imag_horizon: 2,
            eval_every: 1,
            eval_episodes_real: 1,
            ..DreamerConfig::default()
        };
        config.world_model.snapshot_count = 1;
        config.world_model.episodes_per_snapshot = 1;
        config.world_model.reinforce.iterations = 1;
        config.world_model.reinforce.episodes_per_update = 1;
        config.world_model.reinforce.max_episode_steps = 12;
        config.world_model.batch_size = 4;
        config.world_model.window = 4;
        config.world_model.warmup = 1;
        config.world_model.rssm.hidden = 16;
        config.world_model.rssm.groups = 2;
        config.world_model.rssm.classes = 4;
        config.world_model.rssm.feature = 16;
        config
    }

    #[test]
    fn discrete_resume_rejects_a_structurally_valid_wrong_width_replay_without_panicking() {
        let _guard = crate::test_rng_guard();
        let config = tiny_resume_config();
        let base = tempfile::tempdir().expect("tempdir succeeds");
        let checkpoints = base.path().join("checkpoints");
        fs::create_dir_all(&checkpoints).expect("create_dir_all succeeds");
        run_dreamer(
            &config,
            &|seed| CartPole::try_new(seed),
            &checkpoints,
            None,
            1,
        )
        .expect("base Dreamer run");

        let replay_path = checkpoints.join("replay.json");
        let mut replay = checkpoint::load_replay(&replay_path).expect("load valid base replay");
        for episode in &mut replay {
            episode
                .observations
                .pop()
                .expect("base episode has observations");
        }
        checkpoint::save_replay(&replay, &replay_path)
            .expect("the wrong-width replay remains structurally valid");

        let output = tempfile::tempdir().expect("tempdir succeeds");
        let output_checkpoints = output.path().join("checkpoints");
        fs::create_dir_all(&output_checkpoints).expect("create_dir_all succeeds");
        let error = run_dreamer(
            &config,
            &|seed| CartPole::try_new(seed),
            &output_checkpoints,
            Some(base.path()),
            1,
        )
        .expect_err("wrong-width replay must be refused");
        assert!(
            matches!(error, crate::OniroError::Replay(_)),
            "got: {error}"
        );
        assert!(
            error.to_string().contains("shape mismatch")
                && error.to_string().contains("observations")
        );
    }

    /// Acquires a family training context, tolerating a transient hold by a fail-fast lib test
    /// that does not take [`crate::test_rng_guard`] (see `crate::runtime::context::tests`).
    #[must_use]
    fn family_context_eventually(seed: u64) -> RuntimeContext {
        for _ in 0..2000 {
            match RuntimeContext::for_family_training(seed) {
                Ok(context) => return context,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            }
        }
        panic!("the runtime lease stayed foreign-held for two seconds");
    }

    /// Every direct CPU-tier Dreamer entry point enters through the private
    /// [`crate::runtime::RuntimeContext`], which adopts the process-wide lease — one
    /// guard, not two. Holding a family context therefore refuses every direct entry with the exact
    /// same `Busy` before any env or backend work (the counted factories prove it), the public
    /// lease seam sees the same hold, and the family training context owns the family config's
    /// seed.
    ///
    /// The family's CPU face is three files, all covered here: the discrete entries in this file,
    /// the continuous arm's curve-only train + eval (`world_model/continuous.rs`), and the fixed
    /// CartPole open-loop world-model diagnostic (`world_model/diagnostic.rs`), whose env factory is
    /// internal — so its refusal is proven by the error alone. (The resident third is pinned by the
    /// sibling test in [`crate::wedge::dreamer`].)
    #[test]
    fn dreamer_direct_entries_enter_through_the_runtime_context() {
        let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
        let config = DreamerConfig {
            seed: 61,
            ..DreamerConfig::default()
        };
        let context = family_context_eventually(config.seed);
        assert_eq!(
            context.seed(),
            Some(61),
            "the family training context owns the family config's seed"
        );

        let constructed = Cell::new(0usize);
        let make_cartpole = |seed: u64| {
            constructed.set(constructed.get() + 1);
            CartPole::try_new(seed)
        };
        let make_pendulum = |seed: u64| {
            constructed.set(constructed.get() + 1);
            Pendulum::try_new(seed)
        };

        let busy = train_dreamer(&config, &make_cartpole)
            .expect_err("a held context must refuse a second direct run");
        assert!(matches!(busy, crate::OniroError::Busy));
        assert_eq!(
            busy.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(matches!(
            train_dreamer_vectorized(&config, &make_cartpole, 2),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            run_dreamer(
                &config,
                &make_cartpole,
                Path::new("no-such-ckpt-dir"),
                None,
                1
            ),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            eval_dreamer(&config, &make_cartpole, Path::new("no-such-ckpt-dir"), 1),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            super::super::continuous::train_dreamer_continuous(&config, &make_pendulum, 1),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            super::super::continuous::eval_dreamer_continuous(
                &config,
                &make_pendulum,
                Path::new("no-such-ckpt-dir"),
                1
            ),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            world_model::train_world_model_cartpole(&WorldModelConfig::default()),
            Err(crate::OniroError::Busy)
        ));
        assert!(
            matches!(
                crate::try_acquire_runtime_lease().map(|_| ()),
                Err(crate::OniroError::Busy)
            ),
            "the public runtime-lease seam must see the family context's hold — one guard, not two"
        );
        assert_eq!(constructed.get(), 0, "Busy must precede env construction");
        drop(context);

        // Reverse direction: the public lease blocks the family boundary through the same guard.
        let lease = loop {
            match crate::try_acquire_runtime_lease() {
                Ok(lease) => break lease,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("lease acquisition must only fail Busy, got: {other}"),
            }
        };
        assert!(matches!(
            train_dreamer(&config, &make_cartpole),
            Err(crate::OniroError::Busy)
        ));
        drop(lease);
    }

    /// Everything in a family source file BEFORE its unit-test module. Tests legitimately reach
    /// for the public lease seam (`crate::try_acquire_runtime_lease`) to prove the reverse
    /// direction; production entry points must not take the private lease themselves.
    #[must_use]
    fn dreamer_production_section(relative: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
        match source.find("\nmod tests {") {
            Some(index) => source[..index].to_string(),
            None => source,
        }
    }

    /// Dreamer-family entry points admit runtime access through the private
    /// [`crate::runtime::RuntimeContext`], which owns the single
    /// [`crate::runtime::RuntimeLease`] guard. Each entry retains its admission.
    ///
    /// `src/world_model/diagnostic.rs` carries the fixed-CartPole open-loop world-model diagnostic
    /// and no evaluation entry of its own (its held-out eval runs inside the admitted body); the
    /// continuous arm's checkpointing `run_dreamer_continuous` is registry-dispatched through the
    /// admitted seam rather than a direct entry, so `src/world_model/continuous/entry.rs` has one
    /// training context.
    #[test]
    fn dreamer_family_entry_points_admit_through_the_runtime_context_only() {
        for (relative, training, evaluation) in [
            ("src/world_model/entry.rs", 3usize, 1usize),
            ("src/world_model/continuous.rs", 0, 0),
            ("src/world_model/continuous/entry.rs", 1, 1),
            ("src/world_model/continuous/dreamer_continuous.rs", 0, 0),
            ("src/world_model/continuous/behaviour.rs", 0, 0),
            ("src/world_model/continuous/continuous_step_face.rs", 0, 0),
            ("src/world_model/diagnostic.rs", 1, 0),
            ("src/wedge/dreamer.rs", 3, 1),
            ("src/wedge/dreamer_continuous.rs", 2, 1),
        ] {
            let production = dreamer_production_section(relative);
            assert!(
                !production.contains("RuntimeLease::try_acquire"),
                "{relative} still takes a bare runtime lease; the `dreamer` family admits \
                 through `RuntimeContext::for_family_training` / `for_evaluation`, which ADOPT \
                 that same single runtime-lease guard"
            );
            assert_eq!(
                (production
                    .matches("RuntimeContext::for_family_training")
                    .count()
                    + production
                        .matches("RuntimeContext::admit_family_training")
                        .count()),
                training,
                "{relative} must construct exactly {training} family training contexts — one per \
                 direct training entry point"
            );
            assert_eq!(
                (production.matches("RuntimeContext::for_evaluation").count()
                    + production
                        .matches("RuntimeContext::admit_evaluation")
                        .count()),
                evaluation,
                "{relative} must construct exactly {evaluation} evaluation contexts — one per \
                 direct evaluation entry point"
            );
        }
    }
}
