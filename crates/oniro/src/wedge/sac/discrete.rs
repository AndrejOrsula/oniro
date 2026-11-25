//! The implementation behind [`super`]; the parent module only re-exports it.

use crate::sac_continuous;
use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::store::ModuleSnapshot;
use burn::tensor::{Distribution, Int, Tensor};
use cubecl::server::Handle;
use rand::RngExt;
use rand::rngs::StdRng;
use std::path::Path;

use crate::sac_continuous::{SAC_STATE_SCHEMA_VERSION, SacConfig, SacScalars};
use crate::toolkit::nets::{PolicyNet, QEnsemble};
use crate::toolkit::objectives::DiscreteSacCriticInputs;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{self, backend, checkpoint, objectives};

use gymnasium::envs::{ResidentContinuousEnv, WgpuResidentCartPole};

use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::progress;
use crate::wedge::exec::{
    ExecMode, IterationHooks, RESIDENT_DISCRETE_ENV, ResidentDiscreteExt, ResidentErrors,
};
use crate::wedge::{ResidentRun, TransitionReplay, exec};
use crate::wedge_algo::{RESIDENT_EVAL_LANES, ReplayCapacityPolicy};
use crate::{validation, wedge, wedge_algo};
use cubecl::future;
use std::mem;

/// The greedy evaluation window. The resident CartPole has no time limit, so a policy that never
/// falls reads the whole window: CartPole's 500-step episode, above the solved bar.
const SAC_DISCRETE_EVAL_STEPS: usize = 500;

pub(super) const ERRORS: ResidentErrors = ResidentErrors::new("SAC");

/// The discrete config guard, generalized over the typed discrete env surface: the replay width and
/// the action/model shape come from the ENV TYPE's own validated metadata, not from
/// module-level CartPole constants.
pub(super) fn validate_sac_discrete_config<Env: ResidentDiscreteExt>(
    config: &SacConfig,
    num_envs: usize,
    eval_steps: usize,
) -> crate::Result<usize> {
    validate_sac_discrete_config_inner::<Env>(config, num_envs, eval_steps, true)
}

fn validate_sac_discrete_config_inner<Env: ResidentDiscreteExt>(
    config: &SacConfig,
    num_envs: usize,
    eval_steps: usize,
    validate_training_replay: bool,
) -> crate::Result<usize> {
    wedge_algo::validate_resident_schedule("sac", config.iterations, num_envs, 1)?;
    wedge_algo::validate_resident_eval_steps("sac", eval_steps)?;
    wedge_algo::validate_resident_update_count(
        "sac",
        "updates_per_iter",
        config.updates_per_iter,
        64,
        false,
    )?;
    let cap = if validate_training_replay {
        let cap = wedge_algo::validate_resident_replay(
            "sac",
            config.replay_cap,
            num_envs,
            config.batch_size,
            ReplayCapacityPolicy::FloorToLaneMultiple,
        )?;
        wedge_algo::checked_resident_product("sac", "replay_cap × obs_dim", cap, Env::OBS_DIM)?;
        cap
    } else {
        wedge_algo::validate_resident_replay_capacity("sac", config.replay_cap)?;
        validation::check_usize("resident.sac.batch_size", config.batch_size, 1, 2_048)?;
        0
    };
    wedge_algo::checked_resident_product(
        "sac",
        "eval_steps × eval_num_envs",
        eval_steps,
        num_envs.min(RESIDENT_EVAL_LANES),
    )?;
    wedge_algo::validate_resident_discrete_shape(
        "sac",
        Env::OBS_DIM,
        config.hidden,
        Env::N_ACTIONS,
    )?;
    // `eval_every = 0` is the resident diagnostic switch for collection-only runs; validate the
    // rest of the shared SAC contract without changing that established meaning.
    let mut validated = config.clone();
    validated.eval_every = validated.eval_every.max(1);
    if validate_training_replay {
        validated.validate_resident(num_envs)?;
    } else {
        validated.validate()?;
    }
    Ok(cap)
}

pub(super) fn validate_sac_continuous_config<E: ResidentContinuousEnv>(
    config: &SacConfig,
    num_envs: usize,
    eval_steps: usize,
) -> crate::Result<usize> {
    validate_sac_continuous_config_inner::<E>(config, num_envs, eval_steps, true)
}

fn validate_sac_continuous_config_inner<E: ResidentContinuousEnv>(
    config: &SacConfig,
    num_envs: usize,
    eval_steps: usize,
    validate_training_replay: bool,
) -> crate::Result<usize> {
    wedge_algo::validate_resident_schedule("sac_continuous", config.iterations, num_envs, 1)?;
    wedge_algo::validate_resident_eval_steps("sac_continuous", eval_steps)?;
    wedge_algo::validate_resident_update_count(
        "sac_continuous",
        "updates_per_iter",
        config.updates_per_iter,
        64,
        false,
    )?;
    let cap = if validate_training_replay {
        let cap = wedge_algo::validate_resident_replay(
            "sac_continuous",
            config.replay_cap,
            num_envs,
            config.batch_size,
            ReplayCapacityPolicy::FloorToLaneMultiple,
        )?;
        wedge_algo::checked_resident_product(
            "sac_continuous",
            "replay_cap × obs_dim",
            cap,
            E::OBS_DIM,
        )?;
        wedge_algo::checked_resident_product(
            "sac_continuous",
            "replay_cap × act_dim",
            cap,
            E::ACT_DIM,
        )?;
        cap
    } else {
        wedge_algo::validate_resident_replay_capacity("sac_continuous", config.replay_cap)?;
        validation::check_usize(
            "resident.sac_continuous.batch_size",
            config.batch_size,
            1,
            2_048,
        )?;
        0
    };
    wedge_algo::checked_resident_product(
        "sac_continuous",
        "eval_steps × eval_num_envs",
        eval_steps,
        num_envs.min(RESIDENT_EVAL_LANES),
    )?;
    wedge_algo::validate_resident_continuous_shape(
        "sac_continuous",
        E::OBS_DIM,
        config.hidden,
        E::ACT_DIM,
        // Per-dim bounds preserve values and draw order when `action_dim = 1`.
        E::ACTION_LOW_PER_DIM,
        E::ACTION_HIGH_PER_DIM,
    )?;
    let mut validated = config.clone();
    validated.eval_every = validated.eval_every.max(1);
    if validate_training_replay {
        validated.validate_resident(num_envs)?;
    } else {
        validated.validate()?;
    }
    Ok(cap)
}

/// Validate a checkpoint config for the fixed-width resident discrete evaluator.
///
/// Kept as a distinct admission seam from training so evaluator-only constraints can evolve
/// without changing training replay validation.
pub(super) fn validate_sac_discrete_eval_config<Env: ResidentDiscreteExt>(
    config: &SacConfig,
    eval_steps: usize,
) -> crate::Result<()> {
    validate_sac_discrete_config_inner::<Env>(config, RESIDENT_EVAL_LANES, eval_steps, false)
        .map(|_| ())
}

/// Continuous counterpart to [`validate_sac_discrete_eval_config`].
pub(super) fn validate_sac_continuous_eval_config<E: ResidentContinuousEnv>(
    config: &SacConfig,
    eval_steps: usize,
) -> crate::Result<()> {
    validate_sac_continuous_config_inner::<E>(config, RESIDENT_EVAL_LANES, eval_steps, false)
        .map(|_| ())
}

/// Persist the half of a resident SAC learner that [`crate::wedge::save_full_state`] does NOT cover, into
/// the same artefact layout the CPU [`crate::sac_continuous::SacLearner::save_state`] writes: the
/// live twin critic as an id-preserving `critic_state` record (its Adam moments are keyed by
/// `ParamId`, so the safetensors path would silently cold-start them — see [`checkpoint`]'s
/// header), those moments as `critic_optim`, the Polyak target as `target_q.safetensors` (an EMA
/// net is never optimised, so it stays on the portable path), and the auto-tuned temperature in
/// `sac_state.json`. Returns the artefact names to append to the actor trio's; `None` (no
/// checkpoint dir) writes nothing.
///
/// Not optional: SAC's actor loss is backprop THROUGH Q, so a resume that restores only the actor
/// hands it a freshly-initialised critic and drags the trained policy toward a random value function
/// on its first gradient steps — and `log_alpha` snapping back to `init_alpha` re-tunes a temperature
/// that took the whole run to settle. Generic over the critic type so the discrete (`QEnsemble`) and
/// continuous (`QSAEnsemble`) trainers share one definition.
pub(super) fn save_critic_state<Q>(
    q: Q,
    q_optim: &ModuleOptimizer,
    q_target: &Q,
    log_alpha: f32,
    ckpt_dir: Option<&WriteDirectory>,
) -> crate::Result<Vec<String>>
where
    Q: Module + ModuleSnapshot,
{
    let Some(dir) = ckpt_dir else {
        return Ok(Vec::new());
    };
    checkpoint::save_module_record_to(q, &dir.file("critic_state.bpk")?)?;
    checkpoint::save_record_to(q_optim.to_record(), &dir.file("critic_optim.bpk")?)?;
    toolkit::save_module_to::<_>(q_target, &dir.file("target_q.safetensors")?)?;
    sac_continuous::save_scalars_to(
        SacScalars {
            schema_version: SAC_STATE_SCHEMA_VERSION,
            log_alpha,
        },
        &dir.file("sac_state.json")?,
    )?;
    Ok(vec![
        "critic_state.bpk".to_string(),
        "critic_optim.bpk".to_string(),
        "target_q.safetensors".to_string(),
        "sac_state.json".to_string(),
    ])
}

/// Warm-resume the critic half — the inverse of [`save_critic_state`]. Returns the restored
/// `(q, q_target, q_optim, log_alpha)`, ready to continue training warm.
///
/// The live critic takes the record path ONLY (there is no `critic.safetensors`: it is a learner
/// artefact, not an inference one), which is also what realigns the `ParamId`s the Adam moments
/// loaded next are keyed by. The target is restored IN ITS OWN RIGHT rather than re-cloned from the
/// live critic — it is the critic's Polyak LAG, and re-cloning would silently reset the EMA.
pub(super) fn load_critic_state<Q>(
    q: Q,
    q_optim: ModuleOptimizer,
    ck: &Path,
) -> crate::Result<(Q, Q, ModuleOptimizer, f32)>
where
    Q: Module + ModuleSnapshot,
{
    let q = checkpoint::load_module_record(q, &ck.join("critic_state"))?;
    let q_optim = q_optim.load_record(checkpoint::load_record(&ck.join("critic_optim"))?);
    let mut q_target = q.clone();
    toolkit::load_module::<_>(&mut q_target, &ck.join("target_q.safetensors"))?;
    let log_alpha = sac_continuous::load_scalars(&ck.join("sac_state.json"))?.log_alpha;
    Ok((q, q_target, q_optim, log_alpha))
}

/// Discrete off-policy max-entropy SAC on the GPU-resident CartPole collector.
///
/// The categorical actor samples on-device with Gumbel-max into device replay. The exact-expectation
/// update uses twin `QEnsemble` Q(s), auto-tuned α, and a Polyak target, as in CPU `sac`, while
/// keeping observations device-resident. Returns the periodic greedy-evaluation curve (mean episode
/// length).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if the resident
/// environment cannot be built or a collection, update or evaluation step fails.
pub fn train_sac_resident(config: &SacConfig, num_envs: usize) -> crate::Result<Vec<f32>> {
    // The private runtime context guards every direct entry of this family — a second run is
    // refused with `Busy` before validation or any device work, and it owns the family seed at this
    // boundary; the terminal result maps through the shared typed outcome losslessly. See
    // [`crate::sac::train_sac`] for the full rationale.
    RuntimeContext::admit_family_training(config.seed, || {
        train_sac_resident_admitted(config, num_envs)
    })
}

fn train_sac_resident_admitted(config: &SacConfig, num_envs: usize) -> crate::Result<Vec<f32>> {
    Ok(run_sac_resident_admitted(config, num_envs, None, None, None)?.curve)
}

/// [`train_sac_resident`] with optional checkpointing.
///
/// Saves the whole LEARNER — the ACTOR (`policy.safetensors`, what eval reloads) + its optimiser,
/// and the twin Q / its moments / the Polyak target / the tuned `log_alpha` (see
/// `save_critic_state`) — and `resume` warm-starts all of it, because SAC's actor loss is backprop
/// through Q.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if the resident
/// environment cannot be built, a collection, update or evaluation step fails, or the checkpoint
/// cannot be saved.
pub fn run_sac_resident(
    config: &SacConfig,
    num_envs: usize,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context holds the process-wide runtime lease — see [`train_sac_resident`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_sac_discrete_config::<WgpuResidentCartPole>(
        config,
        num_envs,
        SAC_DISCRETE_EVAL_STEPS,
    )?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_sac_resident_admitted(
        config,
        num_envs,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

pub(crate) fn run_sac_resident_admitted(
    config: &SacConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // Dispatch through the ONE typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.sac_run)(
        config,
        num_envs,
        ckpt_dir,
        resume,
        measurement_events,
    )
}

/// The native BLOCKING adapter over the ONE shared discrete body, and the `sac_run` entry each
/// typed env-table row monomorphizes. `cubecl::future::block_on` is the same executor cubecl's own
/// synchronous GPU reads are built from (`read_sync` IS `block_on(read_async)`), so this adapter
/// awaits exactly the reads synchronous callers expect — bit-exactness is pinned by the sealed
/// resident A/B capture/compare pair and by the parity test below.
pub(crate) fn run_sac_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &SacConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // A `Some` sink arms the measurement slot and receives one `action.smoothness` event
    // per evaluation point; `None` is the unmeasured A/B-pinned path.
    let mut measurement_slot = match measurement_events {
        Some(_) => Some(ActionMeasurements::try_new(num_envs, None)?),
        None => None,
    };
    future::block_on(sac_resident_body::<Env>(
        config,
        num_envs,
        ckpt_dir,
        resume,
        ExecMode::Native,
        IterationHooks {
            measurement_events,
            ..IterationHooks::native()
        },
        &mut measurement_slot,
    ))
}

/// The ONE async implementation body behind every resident DISCRETE SAC cell. Adapters around it
/// differ only in the [`IterationHooks`] they attach, the checkpoint IO they request, and the
/// [`ExecMode`] surface label. Wasm-safe by construction: every GPU→host read is `.await`ed
/// (synchronous reads panic on wasm), and on native those awaited reads resolve on the same
/// wgpu device through `read_async`.
///
/// Collection uses device RNG (warmup draw / Gumbel-max); the only host RNG is the replay-index
/// draw, whose order is unchanged. The update awaits `mean_logp` for `log_alpha`. Other host reads
/// are the periodic greedy eval ([`exec::greedy_mean_return`], which batches its `2·steps` per-step
/// scalar reads into one `read_async` round-trip) and the browser overlay snapshot.
///
/// What each adapter preserves:
///   * native ([`run_sac_resident_admitted_on`]): warm-start `resume` of the WHOLE learner, the
///     end-of-run actor + critic checkpoint, and the run orchestrator's per-iteration
///     `resident_tick` seam (`hooks.tick`) — the crash-safe partial curve + clean Ctrl-C abort
///     boundary, driven every iteration and carrying THIS iteration's eval point when one was
///     produced. No callback, so the browser's extra snapshot read never runs.
///   * browser ([`train_sac_resident_browser_admitted`]): the `on_iteration` UI callback with its
///     post-eval `[M, Env::OBS_DIM]` obs snapshot (an EXTRA read that neither samples RNG nor feeds
///     training), fired on the SAME cadence the curve is pushed; the cooperative `should_stop` early
///     break, polled every iteration; and NO filesystem traffic (`ckpt_dir`/`resume` stay `None`, so
///     [`crate::wedge::save_full_state`]/[`save_critic_state`] write nothing and return empty name lists).
#[expect(
    clippy::cast_possible_wrap,
    reason = "Each `0..filled` replay draw becomes a Burn `Int` for resident replay gather; this minibatch loop uses the backend's i32 index representation."
)]
#[expect(
    clippy::too_many_lines,
    reason = "runs discrete resident actor critic, replay updates, and evaluation"
)]
pub(super) async fn sac_resident_body<Env: ResidentDiscreteExt>(
    config: &SacConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    mode: ExecMode,
    mut hooks: IterationHooks<'_, '_>,
    measurement_slot: &mut Option<ActionMeasurements>,
) -> crate::Result<ResidentRun> {
    use rand::SeedableRng;
    let mut action_measurements = measurement_slot.take();
    let n = num_envs;
    // Validate BEFORE any device work, so a rejected config never has to bring a GPU adapter up
    // first (and the error path stays exercisable without one).
    let cap = validate_sac_discrete_config::<Env>(config, n, SAC_DISCRETE_EVAL_STEPS)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    arm_sac_measurement(&mut action_measurements, config, n, mode)?;
    let dev = backend::device();
    dev.seed(config.seed);
    let mut rng = StdRng::seed_from_u64(config.seed);
    // The action/model shape comes from the ENV TYPE's validated metadata, not from
    // module-level CartPole constants.
    let target_entropy = config
        .target_entropy
        .unwrap_or_else(|| 0.98 * (Env::N_ACTIONS as f32).ln());
    let mut log_alpha = config.init_alpha.max(1e-4).ln();

    let mut actor = PolicyNet::new(Env::OBS_DIM, config.hidden, Env::N_ACTIONS, &dev);
    let mut q = QEnsemble::new(2, Env::OBS_DIM, config.hidden, Env::N_ACTIONS, &dev);
    let mut actor_optim = AdamConfig::new().init();
    let mut q_optim = AdamConfig::new().init();
    let mut q_target = q.clone();
    if let Some(dir) = resume {
        // Warm-resume the whole LEARNER, not just the actor: the actor loss is backprop THROUGH Q, so
        // an actor restored against a fresh critic is optimised toward a random value function on its
        // first gradient steps. `require_artefacts` first, so an actor-only checkpoint (the layout
        // this trainer wrote before the critics were persisted) names the file it is missing instead
        // of dying inside a loader with a path-less `FileNotFound`.
        let ck = dir.join("checkpoints");
        sac_continuous::require_artefacts(&ck)?;
        (actor, actor_optim) = wedge::load_full_state(actor, actor_optim, &ck)?;
        (q, q_target, q_optim, log_alpha) = load_critic_state(q, q_optim, &ck)?;
    }

    // The replay is sized from the ENV TYPE's own observation width, not the module const.
    let mut replay: TransitionReplay<2, 1> =
        TransitionReplay::new([cap, Env::OBS_DIM], [cap], &dev);
    let mut env = Env::build(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    // Device-only reset (no host read, so the browser runs it too); a provider failure stops the
    // run here.
    exec::reset_discrete_env(&mut env)?;
    // Each step's post-step observation is the next step's input: only collection steps touch
    // this env, so it is packed once per step.
    let mut obs_t = wedge::collect_result(exec::resident_discrete_obs(&env, n, &env_device))?;
    let mut eval_curve = Vec::new();
    // Collection steps awaiting one batched read, kept only while measuring. Warmup steps
    // are recorded too: they are executed and stored, exactly as the CPU SAC tap records them.
    let mut pending_actions: Vec<Tensor<1, Int>> = Vec::new();
    let mut pending_first_handles: Vec<Handle> = Vec::new();

    for iteration in 0..config.iterations {
        // ---- Collect: one on-device step, STOCHASTIC (categorical) action → device replay ----
        // Nothing read to host (device RNG via the warmup draw / Gumbel-max).
        {
            // WARMUP means RANDOM ACTIONS, not just a delayed update: `warmup_steps` is documented as
            // "Random-action environment steps before learning starts (fills the replay)" and the CPU
            // sac branches its ACTION on the same knob (`S::warmup_action`) lane by lane, so the
            // iteration that straddles the threshold mixes random and policy lanes
            // (`warmup_lanes`). A uniform `[n, N_ACTIONS]` draw + `argmax` is the device-RNG uniform
            // categorical (the idiom the resident Dreamer prefill uses).
            let random_lanes =
                super::continuous::warmup_lanes(config.warmup_steps, iteration * n, n);
            let random = || {
                Tensor::<2>::random([n, Env::N_ACTIONS], Distribution::Uniform(0.0, 1.0), &dev)
                    .argmax(1)
            };
            let policy = || {
                exec::action_scores::<Env>(actor.valid().forward(obs_t.clone()), n)
                    .map(|logits| wedge::gumbel_max_sample(logits, &dev))
            };
            let action_t = if random_lanes == n {
                random()
            } else if random_lanes == 0 {
                wedge::collect_result(policy())?
            } else {
                wedge::collect_result(policy())?.mask_where(
                    super::continuous::leading_lanes(random_lanes, n, 1, &dev),
                    random(),
                )
            };
            // SAFETY: every lane's action is an `argmax` over `[n, N_ACTIONS]` (uniform draws or
            // the actor's checked logits plus Gumbel noise), mixed lane-wise, so it lies in
            // `[0, N_ACTIONS)`; this thread built both `action_t` and `env`.
            let step = wedge::collect_result(unsafe {
                exec::step_discrete_in_range(&mut env, &action_t)
            })?;
            let next_obs_t =
                wedge::collect_result(exec::resident_discrete_obs(&env, n, &env_device))?;
            let reward_t = wedge::collect_result(wedge::step_reward(&step, n, &env_device))?
                .mul_scalar(config.reward_scale);
            // The `done` mask flags the terminal step and the autoreset step after it (see
            // `transition_done`). Sound HERE (unlike the continuous body) because the resident
            // CartPole has no step cap: its `terminated` is a genuine physics-failure terminal,
            // never a truncation.
            let terminated_t =
                wedge::collect_result(wedge::step_terminated(&step, n, &env_device))?.float();
            if action_measurements.is_some() {
                pending_actions.push(action_t.clone().reshape([n]));
                pending_first_handles.push(wedge::collect_result(wedge::step_first_handle(&step))?);
            }
            let first_t = wedge::collect_result(wedge::step_first(&step, n, &env_device))?.float();
            replay.push(
                obs_t,
                action_t.reshape([n]),
                reward_t,
                next_obs_t.clone(),
                wedge::transition_done(terminated_t, first_t),
            );
            obs_t = next_obs_t;
        }
        if let Some(measurements) = action_measurements.as_mut()
            && pending_actions.len() >= wedge::MEASURED_READ_STEPS
        {
            wedge::collect_result(
                wedge::record_pending_discrete_actions(
                    "SAC",
                    measurements,
                    &env_device,
                    mem::take(&mut pending_actions),
                    mem::take(&mut pending_first_handles),
                    n,
                    Env::N_ACTIONS,
                )
                .await,
            )?;
        }

        // ---- Update: SAC discrete exact-expectation, FIXED minibatch (cost independent of N) ----
        // Learning starts once the steps collected so far, this iteration's included, reach
        // `warmup_steps`, as the CPU learner counts them (`total_steps` after collection).
        if replay.filled() >= config.batch_size && (iteration + 1) * n >= config.warmup_steps {
            let b = config.batch_size;
            for _ in 0..config.updates_per_iter {
                // INSIDE the loop: `log_alpha` is stepped by every update below, and the CPU
                // `SacLearner::update` re-reads `exp(log_alpha)` per gradient step — hoisting it would feed
                // updates 2.. of an iteration a temperature that is `updates_per_iter - 1` steps stale.
                let alpha = log_alpha.exp();
                let idx: Vec<i32> = (0..b)
                    .map(|_| rng.random_range(0..replay.filled()) as i32)
                    .collect();
                let idx_t = Tensor::<1, Int>::from_ints(idx.as_slice(), &dev);
                let (obs_c, action_c, reward_c, next_obs_c, done_c) = replay.sample(idx_t);

                let obs = Tensor::<2>::from_inner(obs_c);
                let action = Tensor::<1, Int>::from_inner(action_c).reshape([b, 1]);
                let next_obs = Tensor::<2>::from_inner(next_obs_c);
                let reward = Tensor::<1>::from_inner(reward_c);
                let done = Tensor::<1>::from_inner(done_c);

                // Critic: soft twin-Q target over the exact action expectation (q_target is outside
                // the optimiser params; the shared loss detaches the target to seal the graph).
                let critic_loss = objectives::sac_discrete_critic_loss(
                    &q,
                    &q_target,
                    &actor,
                    DiscreteSacCriticInputs {
                        observations: obs.clone(),
                        actions: action,
                        rewards: reward,
                        next_observations: next_obs,
                        done,
                        alpha,
                        gamma: config.gamma,
                    },
                );
                let grads = GradientsParams::from_grads(critic_loss.backward(), &q);
                q = q_optim.step(config.learning_rate, q, grads);

                // Actor (exact expectation) + temperature toward `target_entropy` (mean_logp = -H).
                // `mean_logp` is AWAITED after the actor step is queued: on native these are the
                // exact bytes the shared sync `sac_discrete_actor_loss` reads, so the temperature
                // evolves identically.
                let objectives::SacActorLoss {
                    loss: actor_loss,
                    mean_log_prob: mean_logp,
                } = objectives::sac_discrete_actor_loss_lazy(&q, &actor, obs, alpha);
                let grads = GradientsParams::from_grads(actor_loss.backward(), &actor);
                actor = actor_optim.step(config.learning_rate, actor, grads);
                let mean_logp = mean_logp
                    .into_data_async()
                    .await
                    .map_err(|error| {
                        ERRORS.backend(mode, "discrete SAC log-prob export failed", error)
                    })
                    .map_err(wedge::update_error)?
                    .try_to_vec::<f32>()
                    .map_err(|error| {
                        ERRORS.component_with(mode, "log-prob data conversion failed", error)
                    })
                    .map_err(wedge::update_error)?
                    .first()
                    .copied()
                    .ok_or_else(|| ERRORS.component(mode, "discrete SAC log-prob is empty"))
                    .map_err(wedge::update_error)?;
                log_alpha =
                    (log_alpha + config.alpha_lr * (mean_logp + target_entropy)).clamp(-10.0, 2.0);

                // Polyak target (soft_update's τ is RETENTION → `1 - tau`).
                q_target = q_target.soft_update(&q, 1.0 - config.tau);
            }
        }

        // Kept alongside the push so the tick below can report THIS iteration's eval without
        // re-deriving which iterations evaluated (as `round_loop::run_rounds` does for rounds).
        let mut evaluated = None;
        if wedge::eval_due(config.eval_every, iteration, config.iterations) {
            let point = exec::greedy_mean_return::<Env>(
                &actor.valid(),
                n.min(RESIDENT_EVAL_LANES),
                SAC_DISCRETE_EVAL_STEPS,
                eval_seed,
                ERRORS,
                mode,
            )
            .await
            .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            evaluated = Some(point);
            eval_curve.push(point);
            // Intervals close on the curve's own cadence, so each event lands at an
            // iteration `wedge_outcome` stamps with a `resident.update` event.
            if let Some(measurements) = action_measurements.as_mut() {
                wedge::collect_result(
                    wedge::record_pending_discrete_actions(
                        "SAC",
                        measurements,
                        &env_device,
                        mem::take(&mut pending_actions),
                        mem::take(&mut pending_first_handles),
                        n,
                        Env::N_ACTIONS,
                    )
                    .await,
                )?;
                hooks.close_measurement_interval(measurements, iteration as u64)?;
            }
            // Overlay snapshot (browser adapter only, fired on the SAME cadence the curve is
            // pushed): async-read the collection env's current packed obs and hand the first M lanes
            // ([M, Env::OBS_DIM] row-major) to the callback for the swarm. An EXTRA read that samples
            // no RNG and feeds no training, so the curve stays bit-for-bit identical. The native
            // adapter attaches no callback, so none of this runs there.
            if let Some(on_iteration) = hooks.on_iteration.as_mut() {
                let snapshot = exec::overlay_snapshot(
                    exec::resident_discrete_obs(&env, n, &env_device)?,
                    ERRORS,
                    mode,
                )
                .await?;
                on_iteration(iteration, point, &snapshot);
            }
            hooks.publish_measurement()?;
        }
        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe partial
        // curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and how a run
        // killed mid-training still leaves the iterations it finished. No-op when nobody observes.
        // Native only: the browser adapter never ticks (its host is the UI callback above).
        if hooks.tick {
            progress::resident_tick(iteration as u64, evaluated)?;
        }
        if hooks.should_stop.is_some_and(|should_stop| should_stop()) {
            break;
        }
    }

    // An early stop leaves no family event for a trailing interval, so its pending steps
    // are dropped rather than read; the lanes are flushed so the slot is returned closed.
    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..n {
            wedge::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let mut saved = wedge::save_full_state(actor, &actor_optim, ckpt_dir)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    saved.extend(
        save_critic_state(q, &q_optim, &q_target, log_alpha, ckpt_dir)
            .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?,
    );
    *measurement_slot = action_measurements;
    Ok(ResidentRun {
        curve: eval_curve,
        checkpoints: saved,
    })
}

/// Refuse a measured run that could never close an interval, then flush the slot's lanes.
pub(super) fn arm_sac_measurement(
    measurements: &mut Option<ActionMeasurements>,
    config: &SacConfig,
    num_envs: usize,
    mode: ExecMode,
) -> crate::Result<()> {
    let Some(measurements) = measurements.as_mut() else {
        return Ok(());
    };
    if config.eval_every == 0 {
        // Intervals close on evaluation points; with none, every measured decision would be lost.
        return Err(ERRORS.component(mode, "action measurement requires a nonzero eval_every"));
    }
    for lane in 0..num_envs {
        wedge::collect_result(measurements.flush_lane(lane))?;
    }
    Ok(())
}

/// Async, wasm-safe SAC-resident (discrete) training for the browser: uses the same
/// `sac_resident_body` [`train_sac_resident`] blocks on, with the UI hooks attached.
///
/// Its greedy-eval curve comes from `exec::greedy_mean_return` (awaited, batched reads) and the
/// collection env resets device-only — collection uses device RNG via `Tensor::random`; the only
/// host RNG is the replay-index draw, whose order is unchanged. The update awaits `mean_logp` for
/// `log_alpha`. `on_iteration(iter, eval_return, obs_snapshot)` fires once per eval point (the SAME
/// cadence the native adapter pushes its curve) with a `[M, OBS_DIM]` (`M = n.min(64)`, row-major)
/// swarm snapshot of the collection env; stops early if `should_stop()`. No checkpoint IO. On
/// native the shared body's awaited reads resolve on the same wgpu device the blocking adapter
/// uses, so the returned curve equals `train_sac_resident(&config, num_envs)` — see the parity test
/// in this module's `tests`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if the resident
/// environment cannot be built or a collection, update or evaluation step fails.
pub async fn train_sac_resident_browser(
    config: &SacConfig,
    num_envs: usize,
    ready: &crate::WebGpuReady, // proof the wgpu device was init'd async
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds the process-wide runtime lease — see [`train_sac_resident`]. It is
    // held across the await (the admitted seam below stays the lease-free entry the GPU browser
    // calls under its own externally-held lease).
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_sac_resident_browser_admitted(
            config,
            num_envs,
            ready,
            on_iteration,
            should_stop,
            None,
        )
        .await,
    )
    .into_result()
}

/// API policy: `unstable` hidden seam for the lease-holding GPU-browser backend
/// (`hatch:resident-browser-admitted` in `docs/api_policy.md`) — change or remove only in
/// lockstep with the detached `oniro_web_gpu` workspace.
#[doc(hidden)]
pub async fn train_sac_resident_browser_admitted<'a>(
    config: &SacConfig,
    num_envs: usize,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // The browser ADAPTER over the ONE shared discrete body — hooks on, no filesystem, no
    // orchestrator tick, the same CartPole cell the roster admits.
    let mut action_measurements = if measurement_callback.is_some() {
        Some(ActionMeasurements::try_new(num_envs, None)?)
    } else {
        None
    };
    let hooks = IterationHooks {
        on_iteration: Some(&mut on_iteration),
        should_stop: Some(&should_stop),
        tick: false,
        measurement_events: None,
        measurement_callback,
        pending_measurement: None,
    };
    let ResidentRun { curve, .. } = sac_resident_body::<WgpuResidentCartPole>(
        config,
        num_envs,
        None,
        None,
        ExecMode::Browser,
        hooks,
        &mut action_measurements,
    )
    .await?;
    Ok(curve)
}

/// Load a resident SAC checkpoint (`policy.safetensors`, the actor `PolicyNet`) and run a greedy
/// rollout on the resident CartPole, returning the completed-episode returns. `config` must match.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `eval_steps` fails validation, an error if the checkpoint at
/// `ckpt_path` cannot be loaded into the configured network shape, and an error if the resident
/// environment cannot be built or the greedy rollout fails.
pub fn eval_sac_resident(
    config: &SacConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_sac_resident_admitted(config, ckpt_path, eval_steps, None)
    })
}

pub(crate) fn eval_sac_resident_admitted(
    config: &SacConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    // Dispatch through the ONE typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.sac_eval)(
        config,
        ckpt_path,
        eval_steps,
        measurement_events,
    )
}

/// [`eval_sac_resident_admitted`] generalized over the typed discrete env surface — the `sac_eval`
/// entry each typed env-table row monomorphizes. The actor `PolicyNet` is sized from the ENV TYPE's
/// validated metadata, so a checkpoint trained on one shape fails loudly against another instead of
/// silently loading.
pub(crate) fn eval_sac_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &SacConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    validate_sac_discrete_eval_config::<Env>(config, eval_steps)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let mut actor = PolicyNet::new(Env::OBS_DIM, config.hidden, Env::N_ACTIONS, &dev);
    toolkit::load_module::<_>(&mut actor, ckpt_path)?;
    exec::greedy_episode_returns_on::<Env>(
        &actor.valid(),
        RESIDENT_EVAL_LANES,
        eval_steps,
        eval_seed,
        measurement_events,
    )
}
