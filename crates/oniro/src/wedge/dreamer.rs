//! GPU-resident discrete DreamerV3 collection and learning.
//!
//! It reuses the CPU tier's RSSM
//! ([`Rssm`], [`crate::world_model`]) loss ([`rssm::run_sequence_async`]) and actor-critic loss
//! ([`world_model::behaviour_losses_async`]), including their ops and RNG draws; awaited GPU
//! reads make the shared implementation browser-safe. CPU differences are collection and
//! imagination roots:
//!
//! - Collection is recurrent and on-device: each lane carries `h [num_envs, hidden]` across
//!   `rollout_steps`, resetting on `first==1`; actions use Gumbel-max. No per-step host round-trip.
//! - WM updates sample ring windows that may cross autoresets and build the `[b, window]`
//!   alive-prefix mask from `first`/`terminated` on-device, rather than from CPU `EpisodeData`;
//!   this mirrors [`super::tdmpc2`].
//! - Each imagination root starts from one observation and zero recurrent state by default.
//!   With `imag_root_prefix > 0` and enough history, it replays one ring lane and resets on `first`.
//!
//! CPU coefficients and learning rules remain: KL balance/scale/free-bits, overshoot and
//! continuation scales, λ-returns, EMA critic τ and entropy schedule. Every resident latent
//! (collection, root/prefix replay and greedy evaluation) uses `soft_latent_unimix` with the
//! configured RSSM `unimix`; the TOML mapping is in `wedge_algo::dreamer_resident_config`. At the
//! shipped `unimix = 0`, this mixer short-circuits verbatim. Configurations with
//! `[world_model.rssm] reward_bins >= 2` are refused by name in
//! [`validation::validate_resident_config`]: the shared discrete loss expects one scalar reward
//! column, not a `[batch, bins]` two-hot head.
//!
//! [`dreamer_resident_body`] is generic over [`super::exec::ResidentDiscreteExt`], sizing RSSM,
//! actor and ring from validated env metadata. [`DeviceRing`] holds replay windows.
//! [`wm_update`] trains the world model; [`sample_start_states_device`] and
//! [`greedy_recurrent_returns_on`] supply imagination roots and greedy evaluation. Native blocking
//! adapters [`run_dreamer_resident_admitted_on`] and [`eval_dreamer_resident_admitted_on`] use
//! cubecl `block_on`; browser training shares the async body and adds UI hooks. Dispatch uses
//! [`super::exec`]. The family owns a column pair and checkpoint eval because its artifact combines
//! RSSM, actor and critic and evaluation carries GRU state.

use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Distribution, Int, Tensor};
use cubecl::server::Handle;
use rand::rngs::StdRng;
use std::path::Path;

use crate::toolkit::backend::{self, Device};
use crate::toolkit::nets::{Actor, Critic};
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::{self, checkpoint, distributions, rssm};
use crate::wedge_algo::RESIDENT_EVAL_LANES;
use crate::world_model::DreamerConfig;

use gymnasium::envs::WgpuResidentCartPole;

use super::exec::{
    EpisodeColumnRequest, EpisodeColumns, ExecMode, IterationHooks, RESIDENT_DISCRETE_ENV,
    ResidentDiscreteExt, ResidentErrors,
};
use super::{DeviceRing, ResidentEvalControls, WindowBatch, exec};
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::progress;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::{wedge, wedge_algo, world_model};
use cubecl::future;
use std::mem;
pub(super) use validation::ResidentValidationMode;
// By name: the child `validation` module shadows `crate::validation` here.
use crate::validation::{evaluation_reset_seed, wrapping_seed};
use crate::wedge::ResidentRun;

/// One-hot encode integer actions without Burn's host-validating `Tensor::one_hot` path.
///
/// Burn 0.22 implements that convenience API with synchronous `into_scalar` and `to_data`
/// reads, which panic on WASM. Resident actions have already passed the environment's checked
/// admission boundary, so an on-device equality against the class axis preserves the encoding
/// while keeping browser execution asynchronous.
#[must_use]
fn device_one_hot(
    actions: Tensor<1, Int>,
    rows: usize,
    classes: usize,
    device: &Device,
) -> Tensor<2> {
    let class_axis = Tensor::<1, Int>::arange(
        0..i64::try_from(classes).expect("class axis fits backend arange"),
        device,
    )
    .reshape([1, classes]);
    actions.reshape([rows, 1]).equal(class_axis).float()
}

const ERRORS: ResidentErrors = ResidentErrors::new("Dreamer");

pub(super) fn validate_imagined_return(imagined: f32) -> crate::Result<()> {
    if imagined.is_finite() {
        Ok(())
    } else {
        Err(world_model::non_finite_imagined_return_error())
    }
}

pub(super) fn validate_behaviour_objectives(values: &[f32]) -> crate::Result<()> {
    let &[actor, critic] = values else {
        return Err(crate::OniroError::Component(
            "resident Dreamer actor/critic objective tensor had an unexpected shape".to_string(),
        ));
    };
    if !actor.is_finite() {
        return Err(crate::OniroError::Component(
            "Dreamer actor objective is non-finite; actor/critic optimisation was aborted before the optimizer step"
                .to_string(),
        ));
    }
    if !critic.is_finite() {
        return Err(crate::OniroError::Component(
            "Dreamer critic objective is non-finite; actor/critic optimisation was aborted before the optimizer step"
                .to_string(),
        ));
    }
    Ok(())
}

/// Hyper-parameters for [`train_dreamer_resident`].
///
/// The RSSM / imagination knobs mirror the CPU stabilized defaults (`critic_ema_tau 0.98`,
/// `imag_horizon 5`, `imag_batch 64`, `actor_lr` / `critic_lr 4e-4`, `lambda 0.95`, `kl_scale 0.2`,
/// `kl_balance 0.8`, `free_bits 0.1`, RSSM hidden 128 / groups 8 / classes 8 / feature 128,
/// overshoot / continue scale 1.0, entropy 1e-2); the resident-collector shape (parallel envs, a
/// device ring, prefill / rollout / WM / AC step schedules) mirrors
/// [`super::TdMpc2ResidentConfig`].
#[derive(Debug, Clone)]
pub struct DreamerResidentConfig {
    /// Training iterations (collect + fixed WM/AC updates per iteration).
    pub iterations: usize,
    /// Parallel resident-collection lanes.
    pub num_envs: usize,
    /// On-device steps collected into the ring per iteration.
    pub rollout_steps: usize,
    /// Random-action steps collected before ANY update (off-policy prefill).
    pub prefill_steps: usize,
    /// World-model gradient steps per iteration (post-prefill).
    pub wm_steps_per_round: usize,
    /// Actor-critic imagination updates per iteration (post-prefill).
    pub ac_steps_per_round: usize,
    /// Window-minibatch size for BOTH the WM window sample and the imagination start-state batch.
    pub batch_size: usize,
    /// WM training-window length `window`: `run_sequence` rolls the RSSM this many steps.
    pub window: usize,
    /// Posterior warmup steps before the open-loop overshoot pass inside `run_sequence`.
    pub warmup: usize,
    /// Replay ring capacity in transitions (floored to a multiple of `num_envs`).
    pub replay_cap: usize,
    /// World-model Adam learning rate over the combined 5-term RSSM loss.
    pub wm_lr: f64,
    /// RSSM architecture + KL (hidden, groups, classes, feature, `free_bits`, `kl_balance`, `kl_scale`).
    /// `obs_dim` / `n_actions` are overwritten from the resident env TYPE's own validated shape
    /// metadata at construction (see `resident_rssm`), not from a CartPole constant.
    pub rssm: RssmConfig,
    /// Weight on the free-running overshoot (open-loop) term of the WM loss.
    pub overshoot_scale: f64,
    /// Weight on the continuation (termination) BCE term of the WM loss.
    pub continue_scale: f64,
    /// Actor + critic + imagination hyper-params (lr, γ, λ, horizon, batch, EMA τ, entropy, the
    /// stabilization toggles) — the SAME [`DreamerConfig`] the CPU `behaviour_losses` consumes.
    pub dreamer: DreamerConfig,
    /// Greedy-eval cadence in iterations: evaluates after iteration 0, every later iteration whose
    /// zero-based index is a multiple of this value, and the last iteration; zero disables
    /// evaluation. The returned curve holds one point per evaluation.
    pub eval_every: usize,
    /// Greedy-eval horizon in steps; a never-terminating (solved) lane reads this as its length.
    pub eval_steps: usize,
    /// RNG seed.
    pub seed: u64,
    /// Run the WM + AC updates (`true`). `false` collects only (fixed weights) — a diagnostic knob
    /// to isolate the collection cost, mirroring [`super::TdMpc2ResidentConfig::update`].
    pub update: bool,
}

impl Default for DreamerResidentConfig {
    fn default() -> Self {
        // The CPU stabilized defaults for the imagination AC (critic_ema_tau 0.98, imag_horizon 5,
        // imag_batch 64, actor/critic lr 4e-4, lambda 0.95, entropy 1e-2, EMA critic ON) come
        // straight from `DreamerConfig::default()`; only imag_batch is pinned to `batch_size`.
        let dreamer = DreamerConfig::default();
        Self {
            iterations: 300,
            num_envs: 128,
            rollout_steps: 16,
            prefill_steps: 4000,
            wm_steps_per_round: 8,
            ac_steps_per_round: 8,
            batch_size: 64,
            window: 20,
            warmup: 5,
            replay_cap: 128 * 512,
            wm_lr: 3e-4,
            rssm: RssmConfig::default(),
            overshoot_scale: 1.0,
            continue_scale: 1.0,
            dreamer,
            eval_every: 10,
            eval_steps: 512,
            seed: 0,
            update: true,
        }
    }
}

/// The three optimised nets, checkpointed as ONE `policy.safetensors` (the primary inference
/// artefact `eval` reloads: eval needs the RSSM encoder/posterior/GRU to carry the recurrent state
/// AND the actor for the greedy action; the critic rides along for a full-state resume). Each net
/// keeps its OWN Adam optimiser (world-model / actor / critic), mirroring the CPU `Dreamer`.
#[derive(Module, Debug)]
struct DreamerNets {
    rssm: Rssm,
    actor: Actor,
    critic: Critic,
}

type WorldModelOptimizer = ModuleOptimizer;
type ActorOptim = ModuleOptimizer;
type CriticOptim = ModuleOptimizer;

/// Build the RSSM config for the resident env TYPE's shape from the collector config: the
/// widths come from the env's own validated metadata, not from module-level CartPole constants.
///
/// This is also where the shape REACHES the helpers that take an `RssmConfig` rather than an `Env`
/// — [`wm_update`] and [`root_from_window`] read `obs_dim`/`n_actions` off the record built here,
/// exactly as `run_sequence` itself does, so those two are shape-generic without a second type
/// parameter and the numbers are the env's by construction.
#[must_use]
fn resident_rssm<Env: ResidentDiscreteExt>(config: &DreamerResidentConfig) -> RssmConfig {
    let mut rssm = config.rssm.clone();
    rssm.obs_dim = Env::OBS_DIM;
    rssm.n_actions = Env::N_ACTIONS;
    // Keep the imagination AC's KL scale in step with the WM loss (both read the RssmConfig).
    rssm.pixel = None; // a resident DISCRETE state env is flat vector obs
    rssm
}

/// Assemble the `DreamerConfig` the CPU `behaviour_losses` consumes, with the RSSM dims and the
/// resident collector's imagination batch overriding the embedded defaults.
#[must_use]
fn resident_dreamer_config(config: &DreamerResidentConfig, rssm: &RssmConfig) -> DreamerConfig {
    let mut dc = config.dreamer.clone();
    dc.imag_batch = config.batch_size;
    dc.world_model.rssm = rssm.clone();
    // The resident imagination path uses per-batch advantage z-normalisation and a SCALAR critic:
    // the DreamerV3 return-spread EMA (`adv_return_ema`) is not persisted across AC steps here, and
    // the two-hot categorical value head (`value_bins >= 2`) is not built (the imagination passes a
    // `None` two-hot codec + a 1-output critic). FORCE both to their resident-supported values so a
    // plumbed-but-unsupported `[dreamer]` toggle can never silently diverge from behaviour rather
    // than merely being commented as off. The swept stabilized defaults have both off anyway, so
    // the validated default solve is unaffected; honouring these two DreamerV3 knobs on the
    // resident path (persist the return EMA; build a sized two-hot critic) is a noted future
    // enhancement.
    dc.adv_return_ema = false;
    dc.value_bins = 0;
    // The resident A/B fixtures pin the unweighted imagined losses, so the resident trainers keep
    // them; the CPU faces weight by predicted continuation (DreamerV3).
    dc.continuation_weighted = false;
    dc
}

/// Train DreamerV3-style on the GPU-resident CartPole collector and return the periodic greedy
/// recurrent-eval curve (mean episode length).
///
/// Observations stay device-resident during collection and the world-model gradient update.
/// Imagination runs on the same autodiff backend.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment
/// cannot be built or a collection, update or evaluation step fails.
pub fn train_dreamer_resident(config: &DreamerResidentConfig) -> crate::Result<Vec<f32>> {
    // The private runtime context guards every direct entry of this family — one guard refuses a
    // second run with `Busy` before validation and every device touch, and it owns the family
    // config's seed at this boundary; the terminal result maps through the shared typed outcome
    // losslessly. Mirrors [`super::dqn::train_dqn_resident`].
    RuntimeContext::admit_family_training(config.seed, || {
        train_dreamer_resident_admitted(config, config.num_envs)
    })
}

pub(crate) fn train_dreamer_resident_admitted(
    config: &DreamerResidentConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    Ok(run_dreamer_resident_admitted(config, num_envs, None, None, None)?.curve)
}

/// [`train_dreamer_resident`] with optional checkpointing.
///
/// Saves the RSSM + actor + critic (`policy.safetensors`, what `eval` reloads) + the three Adam
/// optimiser moment records + the EMA target critic (`target_critic.safetensors`); `resume`
/// warm-starts all three nets and restores the target (a checkpoint without it, written before
/// targets were persisted, starts the target from the reloaded live critic).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, an error if `ckpt_dir` cannot be opened for
/// writing or the `resume` state cannot be loaded, and an error if the resident environment
/// cannot be built, a collection, update or evaluation step fails, or the checkpoint cannot be
/// saved.
pub fn run_dreamer_resident(
    config: &DreamerResidentConfig,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context manages lease acquisition — see [`train_dreamer_resident`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validation::validate_resident_config::<WgpuResidentCartPole>(
        config,
        config.num_envs,
        config.eval_steps,
    )?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_dreamer_resident_admitted(
        config,
        config.num_envs,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

pub(crate) fn run_dreamer_resident_admitted(
    config: &DreamerResidentConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // Dispatch through the ONE typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.dreamer_run)(
        config,
        num_envs,
        ckpt_dir,
        resume,
        measurement_events,
    )
}

/// The native blocking adapter over the shared body, and the `dreamer_run` entry each typed
/// env-table row monomorphizes. `cubecl::future::block_on` is the same executor cubecl's own
/// synchronous GPU reads are built from (`read_sync` IS `block_on(read_async)`).
pub(crate) fn run_dreamer_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &DreamerResidentConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // A `Some` sink arms the measurement slot and receives one `action.smoothness` event
    // per evaluation point; `None` is the unmeasured path.
    let mut measurement_slot = match measurement_events {
        Some(_) => Some(ActionMeasurements::try_new(num_envs, None)?),
        None => None,
    };
    future::block_on(dreamer_resident_body::<Env>(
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

/// The async implementation body behind every resident DISCRETE Dreamer cell. The adapters around
/// it differ only in the [`IterationHooks`] they attach, the checkpoint IO they request, and the
/// [`ExecMode`] surface label. Wasm-safe by construction: every GPU→host read is `.await`ed
/// (synchronous reads panic on wasm), and on native those awaited reads resolve on the same wgpu
/// device through `read_async`.
///
/// The collection rollout and the imagination actor-critic read nothing to host that was not
/// already awaited (device RNG via `Tensor::random` and the on-device Gumbel-max draw; the host RNG
/// is the WM window sample, `run_sequence`'s draws and the imagination start-state sample), so the
/// reads this body performs are the periodic greedy RECURRENT eval
/// ([`greedy_recurrent_returns_on`], which batches its `2·steps` per-step scalar reads into one
/// `read_async` round-trip), `behaviour_losses_async`'s one packed trace read, and the browser
/// overlay snapshot. The world-model loss is not read at all: [`wm_update`] simply never performs
/// that read.
///
/// What each adapter preserves:
///   * native ([`run_dreamer_resident_admitted_on`]): warm-start `resume` of all three nets and
///     their three Adam moment records, the end-of-run checkpoint via [`save_dreamer_state`], and
///     the run orchestrator's per-iteration `resident_tick` seam (`hooks.tick`) — the crash-safe
///     partial curve + clean Ctrl-C abort boundary, carrying THIS iteration's eval point when one
///     was produced. No callback, so the browser's extra snapshot read never runs.
///   * browser ([`train_dreamer_resident_browser_admitted`]): the `on_iteration` UI callback with
///     its post-eval `[M, Env::OBS_DIM]` obs snapshot (an EXTRA read that neither samples RNG nor
///     feeds training), fired on the SAME cadence the curve is pushed; the cooperative
///     `should_stop` early break; and NO filesystem traffic (`ckpt_dir`/`resume` stay `None`, so
///     [`save_dreamer_state`] writes nothing and returns an empty name list).
#[expect(
    clippy::too_many_lines,
    reason = "runs resident dreamer model updates, imagination, and evaluation"
)]
async fn dreamer_resident_body<Env: ResidentDiscreteExt>(
    config: &DreamerResidentConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    mode: ExecMode,
    mut hooks: IterationHooks<'_, '_>,
    measurement_slot: &mut Option<ActionMeasurements>,
) -> crate::Result<ResidentRun> {
    use rand::SeedableRng;
    let mut action_measurements = measurement_slot.take();
    // Validate BEFORE any device work, so a rejected config never has to bring a GPU adapter up
    // first (and the error path stays exercisable without one).
    let cap = validation::validate_resident_config::<Env>(config, num_envs, config.eval_steps)?;
    // Training only: evaluation never samples replay windows.
    wedge_algo::validate_resident_window_capacity(
        "dreamer",
        cap,
        num_envs,
        "window",
        config.window,
        config.update,
    )?;
    let env_seed = wrapping_seed(config.seed, 1)?;
    let eval_seed = evaluation_reset_seed(config.seed);
    if let Some(measurements) = action_measurements.as_mut() {
        if config.eval_every == 0 {
            // Intervals close on evaluation points; with none, every measured decision would be lost.
            return Err(ERRORS.component(mode, "action measurement requires a nonzero eval_every"));
        }
        for lane in 0..num_envs {
            super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let dev = backend::device();
    dev.seed(config.seed);
    let n = num_envs;
    let mut rng = StdRng::seed_from_u64(config.seed);

    let rssm_config = resident_rssm::<Env>(config);
    let dreamer_config = resident_dreamer_config(config, &rssm_config);
    let latent = rssm_config.latent_dim();
    let hidden = rssm_config.hidden;
    let state_dim = hidden + latent;

    // The three optimised nets (init order rssm → actor → critic, each drawing the seeded global
    // init RNG), each under its OWN Adam — a faithful device mirror of the CPU `Dreamer`. The
    // actor's logit width is the ENV TYPE's action count, not a module constant.
    let mut rssm = Rssm::new(&rssm_config, &dev);
    let mut actor = Actor::new(state_dim, hidden, Env::N_ACTIONS, &dev);
    let mut critic = Critic::new(state_dim, hidden, 1, &dev);
    let mut wm_optim: WorldModelOptimizer = AdamConfig::new().init();
    let mut actor_optim: ActorOptim = AdamConfig::new().init();
    let mut critic_optim: CriticOptim = AdamConfig::new().init();

    if let Some(dir) = resume {
        // Warm-resume all three nets from the combined `policy.safetensors` + optimiser moments.
        let ck = dir.join("checkpoints");
        let mut nets = DreamerNets {
            rssm,
            actor,
            critic,
        };
        toolkit::load_module::<_>(&mut nets, &ck.join("policy.safetensors"))?;
        nets = checkpoint::load_module_record(nets, &ck.join("policy_state"))?;
        rssm = nets.rssm;
        actor = nets.actor;
        critic = nets.critic;
        wm_optim = wm_optim.load_record(checkpoint::load_record(&ck.join("wm_optim"))?);
        actor_optim = actor_optim.load_record(checkpoint::load_record(&ck.join("actor_optim"))?);
        critic_optim = critic_optim.load_record(checkpoint::load_record(&ck.join("critic_optim"))?);
    }
    // Force the critic's lazy init NOW (throwaway forward), then clone — so the EMA target critic
    // is a true VALUE copy of the live critic (proper target-network init), matching the CPU path.
    let _ = critic.raw(Tensor::<2>::zeros([1, state_dim], &dev));
    let mut target_critic: Critic = super::checkpoint::resume_ema_target(
        &critic,
        resume.map(|dir| dir.join("checkpoints")).as_deref(),
        "target_critic.safetensors",
    )?;

    // The replay is sized from the ENV TYPE's own observation width, not the module const.
    let mut replay = DeviceRing::with_obs_dim(cap, n, Env::OBS_DIM, &dev);
    let mut env = Env::build(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    // Device-only reset (no host read, so the browser runs it too); a provider failure stops the
    // run here.
    exec::reset_discrete_env(&mut env)?;
    // The LOCAL recurrent state carried across the on-device rollout (reset per-lane on
    // `first==1`).
    let mut h = Tensor::<2>::zeros([n, hidden], &dev);
    let mut eval_curve = Vec::new();

    for iteration in 0..config.iterations {
        let collected_before = iteration * n * config.rollout_steps;
        // The POLICY steps' sampled actions and first-flag handles, kept only while measuring.
        // Random prefill actions are not the agent's decisions, so they stay unmeasured exactly
        // as on the CPU agent (whose tap is armed after its random prefill).
        let mut measured_actions = Vec::new();
        let mut measured_first_handles = Vec::new();
        // ---- Collect `rollout_steps` on-device: RECURRENT actor rollout → ring (zero host sync)
        // --
        {
            let rssm_valid = rssm.valid();
            let actor_valid = actor.valid();
            for step_i in 0..config.rollout_steps {
                let steps_done = collected_before + step_i * n;
                let prefill = steps_done < config.prefill_steps;

                let obs_t =
                    super::collect_result(exec::resident_discrete_obs(&env, n, &env_device))?;
                // Encode → posterior(cat(h, feature)) → soft latent z, mixed with `unimix` — the
                // SAME mixer `run_sequence` fits the world model on and the CPU `act_batch`
                // collects with, so this tier cannot be trained on one latent distribution and act
                // on another. `unimix = 0` (the shipped default) short-circuits to plain softmax
                // VERBATIM, so the resident curves are unchanged.
                let feature = rssm_valid.encoder.forward(obs_t.clone());
                let post = rssm_valid
                    .posterior
                    .forward(Tensor::cat(vec![h.clone(), feature], 1))
                    .reshape([n, rssm_config.groups, rssm_config.classes]);
                let z = distributions::soft_latent_unimix(post, rssm_config.unimix); // [n, latent]
                let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
                // Action: prefill → uniform random; else on-device Gumbel-max policy sample.
                let action_t = if prefill {
                    Tensor::<2>::random([n, Env::N_ACTIONS], Distribution::Uniform(0.0, 1.0), &dev)
                        .argmax(1)
                        .reshape([n])
                } else {
                    let logits = super::collect_result(exec::action_scores::<Env>(
                        actor_valid.logits(state),
                        n,
                    ))?;
                    super::gumbel_max_sample(logits, &dev).reshape([n])
                };
                // SAFETY: both branches are an `argmax` over `[n, N_ACTIONS]` (uniform draws or the
                // actor's checked logits plus Gumbel noise), so every action lies in
                // `[0, N_ACTIONS)`; this thread built both `action_t` and `env`.
                let step = super::collect_result(unsafe {
                    exec::step_discrete_in_range(&mut env, &action_t)
                })?;
                let reward_t = super::collect_result(super::step_reward(&step, n, &env_device))?;
                let terminated_t =
                    super::collect_result(super::step_terminated(&step, n, &env_device))?.float();
                if action_measurements.is_some() && !prefill {
                    measured_actions.push(action_t.clone());
                    measured_first_handles
                        .push(super::collect_result(super::step_first_handle(&step))?);
                }
                let first_t =
                    super::collect_result(super::step_first(&step, n, &env_device))?.float();

                // Advance the GRU with (z, one-hot action), then RESET h for lanes that JUST reset
                // (first_next==1 marks a fresh episode start at s2 → its h must be 0). We read the
                // NEXT step's `first` flag (the resident env autoresets on step), so mask AFTER the
                // roll: the lane that terminated at this step is reset to h=0 for the next step.
                let action_oh = device_one_hot(action_t.clone(), n, Env::N_ACTIONS, &dev);
                let gru_in = Tensor::cat(vec![z, action_oh], 1);
                h = rssm_valid.gru.step(gru_in, h);
                // `first_t` comes from this step, so it flags the state AFTER stepping (s2), not
                // obs_t: a lane that just ended has first==1 at s2 → zero its carried h.
                let keep = first_t.clone().neg().add_scalar(1.0).reshape([n, 1]); // 1 unless reset
                h = h.mul(keep);

                replay.push(obs_t, action_t, reward_t, terminated_t, first_t);
            }
        }
        // One stacked action read plus one batched first-flag read per measured iteration
        // (none when off or all-prefill).
        if let Some(measurements) = action_measurements.as_mut() {
            super::collect_result(
                super::record_pending_discrete_actions(
                    "Dreamer",
                    measurements,
                    &env_device,
                    measured_actions,
                    measured_first_handles,
                    n,
                    Env::N_ACTIONS,
                )
                .await,
            )?;
        }

        let prefilled = collected_before + config.rollout_steps * n >= config.prefill_steps;
        let can_update = config.update && prefilled && replay.filled() >= config.batch_size;

        // ---- World-model update: `wm_steps_per_round` masked window losses via run_sequence
        // ------
        if can_update {
            for _ in 0..config.wm_steps_per_round {
                let Some(w) = replay.sample_windows(config.batch_size, config.window, &mut rng)
                else {
                    break;
                };
                let (updated_rssm, updated_optim) = Box::pin(wm_update(
                    rssm,
                    &w,
                    config,
                    &rssm_config,
                    wm_optim,
                    &mut rng,
                    &dev,
                ))
                .await?;
                rssm = updated_rssm;
                wm_optim = updated_optim;
            }
        }

        // ---- Imagination actor-critic: `ac_steps_per_round` × behaviour_losses_async (the awaited
        // twin of the CPU `behaviour_losses`, reused UNCHANGED; its one packed value/reward/
        // continuation/bootstrap read is the same bytes, awaited instead of blocked on). ----
        if can_update {
            for _ in 0..config.ac_steps_per_round {
                let Some((h0, z0)) = sample_start_states_device(
                    &rssm,
                    &rssm_config,
                    &replay,
                    config.batch_size,
                    dreamer_config.imag_root_prefix,
                    &mut rng,
                    &dev,
                ) else {
                    break;
                };
                // Unused: `resident_dreamer_config` forces `adv_return_ema = false`, so
                // `behaviour_losses` takes the per-batch z-norm branch and never reads this.
                let mut range_ema = 1.0f32;
                let (actor_loss, critic_loss, imagined) = world_model::behaviour_losses_async(
                    &rssm,
                    &actor,
                    &critic,
                    &target_critic,
                    None, // scalar critic head (value_bins 0)
                    // The shared CPU imagination loss reads the family's immutable knob record,
                    // built by the `DreamerConfig::hyper` mapper, rather than the public config.
                    &dreamer_config.hyper(),
                    dreamer_config.entropy_coef,
                    &mut range_ema,
                    &rssm_config,
                    h0,
                    z0,
                    &dev,
                )
                .await;
                super::update_result(validate_imagined_return(imagined))?;
                let objective_values = super::update_result(
                    Tensor::cat(vec![actor_loss.clone(), critic_loss.clone()], 0)
                        .into_data_async()
                        .await
                        .map_err(|error| {
                            ERRORS.backend(mode, "objectives tensor read failed", error)
                        })
                        .and_then(|data| {
                            data.try_to_vec::<f32>().map_err(|error| {
                                ERRORS.component_with(mode, "objectives conversion failed", error)
                            })
                        }),
                )?;
                super::update_result(validate_behaviour_objectives(&objective_values))?;
                // Critic step, then actor step (both from the same forward) — the CPU order.
                let grads = GradientsParams::from_grads(critic_loss.backward(), &critic);
                critic = critic_optim.step(dreamer_config.critic_lr, critic, grads);
                let grads = GradientsParams::from_grads(actor_loss.backward(), &actor);
                actor = actor_optim.step(dreamer_config.actor_lr, actor, grads);
                // EMA the target critic toward the freshly-stepped live critic (Polyak, τ).
                target_critic = target_critic.soft_update(&critic, dreamer_config.critic_ema_tau);
            }
        }

        // Kept alongside the push so the tick below can report THIS iteration's eval without
        // re-deriving which iterations evaluated (as `round_loop::run_rounds` does for rounds).
        let mut evaluated = None;
        if super::eval_due(config.eval_every, iteration, config.iterations) {
            let point = super::mean_or_zero(
                &greedy_recurrent_returns_on::<Env>(
                    &rssm.valid(),
                    &actor.valid(),
                    &rssm_config,
                    ResidentEvalControls {
                        lanes: n.min(RESIDENT_EVAL_LANES),
                        steps: config.eval_steps,
                        seed: eval_seed,
                    },
                    mode,
                    None,
                )
                .await
                .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?,
            );
            evaluated = Some(point);
            eval_curve.push(point);
            // Intervals close on the curve's own cadence, so each event lands at an
            // iteration `wedge_outcome` stamps with a `resident.update` event.
            if let Some(measurements) = action_measurements.as_mut() {
                hooks.close_measurement_interval(measurements, iteration as u64)?;
            }
            if let Some(on_iteration) = hooks.on_iteration.as_mut() {
                // Overlay snapshot (browser adapter only, fired on the SAME cadence the curve is
                // pushed): async-read the collection env's current packed obs and hand the first M
                // lanes ([M, Env::OBS_DIM] row-major) to the callback for the swarm. An EXTRA read
                // that samples no RNG and feeds no training, so the curve stays bit-for-bit
                // identical. The native adapter attaches no callback, so none of this runs there.
                let snapshot = exec::overlay_snapshot(
                    exec::resident_discrete_obs(&env, n, &env_device)?,
                    ERRORS,
                    mode,
                )
                .await?;
                on_iteration(iteration, point, &snapshot);
            }
        }
        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe
        // partial curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and
        // how a run killed mid-training still leaves the iterations it finished. No-op when nobody
        // observes. Native only: the browser adapter never ticks (its host is the UI callback
        // above).
        if hooks.tick {
            progress::resident_tick(iteration as u64, evaluated)?;
        }
        hooks.publish_measurement()?;
        if hooks.should_stop.is_some_and(|should_stop| should_stop()) {
            break;
        }
    }

    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..n {
            super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let saved = save_dreamer_state(
        rssm,
        actor,
        critic,
        &wm_optim,
        &actor_optim,
        &critic_optim,
        ckpt_dir,
    )
    .and_then(|mut saved| {
        saved.extend(super::checkpoint::save_ema_target(
            &target_critic,
            "target_critic.safetensors",
            ckpt_dir,
        )?);
        Ok(saved)
    })
    .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    *measurement_slot = action_measurements;
    Ok(ResidentRun {
        curve: eval_curve,
        checkpoints: saved,
    })
}

/// Async, wasm-safe DreamerV3-resident training for the browser: the same `dreamer_resident_body`
/// [`train_dreamer_resident`] blocks on, with the UI hooks attached.
///
/// Its greedy-eval curve comes from `greedy_recurrent_returns_on` (awaited, batched reads), the
/// collection env resets device-only, the world-model window update never reads its loss to host,
/// and the imagination actor-critic awaits `behaviour_losses_async`'s packed trace read — so the
/// whole call graph is free of the synchronous reads that panic on wasm. The host RNG (`rng` for
/// the WM window sample + `run_sequence`'s draws + the imagination start-state sample;
/// `Backend::seed` for the device stream) advances identically on both adapters.
/// `on_iteration(iter, eval_return, obs_snapshot)` fires once per eval point (the SAME cadence the
/// native adapter pushes its curve) with a `[M, Env::OBS_DIM]` (`M = num_envs.min(64)`, row-major)
/// swarm snapshot of the collection env; stops early if `should_stop()`. No checkpoint IO. On
/// native the shared body's awaited reads resolve on the same wgpu device the blocking adapter
/// uses, so the returned curve equals `train_dreamer_resident(&config)` — see the parity test.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment
/// cannot be built or a collection, update or evaluation step fails.
pub async fn train_dreamer_resident_browser(
    config: &DreamerResidentConfig,
    ready: &crate::WebGpuReady, // proof the wgpu device was init'd async
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // The runtime context manages lease acquisition — see [`train_dreamer_resident`]. Held
    // across the await (the admitted seam below stays the lease-free entry the GPU browser
    // calls under its own externally-held lease).
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_dreamer_resident_browser_admitted(config, ready, on_iteration, should_stop, None)
            .await,
    )
    .into_result()
}

/// API policy: `unstable` hidden seam for the lease-holding GPU-browser backend
/// (`hatch:resident-browser-admitted` in `docs/api_policy.md`) — change or remove only in
/// lockstep with the detached `oniro_web_gpu` workspace.
#[doc(hidden)]
pub async fn train_dreamer_resident_browser_admitted<'a>(
    config: &DreamerResidentConfig,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // Browser adapter over the shared body — hooks on, no filesystem, no
    // orchestrator tick, the same CartPole cell the roster admits.
    let mut action_measurements = if measurement_callback.is_some() {
        Some(ActionMeasurements::try_new(config.num_envs, None)?)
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
    let ResidentRun { curve, .. } = Box::pin(dreamer_resident_body::<WgpuResidentCartPole>(
        config,
        config.num_envs,
        None,
        None,
        ExecMode::Browser,
        hooks,
        &mut action_measurements,
    ))
    .await?;
    Ok(curve)
}

/// The world-model window update behind both adapters — a device-side mirror of the
/// CPU `wm_update`, sourcing its masked sequence from the [`DeviceRing`] and calling
/// [`rssm::run_sequence_async`] UNCHANGED. Aligns the window's device tensors to `run_sequence`'s
/// expected `[b, window, ...]` layout: `obs[:, 0..obs_dim]` (drop the extra trailing obs row),
/// one-hot `action`, `reward → [b, window, 1]`, `continue = (1 - terminated) → [b, window, 1]`, and
/// a `[b, window]` alive-prefix mask built on-device from `first`/`terminated` (identical
/// construction to [`super::tdmpc2`]'s mask: 1 until AND including the first boundary — a real
/// terminal or a spurious autoreset start — then 0). The autoreset transition (`first==1`) is
/// masked out, so a window spanning a reset trains only its first, valid episode segment.
///
/// It performs NO host read: the Dreamer curve is the greedy EVAL, never this loss, so the combined
/// loss stays on the device, and [`rssm::run_sequence_async`] (the awaited twin of `run_sequence`,
/// whose internal normalizer reads are awaited) keeps the sequence loss free of synchronous reads,
/// which panic on wasm.
///
/// Shape-generic without a second type parameter: `obs_dim`/`n_actions` come off the `RssmConfig`
/// that [`resident_rssm`] filled from the ENV TYPE's validated metadata, exactly as `run_sequence`
/// itself reads its shapes.
async fn wm_update(
    rssm: Rssm,
    w: &WindowBatch,
    config: &DreamerResidentConfig,
    rssm_config: &RssmConfig,
    optim: WorldModelOptimizer,
    rng: &mut StdRng,
    device: &Device,
) -> crate::Result<(Rssm, WorldModelOptimizer)> {
    let b = w.batch;
    let win = w.w;
    let obs_dim = rssm_config.obs_dim;
    let n_actions = rssm_config.n_actions;
    let mut optim = optim;

    // Bridge the window's Compute tensors into the autodiff Backend.
    let obs_full = Tensor::<3>::from_inner(w.obs.clone()); // [b, win+1, obs_dim]
    let action_i = Tensor::<2, Int>::from_inner(w.action.clone()); // [b, win]
    let reward = Tensor::<2>::from_inner(w.reward.clone()); // [b, win]
    let terminated = Tensor::<2>::from_inner(w.terminated.clone()); // [b, win]
    let first = Tensor::<2>::from_inner(w.first.clone()); // [b, win]

    // Observations aligned to the `win` transition steps (drop the trailing (win+1)-th obs row).
    let obs = obs_full.slice([0..b, 0..win, 0..obs_dim]);
    // One-hot actions → [b, win, n_actions].
    let actions = device_one_hot(action_i.reshape([b * win]), b * win, n_actions, device)
        .reshape([b, win, n_actions]);
    let rewards = reward.reshape([b, win, 1]);
    // continue = 1 - terminated (the survival target the continuation head predicts).
    let continues = terminated
        .clone()
        .neg()
        .add_scalar(1.0)
        .reshape([b, win, 1]);

    // Alive-prefix mask [b, win]: 1 until AND including the first boundary, then 0. A boundary is a
    // real terminal (terminated==1) OR an autoreset start (first==1). The autoreset step ITSELF is
    // masked (it is a spurious cross-episode edge), matching the CPU window semantics.
    let mut alive = super::AlivePrefix::new(b, device);
    let mut mask_cols: Vec<Tensor<2>> = Vec::with_capacity(win);
    for k in 0..win {
        let term_k = terminated.clone().slice([0..b, k..k + 1]);
        let first_k = first.clone().slice([0..b, k..k + 1]);
        // valid[k] = alive[k] * (1 - first[k]) — drop the spurious autoreset transition.
        mask_cols.push(alive.valid(&first_k));
        // Advance alive PAST this step: a boundary here ends the episode.
        alive = alive.advance(term_k, first_k);
    }
    let mask = Tensor::cat(mask_cols, 1); // [b, win]

    let losses = rssm::run_sequence_async(
        &rssm,
        rssm_config,
        &obs,
        &actions,
        &rewards,
        &continues,
        &mask,
        config.warmup.min(win),
        rng,
        device,
    )
    .await?;
    let total = losses.recon
        + losses.reward
        + losses.kl.mul_scalar(rssm_config.kl_scale as f32)
        + losses.open_loop.mul_scalar(config.overshoot_scale as f32)
        + losses
            .continue_loss
            .mul_scalar(config.continue_scale as f32);
    let grads = GradientsParams::from_grads(total.backward(), &rssm);
    let rssm = optim.step(config.wm_lr, rssm, grads);
    Ok((rssm, optim))
}

/// Device analogue of the CPU `sample_start_states`, including replay-prefix roots: sample
/// `batch` lane-consistent ring WINDOWS of `prefix` transitions, replay each one through encoder →
/// posterior → GRU to recover the recurrent state its trailing observation was reached in, and read
/// the root latent from the posterior there. Returned detached (imagination never trains the world
/// model).
///
/// The recovered recursion is the COLLECTOR's, term for term: same `soft_latent_unimix` latent,
/// same GRU input, and the same per-lane reset — `h` is zeroed after any step whose `first` flag
/// is set, exactly as the collection loop's `h.mul(keep)` does, so a window that spans an
/// autoreset resumes from the true `h = 0` of the new episode rather than smearing across the
/// boundary. What it cannot recover is depth BEFORE the window: `h` starts at 0 at the window's
/// first row, so a root is exactly the deployed state only when the window contains that episode's
/// start, and a bounded-depth approximation of it otherwise. This is the same cap the CPU twin
/// carries, with a ring window standing in for a host `EpisodeData` prefix.
///
/// `prefix = 0` — and a ring too short to hold one window, i.e. the first rounds of a cold run —
/// take the zero-depth path (one uniform obs row, `h = 0`). Returns `None` if the ring is empty.
///
/// The root latent takes `config.unimix`, like the CPU twin and like every later imagination step
/// inside the shared `behaviour_losses` — rooting a rollout in a plain softmax while its prior
/// steps are unimixed would hand the heads a start state they were never fit on. Inert at the
/// shipped default `unimix = 0` (the mixer short-circuits verbatim).
fn sample_start_states_device(
    rssm: &Rssm,
    config: &RssmConfig,
    replay: &DeviceRing,
    batch: usize,
    prefix: usize,
    rng: &mut StdRng,
    device: &Device,
) -> Option<(Tensor<2>, Tensor<2>)> {
    if prefix > 0
        && let Some(window) = replay.sample_windows(batch, prefix, rng)
    {
        return Some(root_from_window(rssm, config, &window, device));
    }
    let obs = replay.sample_obs(batch, rng)?; // [batch, OBS_DIM] on Compute
    let obs = Tensor::<2>::from_inner(obs);
    let h0 = Tensor::<2>::zeros([batch, config.hidden], device);
    let feature = rssm.encoder.forward(obs);
    let post = rssm
        .posterior
        .forward(Tensor::cat(vec![h0.clone(), feature], 1))
        .reshape([batch, config.groups, config.classes]);
    Some((
        h0.detach(),
        distributions::soft_latent_unimix(post, config.unimix).detach(),
    ))
}

/// Replay one sampled ring window into the `(h, z)` imagination root at its TRAILING observation
/// row. Split out of [`sample_start_states_device`] so the recursion — which must stay the
/// collector's, boundary reset included — is written down once and testable on its own.
///
/// Shape-generic without a second type parameter, like [`wm_update`]: `obs_dim`/`n_actions` come
/// off the `RssmConfig` that [`resident_rssm`] filled from the ENV TYPE's validated metadata.
#[must_use]
fn root_from_window(
    rssm: &Rssm,
    config: &RssmConfig,
    window: &WindowBatch,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let b = window.batch;
    let win = window.w;
    let obs_dim = config.obs_dim;
    let n_actions = config.n_actions;
    let obs_full = Tensor::<3>::from_inner(window.obs.clone()); // [b, win+1, obs_dim]
    let first = Tensor::<2>::from_inner(window.first.clone()); // [b, win]
    let actions = device_one_hot(
        Tensor::<2, Int>::from_inner(window.action.clone()).reshape([b * win]),
        b * win,
        n_actions,
        device,
    )
    .reshape([b, win, n_actions]);

    let mut h = Tensor::<2>::zeros([b, config.hidden], device);
    for k in 0..win {
        let obs_k = obs_full
            .clone()
            .slice([0..b, k..k + 1, 0..obs_dim])
            .squeeze_dim::<2>(1);
        let action_k = actions
            .clone()
            .slice([0..b, k..k + 1, 0..n_actions])
            .squeeze_dim::<2>(1);
        let feature = rssm.encoder.forward(obs_k);
        let post = rssm
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([b, config.groups, config.classes]);
        let z = distributions::soft_latent_unimix(post, config.unimix);
        h = rssm.gru.step(Tensor::cat(vec![z, action_k], 1), h);
        // The collector's per-lane reset (`h.mul(keep)`), verbatim: `first[k]` marks the row AFTER
        // this step as a fresh episode start, so that lane's carried state must be zero there.
        // Detached each step — the root never trains the world model, and an undetached 19-step
        // replay would build an autodiff tape per actor-critic update for nothing.
        let keep = first.clone().slice([0..b, k..k + 1]).neg().add_scalar(1.0);
        h = h.mul(keep).detach();
    }

    let root_obs = obs_full
        .slice([0..b, win..win + 1, 0..obs_dim])
        .squeeze_dim::<2>(1);
    let feature = rssm.encoder.forward(root_obs);
    let post = rssm
        .posterior
        .forward(Tensor::cat(vec![h.clone(), feature], 1))
        .reshape([b, config.groups, config.classes]);
    (
        h.detach(),
        distributions::soft_latent_unimix(post, config.unimix).detach(),
    )
}

/// The greedy RECURRENT rollout behind resident DISCRETE Dreamer eval, generalized over the
/// typed discrete env surface. On a fresh resident env of type `Env` it carries the GRU state `h`
/// for `steps`, picks the argmax action (no exploration) and resets `h` per-lane on autoreset,
/// returning each COMPLETED episode's return (a never-terminating lane contributes its full
/// window, so a solved policy reads ~`steps`).
///
/// Key characteristics:
///   * the env resets device-only (`try_reset_device`) and steps through the unchecked door,
///     avoiding synchronous host reads that panic on wasm.
///   * the per-lane keep mask is built on-device from the `first` handle (`1 - first`) instead
///     of from a host read, deferring scalar reads into one batched `read_async` round-trip.
///
/// Bridge refusals are typed rather than panicking, so the native surface reports them under
/// [`ExecMode::surface`]'s `native` label instead of aborting the process.
///
/// A `Some` sink measures every lane's greedy action over the whole rollout and pushes exactly
/// one `action.smoothness` event plus the per-episode records aligned with the returned episodes
/// ([`super::finish_resident_eval_measurements`]). The measured path retains the argmax tensors
/// and, every `MEASURED_READ_STEPS` steps (plus a partial tail), reads them and the matching
/// first-flag handles once each and records the chunk;
/// `None` retains nothing and adds no read.
async fn greedy_recurrent_returns_on<Env: ResidentDiscreteExt>(
    rssm: &Rssm,
    actor: &Actor,
    config: &RssmConfig,
    eval: ResidentEvalControls,
    mode: ExecMode,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    let ResidentEvalControls {
        lanes: n,
        steps,
        seed,
    } = eval;
    let mut measurements = match measurement_events {
        Some(_) => Some(super::resident_eval_measurements(n, None)?),
        None => None,
    };
    let dev = backend::device();
    let mut env = Env::build(n, seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    exec::reset_discrete_env(&mut env)?;
    let mut h = Tensor::<2>::zeros([n, config.hidden], &dev);
    let mut reward_handles: Vec<Handle> = Vec::with_capacity(steps);
    let mut first_handles: Vec<Handle> = Vec::with_capacity(steps);
    // The not-yet-read measured action tensors.
    let mut pending: Vec<Tensor<1, Int>> = Vec::new();
    for t in 0..steps {
        let s_t = exec::resident_discrete_obs(&env, n, &env_device)?;
        let feature = rssm.encoder.forward(s_t);
        let post = rssm
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([n, config.groups, config.classes]);
        // Same `unimix` mix as collection / training / imagination (verbatim softmax at the
        // shipped default 0) — greedy eval must read the latent the actor was fit on.
        let z = distributions::soft_latent_unimix(post, config.unimix);
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let action = exec::action_scores::<Env>(actor.logits(state), n)?
            .argmax(1)
            .reshape([n]);
        let action_oh = device_one_hot(action.clone(), n, Env::N_ACTIONS, &dev);
        if measurements.is_some() {
            pending.push(action.clone());
        }
        // SAFETY: a greedy `argmax` over `[n, N_ACTIONS]` scores (checked above) lies in
        // `[0, N_ACTIONS)`; this thread built both `action` and `env`.
        let step = unsafe { exec::step_discrete_in_range(&mut env, &action) }?;
        // Advance the GRU, then reset h for lanes that just autoreset (first==1 at the new state).
        let keep = super::step_first(&step, n, &env_device)?
            .float()
            .neg()
            .add_scalar(1.0)
            .reshape([n, 1]);
        let gru_in = Tensor::cat(vec![z, action_oh], 1);
        h = rssm.gru.step(gru_in, h);
        h = h.mul(keep);
        reward_handles.push(super::step_reward_handle(&step)?);
        first_handles.push(super::step_first_handle(&step)?);
        // Step `t`'s action pairs with step `t`'s first row (the flags of the step that consumed
        // it); a `first == 1` row is the discarded autoreset action, which the helper flushes and
        // skips.
        if let Some(measurements) = measurements.as_mut()
            && (pending.len() == super::MEASURED_READ_STEPS || t + 1 == steps)
        {
            let chunk = first_handles[first_handles.len() - pending.len()..].to_vec();
            super::record_pending_discrete_actions(
                "Dreamer evaluation",
                measurements,
                &env_device,
                mem::take(&mut pending),
                chunk,
                n,
                Env::N_ACTIONS,
            )
            .await?;
        }
    }
    // Batch the deferred per-step reward/first reads into ONE round-trip each.
    let EpisodeColumns {
        rewards: rew,
        first,
    } = ERRORS
        .read_episode_columns(
            &client,
            mode,
            EpisodeColumnRequest {
                eval: "recurrent",
                reward_handles,
                first_handles,
                lanes: n,
                steps,
            },
        )
        .await?;
    if let (Some(measurements), Some(events)) = (measurements, measurement_events) {
        super::finish_resident_eval_measurements(measurements, events)?;
    }
    Ok(super::episode_returns_from(&rew, &first, n, steps))
}

/// Load a resident Dreamer checkpoint (`policy.safetensors`, the RSSM + actor + critic) and run a
/// greedy recurrent rollout on the resident discrete env, returning the completed-episode returns.
///
/// `config` must match the checkpoint's shape.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `eval_steps` fails validation, an error if the checkpoint at
/// `ckpt_path` cannot be loaded into the configured network shape, and an error if the resident
/// environment cannot be built or the greedy rollout fails.
pub fn eval_dreamer_resident(
    config: &DreamerResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) manages admission.
    RuntimeContext::admit_evaluation(|| {
        eval_dreamer_resident_admitted(config, ckpt_path, eval_steps, None)
    })
}

pub(crate) fn eval_dreamer_resident_admitted(
    config: &DreamerResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    // Dispatch through the ONE typed discrete env table, not a hardwired constructor. This
    // family owns its eval column (unlike `dqn`, which routes its checkpoint eval into
    // REINFORCE's): the artefact reloaded here is a combined RSSM + actor + critic, and the rollout
    // carries GRU state, so no other family's column can serve it.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.dreamer_eval)(
        config,
        ckpt_path,
        eval_steps,
        measurement_events,
    )
}

/// [`eval_dreamer_resident_admitted`] generalized over the typed discrete env surface — the
/// `dreamer_eval` entry each typed env-table row monomorphizes, and the second native BLOCKING
/// adapter over shared async code (see [`run_dreamer_resident_admitted_on`] for the
/// `cubecl::future::block_on` contract). The
/// RSSM and actor are sized from the ENV TYPE's validated metadata, so a checkpoint trained on one
/// shape fails loudly against another instead of silently loading.
pub(crate) fn eval_dreamer_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &DreamerResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    validation::validate_resident_eval_config::<Env>(config, eval_steps)?;
    let eval_seed = evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let rssm_config = resident_rssm::<Env>(config);
    let state_dim = rssm_config.hidden + rssm_config.latent_dim();
    let mut nets = DreamerNets {
        rssm: Rssm::new(&rssm_config, &dev),
        actor: Actor::new(state_dim, rssm_config.hidden, Env::N_ACTIONS, &dev),
        critic: Critic::new(state_dim, rssm_config.hidden, 1, &dev),
    };
    toolkit::load_module::<_>(&mut nets, ckpt_path)?;
    future::block_on(greedy_recurrent_returns_on::<Env>(
        &nets.rssm.valid(),
        &nets.actor.valid(),
        &rssm_config,
        ResidentEvalControls {
            lanes: RESIDENT_EVAL_LANES,
            steps: eval_steps,
            seed: eval_seed,
        },
        ExecMode::Native,
        measurement_events,
    ))
}

/// Save the RSSM + actor + critic as ONE `policy.safetensors` (the inference artefact `eval`
/// reloads) plus the id-preserving module record and the three Adam optimiser moment records. The
/// caller saves the EMA target critic beside them (`save_ema_target`).
fn save_dreamer_state(
    rssm: Rssm,
    actor: Actor,
    critic: Critic,
    wm_optim: &WorldModelOptimizer,
    actor_optim: &ActorOptim,
    critic_optim: &CriticOptim,
    ckpt_dir: Option<&WriteDirectory>,
) -> crate::Result<Vec<String>> {
    let Some(dir) = ckpt_dir else {
        return Ok(Vec::new());
    };
    let nets = DreamerNets {
        rssm,
        actor,
        critic,
    };
    toolkit::save_module_to::<_>(&nets, &dir.file("policy.safetensors")?)?;
    checkpoint::save_record_to(wm_optim.to_record(), &dir.file("wm_optim.bpk")?)?;
    checkpoint::save_record_to(actor_optim.to_record(), &dir.file("actor_optim.bpk")?)?;
    checkpoint::save_record_to(critic_optim.to_record(), &dir.file("critic_optim.bpk")?)?;
    checkpoint::save_module_record_to(nets, &dir.file("policy_state.bpk")?)?;
    Ok(vec![
        "policy.safetensors".to_string(),
        "policy_state.bpk".to_string(),
        "wm_optim.bpk".to_string(),
        "actor_optim.bpk".to_string(),
        "critic_optim.bpk".to_string(),
    ])
}

mod validation;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod wedge_tests;
