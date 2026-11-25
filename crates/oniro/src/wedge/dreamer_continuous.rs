//! Experimental GPU-resident DreamerV3 for continuous actions.
//!
//! This sibling of [`super::dreamer`] shares two losses with [`crate::world_model::continuous`],
//! the RSSM loss in [`rssm::run_sequence`] and the actor-critic loss in
//! [`continuous::behaviour_losses_continuous`]. The two trainers collect and replay data differently.
//!
//! [`GaussianPolicy`] samples `clip(mid + half·tanh(mean_raw) + std·ε, low, high)` on device.
//! The action steps the environment through [`super::exec::ContinuousGate`] and feeds the RSSM GRU.
//! [`ContinuousDeviceRing`] stores `[cap, act_dim]` actions and yields `[b, win, act_dim]` windows.
//! Every resident continuous env reports its step cap through [`super::step_truncated`]. Only
//! real termination sets continuation to zero, removing the discounted next-return term from
//! imagination λ-returns, as in [`super::tdmpc2_continuous`].
//!
//! After random prefill, the trainer collects recurrent rollouts on device. By default, each
//! imagination root starts from one observation and zero recurrent state (`imag_root_prefix = 0`).
//! With a positive prefix and enough history, [`sample_start_states_device_c`] replays one ring
//! lane and resets at episode boundaries. The CPU trainer reads its prefix from `EpisodeData`.
//!
//! ## WHERE THIS IS NOT A LIKE-FOR-LIKE PORT
//!
//! - Observations are raw on the GPU. The CPU symlog-compresses them. On Pendulum, angular
//!   velocity in `[-8, 8]` can dominate sine and cosine in `[-1, 1]` in the reconstruction loss.
//!   The resulting learning curves cannot be compared directly.
//! - The imagination actor is score-function ONLY. It ignores `pathwise`. Its bare Adam optimizer
//!   ignores `actor_grad_clip`.
//! - [`resident_dreamer_config_c`] pins `value_bins 0` (scalar critic) and `adv_return_ema false`
//!   (per-batch advantage normalization). The target critic uses an exponential moving average.
//! - `reward_bins >= 2` is REFUSED by [`validate_resident_config`]. The two-hot reward loss reads
//!   back to the host every world-model step and panics on wasm.
//! - The entropy coefficient is CONSTANT. The CPU ramps it to `entropy_coef_end`. This trainer
//!   rejects unequal endpoints during training and accepts them for checkpoint evaluation.
//!
//! `wedge_algo::dreamer_resident_config` maps `[dreamer]` and `[world_model]`. `unimix` applies
//! at every latent read. Set `imagine_hard_latent` only through a Rust [`DreamerResidentConfig`].
//! For Pendulum solve tuning, see the CPU trainer.

use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Distribution, Tensor, TensorData};
use rand::rngs::StdRng;
use std::path::Path;

use crate::toolkit::backend::{self, Device};
use crate::toolkit::nets::{Critic, GaussianParameters, GaussianPolicy};
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::{self, checkpoint, distributions, rssm};
use crate::world_model::{DreamerConfig, continuous};

use gymnasium::envs::ResidentContinuousEnv;

use super::exec::{BatchedEpisodeColumns, ContinuousGate, ExecMode, ResidentErrors, step_admitted};
use super::{ContinuousDeviceRing, DreamerResidentConfig};
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::progress;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::wedge::ResidentRun;
use crate::wedge_algo::{RESIDENT_EVAL_LANES, ReplayCapacityPolicy};
use crate::{validation, wedge, wedge_algo};
use cubecl::future;

const ERRORS: ResidentErrors = ResidentErrors::new("continuous Dreamer");

/// The three checkpointed nets bundled as ONE Module (saved as one `policy.safetensors`), with a
/// [`GaussianPolicy`] actor in place of the discrete `Actor`.
#[derive(Module, Debug)]
struct DreamerContinuousNets {
    rssm: Rssm,
    actor: GaussianPolicy,
    critic: Critic,
}

type WorldModelOptimizer = ModuleOptimizer;
type ActorOptim = ModuleOptimizer;
type CriticOptim = ModuleOptimizer;

/// The resident RSSM shape for a continuous env `E`: obs/action widths from the env's associated
/// consts (`act_dim` is the GRU action-input width for the continuous path). Mirrors the discrete
/// `resident_rssm` (which forces the CartPole shape).
#[must_use]
fn resident_rssm_c<E: ResidentContinuousEnv>(config: &DreamerResidentConfig) -> RssmConfig {
    let mut rssm = config.rssm.clone();
    rssm.obs_dim = E::OBS_DIM;
    rssm.n_actions = E::ACT_DIM;
    rssm.pixel = None;
    rssm
}

/// The imagination config: scalar critic + per-batch advantage z-norm (the resident-stabilized
/// defaults). IDENTICAL to the discrete `resident_dreamer_config` — `behaviour_losses_continuous`
/// also takes `Option<&Twohot>` (passed `None`) and honours the same forced values.
#[must_use]
fn resident_dreamer_config_c(config: &DreamerResidentConfig, rssm: &RssmConfig) -> DreamerConfig {
    let mut dc = config.dreamer.clone();
    dc.imag_batch = config.batch_size;
    dc.world_model.rssm = rssm.clone();
    dc.adv_return_ema = false;
    dc.value_bins = 0;
    // The resident A/B fixtures pin the unweighted imagined losses, so the resident trainers keep
    // them; the CPU faces weight by predicted continuation (DreamerV3).
    dc.continuation_weighted = false;
    dc
}

fn validate_resident_config<E: ResidentContinuousEnv>(
    config: &DreamerResidentConfig,
    num_envs: usize,
    eval_steps: usize,
) -> crate::Result<usize> {
    validate_resident_config_inner::<E>(
        config,
        num_envs,
        eval_steps,
        super::dreamer::ResidentValidationMode::Training,
    )
}

/// Checkpoint-evaluation admission seam. Kept separate from training validation because its lane
/// count is an evaluator detail, independent of the checkpoint's replay geometry: a run trained on
/// fewer lanes must not be refused by a 256-lane replay floor evaluation never allocates.
fn validate_resident_eval_config<E: ResidentContinuousEnv>(
    config: &DreamerResidentConfig,
    eval_steps: usize,
) -> crate::Result<()> {
    validate_resident_config_inner::<E>(
        config,
        RESIDENT_EVAL_LANES,
        eval_steps,
        super::dreamer::ResidentValidationMode::Evaluation,
    )
    .map(|_| ())
}

#[expect(
    clippy::too_many_lines,
    reason = "checks continuous dreamer bounds, schedule, and tensor sizes"
)]
fn validate_resident_config_inner<E: ResidentContinuousEnv>(
    config: &DreamerResidentConfig,
    num_envs: usize,
    eval_steps: usize,
    validation_mode: super::dreamer::ResidentValidationMode,
) -> crate::Result<usize> {
    let validate_training_replay =
        validation_mode == super::dreamer::ResidentValidationMode::Training;
    wedge_algo::validate_resident_schedule(
        "dreamer_continuous",
        config.iterations,
        num_envs,
        config.rollout_steps,
    )?;
    wedge_algo::validate_resident_eval_steps("dreamer_continuous", eval_steps)?;
    // Action widths come from `E::ACT_DIM` throughout; behavior matches the 1-D path at action_dim = 1.
    validation::check_usize(
        "resident.dreamer_continuous.rssm.hidden",
        config.rssm.hidden,
        8,
        1024,
    )?;
    validation::check_usize(
        "resident.dreamer_continuous.rssm.groups",
        config.rssm.groups,
        1,
        128,
    )?;
    validation::check_usize(
        "resident.dreamer_continuous.rssm.classes",
        config.rssm.classes,
        2,
        128,
    )?;
    validation::check_usize(
        "resident.dreamer_continuous.rssm.feature",
        config.rssm.feature,
        8,
        1024,
    )?;
    validation::check_f64(
        "resident.dreamer_continuous.rssm.free_bits",
        config.rssm.free_bits,
        0.0,
        100.0,
    )?;
    validation::check_f64(
        "resident.dreamer_continuous.rssm.kl_balance",
        config.rssm.kl_balance,
        0.0,
        1.0,
    )?;
    validation::check_f64(
        "resident.dreamer_continuous.rssm.kl_scale",
        config.rssm.kl_scale,
        0.0,
        10.0,
    )?;
    validation::check_f32(
        "resident.dreamer_continuous.rssm.unimix",
        config.rssm.unimix,
        0.0,
        1.0,
    )?;
    // The CPU continuous imagination body this tier reuses can decode a two-hot reward head, but
    // the resident world-model recursion runs on the Wgpu backend, where the two-hot reward loss's
    // per-step host read of the reward TARGETS is a blocking device sync inside the training loop
    // (and panics outright on the wasm browser variant). The head is therefore refused by name here
    // rather than shipped as a silently device-syncing path — the CPU continuous tier remains its
    // one supported home (see `require_scalar_reward_head`).
    config
        .rssm
        .require_scalar_reward_head("resident.dreamer_continuous (continuous, GPU tier)")?;
    validation::check_usize(
        "resident.dreamer_continuous.batch_size",
        config.batch_size,
        1,
        1024,
    )?;
    validation::check_usize("resident.dreamer_continuous.window", config.window, 1, 2048)?;
    validation::check_usize("resident.dreamer_continuous.warmup", config.warmup, 0, 2048)?;
    if validate_training_replay {
        validation::check_overshoot_warmup(
            "resident.dreamer_continuous",
            config.warmup,
            config.window,
        )?;
    }
    validation::check_f64(
        "resident.dreamer_continuous.wm_lr",
        config.wm_lr,
        1.0e-5,
        1.0e-2,
    )?;
    validation::check_f64(
        "resident.dreamer_continuous.overshoot_scale",
        config.overshoot_scale,
        0.0,
        10.0,
    )?;
    validation::check_f64(
        "resident.dreamer_continuous.continue_scale",
        config.continue_scale,
        0.0,
        10.0,
    )?;
    config.dreamer.validate()?;
    // Training only: evaluation never reads the entropy coefficient, so a checkpoint whose saved
    // run config carries a ramp stays evaluable.
    if validate_training_replay {
        config
            .dreamer
            .require_constant_entropy("resident.dreamer_continuous (continuous, GPU tier)")?;
    }
    validation::check_usize(
        "resident.dreamer_continuous.eval_every",
        config.eval_every,
        0,
        1_000_000,
    )?;
    wedge_algo::validate_resident_update_count(
        "dreamer_continuous",
        "wm_steps_per_round",
        config.wm_steps_per_round,
        500,
        config.update,
    )?;
    wedge_algo::validate_resident_update_count(
        "dreamer_continuous",
        "ac_steps_per_round",
        config.ac_steps_per_round,
        500,
        config.update,
    )?;
    let cap = if validate_training_replay {
        wedge_algo::validate_resident_replay(
            "dreamer_continuous",
            config.replay_cap,
            num_envs,
            config.batch_size,
            ReplayCapacityPolicy::FloorToLaneMultiple,
        )?
    } else {
        0
    };
    let latent = wedge_algo::checked_resident_product(
        "dreamer_continuous",
        "rssm.groups × rssm.classes",
        config.rssm.groups,
        config.rssm.classes,
    )?;
    let window_width =
        wedge_algo::checked_resident_sum("dreamer_continuous", "window + 1", config.window, 1)?;
    wedge_algo::checked_resident_product(
        "dreamer_continuous",
        "batch_size × window",
        config.batch_size,
        window_width,
    )?;
    wedge_algo::checked_resident_product(
        "dreamer_continuous",
        "num_envs × rssm.hidden",
        num_envs,
        config.rssm.hidden,
    )?;
    wedge_algo::checked_resident_product(
        "dreamer_continuous",
        "batch_size × latent",
        config.batch_size,
        latent,
    )?;
    wedge_algo::checked_resident_product(
        "dreamer_continuous",
        "eval_steps × eval_num_envs",
        eval_steps,
        num_envs.min(RESIDENT_EVAL_LANES),
    )?;
    if validate_training_replay {
        wedge_algo::checked_resident_product(
            "dreamer_continuous",
            "replay_cap × observation_dim",
            cap,
            E::OBS_DIM,
        )?;
        wedge_algo::checked_resident_product(
            "dreamer_continuous",
            "replay_cap × action_dim",
            cap,
            E::ACT_DIM,
        )?;
    }
    let state_dim = wedge_algo::checked_resident_sum(
        "dreamer_continuous",
        "rssm.hidden + latent",
        config.rssm.hidden,
        latent,
    )?;
    wedge_algo::validate_resident_continuous_shape(
        "dreamer_continuous",
        state_dim,
        config.rssm.hidden,
        E::ACT_DIM,
        // Width comes from `E::ACT_DIM` and bounds are per-dimension; action_dim = 1 preserves behavior.
        E::ACTION_LOW_PER_DIM,
        E::ACTION_HIGH_PER_DIM,
    )?;
    Ok(cap)
}

/// The action-box affine + bounds as `[1, act_dim]` tensors on backend `B`: `mid = ½(lo+hi)`,
/// `half = ½(hi-lo)`, plus the raw low/high (for the imagination clip), each computed per
/// dimension from the trait's per-dim bound slices.
// Width comes from `E::ACT_DIM`; at `action_dim = 1`, affine rows use the scalar `0.5 * (lo + hi)` and
// `0.5 * (hi - lo)` arithmetic.
#[must_use]
fn box_rows(
    low: &[f32],
    high: &[f32],
    act_dim: usize,
    device: &Device,
) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
    let row =
        |values: Vec<f32>| Tensor::<2>::from_data(TensorData::new(values, [1, act_dim]), device);
    let per_dim = |f: fn(f32, f32) -> f32| {
        low.iter()
            .zip(high)
            .map(|(&l, &h)| f(l, h))
            .collect::<Vec<f32>>()
    };
    (
        row(per_dim(|l, h| 0.5 * (l + h))),
        row(per_dim(|l, h| 0.5 * (h - l))),
        row(low.to_vec()),
        row(high.to_vec()),
    )
}

/// Draw resident Dreamer's random prefill actions. Kept as a device-generic production seam so
/// bound regressions can exercise the exact sampler with Flex, without bringing up Wgpu.
///
/// Preserve the existing single Uniform draw for scalar/equal-bound envs, keeping sampled values
/// and RNG consumption unchanged. For heterogeneous bounds, map one unit-box draw through the
/// validated per-dimension affine box; clamping an envelope draw would bias narrower dimensions.
#[must_use]
fn prefill_actions<E: ResidentContinuousEnv>(
    n: usize,
    device: &Device,
    mid: &Tensor<2>,
    half: &Tensor<2>,
) -> Tensor<2> {
    let scalar_bounds = E::ACTION_LOW_PER_DIM
        .iter()
        .zip(E::ACTION_HIGH_PER_DIM)
        .all(|(&low, &high)| low == E::ACTION_LOW && high == E::ACTION_HIGH);
    if scalar_bounds {
        // Keep this exact call for the scalar/equal-bound path: one draw, same shape and stream.
        Tensor::<2>::random(
            [n, E::ACT_DIM],
            Distribution::Uniform(f64::from(E::ACTION_LOW), f64::from(E::ACTION_HIGH)),
            device,
        )
    } else {
        let unit = Tensor::<2>::random([n, E::ACT_DIM], Distribution::Uniform(-1.0, 1.0), device);
        mid.clone() + half.clone() * unit
    }
}

/// Device-resident Dreamer on the continuous env `E`, returning the greedy-eval curve. Mirrors
/// [`super::train_dreamer_resident`].
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment
/// cannot be built or a collection, update or evaluation step fails.
pub fn train_dreamer_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &DreamerResidentConfig,
) -> crate::Result<Vec<f32>> {
    // The runtime context owns lease admission and the family seed at this boundary.
    // It refuses a concurrent run before validation or device access.
    RuntimeContext::admit_family_training(config.seed, || {
        train_dreamer_resident_continuous_admitted::<E>(config, config.num_envs)
    })
}

pub(crate) fn train_dreamer_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &DreamerResidentConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    Ok(run_dreamer_resident_continuous_admitted::<E>(config, num_envs, None, None, None)?.0)
}

/// [`train_dreamer_resident_continuous`] with optional checkpointing.
///
/// Saves the world model + actor + critic, their optimiser moments and the EMA target critic;
/// `resume` warm-starts all three and restores the target. Mirrors [`super::run_dreamer_resident`].
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, an error if `ckpt_dir` cannot be opened for
/// writing or the `resume` state cannot be loaded, and an error if the resident environment
/// cannot be built, a collection, update or evaluation step fails, or the checkpoint cannot be
/// saved.
pub fn run_dreamer_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &DreamerResidentConfig,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context holds admission across this training call.
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_resident_config::<E>(config, config.num_envs, config.eval_steps)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    let (curve, saved, _) = RunOutcome::from_result(run_dreamer_resident_continuous_admitted::<E>(
        config,
        config.num_envs,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()?;
    Ok(ResidentRun {
        curve,
        checkpoints: saved,
    })
}

/// Successful optimizer calls of one resident continuous Dreamer run segment, cumulative through
/// an iteration (a resumed segment counts from zero).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OptimizerStepCounts {
    pub(crate) world_model: usize,
    pub(crate) actor: usize,
    pub(crate) critic: usize,
}

pub(crate) fn run_dreamer_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &DreamerResidentConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<(Vec<f32>, Vec<String>, Vec<OptimizerStepCounts>)> {
    // A `Some` sink measures actions over the env's own action box and receives
    // one `action.smoothness` event per evaluation point; `None` is the unmeasured A/B-pinned path.
    let mut action_measurements = match measurement_events {
        Some(_) => {
            let bounds = super::action_bounds::<E>();
            Some(ActionMeasurements::try_new(num_envs, Some(&bounds))?)
        }
        None => None,
    };
    train_dreamer_resident_continuous_impl::<E>(
        config,
        num_envs,
        ckpt_dir,
        resume,
        measurement_events,
        action_measurements.as_mut(),
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "trains continuous dreamer across resident rollouts and model updates"
)]
fn train_dreamer_resident_continuous_impl<E: ResidentContinuousEnv + 'static>(
    config: &DreamerResidentConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    mut measurement_events: Option<&mut Vec<crate::MetricEvent>>,
    mut action_measurements: Option<&mut ActionMeasurements>,
) -> crate::Result<(Vec<f32>, Vec<String>, Vec<OptimizerStepCounts>)> {
    use rand::SeedableRng;
    let cap = validate_resident_config::<E>(config, num_envs, config.eval_steps)?;
    // Training only: evaluation never samples replay windows.
    wedge_algo::validate_resident_window_capacity(
        "dreamer_continuous",
        cap,
        num_envs,
        "window",
        config.window,
        config.update,
    )?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    if let Some(measurements) = action_measurements.as_deref_mut() {
        if config.eval_every == 0 {
            // Intervals close on evaluation points; with none, every measured decision would be lost.
            return Err(crate::OniroError::Component(
                "resident Dreamer continuous action measurement requires a nonzero eval_every"
                    .to_string(),
            ));
        }
        for lane in 0..num_envs {
            super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let n = num_envs;
    let mut optimizer_steps = Vec::with_capacity(config.iterations);
    let mut optimizer_totals = OptimizerStepCounts::default();
    let dev = backend::device();
    dev.seed(config.seed);
    // Every action width comes from `E::ACT_DIM` and every bound from the per-dimension
    // slices — nothing in this body assumes a 1-D action; byte-neutral at action_dim = 1.
    let (obs_dim, action_dim) = (E::OBS_DIM, E::ACT_DIM);
    let mut rng = StdRng::seed_from_u64(config.seed);

    let rssm_config = resident_rssm_c::<E>(config);
    let dreamer_config = resident_dreamer_config_c(config, &rssm_config);
    let latent = rssm_config.latent_dim();
    let hidden = rssm_config.hidden;
    let state_dim = hidden + latent;

    // The action-box affine + bounds on the autodiff Backend (imagination) and on Compute (collection).
    // Width comes from E::ACT_DIM and bounds are per-dimension; action_dim = 1 preserves behavior.
    let (mid, half, low_t, high_t) = box_rows(
        E::ACTION_LOW_PER_DIM,
        E::ACTION_HIGH_PER_DIM,
        action_dim,
        &dev,
    );
    let (mid_c, half_c, low_c, high_c) = box_rows(
        E::ACTION_LOW_PER_DIM,
        E::ACTION_HIGH_PER_DIM,
        action_dim,
        &dev,
    );

    // Init order rssm → actor → critic (each drawing the seeded global init RNG) — the CPU order.
    let mut rssm = Rssm::new(&rssm_config, &dev);
    let mut actor = GaussianPolicy::new(state_dim, action_dim, hidden, &dev);
    let mut critic = Critic::new(state_dim, hidden, 1, &dev);
    let mut wm_optim: WorldModelOptimizer = AdamConfig::new().init();
    let mut actor_optim: ActorOptim = AdamConfig::new().init();
    let mut critic_optim: CriticOptim = AdamConfig::new().init();

    if let Some(dir) = resume {
        let ck = dir.join("checkpoints");
        let mut nets = DreamerContinuousNets {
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
    // Force the critic's lazy init NOW, then copy — the EMA target is a true VALUE copy, restored
    // from the checkpoint when it holds one.
    let _ = critic.raw(Tensor::<2>::zeros([1, state_dim], &dev));
    let mut target_critic: Critic = super::checkpoint::resume_ema_target(
        &critic,
        resume.map(|dir| dir.join("checkpoints")).as_deref(),
        "target_critic.safetensors",
    )?;

    let mut replay = ContinuousDeviceRing::new(cap, n, obs_dim, action_dim, &dev);
    let mut env = super::build_continuous_env::<E>(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    // Device-only reset (no host read); a provider failure stops the run here.
    env.try_reset().map_err(super::bridge_error)?;
    // Only collection steps move this env, so after this lease each step's attached observation is
    // the next step's input.
    let mut next_obs = super::collect_result(super::resident_obs(&env, n, obs_dim, &env_device))?;
    let mut h = Tensor::<2>::zeros([n, hidden], &dev);
    let mut eval_curve = Vec::new();
    let mut gate = ContinuousGate::new::<E>(n, &dev);

    for iteration in 0..config.iterations {
        let collected_before = iteration * n * config.rollout_steps;
        // Policy-step actions and first-flag handles are kept only while
        // measuring; random prefill actions stay unmeasured, as on the CPU agent.
        let mut measured_actions = Vec::new();
        let mut measured_first_handles = Vec::new();
        // ---- Collect `rollout_steps` on-device: RECURRENT actor rollout → continuous ring ----
        {
            let rssm_valid = rssm.valid();
            let actor_valid = actor.valid();
            for step_i in 0..config.rollout_steps {
                let steps_done = collected_before + step_i * n;
                let prefill = steps_done < config.prefill_steps;

                let obs_t = next_obs;
                let feature = rssm_valid.encoder.forward(obs_t.clone());
                let post = rssm_valid
                    .posterior
                    .forward(Tensor::cat(vec![h.clone(), feature], 1))
                    .reshape([n, rssm_config.groups, rssm_config.classes]);
                // Use the same `unimix` mix as the world-model recursion and imagination
                // rollout apply — acting on a plain softmax while the heads were fit on
                // `(1-u)·softmax + u/classes` would split collection from training. Verbatim
                // softmax at the shipped default `unimix = 0`.
                let z = distributions::soft_latent_unimix(post, rssm_config.unimix); // [n, latent]
                let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
                // Action: prefill → uniform in the box; else bounded-mean Gaussian sample, clipped.
                let action_t = if prefill {
                    prefill_actions::<E>(n, &dev, &mid_c, &half_c)
                } else {
                    let GaussianParameters {
                        mean: mean_raw,
                        log_std,
                    } = actor_valid.forward(state);
                    let mean = mid_c.clone() + half_c.clone() * mean_raw.tanh();
                    let std = log_std.exp();
                    let eps =
                        Tensor::<2>::random([n, action_dim], Distribution::Normal(0.0, 1.0), &dev);
                    // Width comes from E::ACT_DIM and bounds are per-dimension; action_dim = 1 preserves
                    // (`min(max(x, lo), hi)` is exactly the scalar clamp's f32 value per element).
                    (mean + std * eps)
                        .max_pair(low_c.clone())
                        .min_pair(high_c.clone())
                };

                // The gate takes the lane-major `[n·action_dim]` flattening and passes the clipped
                // sample unchanged; its NaN flag rides the next objectives read.
                let admitted =
                    super::collect_result(gate.admit(action_t.clone().reshape([n * action_dim])))?;
                // SAFETY: this thread built `admitted` and `env`.
                let step = super::collect_result(unsafe { step_admitted(&mut env, admitted) })?;
                next_obs = super::collect_result(super::step_obs(&step, n, obs_dim, &env_device))?;
                let reward_t = super::collect_result(super::step_reward(&step, n, &env_device))?;
                // `terminated_t` excludes time-limit truncations, which the env reports separately
                // (see [`super::step_truncated`]). `continues = 1 - terminated` is the continuation
                // target. In imagination, predicted continuation scales the discounted blend of the
                // next critic value and next λ-return. Training it as zero on ordinary Pendulum
                // states would shrink targets for rollouts that include them. The CPU replay path
                // also sets `continue = 0` only at real terminals, which Pendulum never reaches.
                let terminated_t =
                    super::collect_result(super::step_terminated(&step, n, &env_device))?.float();
                if action_measurements.is_some() && !prefill {
                    measured_actions.push(action_t.clone());
                    measured_first_handles
                        .push(super::collect_result(super::step_first_handle(&step))?);
                }
                let first_t =
                    super::collect_result(super::step_first(&step, n, &env_device))?.float();

                // Advance the GRU with (z, raw action), then reset h for lanes that JUST autoreset.
                let gru_in = Tensor::cat(vec![z, action_t.clone()], 1);
                h = rssm_valid.gru.step(gru_in, h);
                let keep = first_t.clone().neg().add_scalar(1.0).reshape([n, 1]);
                h = h.mul(keep);

                replay.push(obs_t, action_t, reward_t, terminated_t, first_t);
            }
        }
        // One stacked action read plus one batched first-flag read per measured iteration
        // (none when off or all-prefill), awaited on cubecl's executor like every sync read here.
        if let Some(measurements) = action_measurements.as_deref_mut() {
            super::collect_result(future::block_on(super::record_pending_continuous_actions(
                super::PendingContinuousActionGrid {
                    family: "Dreamer continuous",
                    measurements,
                    device: &env_device,
                    actions: measured_actions,
                    first_handles: measured_first_handles,
                    num_envs: n,
                    low: E::ACTION_LOW_PER_DIM,
                    high: E::ACTION_HIGH_PER_DIM,
                },
            )))?;
        }

        let prefilled = collected_before + config.rollout_steps * n >= config.prefill_steps;
        let can_update = config.update && prefilled && replay.filled() >= config.batch_size;

        // ---- World-model update via run_sequence (float actions, no one-hot) ----
        if can_update {
            for _ in 0..config.wm_steps_per_round {
                let Some(w) = replay.sample_windows(config.batch_size, config.window, &mut rng)
                else {
                    break;
                };
                let (updated_rssm, updated_optim) =
                    wm_update_c(rssm, &w, config, &rssm_config, wm_optim, &mut rng, &dev)
                        .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateWorldModel))?;
                rssm = updated_rssm;
                wm_optim = updated_optim;
                optimizer_totals.world_model += 1;
            }
        }

        // ---- Imagination actor-critic via behaviour_losses_continuous (reused UNCHANGED) ----
        if can_update {
            for _ in 0..config.ac_steps_per_round {
                let Some((h0, z0)) = sample_start_states_device_c(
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
                let mut range_ema = 1.0f32; // unused: adv_return_ema forced false
                let (actor_loss, critic_loss, imagined) =
                    super::update_result(continuous::behaviour_losses_continuous(
                        &rssm,
                        &actor,
                        &critic,
                        &target_critic,
                        None, // scalar critic head (value_bins 0)
                        // One immutable knob record from the family's single
                        // `DreamerConfig::hyper` mapper, not the whole public config.
                        &dreamer_config.hyper(),
                        dreamer_config.entropy_coef,
                        &mut range_ema,
                        &rssm_config,
                        &mid,
                        &half,
                        &low_t,
                        &high_t,
                        h0,
                        z0,
                        &dev,
                        &mut rng,
                    ))?;
                super::update_result(super::dreamer::validate_imagined_return(imagined))?;
                let objectives = Tensor::cat(vec![actor_loss.clone(), critic_loss.clone()], 0);
                let (objectives, flag_folded) = gate.fold(objectives);
                let objective_values = super::update_result(
                    objectives
                        .try_into_data()
                        .map_err(|error| {
                            crate::OniroError::BackendAdapter(format!(
                                "resident Dreamer objectives tensor read failed: {error:?}"
                            ))
                        })
                        .and_then(|data| {
                            data.try_to_vec::<f32>().map_err(|error| {
                                crate::OniroError::Component(format!(
                                    "resident Dreamer objectives conversion failed: {error:?}"
                                ))
                            })
                        }),
                )?;
                let objective_values = ContinuousGate::unfold(
                    &objective_values,
                    flag_folded,
                    ERRORS,
                    ExecMode::Native,
                )
                .map_err(super::collect_error)?;
                super::update_result(super::dreamer::validate_behaviour_objectives(
                    objective_values,
                ))?;
                let grads = GradientsParams::from_grads(critic_loss.backward(), &critic);
                critic = critic_optim.step(dreamer_config.critic_lr, critic, grads);
                optimizer_totals.critic += 1;
                let grads = GradientsParams::from_grads(actor_loss.backward(), &actor);
                actor = actor_optim.step(dreamer_config.actor_lr, actor, grads);
                optimizer_totals.actor += 1;
                target_critic = target_critic.soft_update(&critic, dreamer_config.critic_ema_tau);
            }
        }

        // Kept alongside the push so the tick below can report this iteration's evaluation.
        let mut evaluated = None;
        if super::eval_due(config.eval_every, iteration, config.iterations) {
            let returns = greedy_recurrent_returns_c::<E>(
                &rssm.valid(),
                &actor.valid(),
                &rssm_config,
                n.min(RESIDENT_EVAL_LANES),
                config.eval_steps,
                eval_seed,
                None,
            )
            .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            let point = super::mean_or_zero(&returns);
            evaluated = Some(point);
            eval_curve.push(point);
            // Intervals close on the curve's own cadence, so each event lands at an
            // iteration `wedge_outcome` stamps with a `resident.update` event.
            if let (Some(measurements), Some(events)) = (
                action_measurements.as_deref_mut(),
                measurement_events.as_deref_mut(),
            ) {
                events.push(super::collect_result(
                    measurements.finish_interval(iteration as u64),
                )?);
            }
        }
        // The run orchestrator's per-iteration seam — see the discrete twin.
        progress::resident_tick(iteration as u64, evaluated)?;
        optimizer_steps.push(optimizer_totals);
    }

    // Check the NaN flag of the actions that no objectives read carried.
    future::block_on(gate.finish(ERRORS, ExecMode::Native)).map_err(super::collect_error)?;
    if let Some(measurements) = action_measurements {
        for lane in 0..n {
            super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let saved = save_dreamer_state_c(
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
    Ok((eval_curve, saved, optimizer_steps))
}

/// RSSM world-model window loss — mirrors [`super::dreamer`]'s `wm_update`, with the window's action
/// taken as a `[b, win, act_dim]` FLOAT tensor fed to `run_sequence` directly (no one-hot).
fn wm_update_c(
    rssm: Rssm,
    w: &super::ContinuousWindowBatch,
    config: &DreamerResidentConfig,
    rssm_config: &RssmConfig,
    optim: WorldModelOptimizer,
    rng: &mut StdRng,
    device: &Device,
) -> crate::Result<(Rssm, WorldModelOptimizer)> {
    let b = w.batch;
    let win = w.w;
    let obs_dim = rssm_config.obs_dim;
    let mut optim = optim;

    let obs_full = Tensor::<3>::from_inner(w.obs.clone()); // [b, win+1, obs_dim]
    let actions = Tensor::<3>::from_inner(w.action.clone()); // [b, win, act_dim] — FLOAT, no one-hot
    let reward = Tensor::<2>::from_inner(w.reward.clone()); // [b, win]

    // This ring's terminal column holds REAL terminals only — the collection loop already stripped
    // the step-cap truncations out of the device's conflated `terminated` flag.
    let terminal = Tensor::<2>::from_inner(w.terminated.clone()); // [b, win]
    let first = Tensor::<2>::from_inner(w.first.clone()); // [b, win]

    let obs = obs_full.slice([0..b, 0..win, 0..obs_dim]);
    let rewards = reward.reshape([b, win, 1]);
    let continues = terminal.clone().neg().add_scalar(1.0).reshape([b, win, 1]);

    // Alive-prefix mask [b, win]: 1 until AND including the first boundary, then 0 (the autoreset
    // step itself is masked) — identical to the discrete resident's mask. A truncation is still a
    // boundary though absent from `terminal`: its autoreset step always carries `first = 1`,
    // which both zeroes that step's `valid` and closes `alive` behind it, so
    // the mask is unchanged by stripping truncations out of the terminal column.
    let mut alive = super::AlivePrefix::new(b, device);
    let mut mask_cols: Vec<Tensor<2>> = Vec::with_capacity(win);
    for k in 0..win {
        let term_k = terminal.clone().slice([0..b, k..k + 1]);
        let first_k = first.clone().slice([0..b, k..k + 1]);
        mask_cols.push(alive.valid(&first_k));
        alive = alive.advance(term_k, first_k);
    }
    let mask = Tensor::cat(mask_cols, 1);

    let losses = rssm::run_sequence(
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
    )?;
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

/// Imagination start `(h0, z0)` — device analogue of the CPU `sample_start_states`, mirroring
/// [`super::dreamer`]'s `sample_start_states_device` over the continuous ring. Replay-prefix roots
/// are included: a lane-consistent ring window of `prefix` transitions is replayed
/// through encoder → posterior → GRU (with the collector's `first`-triggered per-lane reset) to
/// recover the recurrent state its trailing observation was reached in. The one structural
/// difference from the discrete twin is the action column — RAW `[b, w, act_dim]` floats fed to
/// the GRU directly, no one-hot — which is the same difference `wm_update_c` carries.
///
/// `prefix = 0`, and a ring too short to hold one window, take the original zero-depth path
/// verbatim. Returns `None` if the ring is empty.
fn sample_start_states_device_c(
    rssm: &Rssm,
    config: &RssmConfig,
    replay: &ContinuousDeviceRing,
    batch: usize,
    prefix: usize,
    rng: &mut StdRng,
    device: &Device,
) -> Option<(Tensor<2>, Tensor<2>)> {
    if prefix > 0
        && let Some(window) = replay.sample_windows(batch, prefix, rng)
    {
        return Some(root_from_window_c(rssm, config, &window, device));
    }
    let obs = replay.sample_obs(batch, rng)?; // [batch, obs_dim] on Compute
    let obs = Tensor::<2>::from_inner(obs);
    let h0 = Tensor::<2>::zeros([batch, config.hidden], device);
    let feature = rssm.encoder.forward(obs);
    let post = rssm
        .posterior
        .forward(Tensor::cat(vec![h0.clone(), feature], 1))
        .reshape([batch, config.groups, config.classes]);
    // The root latent takes `config.unimix`, as in the discrete resident twin and
    // every later imagination step inside `behaviour_losses_continuous`.
    Some((
        h0.detach(),
        distributions::soft_latent_unimix(post, config.unimix).detach(),
    ))
}

/// Replay one sampled continuous ring window into the `(h, z)` imagination root at its trailing
/// observation row — the continuous twin of [`super::dreamer`]'s `root_from_window`.
#[must_use]
fn root_from_window_c(
    rssm: &Rssm,
    config: &RssmConfig,
    window: &super::ContinuousWindowBatch,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let b = window.batch;
    let win = window.w;
    let action_dim = window.act_dim;
    let obs_dim = config.obs_dim;
    let obs_full = Tensor::<3>::from_inner(window.obs.clone()); // [b, win+1, obs_dim]
    let actions = Tensor::<3>::from_inner(window.action.clone()); // [b, win, act_dim]
    let first = Tensor::<2>::from_inner(window.first.clone()); // [b, win]

    let mut h = Tensor::<2>::zeros([b, config.hidden], device);
    for k in 0..win {
        let obs_k = obs_full
            .clone()
            .slice([0..b, k..k + 1, 0..obs_dim])
            .squeeze_dim::<2>(1);
        let action_k = actions
            .clone()
            .slice([0..b, k..k + 1, 0..action_dim])
            .squeeze_dim::<2>(1);
        let feature = rssm.encoder.forward(obs_k);
        let post = rssm
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([b, config.groups, config.classes]);
        let z = distributions::soft_latent_unimix(post, config.unimix);
        h = rssm.gru.step(Tensor::cat(vec![z, action_k], 1), h);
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

/// Greedy RECURRENT eval on a fresh resident continuous env `E`: carry the GRU state `h`, act with the
/// bounded policy MEAN (no exploration), clip to the box, step through a [`ContinuousGate`], reset
/// `h` per-lane on autoreset. Returns the per-episode return vector. Mirrors [`super::dreamer`]'s
/// greedy eval. A NaN actor output fails the rollout at its next batched read.
///
/// A `Some` sink measures every lane's executed (clipped) action over the whole rollout and
/// pushes exactly one `action.smoothness` event plus the per-episode records aligned with the
/// returned episodes ([`super::finish_resident_eval_measurements`]). The measured path retains
/// the clipped action tensors and reads them back at most `MEASURED_READ_STEPS` steps at a time,
/// against the first flags the rollout reads in the same batches; `None` retains nothing and adds
/// no read.
fn greedy_recurrent_returns_c<E: ResidentContinuousEnv + 'static>(
    rssm: &Rssm,
    actor: &GaussianPolicy,
    config: &RssmConfig,
    n: usize,
    steps: usize,
    seed: u64,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    let mut measurements = match measurement_events {
        Some(_) => {
            let bounds = super::action_bounds::<E>();
            Some(super::resident_eval_measurements(n, Some(&bounds))?)
        }
        None => None,
    };
    let dev = backend::device();
    // Width comes from E::ACT_DIM and bounds are per-dimension; action_dim = 1 preserves behavior.
    let (mid_c, half_c, low_c, high_c) = box_rows(
        E::ACTION_LOW_PER_DIM,
        E::ACTION_HIGH_PER_DIM,
        E::ACT_DIM,
        &dev,
    );
    let mut env = super::build_continuous_env::<E>(n, seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    env.try_reset().map_err(super::bridge_error)?;
    let mut h = Tensor::<2>::zeros([n, config.hidden], &dev);
    let mut columns = BatchedEpisodeColumns::new(&client, "Dreamer continuous", n, steps);
    let mut gate = ContinuousGate::new::<E>(n, &dev);
    let mut pending: Vec<Tensor<2>> = Vec::new();
    // Each step's attached observation is the next step's input.
    let mut s_t = super::resident_obs(&env, n, E::OBS_DIM, &env_device)?;
    for t in 0..steps {
        let feature = rssm.encoder.forward(s_t);
        let post = rssm
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([n, config.groups, config.classes]);
        // Greedy eval reads the latent the actor was fit on (verbatim softmax at 0).
        let z = distributions::soft_latent_unimix(post, config.unimix);
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let GaussianParameters { mean: mean_raw, .. } = actor.forward(state);
        // Width comes from E::ACT_DIM and bounds are per-dimension; action_dim = 1 preserves behavior
        // `min(max(x, lo), hi)` equals the scalar clamp per element, and `[n·action_dim]` = `[n]`).
        let action = (mid_c.clone() + half_c.clone() * mean_raw.tanh())
            .max_pair(low_c.clone())
            .min_pair(high_c.clone());
        if measurements.is_some() {
            pending.push(action.clone());
        }
        let admitted = gate.admit(action.clone().reshape([n * E::ACT_DIM]))?;
        // SAFETY: this thread built `admitted` and `env`.
        let step = unsafe { step_admitted(&mut env, admitted) }?;
        s_t = super::step_obs(&step, n, E::OBS_DIM, &env_device)?;
        // Advance the GRU, then zero `h` for lanes that just autoreset (`first == 1` at the new
        // state): `1 - first` is exactly 1.0 or 0.0 for the 0/1 flags.
        let gru_in = Tensor::cat(vec![z, action.reshape([n, E::ACT_DIM])], 1);
        h = rssm.gru.step(gru_in, h);
        let keep = super::step_first(&step, n, &env_device)?
            .float()
            .neg()
            .add_scalar(1.0)
            .reshape([n, 1]);
        h = h.mul(keep);
        if columns.push_admitted(&step, t + 1 == steps, &mut gate)?
            && let Some(measurements) = measurements.as_mut()
        {
            super::record_greedy_continuous_actions(
                "Dreamer continuous evaluation",
                measurements,
                &mut pending,
                columns.first(),
                n,
                E::ACTION_LOW_PER_DIM,
                E::ACTION_HIGH_PER_DIM,
            )?;
        }
    }
    if let (Some(measurements), Some(events)) = (measurements, measurement_events) {
        super::finish_resident_eval_measurements(measurements, events)?;
    }
    Ok(columns.returns())
}

/// Load a continuous-resident Dreamer checkpoint (`policy.safetensors`) and run a greedy recurrent
/// eval on `E`. Mirrors [`super::eval_dreamer_resident`].
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `eval_steps` fails validation, an error if the checkpoint at
/// `ckpt_path` cannot be loaded into the configured network shape, and an error if the resident
/// environment cannot be built or the greedy rollout fails.
pub fn eval_dreamer_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &DreamerResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // Evaluation admission uses the runtime context and does not own a seed.
    RuntimeContext::admit_evaluation(|| {
        eval_dreamer_resident_continuous_admitted::<E>(config, ckpt_path, eval_steps, None)
    })
}

pub(crate) fn eval_dreamer_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &DreamerResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    validate_resident_eval_config::<E>(config, eval_steps)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let rssm_config = resident_rssm_c::<E>(config);
    let state_dim = rssm_config.hidden + rssm_config.latent_dim();
    let mut nets = DreamerContinuousNets {
        rssm: Rssm::new(&rssm_config, &dev),
        actor: GaussianPolicy::new(state_dim, E::ACT_DIM, rssm_config.hidden, &dev),
        critic: Critic::new(state_dim, rssm_config.hidden, 1, &dev),
    };
    toolkit::load_module::<_>(&mut nets, ckpt_path)?;
    greedy_recurrent_returns_c::<E>(
        &nets.rssm.valid(),
        &nets.actor.valid(),
        &rssm_config,
        RESIDENT_EVAL_LANES,
        eval_steps,
        eval_seed,
        measurement_events,
    )
}

/// Save the RSSM + `GaussianPolicy` actor + critic as ONE `policy.safetensors` + the id-preserving
/// record + the three Adam moment records. Mirrors [`super::dreamer`]'s `save_dreamer_state`; the
/// caller saves the EMA target critic beside them.
fn save_dreamer_state_c(
    rssm: Rssm,
    actor: GaussianPolicy,
    critic: Critic,
    wm_optim: &WorldModelOptimizer,
    actor_optim: &ActorOptim,
    critic_optim: &CriticOptim,
    ckpt_dir: Option<&WriteDirectory>,
) -> crate::Result<Vec<String>> {
    let Some(dir) = ckpt_dir else {
        return Ok(Vec::new());
    };
    let nets = DreamerContinuousNets {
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

/// Tests for the continuous resident Dreamer training and evaluation paths. This tier has no
/// browser page, so no browser parity test exists for it.
#[cfg(test)]
mod tests;
