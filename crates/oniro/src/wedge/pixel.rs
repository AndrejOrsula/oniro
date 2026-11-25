//! Pixel wedge — a Burn conv net trained through the resident collector on the env's on-device
//! render (REINFORCE + DQN from pixels). Observations (stacked frames) stay device-resident end to
//! end.

use burn::backend::wgpu::Wgpu;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{DType, Int, Tensor, TensorData, activation};
use cubecl::CubeElement;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuDevice;
use rand::rngs::StdRng;
use std::path::Path;

use crate::toolkit::backend::Device;
use crate::toolkit::nets::ConvEncoder;
use crate::toolkit::obs_layout::ObsLayout;
use crate::toolkit::{self, returns};

use gymnasium::envs::{DeviceStep, ResidentPixelEnv};
use gymnasium::{CubeClWgpuBuffer, DeviceDType};

use super::dqn::learner;
use super::dqn::learner::DqnLearner;
use super::{DqnConfig, ResidentConfig, TransitionReplay};
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::{backend, progress};
use crate::wedge::ResidentRun;
use crate::wedge::exec::{
    BatchedEpisodeColumns, ExecMode, ResidentErrors, pixel_action_scores, step_pixel_in_range,
};
use crate::wedge_algo::{RESIDENT_EVAL_LANES, ReplayCapacityPolicy};
use crate::{validation, wedge, wedge_algo};

/// Pixel REINFORCE's labelled failures; the pixel trainers run natively only.
const REINFORCE_ERRORS: ResidentErrors = ResidentErrors::new("pixel REINFORCE");

fn pixel_dims<E: ResidentPixelEnv>(family: &str) -> crate::Result<(usize, usize)> {
    let channels = wedge_algo::checked_resident_product(
        family,
        "frame_stack × render_channels",
        E::FRAME_STACK,
        E::RENDER_C,
    )?;
    let pixels = wedge_algo::checked_resident_product(
        family,
        "stacked_channels × render_height",
        channels,
        E::RENDER_H,
    )?;
    let pixels = wedge_algo::checked_resident_product(
        family,
        "stacked_channels × render_height × render_width",
        pixels,
        E::RENDER_W,
    )?;
    Ok((channels, pixels))
}

/// The observation a resident pixel trainer stacks: one `pixels` component of
/// `FRAME_STACK × RENDER_C` channels over `RENDER_H × RENDER_W`, recorded as the run's
/// `obs_layout_fingerprint`.
pub(crate) fn obs_layout<E: ResidentPixelEnv>() -> crate::Result<ObsLayout> {
    let (channels, _) = pixel_dims::<E>("pixel")?;
    ObsLayout::pixels(channels, E::RENDER_H, E::RENDER_W)
}

fn validate_pixel_reinforce_config<E: ResidentPixelEnv>(
    config: &ResidentConfig,
    eval_steps: usize,
) -> crate::Result<(usize, usize)> {
    wedge_algo::validate_resident_schedule(
        "reinforce_pixel",
        config.iterations,
        config.num_envs,
        config.rollout_steps,
    )?;
    validation::check_usize("resident.reinforce_pixel.hidden", config.hidden, 8, 512)?;
    validation::check_f64(
        "resident.reinforce_pixel.learning_rate",
        config.learning_rate,
        1.0e-5,
        1.0e-2,
    )?;
    validation::check_f32("resident.reinforce_pixel.gamma", config.gamma, 0.0, 0.999)?;
    wedge_algo::validate_resident_eval_steps("reinforce_pixel", eval_steps)?;
    let (channels, pixels) = pixel_dims::<E>("reinforce_pixel")?;
    wedge_algo::checked_resident_product(
        "reinforce_pixel",
        "rollout_steps × num_envs",
        config.rollout_steps,
        config.num_envs,
    )?;
    wedge_algo::checked_resident_product(
        "reinforce_pixel",
        "eval_steps × eval_num_envs",
        eval_steps,
        config.num_envs.min(RESIDENT_EVAL_LANES),
    )?;
    wedge_algo::validate_resident_discrete_shape(
        "reinforce_pixel",
        pixels,
        config.hidden,
        E::N_ACTIONS,
    )?;
    Ok((channels, pixels))
}

fn validate_pixel_dqn_config<E: ResidentPixelEnv>(
    config: &DqnConfig,
) -> crate::Result<(usize, usize)> {
    wedge_algo::validate_resident_schedule(
        "dqn_pixel",
        config.iterations,
        config.num_envs,
        config.collect_steps,
    )?;
    wedge_algo::validate_resident_eval_steps("dqn_pixel", config.eval_steps)?;
    validation::check_usize(
        "resident.dqn_pixel.eval_num_envs",
        config.eval_num_envs,
        1,
        1_024,
    )?;
    validation::check_usize("resident.dqn_pixel.hidden", config.hidden, 8, 512)?;
    validation::check_f64(
        "resident.dqn_pixel.learning_rate",
        config.learning_rate,
        1.0e-5,
        1.0e-2,
    )?;
    validation::check_f32("resident.dqn_pixel.gamma", config.gamma, 0.0, 0.999)?;
    validation::check_f32("resident.dqn_pixel.epsilon", config.epsilon, 0.0, 1.0)?;
    validation::check_usize(
        "resident.dqn_pixel.target_update_every",
        config.target_update_every,
        1,
        1_000_000,
    )?;
    validation::check_usize(
        "resident.dqn_pixel.eval_every",
        config.eval_every,
        0,
        1_000_000,
    )?;
    wedge_algo::validate_resident_update_count(
        "dqn_pixel",
        "updates_per_iter",
        config.updates_per_iter,
        64,
        true,
    )?;
    let cap = wedge_algo::validate_resident_replay(
        "dqn_pixel",
        config.replay_cap,
        config.num_envs,
        config.batch_size,
        ReplayCapacityPolicy::RequireLaneMultiple,
    )?;
    let (channels, pixels) = pixel_dims::<E>("dqn_pixel")?;
    wedge_algo::checked_resident_product(
        "dqn_pixel",
        "eval_steps × eval_num_envs",
        config.eval_steps,
        config.eval_num_envs,
    )?;
    let image_rows = wedge_algo::checked_resident_product(
        "dqn_pixel",
        "replay_cap × stacked_channels",
        cap,
        channels,
    )?;
    let image_rows = wedge_algo::checked_resident_product(
        "dqn_pixel",
        "replay_rows × render_height",
        image_rows,
        E::RENDER_H,
    )?;
    wedge_algo::checked_resident_product(
        "dqn_pixel",
        "replay_rows × render_width",
        image_rows,
        E::RENDER_W,
    )?;
    wedge_algo::validate_resident_discrete_shape("dqn_pixel", pixels, config.hidden, E::N_ACTIONS)?;
    Ok((channels, cap))
}

/// Greedy rollout of a PIXEL policy over the resident env's on-device render; returns the
/// completed-episode returns. The frame stack advances on the device first flags; rewards and
/// flags reach the host in batched reads.
fn greedy_episode_returns_pixel<E: ResidentPixelEnv + 'static>(
    net: &PixelNet,
    n: usize,
    steps: usize,
    seed: u64,
) -> crate::Result<Vec<f32>> {
    let dev = backend::device();
    let mut env = super::build_pixel_env::<E>(n, seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    env.try_reset_env().map_err(super::bridge_error)?;
    // Same frame-stack the trainer uses, so eval observations match training.
    let mut stacker = FrameStack::new(
        n,
        E::FRAME_STACK,
        E::RENDER_C,
        E::RENDER_H,
        E::RENDER_W,
        &dev,
    );
    stacker.push(
        resident_pixels(&env, n, &env_device)?,
        Tensor::<1, Int>::ones([n], &dev),
    );
    let mut columns = BatchedEpisodeColumns::new(&client, "pixel", n, steps);
    for t in 0..steps {
        let action = pixel_action_scores::<E>(net.forward(stacker.obs()), n)?.argmax(1);
        // SAFETY: an `argmax` over `[n, N_ACTIONS]` scores (checked above) lies in
        // `[0, N_ACTIONS)`, and this thread built both `action` and `env`.
        let step = unsafe { step_pixel_in_range(&mut env, &action) }?;
        stacker.push(
            step_pixels::<E>(&step, n, &env_device)?,
            super::step_first(&step, n, &env_device)?,
        );
        columns.push(&step, t + 1 == steps)?;
    }
    Ok(columns.returns())
}

/// Load a resident PIXEL policy checkpoint (`policy.safetensors`, a `PixelNet`) and run a greedy
/// rollout over the on-device render, returning the completed-episode returns.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `eval_steps` fails validation, an error if the checkpoint at
/// `ckpt_path` cannot be loaded into the configured network shape, and an error if the resident
/// environment cannot be built or the greedy rollout fails.
pub fn eval_pixel_resident<E: ResidentPixelEnv + 'static>(
    config: &ResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // An evaluation context (no
    // owned seed — the caller's config carries it into the family boundary) replaces the bare
    // lease. It adopts the process-wide lease, so `Busy` and its message are unchanged and
    // still precede validation and every device touch.
    RuntimeContext::admit_evaluation(|| {
        eval_pixel_resident_admitted::<E>(config, ckpt_path, eval_steps, None)
    })
}

pub(crate) fn eval_pixel_resident_admitted<E: ResidentPixelEnv + 'static>(
    config: &ResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    // pixel observations refuse the measurement opt-in, so this entry has no evaluation
    // action tap and pushes nothing.
    _measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    let (c, _pixels) = validate_pixel_reinforce_config::<E>(config, eval_steps)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let mut net = PixelNet::new(
        c,
        E::RENDER_H,
        E::RENDER_W,
        E::N_ACTIONS,
        config.hidden,
        &dev,
    );
    toolkit::load_module::<_>(&mut net, ckpt_path)?;
    greedy_episode_returns_pixel::<E>(
        &net.valid(),
        config.num_envs.min(RESIDENT_EVAL_LANES),
        eval_steps,
        eval_seed,
    )
}

/// Conv policy over the resident env's on-device pixel render: [`ConvEncoder`] + a linear head
/// to action logits.
#[derive(Module, Debug)]
struct PixelNet {
    encoder: ConvEncoder,
    head: Linear,
}

impl PixelNet {
    fn new(c: usize, h: usize, w: usize, n_actions: usize, hidden: usize, device: &Device) -> Self {
        Self {
            encoder: ConvEncoder::try_new_compat(c, h, w, hidden, device)
                .expect("validated network dimensions"),
            head: LinearConfig::new(hidden, n_actions).init(device),
        }
    }

    #[must_use]
    fn forward(&self, img: Tensor<4>) -> Tensor<2> {
        self.head
            .forward(activation::relu(self.encoder.forward(img)))
    }
}

/// Bridge a pixel-render LEASE (`[N, C, H, W]` f32) into a Burn `[N, C, H, W]` inner tensor —
/// zero-copy, the shape a Conv2d wants, after checking the lease against the ENV's device selector.
/// `c/h/w` are the env's raw render dims (NOT the stacked channel count) — hardcoding CartPole's
/// would mis-shape a different env's render. See [`super::bridge_lease`].
fn bridge_pixels(
    buffer: CubeClWgpuBuffer,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<4>> {
    Ok(Tensor::from_primitive::<Wgpu>(super::bridge_lease(
        buffer,
        [n, c, h, w],
        DeviceDType::F32,
        device,
        DType::F32,
    )?))
}

/// A resident pixel env's CURRENT render, leased and bridged.
fn resident_pixels<E: ResidentPixelEnv>(
    env: &E,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<4>> {
    bridge_pixels(
        env.render_packed_buffer().map_err(super::bridge_error)?,
        n,
        E::RENDER_C,
        E::RENDER_H,
        E::RENDER_W,
        device,
    )
}

/// A resident pixel transition's post-step `[N, C, H, W]` render, bridged. It holds the values a
/// fresh render lease of the stepped env packs.
fn step_pixels<E: ResidentPixelEnv>(
    step: &DeviceStep,
    n: usize,
    device: &WgpuDevice,
) -> crate::Result<Tensor<4>> {
    bridge_pixels(
        step.observation_buffer().map_err(super::bridge_error)?,
        n,
        E::RENDER_C,
        E::RENDER_H,
        E::RENDER_W,
        device,
    )
}

/// REINFORCE over PIXEL observations rendered on-device by the resident collector — the pixel
/// wedge.
///
/// Structurally identical to [`super::train_reinforce_resident`] but the observation is the env's
/// `[N, C, H, W]` render (bridged to a conv net for both collection and the update), so the renders
/// never leave the GPU. Returns the per-iteration mean completed-episode return — the env and its
/// frame stack persist across iterations, so an episode spanning several rollouts is reported whole
/// rather than clipped to `rollout_steps`.
///
/// Same caveat as the state-vector twin: a window in which no lane closes an episode reports the
/// mean IN-PROGRESS return instead (`mean_episode_return_carry`), so a policy whose episodes outlast
/// the rollout yields a curve climbing by exactly `rollout_steps` per iteration — an arithmetic
/// ramp, not a measurement. [`eval_pixel_resident`] gives completed-episode returns there.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment
/// cannot be built or a rollout or update step fails.
pub fn train_reinforce_resident_pixel<E: ResidentPixelEnv + 'static>(
    config: &ResidentConfig,
) -> crate::Result<Vec<f32>> {
    // The family training context owns this run — see [`eval_pixel_resident`].
    // The two pixel-REINFORCE entries share this file with the pixel-DQN pair; splitting one file
    // across two family locks would put two workers in it.
    RuntimeContext::admit_family_training(config.seed, || {
        train_reinforce_resident_pixel_admitted::<E>(config)
    })
}

pub(crate) fn train_reinforce_resident_pixel_admitted<E: ResidentPixelEnv + 'static>(
    config: &ResidentConfig,
) -> crate::Result<Vec<f32>> {
    Ok(run_reinforce_resident_pixel_admitted::<E>(config, None, None, None)?.curve)
}

/// [`train_reinforce_resident_pixel`] with optional checkpointing (see
/// [`super::run_reinforce_resident`]). `resume` warm-starts the conv net; `ckpt_dir` saves it.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, an error if `ckpt_dir` cannot be opened for
/// writing or the `resume` state cannot be loaded, and an error if the resident environment cannot
/// be built, a rollout or update step fails, or the checkpoint cannot be saved.
pub fn run_reinforce_resident_pixel<E: ResidentPixelEnv + 'static>(
    config: &ResidentConfig,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context owns this run — see [`train_reinforce_resident_pixel`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_pixel_reinforce_config::<E>(config, config.rollout_steps)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_reinforce_resident_pixel_admitted::<E>(
        config,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "pixel runs reject a measurement request by presence and intentionally do not consume its sink"
)]
pub(crate) fn run_reinforce_resident_pixel_admitted<E: ResidentPixelEnv + 'static>(
    config: &ResidentConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    if measurement_events.is_some() {
        return Err(crate::OniroError::InvalidConfig(
            "smoothing.measure: resident pixel REINFORCE has no action-measurement tap".to_string(),
        ));
    }
    train_reinforce_resident_pixel_impl::<E>(config, ckpt_dir, resume)
}

#[expect(
    clippy::many_single_char_names,
    reason = "names follow the `[N, k·C, H, W]` frame-stack tensor-shape notation"
)]
#[expect(
    clippy::cast_possible_wrap,
    reason = "Each collected row offset selects a concatenated resident image; the GPU gather consumes Burn `Int` (i32) indices in this minibatch loop."
)]
#[expect(
    clippy::too_many_lines,
    reason = "keeps the fixed rollout, tensor export, and REINFORCE update together"
)]
fn train_reinforce_resident_pixel_impl<E: ResidentPixelEnv + 'static>(
    config: &ResidentConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    let (c, _pixels) = validate_pixel_reinforce_config::<E>(config, config.rollout_steps)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    let dev = backend::device();
    let n = config.num_envs;
    let k = config.rollout_steps;
    let (h, w, na) = (E::RENDER_H, E::RENDER_W, E::N_ACTIONS);
    dev.seed(config.seed);

    let mut policy = PixelNet::new(c, h, w, na, config.hidden, &dev);
    let mut optim = AdamConfig::new().init();
    if let Some(dir) = resume {
        (policy, optim) = super::load_full_state(policy, optim, &dir.join("checkpoints"))?;
    }
    let mut curve = Vec::with_capacity(config.iterations);

    // ONE resident env + ONE frame stack for the whole run, matching the state-vector REINFORCE next
    // door (see [`super::train_reinforce_resident`] for why rebuilding them each iteration restarted
    // every lane at an episode start and so hard-capped the curve at `rollout_steps`). The stack is
    // primed HERE, where every lane genuinely is an episode start; its `first`-masked refill already
    // handles every later boundary, including one landing mid-rollout. The pixel DQN below has kept
    // its env + stack outside the loop all along — this is the same discipline.
    let mut env = super::build_pixel_env::<E>(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    // Device-only reset (no host read); a provider failure stops the run here.
    env.try_reset_env().map_err(super::bridge_error)?;
    let mut stacker = FrameStack::new(n, E::FRAME_STACK, E::RENDER_C, h, w, &dev);
    stacker.push(
        super::collect_result(resident_pixels(&env, n, &env_device))?,
        Tensor::<1, Int>::ones([n], &dev),
    );
    // Per-lane accumulating episode return, persisting across iterations now that an episode can
    // span rollouts (see [`wedge::mean_episode_return_carry`]).
    let mut ep_ret = vec![0.0f32; n];

    let client = wedge::wgpu_client(&env_device);
    for iteration in 0..config.iterations {
        let mut obs_stacks: Vec<Tensor<4>> = Vec::with_capacity(k);
        let mut action_tensors: Vec<Tensor<2, Int>> = Vec::with_capacity(k);
        let mut reward_handles: Vec<Handle> = Vec::with_capacity(k);
        let mut first_handles: Vec<Handle> = Vec::with_capacity(k);

        let policy_valid = policy.valid();
        for _ in 0..k {
            let s = stacker.obs();
            let logits = pixel_action_scores::<E>(policy_valid.forward(s.clone()), n);
            let action_t = super::gumbel_max_sample(super::collect_result(logits)?, &dev);
            // SAFETY: a Gumbel-max sample over `[n, N_ACTIONS]` logits (checked above) is an
            // `argmax` kernel output in `[0, N_ACTIONS)`, built on the thread that built `env`.
            let step = unsafe { step_pixel_in_range(&mut env, &action_t) };
            let step = super::collect_result(step)?;
            stacker.push(
                super::collect_result(step_pixels::<E>(&step, n, &env_device))?,
                super::collect_result(super::step_first(&step, n, &env_device))?,
            );

            obs_stacks.push(s);
            action_tensors.push(action_t);
            reward_handles.push(super::collect_result(super::step_reward_handle(&step))?);
            first_handles.push(super::collect_result(super::step_first_handle(&step))?);
        }

        // ONE blocking read of the rollout's reward and first-flag columns, as in the state-vector
        // twin; observations and actions stay on the device. Actions are row `t·n + lane`, the
        // order the update's flat rows use.
        let action_all = Tensor::cat(
            action_tensors.into_iter().map(|a| a.reshape([n])).collect(),
            0,
        );
        let mut handles = reward_handles;
        handles.extend(first_handles);
        let bytes = client
            .read(handles)
            .map_err(|error| REINFORCE_ERRORS.backend(ExecMode::Native, "rollout read", error))
            .map_err(super::collect_error)?;
        if bytes.len() != 2 * k {
            return Err(super::collect_error(REINFORCE_ERRORS.component(
                ExecMode::Native,
                &format!(
                    "rollout read returned {} buffers, expected {}",
                    bytes.len(),
                    2 * k
                ),
            )));
        }
        let rewards: Vec<Vec<f32>> = bytes[..k]
            .iter()
            .map(|b| f32::from_bytes(b).to_vec())
            .collect();
        let firsts: Vec<Vec<u32>> = bytes[k..]
            .iter()
            .map(|b| u32::from_bytes(b).to_vec())
            .collect();

        // Truncated Monte-Carlo returns-to-go, the window horizon credited as terminal — the same
        // deliberate choice the state-vector REINFORCE documents, for the same reason (no value
        // function to bootstrap the boundary with).
        let returns = returns::discounted_returns_to_go(&rewards, &firsts, config.gamma);
        // The rows the update may train on (t-major, row t*N + lane): every row EXCEPT the kernel's
        // autoreset launches, exactly as [`super::train_reinforce_resident`] — `obs_stacks[t]` is the
        // frame stack read BEFORE the launch, so on an autoreset row it is the finished episode's
        // TERMINAL frames, the action was discarded and r = 0, while `discounted_returns_to_go`
        // credits the row with γ × the NEXT episode's return. See [`training_rows`].
        let rows = super::training_rows(&firsts, n, k);
        let mut returns_flat: Vec<f32> = Vec::with_capacity(rows.len());
        for &row in &rows {
            returns_flat.push(returns[row / n][row % n]);
        }
        returns::normalize_in_place(&mut returns_flat);
        // Whole-episode metric with the per-lane partial carried across windows — the env persists,
        // so an episode outliving a rollout must still be reported once, whole.
        let point = wedge::mean_episode_return_carry(&rewards, &firsts, n, k, &mut ep_ret);
        curve.push(point);

        if config.update && !rows.is_empty() {
            let b = rows.len();
            let obs_parts: Vec<Tensor<4>> =
                obs_stacks.into_iter().map(Tensor::from_inner).collect();
            let row_i: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
            let row_index = Tensor::<1, Int>::from_ints(row_i.as_slice(), &dev);
            // [K*N, k·C, H, W] gathered down to the trained rows (stays device-resident).
            let obs_batch = Tensor::cat(obs_parts, 0).select(0, row_index.clone());
            // The trained rows' actions, gathered on the device as an untracked constant.
            let action_index = Tensor::<1, Int>::from_inner(action_all.without_autodiff())
                .select(0, row_index)
                .reshape([b, 1]);
            let return_batch = Tensor::<1>::from_data(TensorData::new(returns_flat, [b]), &dev);

            let loss =
                super::reinforce_policy_loss(policy.forward(obs_batch), action_index, return_batch);

            let gradients = loss.backward();
            let gradients = GradientsParams::from_grads(gradients, &policy);
            policy = optim.step(config.learning_rate, policy, gradients);
        }

        // The run orchestrator's per-iteration seam — see the state-vector twin
        // [`super::train_reinforce_resident`]. This path pushes a curve point EVERY iteration.
        progress::resident_tick(iteration as u64, Some(point))?;
    }

    let saved = super::save_full_state(policy, &optim, ckpt_dir)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    Ok(ResidentRun {
        curve,
        checkpoints: saved,
    })
}

/// Device-resident frame-stack wrapper: keeps the last `k` rendered frames as one `[N, k·C, H, W]`
/// Burn tensor on the compute backend, so a conv policy reads velocity from consecutive frames.
/// [`Self::push`] shifts in a fresh `[N, C, H, W]` frame (oldest dropped); a lane flagged `first`
/// (episode start) has its whole `k`-frame history refilled with the new frame, so velocity never
/// crosses an episode boundary. All ops run on-device (the `first` flags arrive as a device
/// tensor) — no host sync, preserving residency. The plain counterpart to a baked lookahead:
/// temporality lives in the wrapper, the env renders one truthful frame.
struct FrameStack {
    /// `[N, k·C, H, W]`, most-recent frame in the last `C` channels.
    stack: Tensor<4>,
    n: usize,
    k: usize,
    c: usize,
    h: usize,
    w: usize,
}

impl FrameStack {
    #[expect(
        clippy::many_single_char_names,
        reason = "names follow the `[N, k·C, H, W]` frame-stack tensor-shape notation"
    )]
    fn new(n: usize, k: usize, c: usize, h: usize, w: usize, device: &Device) -> Self {
        Self {
            stack: Tensor::zeros([n, k * c, h, w], device),
            n,
            k,
            c,
            h,
            w,
        }
    }

    /// Append a fresh `[N, C, H, W]` frame (drop the oldest); refill the whole history of any lane
    /// flagged `first` with the new frame. `first` is a device `[N]` int tensor (1 = episode
    /// start), so the reset is masked on-device with no host read.
    #[expect(
        clippy::many_single_char_names,
        reason = "names follow the `[N, k·C, H, W]` frame-stack tensor-shape notation"
    )]
    fn push(&mut self, frame: Tensor<4>, first: Tensor<1, Int>) {
        let (n, c, h, w) = (self.n, self.c, self.h, self.w);
        let kc = self.k * c;
        // Shift: keep the newest (k-1) frames, append the fresh one as most-recent.
        let shifted = if self.k == 1 {
            frame.clone()
        } else {
            let keep = self.stack.clone().slice([0..n, c..kc, 0..h, 0..w]);
            Tensor::cat(vec![keep, frame.clone()], 1)
        };
        // Reset lanes: all k slots = the fresh frame (zero inferred velocity at spawn).
        let reset_fill = frame.repeat_dim(1, self.k);
        // Per-lane reset mask expanded to full shape, then an arithmetic blend (avoids relying on
        // mask_where broadcasting): stack = shifted·(1-m) + reset_fill·m.
        let m = first
            .float()
            .reshape([n, 1, 1, 1])
            .repeat_dim(1, kc)
            .repeat_dim(2, h)
            .repeat_dim(3, w);
        let keep_mask = m.clone().mul_scalar(-1.0).add_scalar(1.0);
        self.stack = shifted.mul(keep_mask) + reset_fill.mul(m);
    }

    /// The current `[N, k·C, H, W]` stacked observation.
    #[must_use]
    fn obs(&self) -> Tensor<4> {
        self.stack.clone()
    }
}

/// Off-policy DQN over PIXEL observations rendered on-device — DQN-from-pixels, fully resident.
///
/// The conv analogue of [`super::train_dqn_resident`]: ε-greedy conv-Q collection into a device
/// pixel replay + a fixed-minibatch Double-DQN + Huber update. The `PixelNet` doubles as the Q-net
/// (its linear head reads out per-action values). Returns the per-iteration greedy-eval curve.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, and an error if the resident environment
/// cannot be built or a collection, update or evaluation step fails.
pub fn train_dqn_resident_pixel<E: ResidentPixelEnv + 'static>(
    config: &DqnConfig,
) -> crate::Result<Vec<f32>> {
    // The runtime context owns this run — see [`eval_pixel_resident`].
    RuntimeContext::admit_family_training(config.seed, || {
        train_dqn_resident_pixel_admitted::<E>(config)
    })
}

pub(crate) fn train_dqn_resident_pixel_admitted<E: ResidentPixelEnv + 'static>(
    config: &DqnConfig,
) -> crate::Result<Vec<f32>> {
    Ok(run_dqn_resident_pixel_admitted::<E>(config, None, None, None)?.curve)
}

/// [`train_dqn_resident_pixel`] with optional full-state checkpointing (see [`super::run_dqn_resident`]).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails validation, an error if `ckpt_dir` cannot be opened for
/// writing or the `resume` state cannot be loaded, and an error if the resident environment cannot
/// be built, a collection, update or evaluation step fails, or the checkpoint cannot be saved.
pub fn run_dqn_resident_pixel<E: ResidentPixelEnv + 'static>(
    config: &DqnConfig,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context owns this run — see [`train_dqn_resident_pixel`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_pixel_dqn_config::<E>(config)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_dqn_resident_pixel_admitted::<E>(
        config,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "pixel runs reject a measurement request by presence and intentionally do not consume its sink"
)]
pub(crate) fn run_dqn_resident_pixel_admitted<E: ResidentPixelEnv + 'static>(
    config: &DqnConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    if measurement_events.is_some() {
        return Err(crate::OniroError::InvalidConfig(
            "smoothing.measure: resident pixel DQN has no action-measurement tap".to_string(),
        ));
    }
    train_dqn_resident_pixel_impl::<E>(config, ckpt_dir, resume)
}

fn train_dqn_resident_pixel_impl<E: ResidentPixelEnv + 'static>(
    config: &DqnConfig,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    use rand::SeedableRng;
    let (c, cap) = validate_pixel_dqn_config::<E>(config)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    let eval_seed = validation::wrapping_seed(config.seed, 9973)?;
    let dev = backend::device();
    dev.seed(config.seed);
    let n = config.num_envs;
    let mut rng = StdRng::seed_from_u64(config.seed);

    // Conv/replay dims come from the env's render + its recommended frame-stack (E::FRAME_STACK ·
    // RENDER_C channels). CartPole → k=1 (its baked render is self-sufficient); a real image env
    // (Flappy) → k=4, so velocity is recoverable by differencing frames.
    let (h, w, na) = (E::RENDER_H, E::RENDER_W, E::N_ACTIONS);

    // The same learner the state-vector face uses — one Double-DQN + Huber
    // update, one ε schedule, one target-sync cadence, one Adam step — with only the net BUILD and
    // the two Q reads supplied per face. `D = 4`: this face's observations are `[batch, k·C, H, W]`.
    let mut learner: DqnLearner<PixelNet> =
        DqnLearner::try_new(&config.hyper(), &dev, resume, |dev| {
            PixelNet::new(c, h, w, na, config.hidden, dev)
        })?;

    // Image transitions: `[cap, k·C, H, W]` frames, the same replay as the state-vector face.
    let mut replay: TransitionReplay<4, 1> = TransitionReplay::new([cap, c, h, w], [cap], &dev);
    let mut env = super::build_pixel_env::<E>(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    // Device-only reset (no host read); a provider failure stops the run here.
    env.try_reset_env().map_err(super::bridge_error)?;
    // Frame-stack wrapper primed with the initial frame in every slot (all lanes are episode-start).
    let mut stacker = FrameStack::new(n, E::FRAME_STACK, E::RENDER_C, h, w, &dev);
    stacker.push(
        super::collect_result(resident_pixels(&env, n, &env_device))?,
        Tensor::<1, Int>::ones([n], &dev),
    );
    let mut eval_curve = Vec::new();

    for iteration in 0..config.iterations {
        // See the state-vector twin: one ε schedule, owned by the learner.
        let eps = learner.epsilon_at(iteration);

        // ---- Collect: ε-greedy conv-Q rollout on-device; image transitions pushed to the
        // device pixel replay. The renders never leave the GPU. ----
        let q_valid = learner.online_valid();
        for _ in 0..config.collect_steps {
            let obs_t = stacker.obs();
            // The exploration policy is the learner's (one site, shared with the state-vector
            // face); the conv-Q read is this face's own, on its own net and observation rank.
            let scores = pixel_action_scores::<E>(q_valid.forward(obs_t.clone()), n);
            let action_t =
                learner::epsilon_greedy_actions(super::collect_result(scores)?, eps, &dev);
            // SAFETY: both ε-greedy branches are `argmax` kernel outputs over the `[n, N_ACTIONS]`
            // Q values (checked above), so every value lies in `[0, N_ACTIONS)`; this thread built
            // `action_t` and `env`.
            let step = unsafe { step_pixel_in_range(&mut env, &action_t) };
            let step = super::collect_result(step)?;

            let first_t = super::collect_result(super::step_first(&step, n, &env_device))?;
            let reward_t = super::collect_result(super::step_reward(&step, n, &env_device))?;
            let done_t = super::transition_done(
                super::collect_result(super::step_terminated(&step, n, &env_device))?.float(),
                first_t.clone().float(),
            );
            // Advance the stack with the post-step frame; reset lanes refill their history.
            stacker.push(
                super::collect_result(step_pixels::<E>(&step, n, &env_device))?,
                first_t,
            );
            let next_obs_t = stacker.obs();
            replay.push(obs_t, action_t.reshape([n]), reward_t, next_obs_t, done_t);
        }

        // ---- Update: FIXED minibatch Double-DQN + Huber; cost independent of num_envs ----
        // The whole schedule is the learner's; this face contributes its pixel storage and its two
        // conv-Q reads. See the state-vector twin.
        learner.run_updates(
            replay.filled(),
            &mut rng,
            &dev,
            |idx| {
                let (observation, action, reward, next_observation, done) = replay.sample(idx);
                learner::Transitions {
                    observation,
                    action,
                    reward,
                    next_observation,
                    done,
                }
            },
            PixelNet::forward,
            PixelNet::forward,
        );

        learner.sync_target_if_due(iteration);

        // Kept alongside the push so the tick below can report THIS iteration's eval — see the
        // state-vector twin [`super::train_dqn_resident`].
        let mut evaluated = None;
        if super::eval_due(config.eval_every, iteration, config.iterations) {
            let returns = greedy_episode_returns_pixel::<E>(
                &learner.online_valid(),
                config.eval_num_envs,
                config.eval_steps,
                eval_seed,
            )
            .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            let point = super::mean_or_zero(&returns);
            evaluated = Some(point);
            eval_curve.push(point);
        }
        // The run orchestrator's per-iteration seam — see the state-vector twin.
        progress::resident_tick(iteration as u64, evaluated)?;
    }

    let saved = learner
        .save(ckpt_dir)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    Ok(ResidentRun {
        curve: eval_curve,
        checkpoints: saved,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::RuntimeContext;
    use gymnasium::envs::WgpuResidentCartPole;
    use std::thread;
    use std::time::Duration;

    /// The pixel half of
    /// `super::super::dqn::tests::dqn_direct_entries_enter_through_the_runtime_context` — every
    /// direct entry in this MIXED-FAMILY file (two pixel-REINFORCE trainers, two pixel-DQN
    /// trainers, and the shared pixel evaluator) enters through the private
    /// [`crate::runtime::RuntimeContext`] adopts one process-wide lease, so a held
    /// family context refuses all five with the exact same `Busy` before validation or any device
    /// work. The source-scan test that pins this file's context counts lives next to the
    /// family's other entries, in [`super::super::dqn`].
    #[test]
    fn pixel_direct_entries_enter_through_the_runtime_context() {
        let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
        let resident = ResidentConfig::default();
        let dqn = DqnConfig::default();
        let context = loop {
            match RuntimeContext::for_family_training(resident.seed) {
                Ok(context) => break context,
                Err(crate::OniroError::Busy) => {
                    // Tolerate a transient hold by a fail-fast lib test that does not take
                    // `test_rng_guard` (see `crate::runtime::context::tests`).
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            }
        };

        let busy = train_reinforce_resident_pixel::<WgpuResidentCartPole>(&resident)
            .expect_err("a held context must refuse a second direct run");
        assert!(matches!(busy, crate::OniroError::Busy));
        assert_eq!(
            busy.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(matches!(
            run_reinforce_resident_pixel::<WgpuResidentCartPole>(
                &resident,
                Path::new("no-such-ckpt-dir"),
                None
            ),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            train_dqn_resident_pixel::<WgpuResidentCartPole>(&dqn),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            run_dqn_resident_pixel::<WgpuResidentCartPole>(
                &dqn,
                Path::new("no-such-ckpt-dir"),
                None
            ),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            eval_pixel_resident::<WgpuResidentCartPole>(&resident, Path::new("no-such-policy"), 16),
            Err(crate::OniroError::Busy)
        ));
        assert!(
            matches!(
                crate::try_acquire_runtime_lease().map(|_| ()),
                Err(crate::OniroError::Busy)
            ),
            "the public runtime-lease seam must see the family context's hold — one guard, not two"
        );
        drop(context);
    }

    /// The pixel wedge carries the state-vector trainer's persistence discipline: ONE env and ONE
    /// frame stack for the whole run, so an episode may outlive a rollout and be CLOSED by a later
    /// window. Rebuilding them each iteration restarted every lane at an episode start, which made
    /// that arithmetically impossible: no window ever saw a completion, so
    /// `mean_episode_return_carry` reported its in-progress fallback every time and the curve became
    /// the exact ramp `(i + 1) · rollout_steps` — which CLEARS the window at index 1, so only a
    /// departure from the ramp discriminates the two. See the twin assertion in
    /// [`super::super::reinforce`], `resident_reinforce_episodes_outlive_the_rollout_window`, for the
    /// full argument. `update: false` keeps the conv weights fixed, so this measures collection only.
    #[test]
    fn resident_pixel_reinforce_episodes_outlive_the_rollout_window() {
        let _guard = crate::test_rng_guard(); // serialise on the process-global cubecl seed RNG
        let config = ResidentConfig {
            iterations: 12,
            num_envs: 32,
            rollout_steps: 4,
            hidden: 16,
            update: false,
            ..Default::default()
        };
        let curve = train_reinforce_resident_pixel::<WgpuResidentCartPole>(&config)
            .expect("valid resident pixel config must train");
        let cap = config.rollout_steps as f32;
        // The ramp points are exact small integers in f32 (`32 · 48 / 32`), so 1e-3 is pure slack.
        assert!(
            curve
                .iter()
                .enumerate()
                .any(|(i, &point)| (point - (i + 1) as f32 * cap).abs() > 1e-3),
            "a persistent env + frame stack must CLOSE episodes that earlier windows opened; a curve \
             that is exactly the {cap}-per-iteration ramp is the no-completion fallback reporting \
             in-progress returns, i.e. every lane was restarted each iteration: {curve:?}"
        );
    }

    /// `FrameStack` allocates `[N, k*C, H, W]`, shifts oldest history on push, and refills reset lanes.
    #[test]
    fn frame_stack_sizes_and_shifts_multi_channel_history() {
        let _guard = crate::test_rng_guard();
        let dev = backend::device();
        let mut stacker = FrameStack::new(2, 4, 3, 2, 2, &dev);
        assert_eq!(stacker.obs().dims(), [2, 12, 2, 2]);

        let frame1 = Tensor::<4>::ones([2, 3, 2, 2], &dev);
        let first1 = Tensor::<1, Int>::from_ints([1, 1], &dev);
        stacker.push(frame1, first1);
        assert_eq!(stacker.obs().dims(), [2, 12, 2, 2]);

        let frame2 = Tensor::<4>::ones([2, 3, 2, 2], &dev).mul_scalar(2.0);
        let first2 = Tensor::<1, Int>::from_ints([0, 1], &dev);
        stacker.push(frame2, first2);
        assert_eq!(stacker.obs().dims(), [2, 12, 2, 2]);

        let data = stacker
            .obs()
            .into_data()
            .try_to_vec::<f32>()
            .expect("frame stack export must succeed");
        let mut expected = Vec::with_capacity(2 * 12 * 2 * 2);
        expected.extend_from_slice(&[1.0; 9 * 4]);
        expected.extend_from_slice(&[2.0; 3 * 4]);
        expected.extend_from_slice(&[2.0; 12 * 4]);
        assert_eq!(data, expected);
    }
}
