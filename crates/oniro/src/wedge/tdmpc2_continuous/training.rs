//! The implementation behind [`super`]; the parent module only re-exports it.

use burn::module::Module;
use burn::optim::{AdamConfig, ModuleOptimizer};
use cubecl::server::Handle;
use rand::RngExt;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use std::path::Path;

use crate::toolkit::nets::{ContinuousNets, LatentModel, QSAEnsemble, TanhGaussianPolicy};
use crate::toolkit::{self, backend, checkpoint, nets};

use gymnasium::envs::ResidentContinuousEnv;

use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::progress;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::wedge::exec::{
    AdmittedAction, ExecMode, IterationHooks, ResidentErrors, overlay_snapshot, step_admitted_on,
};
use crate::wedge::{ContinuousDeviceRing, ResidentEvalControls, ResidentRun};
use crate::wedge_algo::{RESIDENT_EVAL_LANES, ReplayCapacityPolicy};
use crate::{tdmpc2, validation, wedge, wedge_algo};
use cubecl::future;
use std::mem;

pub(super) const ERRORS: ResidentErrors = ResidentErrors::new("continuous TD-MPC2");

/// Hyper-parameters for [`train_tdmpc2_resident_continuous`].
///
/// Mirrors the CPU [`crate::tdmpc2_continuous::TdMpc2ContinuousConfig`]'s model / planner / loss
/// knobs (its tuned swept values are the defaults) plus the resident-collector shape (parallel
/// envs, a device ring, prefill/rollout *step* schedules, high updates-per-iter).
#[derive(Debug)]
pub struct TdMpc2ResidentContinuousConfig {
    /// Training iterations (collect + fixed updates per iteration).
    pub iterations: usize,
    /// Parallel resident-collection lanes (fills the ring fast; the "large N").
    pub num_envs: usize,
    /// On-device steps collected into the ring per iteration.
    pub rollout_steps: usize,
    /// Random-action steps collected before ANY update (uniform prefill on `[low, high]`).
    pub prefill_steps: usize,
    /// Latent width (the tanh-bounded latent `z`).
    pub latent: usize,
    /// MLP hidden width for every head.
    pub hidden: usize,
    /// Q-ensemble size (clipped double-Q min over these for the TD target).
    pub num_q: usize,
    /// MPPI planning horizon (Gaussian action-sequence length).
    pub plan_horizon: usize,
    /// Training latent-rollout length `w` (the window loss rolls the dynamics this many steps).
    /// `1` = single-transition training (the CPU default).
    pub train_horizon: usize,
    /// Adam learning rate over the combined model + Q loss.
    pub learning_rate: f64,
    /// Policy-prior learning rate (its own Adam optimiser).
    pub policy_lr: f64,
    /// L2-norm clip applied to each parameter's gradient separately before every model+value
    /// optimiser step (`Some(1.0)` default, `None` unclipped). THE DECISIVE stabiliser on the CPU
    /// agent (solve-then-forget without it). The `[tdmpc2_continuous] grad_clip` setting maps here,
    /// with `0` as `None`.
    pub grad_clip: Option<f32>,
    /// FIXED window-minibatch size (independent of `num_envs` — the point of the wedge).
    pub batch_size: usize,
    /// Gradient updates per iteration. The CPU DECISIVE lever — continuous value learning needs a
    /// far higher update-to-transition ratio than discrete (the CPU used ~60/round).
    pub updates_per_iter: usize,
    /// Discount factor.
    pub gamma: f32,
    /// EMA rate for the target Q-ensemble (Polyak retention).
    pub q_ema_tau: f32,
    /// Weight on the latent-dynamics consistency loss.
    pub consistency_coef: f32,
    /// Weight on the predicted-reward loss.
    pub reward_coef: f32,
    /// Weight on the continuation-prediction loss.
    pub continue_coef: f32,
    /// Weight on the summed ensemble TD-value loss (per Q head).
    pub value_coef: f32,
    /// Entropy-proxy coefficient on the policy's mean `log_std`.
    pub entropy_coef: f32,
    /// Multiplier on env rewards BEFORE they enter replay (Pendulum: the CPU used ~1 with the
    /// swept defaults; evaluation always reports RAW returns).
    pub reward_scale: f32,
    /// Up-weight the rare terminal class in the continuation BCE.
    pub continue_pos_weight: f64,
    /// MPPI: sampled action sequences per iteration.
    pub plan_samples: usize,
    /// MPPI: additional policy-prior rollouts per iteration.
    pub plan_pi_samples: usize,
    /// MPPI: elites refitting the Gaussian.
    pub plan_elites: usize,
    /// MPPI: refinement iterations.
    pub plan_iters: usize,
    /// MPPI inverse temperature: multiplies the elite score gap before softmax refitting.
    pub plan_temperature: f32,
    /// MPPI: initial per-step std, as a fraction of the action half-range.
    pub plan_init_std: f32,
    /// MPPI: std floor, as a fraction of the action half-range.
    pub plan_min_std: f32,
    /// Collection-time exploration std floor, as a fraction of the action half-range: the executed
    /// action is sampled with at least this std even when the refitted plan variance has collapsed.
    pub explore_std: f32,
    /// Replay ring capacity in transitions (floored to a multiple of `num_envs`).
    pub replay_cap: usize,
    /// Greedy-eval cadence in iterations: evaluates after iteration 0, every later iteration whose
    /// zero-based index is a multiple of this value, and the last iteration; zero disables
    /// evaluation. The returned curve holds one point per evaluation.
    pub eval_every: usize,
    /// Greedy-eval horizon in steps.
    pub eval_steps: usize,
    /// RNG seed.
    pub seed: u64,
    /// Run the gradient update (`true`). `false` collects only (fixed weights) — a diagnostic knob.
    pub update: bool,
}

impl Default for TdMpc2ResidentContinuousConfig {
    fn default() -> Self {
        Self {
            iterations: 300,
            num_envs: 64,
            rollout_steps: 16,
            prefill_steps: 4000,
            latent: 50,
            hidden: 128,
            num_q: 2,
            plan_horizon: 5,
            train_horizon: 1,
            learning_rate: 3e-4,
            policy_lr: 3e-4,
            grad_clip: Some(1.0),
            batch_size: 128,
            updates_per_iter: 40,
            gamma: 0.99,
            q_ema_tau: 0.99,
            consistency_coef: 1.0,
            reward_coef: 1.0,
            continue_coef: 1.0,
            value_coef: 1.0,
            entropy_coef: 1e-3,
            reward_scale: 1.0,
            continue_pos_weight: 5.0,
            plan_samples: 256,
            plan_pi_samples: 24,
            plan_elites: 32,
            plan_iters: 4,
            plan_temperature: 0.5,
            plan_init_std: 0.5,
            plan_min_std: 0.05,
            explore_std: 0.3,
            replay_cap: 64 * 512,
            eval_every: 10,
            eval_steps: 200,
            seed: 0,
            update: true,
        }
    }
}

pub(super) fn validate_resident_config<E: ResidentContinuousEnv>(
    config: &TdMpc2ResidentContinuousConfig,
    num_envs: usize,
    eval_steps: usize,
) -> crate::Result<usize> {
    validate_resident_config_inner::<E>(config, num_envs, eval_steps, true)
}

#[expect(
    clippy::too_many_lines,
    reason = "checks continuous predictive config, replay, planner, tensor sizes"
)]
fn validate_resident_config_inner<E: ResidentContinuousEnv>(
    config: &TdMpc2ResidentContinuousConfig,
    num_envs: usize,
    eval_steps: usize,
    validate_training_replay: bool,
) -> crate::Result<usize> {
    wedge_algo::validate_resident_schedule(
        "tdmpc2_continuous",
        config.iterations,
        num_envs,
        config.rollout_steps,
    )?;
    wedge_algo::validate_resident_eval_steps("tdmpc2_continuous", eval_steps)?;
    validation::check_usize("resident.tdmpc2_continuous.latent", config.latent, 8, 512)?;
    validation::check_usize("resident.tdmpc2_continuous.hidden", config.hidden, 16, 1024)?;
    validation::check_usize("resident.tdmpc2_continuous.num_q", config.num_q, 1, 8)?;
    validation::check_usize(
        "resident.tdmpc2_continuous.plan_horizon",
        config.plan_horizon,
        1,
        20,
    )?;
    validation::check_usize(
        "resident.tdmpc2_continuous.train_horizon",
        config.train_horizon,
        1,
        10,
    )?;
    validation::check_f64(
        "resident.tdmpc2_continuous.learning_rate",
        config.learning_rate,
        1.0e-5,
        1.0e-2,
    )?;
    validation::check_f64(
        "resident.tdmpc2_continuous.policy_lr",
        config.policy_lr,
        1.0e-5,
        1.0e-2,
    )?;
    validation::check_f32("resident.tdmpc2_continuous.gamma", config.gamma, 0.0, 0.999)?;
    validation::check_f32(
        "resident.tdmpc2_continuous.q_ema_tau",
        config.q_ema_tau,
        0.9,
        0.9999,
    )?;
    for (field, value) in [
        ("consistency_coef", config.consistency_coef),
        ("reward_coef", config.reward_coef),
        ("continue_coef", config.continue_coef),
        ("value_coef", config.value_coef),
        ("entropy_coef", config.entropy_coef),
        ("reward_scale", config.reward_scale),
    ] {
        validation::check_f32(
            &format!("resident.tdmpc2_continuous.{field}"),
            value,
            0.0,
            10.0,
        )?;
    }
    validation::check_f64(
        "resident.tdmpc2_continuous.continue_pos_weight",
        config.continue_pos_weight,
        1.0,
        50.0,
    )?;
    validation::check_usize(
        "resident.tdmpc2_continuous.plan_samples",
        config.plan_samples,
        1,
        2048,
    )?;
    validation::check_usize(
        "resident.tdmpc2_continuous.plan_pi_samples",
        config.plan_pi_samples,
        0,
        RESIDENT_EVAL_LANES,
    )?;
    validation::check_usize(
        "resident.tdmpc2_continuous.plan_elites",
        config.plan_elites,
        1,
        RESIDENT_EVAL_LANES,
    )?;
    validation::check_usize(
        "resident.tdmpc2_continuous.plan_iters",
        config.plan_iters,
        1,
        16,
    )?;
    validation::check_f32(
        "resident.tdmpc2_continuous.plan_temperature",
        config.plan_temperature,
        0.01,
        5.0,
    )?;
    validation::check_f32(
        "resident.tdmpc2_continuous.plan_init_std",
        config.plan_init_std,
        0.01,
        1.0,
    )?;
    validation::check_f32(
        "resident.tdmpc2_continuous.plan_min_std",
        config.plan_min_std,
        0.001,
        0.5,
    )?;
    validation::check_f32(
        "resident.tdmpc2_continuous.explore_std",
        config.explore_std,
        0.0,
        1.0,
    )?;
    if config.plan_min_std > config.plan_init_std {
        return Err(crate::OniroError::InvalidConfig(
            "resident.tdmpc2_continuous.plan_min_std must not exceed plan_init_std".into(),
        ));
    }
    let plan_samples = wedge_algo::checked_resident_sum(
        "tdmpc2_continuous",
        "plan_samples + plan_pi_samples",
        config.plan_samples,
        config.plan_pi_samples,
    )?;
    if config.plan_elites > plan_samples {
        return Err(crate::OniroError::InvalidConfig(
            "resident.tdmpc2_continuous.plan_elites must not exceed total planner samples".into(),
        ));
    }
    if plan_samples < 2 {
        return Err(crate::OniroError::InvalidConfig(
            "resident.tdmpc2_continuous.plan_samples + plan_pi_samples must be at least 2: the \
             resident planner keeps at most n - 1 of its n candidates as elites"
                .into(),
        ));
    }
    validation::check_usize(
        "resident.tdmpc2_continuous.eval_every",
        config.eval_every,
        0,
        1_000_000,
    )?;
    if let Some(grad_clip) = config.grad_clip {
        validation::check_f32("resident.tdmpc2_continuous.grad_clip", grad_clip, 0.1, 10.0)?;
    }
    wedge_algo::validate_resident_update_count(
        "tdmpc2_continuous",
        "updates_per_iter",
        config.updates_per_iter,
        64,
        config.update,
    )?;
    let cap = if validate_training_replay {
        let cap = wedge_algo::validate_resident_replay(
            "tdmpc2_continuous",
            config.replay_cap,
            num_envs,
            config.batch_size,
            ReplayCapacityPolicy::FloorToLaneMultiple,
        )?;
        wedge_algo::validate_resident_window_capacity(
            "tdmpc2_continuous",
            cap,
            num_envs,
            "train_horizon",
            config.train_horizon,
            config.update,
        )?;
        cap
    } else {
        wedge_algo::validate_resident_replay_capacity("tdmpc2_continuous", config.replay_cap)?;
        validation::check_usize(
            "resident.tdmpc2_continuous.batch_size",
            config.batch_size,
            1,
            2_048,
        )?;
        0
    };
    let train_width = wedge_algo::checked_resident_sum(
        "tdmpc2_continuous",
        "train_horizon + 1",
        config.train_horizon,
        1,
    )?;
    let planner_rows = wedge_algo::checked_resident_product(
        "tdmpc2_continuous",
        "num_envs × planner_samples",
        num_envs,
        plan_samples,
    )?;
    let planner_rows = wedge_algo::checked_resident_product(
        "tdmpc2_continuous",
        "planner_rows × plan_horizon",
        planner_rows,
        config.plan_horizon,
    )?;
    wedge_algo::checked_resident_product(
        "tdmpc2_continuous",
        "planner_rows × act_dim",
        planner_rows,
        E::ACT_DIM, // width from E::ACT_DIM, per-dim bounds; byte-neutral at action_dim = 1
    )?;
    wedge_algo::checked_resident_product(
        "tdmpc2_continuous",
        "batch_size × train_window",
        config.batch_size,
        train_width,
    )?;
    tdmpc2::planned_eval_host_budget(num_envs.min(RESIDENT_EVAL_LANES), eval_steps).map_err(
        |detail| {
            crate::OniroError::InvalidConfig(format!(
                "resident.tdmpc2_continuous.eval_steps {detail}"
            ))
        },
    )?;
    if validate_training_replay {
        wedge_algo::checked_resident_product(
            "tdmpc2_continuous",
            "replay_cap × observation_dim",
            cap,
            E::OBS_DIM,
        )?;
        wedge_algo::checked_resident_product(
            "tdmpc2_continuous",
            "replay_cap × act_dim",
            cap,
            E::ACT_DIM, // width from E::ACT_DIM, per-dim bounds; byte-neutral at action_dim = 1
        )?;
    }
    wedge_algo::validate_resident_continuous_shape(
        "tdmpc2_continuous",
        E::OBS_DIM,
        config.hidden,
        // Per-dim action width and bounds preserve scalar behavior when `action_dim = 1`.
        E::ACT_DIM,
        E::ACTION_LOW_PER_DIM,
        E::ACTION_HIGH_PER_DIM,
    )?;
    wedge_algo::checked_resident_product(
        "tdmpc2_continuous",
        "latent × hidden",
        config.latent,
        config.hidden,
    )?;
    Ok(cap)
}

/// Checkpoint-evaluation admission seam. Kept separate from training validation because its lane
/// count is an evaluator detail, independent of the checkpoint's replay geometry.
pub(super) fn validate_resident_eval_config<E: ResidentContinuousEnv>(
    config: &TdMpc2ResidentContinuousConfig,
    eval_steps: usize,
) -> crate::Result<()> {
    validate_resident_config_inner::<E>(config, RESIDENT_EVAL_LANES, eval_steps, false).map(|_| ())
}

pub(super) type ContinuousOptim = ModuleOptimizer;
pub(super) type PolicyOptim = ModuleOptimizer;

use super::planner::{ContinuousUpdateRequest, ResidentContinuousPlanner, ResidentPlanRequest};

/// Train continuous TD-MPC2 on the GPU-resident Pendulum collector and return the periodic greedy
/// planned-eval curve (mean episode return).
///
/// Observations stay device-resident during collection and the update. The MPPI planner processes
/// all `config.num_envs` latents in one batched on-device pass per step.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` fails validation, and any error from building the resident
/// environment or reading its device state during collection or evaluation.
pub fn train_tdmpc2_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &TdMpc2ResidentContinuousConfig,
) -> crate::Result<Vec<f32>> {
    // The runtime context owns lease admission and the family seed at this boundary.
    // It refuses a concurrent run before validation or device access.
    RuntimeContext::admit_family_training(config.seed, || {
        train_tdmpc2_resident_continuous_admitted::<E>(config, config.num_envs)
    })
}

fn train_tdmpc2_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &TdMpc2ResidentContinuousConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    Ok(run_tdmpc2_resident_continuous_admitted::<E>(config, num_envs, None, None, None)?.curve)
}

/// [`train_tdmpc2_resident_continuous`] with optional checkpointing. Saves the latent model, Q,
/// policy prior, both optimisers' moments, and the EMA target Q. `resume` warm-starts these states.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` fails validation, if `ckpt_dir` cannot be opened for writing, if
/// the `resume` state cannot be loaded, if building the resident environment or reading its
/// device state fails, or if writing the checkpoint fails.
pub fn run_tdmpc2_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &TdMpc2ResidentContinuousConfig,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context holds admission across this training call.
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_resident_config::<E>(config, config.num_envs, config.eval_steps)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_tdmpc2_resident_continuous_admitted::<E>(
        config,
        config.num_envs,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

pub(crate) fn run_tdmpc2_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &TdMpc2ResidentContinuousConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // A `Some` sink measures actions over the env's own action box and receives
    // one `action.smoothness` event per evaluation point; `None` is the unmeasured A/B-pinned path.
    let mut measurement_slot = match measurement_events {
        Some(_) => {
            let bounds = wedge::action_bounds::<E>();
            Some(ActionMeasurements::try_new(num_envs, Some(&bounds))?)
        }
        None => None,
    };
    // The native blocking adapter drives the shared body through cubecl's executor.
    future::block_on(tdmpc2_resident_continuous_body::<E>(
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

/// The async implementation body behind every resident continuous TD-MPC2 cell. The
/// discrete body's sibling (`crate::wedge::tdmpc2::tdmpc2_resident_body`, whose docs cover the adapter
/// split), generic over gymnasium's own `ResidentContinuousEnv` rather than the crate-private
/// discrete surface. That trait is ALREADY the production dispatch seam for two real shapes —
/// Pendulum (`OBS_DIM = 3`, box ±2) and MountainCarContinuous (`OBS_DIM = 2`, box ±1), both
/// reachable through `wedge_algo::run_tdmpc2_continuous` — so this body's generalization is
/// exercised by production cells, not a test-only adapter.
///
/// Wasm-safe by construction: every GPU→host read is `.await`ed, and on native those awaited reads
/// resolve on the same wgpu device through the same `read_async`. This body reads the MPPI
/// planner's final first-step `(mean, std)` export (once per planned collection step, and once per
/// eval step inside [`super::planner::greedy_plan_returns_on`]), the opt-in action-measurement
/// `first` flags (once per measured iteration) and the browser overlay snapshot. The windowed
/// update reads NOTHING to host —
/// [`super::planner::tdmpc2_continuous_update`] returns its loss as a lazy detached device tensor —
/// and the host RNG order (the prefill draws, the explore-noise draw, the replay-window draw and
/// the policy step's reparam noise) is unchanged.
///
/// Two continuous-only differences from the discrete body:
///   * every action is built on the host, so [`AdmittedAction::from_host`] checks it against the
///     box there and the step reads nothing back;
///   * collection is PLAN-then-SAMPLE on the host: the planner returns `(mean, std)` per lane and
///     the executed action is drawn from that Gaussian with the explore-std floor.
#[expect(
    clippy::too_many_lines,
    reason = "runs continuous resident planning, replay updates, and evaluation"
)]
pub(super) async fn tdmpc2_resident_continuous_body<E: ResidentContinuousEnv + 'static>(
    config: &TdMpc2ResidentContinuousConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    mode: ExecMode,
    mut hooks: IterationHooks<'_, '_>,
    measurement_slot: &mut Option<ActionMeasurements>,
) -> crate::Result<ResidentRun> {
    use cubecl::CubeElement;
    use rand::SeedableRng;
    let mut action_measurements = measurement_slot.take();
    // Validate BEFORE any device work, so a rejected config never has to bring a GPU adapter up
    // first (and the error path stays exercisable without one).
    let cap = validate_resident_config::<E>(config, num_envs, config.eval_steps)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    if let Some(measurements) = action_measurements.as_mut() {
        if config.eval_every == 0 {
            // Intervals close on evaluation points; with none, every measured decision would be lost.
            return Err(ERRORS.component(mode, "action measurement requires a nonzero eval_every"));
        }
        for lane in 0..num_envs {
            wedge::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let dev = backend::device();
    dev.seed(config.seed);
    let (n, obs_dim, action_dim) = (num_envs, E::OBS_DIM, E::ACT_DIM);
    let mut rng = StdRng::seed_from_u64(config.seed);
    // Per-dim bounds preserve the scalar range when `action_dim = 1`.
    let half_range: Vec<f32> = E::ACTION_LOW_PER_DIM
        .iter()
        .zip(E::ACTION_HIGH_PER_DIM)
        .map(|(&lo, &hi)| 0.5 * (hi - lo))
        .collect();

    // The optimised nets: latent world model + Q(z,a) ensemble, under ONE grad-clip Adam; the policy
    // prior under its own Adam (the paper's layout, mirrored from the CPU continuous agent).
    let mut nets: ContinuousNets = ContinuousNets {
        model: LatentModel::new(
            obs_dim,
            action_dim,
            config.latent,
            config.hidden,
            &dev,
            None,
        ),
        q: QSAEnsemble::new(config.num_q, config.latent, action_dim, config.hidden, &dev),
    };
    let mut policy = TanhGaussianPolicy::new(config.latent, action_dim, config.hidden, &dev);
    let mut optim: ContinuousOptim = nets::adam_config(config.grad_clip).init();
    let mut pi_optim: PolicyOptim = AdamConfig::new().init();
    if let Some(dir) = resume {
        (nets, policy, optim, pi_optim) = load_full_state(nets, policy, optim, pi_optim, dir)?;
    }
    // EMA target Q: a true value-copy of the live Q (not an independent re-draw), or on resume the
    // saved target, which is the live Q's lag rather than a copy of it.
    let mut target_q: QSAEnsemble = nets.q.clone();
    if let Some(dir) = resume {
        toolkit::load_module::<_>(
            &mut target_q,
            &dir.join("checkpoints").join("target_q.safetensors"),
        )
        .map_err(|error| match error {
            crate::OniroError::Component(detail) => {
                crate::OniroError::Component(format!("target_q.safetensors: {detail}"))
            }
            other => other,
        })?;
    }

    // Action-box affine on both backends (planning uses Compute, the update uses Backend).
    // Per-dim bounds preserve scalar calculations when `action_dim = 1`.
    let (mid_c, half_c) =
        super::planner::box_tensors(E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM, &dev);
    let (mid_a, half_a) =
        super::planner::box_tensors(E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM, &dev);

    let mut replay = ContinuousDeviceRing::new(cap, n, obs_dim, action_dim, &dev);
    let mut env = wedge::build_continuous_env::<E>(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    // Device-only reset (no host read); a provider failure stops the run here.
    env.try_reset().map_err(wedge::bridge_error)?;
    // Only collection steps move this env, so after this lease each step's attached observation is
    // the next step's input.
    let mut next_obs = wedge::collect_result(wedge::resident_obs(&env, n, obs_dim, &env_device))?;
    let mut eval_curve = Vec::new();
    let measure_client = action_measurements
        .is_some()
        .then(|| wedge::wgpu_client(&env_device));

    for iteration in 0..config.iterations {
        let collected_before = iteration * n * config.rollout_steps;
        // Online-step actions and first-flag handles are kept only while
        // measuring. Prefill draws are uniform noise, not the planner's decisions, so they stay
        // unmeasured exactly as on the CPU agent (whose tap is armed after prefill).
        let mut measured_actions: Vec<Vec<f32>> = Vec::new();
        let mut measured_first_handles: Vec<Handle> = Vec::new();
        // ---- Collect `rollout_steps` on-device: plan on the inference backend → ring ----
        {
            let model_valid = nets.model.valid();
            let q_valid = nets.q.valid();
            let policy_valid = policy.valid();
            for step_i in 0..config.rollout_steps {
                let steps_done = collected_before + step_i * n;
                let prefill = steps_done < config.prefill_steps;

                let s_t = next_obs;
                // The action to execute this step, as a host `[n * act_dim]` vector.
                let action_host: Vec<f32> = if prefill {
                    // Uniform random on [low, high] per env/dim (off-policy prefill).
                    // Per-dim bounds define each draw; `action_dim = 1` preserves range and RNG order.
                    (0..n * action_dim)
                        .map(|i| {
                            rng.random_range(
                                E::ACTION_LOW_PER_DIM[i % action_dim]
                                    ..E::ACTION_HIGH_PER_DIM[i % action_dim],
                            )
                        })
                        .collect()
                } else {
                    // Plan, then SAMPLE from the refitted first-step Gaussian with the explore floor.
                    let z0 = model_valid.encode(s_t.clone(), None);
                    let plans = super::planner::plan_batch_resident_on(ResidentPlanRequest {
                        model: &model_valid,
                        q: &q_valid,
                        policy: &policy_valid,
                        initial_latent: &z0,
                        config,
                        midpoint: &mid_c,
                        half_width: &half_c,
                        action_low: E::ACTION_LOW_PER_DIM,
                        action_high: E::ACTION_HIGH_PER_DIM,
                        device: &dev,
                        mode,
                    })
                    .await
                    .map_err(wedge::collect_error)?;
                    let mut acts = vec![0.0f32; n * action_dim];
                    for (e, (mean, std)) in plans.iter().enumerate() {
                        for k in 0..action_dim {
                            // Per-dim floor and clamp preserve scalar behavior when `action_dim = 1`.
                            let floor = config.explore_std * half_range[k];
                            let s = std[k].max(floor);
                            let eps: f32 = <StandardNormal as Distribution<f32>>::sample(
                                &StandardNormal,
                                &mut rng,
                            );
                            acts[e * action_dim + k] = explored_action(
                                mean[k],
                                s,
                                eps,
                                E::ACTION_LOW_PER_DIM[k],
                                E::ACTION_HIGH_PER_DIM[k],
                            );
                        }
                    }
                    acts
                };

                let measured_step = action_measurements.is_some() && !prefill;
                if measured_step {
                    measured_actions.push(action_host.clone());
                }
                // The upload is lane-major `[n * action_dim]`; the ring stores it as
                // `[n, action_dim]`.
                let action =
                    wedge::collect_result(AdmittedAction::from_host::<E>(action_host, &dev))?;
                let action_t = action.tensor().clone().reshape([n, action_dim]);
                // SAFETY: this thread built `action` and `env`.
                let step = unsafe { step_admitted_on(&mut env, action, mode) }.await;
                let step = wedge::collect_result(step)?;
                next_obs = wedge::collect_result(wedge::step_obs(&step, n, obs_dim, &env_device))?;
                let reward_t = wedge::collect_result(wedge::step_reward(&step, n, &env_device))?
                    .mul_scalar(config.reward_scale);
                if measured_step {
                    measured_first_handles
                        .push(wedge::collect_result(wedge::step_first_handle(&step))?);
                }
                let first_t =
                    wedge::collect_result(wedge::step_first(&step, n, &env_device))?.float();
                // The ring stores the env's truncation-free `terminated` channel; step-cap
                // boundaries retain their TD bootstrap, matching the CPU agent.
                let terminated_t =
                    wedge::collect_result(wedge::step_terminated(&step, n, &env_device))?.float();
                replay.push(s_t, action_t, reward_t, terminated_t, first_t);
            }
        }
        // Read first-flag handles once per measured iteration, except when off or all-prefill.
        // The planner's action is already clamped to the box on the host, so the grid's clamp is
        // the identity and the recorded value is exactly what was stepped.
        if let (Some(measurements), Some(client)) =
            (action_measurements.as_mut(), measure_client.as_ref())
        {
            let online_steps = measured_actions.len();
            let firsts: Vec<Vec<u32>> = if online_steps == 0 {
                Vec::new()
            } else {
                client
                    .read_async(mem::take(&mut measured_first_handles))
                    .await
                    .map_err(|error| ERRORS.backend(mode, "measured first-flag read failed", error))
                    .map_err(wedge::collect_error)?
                    .iter()
                    .map(|bytes| u32::from_bytes(bytes).to_vec())
                    .collect()
            };
            wedge::collect_result(wedge::record_resident_continuous_action_grid(
                wedge::ContinuousActionGrid {
                    family: "TD-MPC2 continuous",
                    measurements,
                    actions: &measured_actions,
                    firsts: &firsts,
                    rollout_steps: online_steps,
                    num_envs: n,
                    low: E::ACTION_LOW_PER_DIM,
                    high: E::ACTION_HIGH_PER_DIM,
                },
            ))?;
        }

        // ---- Update: `updates_per_iter` window losses, FIXED minibatch (post-prefill) ----
        // Reads NOTHING to host: the loss is a lazy detached device tensor, discarded here; host RNG
        // only for the window draw + the policy-step noise (identical order on both adapters).
        let prefilled = collected_before + config.rollout_steps * n >= config.prefill_steps;
        if config.update && prefilled && replay.filled() >= config.batch_size {
            for _ in 0..config.updates_per_iter {
                let Some(w) =
                    replay.sample_windows(config.batch_size, config.train_horizon, &mut rng)
                else {
                    break;
                };
                let (updated_nets, updated_policy, updated_optim, updated_pi, _loss) =
                    super::planner::tdmpc2_continuous_update(ContinuousUpdateRequest {
                        nets,
                        policy,
                        target_q: &target_q,
                        window: &w,
                        config,
                        optim,
                        policy_optim: pi_optim,
                        midpoint: &mid_a,
                        half_width: &half_a,
                        rng: &mut rng,
                        device: &dev,
                    });
                nets = updated_nets;
                policy = updated_policy;
                optim = updated_optim;
                pi_optim = updated_pi;
                target_q = target_q.soft_update(&nets.q, config.q_ema_tau);
            }
        }

        // Kept alongside the push so the tick below can report THIS iteration's eval without
        // re-deriving which iterations evaluated (as `round_loop::run_rounds` does for rounds).
        let mut evaluated = None;
        if wedge::eval_due(config.eval_every, iteration, config.iterations) {
            let point = wedge::mean_or_zero(
                &super::planner::greedy_plan_returns_on::<E>(
                    ResidentContinuousPlanner {
                        model: &nets.model.valid(),
                        q: &nets.q.valid(),
                        policy: &policy.valid(),
                        config,
                    },
                    ResidentEvalControls {
                        lanes: n.min(RESIDENT_EVAL_LANES),
                        steps: config.eval_steps,
                        seed: eval_seed,
                    },
                    &dev,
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
                // pushed): async-read the collection env's current packed obs (E::OBS_DIM wide) and
                // hand the first M lanes to the callback. An EXTRA read that samples no RNG and
                // feeds no training, so the curve stays bit-for-bit identical. The native adapter
                // attaches no callback, so none of this runs there.
                let snapshot = overlay_snapshot(
                    wedge::resident_obs(&env, n, obs_dim, &env_device)?,
                    ERRORS,
                    mode,
                )
                .await?;
                on_iteration(iteration, point, &snapshot);
            }
        }
        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe partial
        // curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and how a run
        // killed mid-training still leaves the iterations it finished. No-op when nobody observes.
        // Native only: the browser adapter never ticks (its host is the UI callback above).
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
            wedge::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let saved = save_full_state(&nets, &policy, &target_q, &optim, &pi_optim, ckpt_dir)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    *measurement_slot = action_measurements;
    Ok(ResidentRun {
        curve: eval_curve,
        checkpoints: saved,
    })
}

/// Async, wasm-safe continuous TD-MPC2-resident training for the browser uses the shared
/// `tdmpc2_resident_continuous_body` [`train_tdmpc2_resident_continuous`] blocks on, with the UI
/// hooks attached.
///
/// Its greedy MPPI-eval curve comes from `greedy_plan_returns_on` (awaited, batched reads) and the
/// collection env's reset is the device-only one both twins already used.
/// `on_iteration(iter, eval_return, obs_snapshot)` fires once per eval point (the SAME cadence the
/// native adapter pushes its curve) with a `[M, E::OBS_DIM]` (`M = num_envs.min(64)`, row-major)
/// swarm snapshot of the collection env; stops early if `should_stop()`. No checkpoint IO. On
/// native the shared body's awaited reads resolve on the same wgpu device the blocking adapter
/// uses, so the returned curve equals `train_tdmpc2_resident_continuous::<E>(&config)` — see the
/// parity test.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` fails validation, and any error from building the resident
/// environment or reading its device state during collection or evaluation.
pub async fn train_tdmpc2_resident_continuous_browser<E: ResidentContinuousEnv + 'static>(
    config: &TdMpc2ResidentContinuousConfig,
    ready: &crate::WebGpuReady, // proof the wgpu device was init'd async
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds admission across this training call. It is held across the await
    // (the admitted seam below stays the lease-free entry the GPU browser calls under its own
    // externally-held lease).
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_tdmpc2_resident_continuous_browser_admitted::<E>(
            config,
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
pub async fn train_tdmpc2_resident_continuous_browser_admitted<
    'a,
    E: ResidentContinuousEnv + 'static,
>(
    config: &TdMpc2ResidentContinuousConfig,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // The browser adapter uses the shared continuous body with hooks, no filesystem, and no
    // orchestrator tick, the same env type the caller selected.
    let mut action_measurements = if measurement_callback.is_some() {
        let bounds = wedge::action_bounds::<E>();
        Some(ActionMeasurements::try_new(config.num_envs, Some(&bounds))?)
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
    let ResidentRun { curve, .. } = tdmpc2_resident_continuous_body::<E>(
        config,
        config.num_envs,
        None,
        None,
        ExecMode::Browser,
        hooks,
        &mut action_measurements,
    )
    .await?;
    Ok(curve)
}

/// Load a continuous resident TD-MPC2 checkpoint (latent model + Q + policy) and run a greedy MPPI
/// rollout on the resident continuous env `E`, returning the completed-episode returns.
///
/// `config` must match.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` or `eval_steps` fails validation, if the checkpoint in `ckpt_dir`
/// cannot be loaded, or if building the resident environment or reading its device state fails.
pub fn eval_tdmpc2_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &TdMpc2ResidentContinuousConfig,
    ckpt_dir: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // Evaluation admission uses the runtime context and does not own a seed.
    RuntimeContext::admit_evaluation(|| {
        eval_tdmpc2_resident_continuous_admitted::<E>(config, ckpt_dir, eval_steps, None)
    })
}

/// A `Some` sink measures every lane's executed plan mean over the whole rollout, over the
/// env's own action box, and receives exactly one `action.smoothness` event plus the per-episode
/// records aligned with the returned episodes ([`crate::wedge::finish_resident_eval_measurements`]);
/// `None` arms nothing.
pub(crate) fn eval_tdmpc2_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &TdMpc2ResidentContinuousConfig,
    ckpt_dir: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    validate_resident_eval_config::<E>(config, eval_steps)?;
    // The fixed checkpoint-eval width `validate_resident_eval_config` admitted.
    let lanes = RESIDENT_EVAL_LANES;
    let mut measurements = match measurement_events {
        Some(_) => {
            let bounds = wedge::action_bounds::<E>();
            Some(wedge::resident_eval_measurements(lanes, Some(&bounds))?)
        }
        None => None,
    };
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let action_dim = E::ACT_DIM;
    let mut nets: ContinuousNets = ContinuousNets {
        model: LatentModel::new(
            E::OBS_DIM,
            action_dim,
            config.latent,
            config.hidden,
            &dev,
            None,
        ),
        q: QSAEnsemble::new(config.num_q, config.latent, action_dim, config.hidden, &dev),
    };
    let mut policy = TanhGaussianPolicy::new(config.latent, action_dim, config.hidden, &dev);
    toolkit::load_module::<_>(&mut nets.model, &ckpt_dir.join("latent_model.safetensors"))?;
    toolkit::load_module::<_>(&mut nets.q, &ckpt_dir.join("q.safetensors"))?;
    toolkit::load_module::<_>(&mut policy, &ckpt_dir.join("policy.safetensors"))?;
    // The MPPI draws come from the process-global device RNG, which cubek seeds from OS entropy
    // until something seeds it. Seed it from the evaluation seed so a checkpoint evaluation is
    // deterministic per seed regardless of what ran before it in the process (a fresh `oniro eval`
    // process included).
    dev.seed(eval_seed);
    // The native blocking adapter drives the shared greedy planned rollout.
    let returns = future::block_on(super::planner::greedy_plan_returns_on::<E>(
        ResidentContinuousPlanner {
            model: &nets.model.valid(),
            q: &nets.q.valid(),
            policy: &policy.valid(),
            config,
        },
        ResidentEvalControls {
            lanes,
            steps: eval_steps,
            seed: eval_seed,
        },
        &dev,
        ExecMode::Native,
        measurements.as_mut(),
    ))?;
    if let (Some(measurements), Some(events)) = (measurements, measurement_events) {
        wedge::finish_resident_eval_measurements(measurements, events)?;
    }
    Ok(returns)
}

/// One planned-collection action component: the planner's `mean` perturbed by `std` times the
/// standard-normal draw `eps`, clamped to the action box `[low, high]`.
pub(super) fn explored_action(mean: f32, std: f32, eps: f32, low: f32, high: f32) -> f32 {
    (mean + std * eps).clamp(low, high)
}

/// Save the full continuous-resident training state to `ckpt_dir`: the portable name-keyed inference
/// artefacts (latent model + Q + policy) PLUS the id-preserving records + both optimisers' moments +
/// the EMA target Q — everything a warm resume needs. Returns the saved filenames (empty when `None`).
fn save_full_state(
    nets: &ContinuousNets,
    policy: &TanhGaussianPolicy,
    target_q: &QSAEnsemble,
    optim: &ContinuousOptim,
    pi_optim: &PolicyOptim,
    ckpt_dir: Option<&WriteDirectory>,
) -> crate::Result<Vec<String>> {
    let Some(dir) = ckpt_dir else {
        return Ok(Vec::new());
    };
    // Portable, name-keyed inference artefacts.
    toolkit::save_module_to::<_>(&nets.model, &dir.file("latent_model.safetensors")?)?;
    toolkit::save_module_to::<_>(&nets.q, &dir.file("q.safetensors")?)?;
    toolkit::save_module_to::<_>(policy, &dir.file("policy.safetensors")?)?;
    toolkit::save_module_to::<_>(target_q, &dir.file("target_q.safetensors")?)?;
    // id-preserving records (so a resume can realign the optimisers' ParamId keys) + moments.
    checkpoint::save_module_record_to(nets.clone(), &dir.file("nets_state.bpk")?)?;
    checkpoint::save_module_record_to(policy.clone(), &dir.file("policy_state.bpk")?)?;
    checkpoint::save_record_to(optim.to_record(), &dir.file("optim.bpk")?)?;
    checkpoint::save_record_to(pi_optim.to_record(), &dir.file("pi_optim.bpk")?)?;
    Ok(vec![
        "latent_model.safetensors".to_string(),
        "q.safetensors".to_string(),
        "policy.safetensors".to_string(),
        "target_q.safetensors".to_string(),
        "nets_state.bpk".to_string(),
        "policy_state.bpk".to_string(),
        "optim.bpk".to_string(),
        "pi_optim.bpk".to_string(),
    ])
}

/// Warm-resume — the inverse of [`save_full_state`]: reload the nets + policy (name-keyed
/// safetensors as a shape guard, then the id-preserving record so the optimisers' `ParamId` keys
/// realign) and restore both Adam optimisers' moments from `ck`'s `checkpoints` dir. The caller
/// restores the EMA target Q from `target_q.safetensors` beside them.
fn load_full_state(
    mut nets: ContinuousNets,
    mut policy: TanhGaussianPolicy,
    optim: ContinuousOptim,
    pi_optim: PolicyOptim,
    dir: &Path,
) -> crate::Result<(
    ContinuousNets,
    TanhGaussianPolicy,
    ContinuousOptim,
    PolicyOptim,
)> {
    let ck = dir.join("checkpoints");
    toolkit::load_module::<_>(&mut nets.model, &ck.join("latent_model.safetensors"))?;
    toolkit::load_module::<_>(&mut nets.q, &ck.join("q.safetensors"))?;
    toolkit::load_module::<_>(&mut policy, &ck.join("policy.safetensors"))?;
    let nets = checkpoint::load_module_record(nets, &ck.join("nets_state"))?;
    let policy = checkpoint::load_module_record(policy, &ck.join("policy_state"))?;
    let optim = optim.load_record(checkpoint::load_record(&ck.join("optim"))?);
    let pi_optim = pi_optim.load_record(checkpoint::load_record(&ck.join("pi_optim"))?);
    Ok((nets, policy, optim, pi_optim))
}
