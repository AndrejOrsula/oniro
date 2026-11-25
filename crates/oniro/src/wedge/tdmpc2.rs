//! GPU-resident discrete TD-MPC2 for the wedge.
//!
//! It reuses CPU [`crate::tdmpc2`] model, planner and
//! four-term update: [`LatentModel`] and [`QEnsemble`], enumeration of all
//! `N_ACTIONS ^ plan_horizon` sequences, discounted survival-weighted reward plus terminal
//! ensemble-min Q, and latent-consistency, reward-MSE, continuation-BCE and TD losses. Collection
//! and gradient updates keep observations device-resident in [`DeviceRing`] windows.
//!
//! The math and coefficients match the CPU tier. Resident windows can cross autoresets, so
//! [`tdmpc2_update`] builds `valid`/`cmask` on-device from ring `terminated`/`first` flags instead
//! of deriving them from per-episode `EpisodeData`. [`tdmpc2_resident_body`] is generic over
//! [`super::exec::ResidentDiscreteExt`]; validated metadata sizes the model, planner and ring.
//! Native and browser adapters share the body and typed dispatch in [`super::exec`].
//! [`greedy_plan_returns_on`] serves periodic and checkpoint evaluation.

use crate::SchedulePoint;
use burn::module::Module;
use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor::{Distribution, Int, Tensor, TensorData};
use cubecl::server::Handle;
use rand::rngs::StdRng;
use std::path::Path;

use crate::toolkit::backend::{self, Device};
use crate::toolkit::nets::{LatentModel, QEnsemble, TdMpc2Nets};
use crate::toolkit::objectives::TdMpc2LossWeights;
use crate::toolkit::{self, distributions, nets, objectives};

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
use crate::wedge::ResidentRun;
use crate::wedge_algo::{RESIDENT_EVAL_LANES, ReplayCapacityPolicy};
use crate::{tdmpc2, validation, wedge, wedge_algo};
use cubecl::future;
use std::mem;

const ERRORS: ResidentErrors = ResidentErrors::new("TD-MPC2");

/// The config guard, generalized over the typed discrete env surface: the planner enumeration, the
/// replay width and the model shape come from the ENV TYPE's own validated metadata, not
/// from module-level CartPole constants.
fn validate_resident_config<Env: ResidentDiscreteExt>(
    config: &TdMpc2ResidentConfig,
    num_envs: usize,
    eval_steps: usize,
) -> crate::Result<(usize, usize)> {
    validate_resident_config_inner::<Env>(config, num_envs, eval_steps, true)
}

#[expect(
    clippy::too_many_lines,
    reason = "checks resident predictive control schedule, replay, and tensor sizes"
)]
fn validate_resident_config_inner<Env: ResidentDiscreteExt>(
    config: &TdMpc2ResidentConfig,
    num_envs: usize,
    eval_steps: usize,
    validate_training_replay: bool,
) -> crate::Result<(usize, usize)> {
    wedge_algo::validate_resident_schedule(
        "tdmpc2",
        config.iterations,
        num_envs,
        config.rollout_steps,
    )?;
    wedge_algo::validate_resident_eval_steps("tdmpc2", eval_steps)?;
    validation::check_usize("resident.tdmpc2.latent", config.latent, 8, 512)?;
    validation::check_usize("resident.tdmpc2.hidden", config.hidden, 16, 1024)?;
    validation::check_usize("resident.tdmpc2.num_q", config.num_q, 1, 8)?;
    validation::check_usize("resident.tdmpc2.plan_horizon", config.plan_horizon, 1, 20)?;
    validation::check_usize("resident.tdmpc2.train_horizon", config.train_horizon, 1, 10)?;
    validation::check_f64(
        "resident.tdmpc2.learning_rate",
        config.learning_rate,
        1.0e-5,
        1.0e-2,
    )?;
    validation::check_f32("resident.tdmpc2.gamma", config.gamma, 0.0, 0.999)?;
    validation::check_f32("resident.tdmpc2.q_ema_tau", config.q_ema_tau, 0.9, 0.9999)?;
    for (field, value) in [
        ("consistency_coef", config.consistency_coef),
        ("reward_coef", config.reward_coef),
        ("continue_coef", config.continue_coef),
        ("value_coef", config.value_coef),
    ] {
        validation::check_f32(&format!("resident.tdmpc2.{field}"), value, 0.0, 10.0)?;
    }
    validation::check_f64(
        "resident.tdmpc2.continue_pos_weight",
        config.continue_pos_weight,
        1.0,
        50.0,
    )?;
    validation::check_f64(
        "resident.tdmpc2.explore_start",
        config.explore_start,
        0.0,
        1.0,
    )?;
    validation::check_f64("resident.tdmpc2.explore_end", config.explore_end, 0.0, 1.0)?;
    if config.explore_end > config.explore_start {
        return Err(crate::OniroError::InvalidConfig(
            "resident.tdmpc2.explore_end must not exceed explore_start".into(),
        ));
    }
    validation::check_usize(
        "resident.tdmpc2.eval_every",
        config.eval_every,
        0,
        1_000_000,
    )?;
    if let Some(grad_clip) = config.grad_clip {
        validation::check_f32("resident.tdmpc2.grad_clip", grad_clip, 0.1, 10.0)?;
    }
    wedge_algo::validate_resident_update_count(
        "tdmpc2",
        "updates_per_iter",
        config.updates_per_iter,
        64,
        config.update,
    )?;
    let cap = if validate_training_replay {
        let cap = wedge_algo::validate_resident_replay(
            "tdmpc2",
            config.replay_cap,
            num_envs,
            config.batch_size,
            ReplayCapacityPolicy::FloorToLaneMultiple,
        )?;
        wedge_algo::validate_resident_window_capacity(
            "tdmpc2",
            cap,
            num_envs,
            "train_horizon",
            config.train_horizon,
            config.update,
        )?;
        cap
    } else {
        wedge_algo::validate_resident_replay_capacity("tdmpc2", config.replay_cap)?;
        validation::check_usize("resident.tdmpc2.batch_size", config.batch_size, 1, 2_048)?;
        0
    };
    let sequences = wedge_algo::validate_resident_plan_budget(
        "tdmpc2",
        Env::N_ACTIONS,
        config.plan_horizon,
        num_envs,
        config.latent,
        config.hidden,
        config.num_q,
    )?;
    let train_width =
        wedge_algo::checked_resident_sum("tdmpc2", "train_horizon + 1", config.train_horizon, 1)?;
    let planner_rows = wedge_algo::checked_resident_product(
        "tdmpc2",
        "num_envs × planner_sequences",
        num_envs,
        sequences,
    )?;
    wedge_algo::checked_resident_product(
        "tdmpc2",
        "planner_sequences × actions",
        sequences,
        Env::N_ACTIONS,
    )?;
    wedge_algo::checked_resident_product(
        "tdmpc2",
        "planner_rows × latent",
        planner_rows,
        config.latent,
    )?;
    wedge_algo::checked_resident_product(
        "tdmpc2",
        "batch_size × train_window",
        config.batch_size,
        train_width,
    )?;
    tdmpc2::planned_eval_host_budget(num_envs.min(RESIDENT_EVAL_LANES), eval_steps).map_err(
        |detail| crate::OniroError::InvalidConfig(format!("resident.tdmpc2.eval_steps {detail}")),
    )?;
    if validate_training_replay {
        wedge_algo::checked_resident_product(
            "tdmpc2",
            "replay_cap × observation_dim",
            cap,
            Env::OBS_DIM,
        )?;
    }
    wedge_algo::validate_resident_discrete_shape(
        "tdmpc2",
        Env::OBS_DIM,
        config.hidden,
        Env::N_ACTIONS,
    )?;
    wedge_algo::checked_resident_product(
        "tdmpc2",
        "latent × hidden",
        config.latent,
        config.hidden,
    )?;
    wedge_algo::checked_resident_sum("tdmpc2", "hidden + latent", config.hidden, config.latent)?;
    Ok((cap, sequences))
}

/// Checkpoint-evaluation admission seam. Kept separate from training validation because its lane
/// count is an evaluator detail, independent of the checkpoint's replay geometry.
fn validate_resident_eval_config<Env: ResidentDiscreteExt>(
    config: &TdMpc2ResidentConfig,
    eval_steps: usize,
) -> crate::Result<()> {
    validate_resident_config_inner::<Env>(config, RESIDENT_EVAL_LANES, eval_steps, false)
        .map(|_| ())
}

/// Hyper-parameters for [`train_tdmpc2_resident`].
///
/// Defaults mirror the CPU [`crate::tdmpc2`] analogues (latent 50, hidden 128, `num_q` 2, plan
/// horizon 5, single-step train window, γ 0.99, lr 3e-4, batch 128, EMA τ 0.99, continuation
/// pos-weight 5, unit coefficients) with the resident-collector shape (parallel envs, a device
/// ring, prefill/explore *step* schedules).
#[derive(Debug)]
pub struct TdMpc2ResidentConfig {
    /// Training iterations (collect + fixed updates per iteration).
    pub iterations: usize,
    /// Parallel resident-collection lanes (fills the ring fast; the "large N").
    pub num_envs: usize,
    /// On-device steps collected into the ring per iteration.
    pub rollout_steps: usize,
    /// Random-action steps collected before ANY update (off-policy prefill; ε forced to 1).
    pub prefill_steps: usize,
    /// Latent width (the tanh-bounded latent `z`).
    pub latent: usize,
    /// MLP hidden width for every head.
    pub hidden: usize,
    /// Q-ensemble size (clipped double-Q min over these for the TD target).
    pub num_q: usize,
    /// MPC planning horizon — the planner enumerates `N_ACTIONS ^ plan_horizon` sequences, bounded
    /// by the SAME two budgets as the CPU face (`crate::tdmpc2::plan_budget`): a candidate
    /// work budget and a plan-table memory budget. On the one production discrete env (2 actions)
    /// that admits `plan_horizon` up to 17.
    pub plan_horizon: usize,
    /// Training latent-rollout length `w`: the loss rolls the dynamics this many steps. `1` =
    /// single-transition training (the CPU default; multi-step degraded the converged solve there).
    pub train_horizon: usize,
    /// Adam learning rate over the combined model + Q loss.
    pub learning_rate: f64,
    /// L2-norm clip applied to each parameter's gradient separately before every optimiser step
    /// (`None` = unclipped, the discrete default). TD-MPC2's stabiliser against post-solve
    /// collapse; mirrors the CPU `[tdmpc2].grad_clip` so a resident run honours the same knob as
    /// the proven agent.
    pub grad_clip: Option<f32>,
    /// FIXED window-minibatch size (independent of `num_envs` — the point of the wedge).
    pub batch_size: usize,
    /// Gradient updates per iteration.
    pub updates_per_iter: usize,
    /// Discount factor.
    pub gamma: f32,
    /// EMA rate for the target Q-ensemble (Polyak retention).
    pub q_ema_tau: f32,
    /// Weight for latent-dynamics consistency error in the four-term update.
    pub consistency_coef: f32,
    /// Weight for predicted-reward mean-squared error in the four-term update.
    pub reward_coef: f32,
    /// Weight for continuation binary cross-entropy in the four-term update.
    pub continue_coef: f32,
    /// Weight for the Q-value temporal-difference loss in the four-term update.
    pub value_coef: f32,
    /// Up-weight the rare terminal class in the continuation BCE (mirrors the CPU default).
    pub continue_pos_weight: f64,
    /// ε-greedy collection exploration, linearly decayed `explore_start -> explore_end` over the run.
    pub explore_start: f64,
    /// Final ε-greedy exploration rate reached at the end of collection.
    pub explore_end: f64,
    /// Replay ring capacity in transitions (floored to a multiple of `num_envs`).
    pub replay_cap: usize,
    /// Greedy-eval cadence in iterations: evaluates after iteration 0, every later iteration whose
    /// zero-based index is a multiple of this value, and the last iteration; zero disables
    /// evaluation. The returned curve holds one point per evaluation.
    pub eval_every: usize,
    /// Greedy-eval horizon in steps; a never-terminating (solved) lane reads this as its length.
    pub eval_steps: usize,
    /// RNG seed.
    pub seed: u64,
    /// Run the gradient update (`true`). `false` collects only and keeps the weights fixed: the
    /// on-device planned rollout and resident env step still run, but no training window is
    /// sampled, so validation skips the window checks. Mirrors `ResidentConfig.update`.
    pub update: bool,
    /// The exploration decay's span across a chain of resumed runs (`[run] schedule_steps`/
    /// `schedule_offset`). `None` decays over this run's `iterations` from iteration 0. The random
    /// prefill always reads this run's own steps: a resumed run starts with an empty ring.
    pub schedule: Option<crate::ScheduleSpan>,
}

impl Default for TdMpc2ResidentConfig {
    fn default() -> Self {
        Self {
            iterations: 300,
            num_envs: 128,
            rollout_steps: 16,
            prefill_steps: 2000,
            latent: 50,
            hidden: 128,
            num_q: 2,
            plan_horizon: 5,
            // Single-transition training (the CPU default — multi-step degraded its converged solve).
            train_horizon: 1,
            learning_rate: 3e-4,
            grad_clip: None,
            batch_size: 128,
            updates_per_iter: 16,
            gamma: 0.99,
            q_ema_tau: 0.99,
            consistency_coef: 1.0,
            reward_coef: 1.0,
            continue_coef: 1.0,
            value_coef: 1.0,
            continue_pos_weight: 5.0,
            explore_start: 0.5,
            explore_end: 0.05,
            replay_cap: 128 * 512,
            eval_every: 10,
            eval_steps: 512,
            seed: 0,
            update: true,
            schedule: None,
        }
    }
}

/// Collection ε at `iteration` after `steps_done` of this run's steps: forced random during the
/// prefill, then decayed `explore_start -> explore_end` over the run or its
/// [`TdMpc2ResidentConfig::schedule`] span. The prefill reads this run's own steps, since a
/// resumed run starts with an empty ring.
#[must_use]
fn collection_epsilon(config: &TdMpc2ResidentConfig, iteration: usize, steps_done: usize) -> f64 {
    let SchedulePoint { position, horizon } = match config.schedule {
        Some(span) => span.at(iteration),
        None => SchedulePoint::new(iteration, config.iterations),
    };
    if steps_done < config.prefill_steps {
        1.0
    } else if horizon <= 1 {
        config.explore_end
    } else {
        // Clamped so a span never extrapolates past `explore_end`; within a run's own schedule
        // `position <= horizon - 1` and the clamp is a no-op.
        let progress = (position as f64 / (horizon - 1) as f64).min(1.0);
        config.explore_start + (config.explore_end - config.explore_start) * progress
    }
}

/// All `n_actions ^ horizon` action sequences (row i = the base-`n_actions` digits of i, length
/// `horizon`) — the discrete planner's enumeration table. Mirrors `tdmpc2::enumerate_sequences`.
/// `n_actions` is the ENV TYPE's own validated action count, not a module constant.
#[must_use]
fn enumerate_sequences(n_actions: usize, horizon: usize) -> Vec<Vec<usize>> {
    let total = n_actions.pow(horizon as u32);
    (0..total)
        .map(|i| {
            let mut rem = i;
            (0..horizon)
                .map(|_| {
                    let d = rem % n_actions;
                    rem /= n_actions;
                    d
                })
                .collect()
        })
        .collect()
}

/// One-hot encode a batch of action indices into `[batch, n_actions]` on the training device.
#[must_use]
fn onehot_batch(actions: &[usize], n_actions: usize, device: &Device) -> Tensor<2> {
    let n = actions.len();
    let mut data = vec![0.0f32; n * n_actions];
    for (row, &a) in data.chunks_exact_mut(n_actions).zip(actions) {
        row[a] = 1.0;
    }
    Tensor::from_data(TensorData::new(data, [n, n_actions]), device)
}

/// Precomputed enumerated-planner tables: per-horizon-step one-hot action tensors and each
/// sequence's first action. Mirrors the CPU agent's `plan_onehots` / `plan_actions`, built once and
/// reused every plan.
struct PlannerTables {
    onehots: Vec<Tensor<2>>,
    /// The number of enumerated action sequences.
    sequences: usize,
    /// Each sequence's FIRST action as a device `[n_seq]` lookup table, gathered by the on-device
    /// per-env argmax so the greedy action never round-trips through the host (parity with SAC/DQN).
    first_actions: Tensor<1, Int>,
    /// The action count the table enumerates; every `first_actions` entry lies below it.
    n_actions: usize,
}

impl PlannerTables {
    /// Refuse a table enumerated for another action count than `Env`'s, so every planned action
    /// is a valid unchecked-step action for `Env`.
    fn ensure_actions<Env: ResidentDiscreteExt>(&self) -> crate::Result<()> {
        if self.n_actions == Env::N_ACTIONS {
            return Ok(());
        }
        Err(crate::OniroError::Component(format!(
            "tdmpc2 resident planner enumerates {} actions, the env takes {}",
            self.n_actions,
            Env::N_ACTIONS
        )))
    }

    /// Build the enumeration for an env with `n_actions` discrete actions (the ENV TYPE's
    /// own validated metadata, so a second discrete shape enumerates ITS action count).
    fn new(
        n_actions: usize,
        horizon: usize,
        num_envs: usize,
        latent: usize,
        hidden: usize,
        num_q: usize,
        device: &Device,
    ) -> Self {
        // Bound the table BEFORE `n_actions.pow` evaluates it: `usize::pow` panics on overflow in
        // debug and WRAPS in release (2^64 wraps to exactly 0 — an EMPTY table `plan_batch` would
        // then argmax over and `select` from), and well below that the enumeration is simply
        // intractable. `plan_horizon` arrives verbatim from `[tdmpc2] horizon` (wedge_algo.rs), and
        // the `#[param(range(1..=20))]` bound on that field is schema metadata the TOML load path
        // never enforces. This is the SHARED decision (`crate::tdmpc2::plan_budget`), so it
        // bounds both the candidate WORK and the plan-table ALLOCATION and reaches exactly the
        // verdict the CPU sibling's `TdMpc2Config::validate_planner` reaches, which rejects the same
        // values as `InvalidConfig`; the public native and browser entries validate before reaching
        // this internal table builder (`validate_resident_config`).
        //
        // `horizon >= 1` is a SEPARATE check, not a special case of the budget: `n_actions^0 == 1`
        // sits comfortably under it, yet `enumerate_sequences(n, 0)` returns `vec![vec![]]` — one
        // EMPTY sequence — and `seq[0]` two lines below then indexes it out of bounds. The native
        // tier rejects this in `TdMpc2Config::validate` before dispatching (`crate::tdmpc2`'s
        // registry block); the browser trainer takes its config straight from JS, so it is caught
        // here.
        assert!(horizon >= 1, "tdmpc2 resident: plan_horizon must be >= 1");
        if let Err(detail) =
            tdmpc2::plan_budget(n_actions, horizon, num_envs, latent, hidden, num_q)
        {
            panic!("tdmpc2 resident: {detail}");
        }
        let actions = enumerate_sequences(n_actions, horizon);
        let onehots = (0..horizon)
            .map(|t| {
                let acts: Vec<usize> = actions.iter().map(|seq| seq[t]).collect();
                onehot_batch(&acts, n_actions, device)
            })
            .collect();
        let first: Vec<i32> = actions
            .iter()
            .map(|seq| i32::try_from(seq[0]).expect("planner action fits backend Int"))
            .collect();
        let first_actions = Tensor::<1, Int>::from_ints(first.as_slice(), device);
        Self {
            onehots,
            sequences: actions.len(),
            first_actions,
            n_actions,
        }
    }
}

/// The enumerated MPC planner, DEVICE-SIDE on the inference backend — a faithful port of
/// [`crate::tdmpc2`]'s `plan_batch`. Expands `z0 [N, latent]` to `[N·n_seq, latent]` (env-major:
/// env `i`'s latent paired with every enumerated sequence `j` at row `i·n_seq + j`), rolls all
/// candidates through the latent model accumulating discounted survival-weighted reward, adds the
/// terminal ensemble-min Q bootstrap, and returns each env's best sequence's FIRST action.
/// RNG-free → the greedy plan is deterministic.
#[must_use]
fn plan_batch(
    model: &LatentModel,
    q: &QEnsemble,
    planner: &PlannerTables,
    gamma: f32,
    z0: &Tensor<2>,
    _device: &Device,
) -> Tensor<1, Int> {
    // The enumerated MPC rollout is the single backend-generic core shared with the CPU trainer
    // ([`crate::tdmpc2::enumerated_plan_batch`]); here it runs on the wgpu inference backend. It
    // returns each env's best sequence INDEX `[n_env]`; gather each env's FIRST action from the
    // device lookup table — no host round-trip (the greedy action stays a device tensor fed straight
    // to the env, matching the SAC/DQN residents). Keep `_device` for call-site stability; the core
    // derives its device from `z0`.
    let best =
        tdmpc2::enumerated_plan_batch(model, q, &planner.onehots, z0, gamma, planner.sequences);
    planner.first_actions.clone().select(0, best)
}

type TdMpc2Optim = ModuleOptimizer;

/// Train discrete TD-MPC2 on the GPU-resident CartPole collector and return the periodic greedy
/// planned-eval curve (mean episode length).
///
/// Observations stay device-resident during collection and the update. The enumerated planner
/// processes all `config.num_envs` latents in one batched pass per step.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` fails validation, and any error from building the resident
/// environment or reading its device state during collection or evaluation.
pub fn train_tdmpc2_resident(config: &TdMpc2ResidentConfig) -> crate::Result<Vec<f32>> {
    // the private runtime context guards every direct entry of this family — a second run is
    // refused with `Busy` before validation or any device work, and it owns the family seed at this
    // boundary; the terminal result maps through the shared typed outcome losslessly. See
    // `crate::tdmpc2::train_tdmpc2` for the full rationale.
    RuntimeContext::admit_family_training(config.seed, || {
        train_tdmpc2_resident_admitted(config, config.num_envs)
    })
}

pub(crate) fn train_tdmpc2_resident_admitted(
    config: &TdMpc2ResidentConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    Ok(run_tdmpc2_resident_admitted(config, num_envs, None, None, None)?.curve)
}

/// [`train_tdmpc2_resident`] with optional checkpointing.
///
/// Saves the latent model + Q-ensemble (`policy.safetensors`, what `eval` reloads) + the Adam
/// optimiser moments + the EMA target Q (`target_q.safetensors`); `resume` warm-starts the nets
/// and restores the target (a checkpoint without it, written before targets were persisted,
/// starts the target from the reloaded live Q).
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` fails validation, if `ckpt_dir` cannot be opened for writing, if
/// the `resume` state cannot be loaded, if building the resident environment or reading its
/// device state fails, or if writing the checkpoint fails.
pub fn run_tdmpc2_resident(
    config: &TdMpc2ResidentConfig,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // the runtime context holds the process-wide runtime lease — see `train_tdmpc2_resident`.
    let _context = RuntimeContext::for_family_training(config.seed)?;
    validate_resident_config::<WgpuResidentCartPole>(config, config.num_envs, config.eval_steps)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_tdmpc2_resident_admitted(
        config,
        config.num_envs,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

pub(crate) fn run_tdmpc2_resident_admitted(
    config: &TdMpc2ResidentConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // dispatch through the ONE typed discrete env table, not a hardwired constructor.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.tdmpc2_run)(
        config,
        num_envs,
        ckpt_dir,
        resume,
        measurement_events,
    )
}

/// Blocking adapter for the shared discrete resident body. Each typed env-table row
/// monomorphizes this entry. `block_on` uses the same executor as CubeCL's synchronous
/// reads, preserving the bit-exact behavior pinned by the resident A/B and parity tests.
pub(crate) fn run_tdmpc2_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &TdMpc2ResidentConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // a `Some` sink arms the measurement slot and receives one `action.smoothness` event
    // per evaluation point; `None` is the unmeasured A/B-pinned path.
    let mut measurement_slot = match measurement_events {
        Some(_) => Some(ActionMeasurements::try_new(num_envs, None)?),
        None => None,
    };
    future::block_on(tdmpc2_resident_body::<Env>(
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

/// The ONE async implementation body behind every resident DISCRETE TD-MPC2 cell. The native and
/// browser adapters differ only in the [`IterationHooks`] they attach, the checkpoint IO they
/// request, and the [`ExecMode`] surface label. Wasm-safe by construction: every GPU→host read is
/// `.await`ed (synchronous reads panic on wasm), and on native those awaited reads resolve on the
/// same wgpu device through the same `read_async` that cubecl's synchronous reads wrap.
///
/// The on-device planned collection and the windowed 4-term update read NOTHING to host on either
/// adapter (device RNG via `Tensor::random`; the planner is RNG-free; the only host RNG is the
/// replay-window draw), so this body reads only the periodic greedy planned eval
/// ([`greedy_plan_returns_on`], which batches its `2·steps` per-step scalar reads into one
/// `read_async` round-trip), the opt-in action measurements and the browser overlay snapshot. The
/// shared update returns its loss LAZILY, so no update reads to host.
///
/// What each adapter preserves:
///   * native ([`run_tdmpc2_resident_admitted_on`]): warm-start `resume` of the nets + Adam
///     moments, the end-of-run checkpoint, and the run orchestrator's per-iteration `resident_tick`
///     seam (`hooks.tick`) — the crash-safe partial curve + clean Ctrl-C abort boundary, carrying
///     THIS iteration's eval point when one was produced. No callback, so the browser's extra
///     snapshot read never runs.
///   * browser ([`train_tdmpc2_resident_browser_admitted`]): the `on_iteration` UI callback with its
///     post-eval `[M, Env::OBS_DIM]` obs snapshot (an EXTRA read that neither samples RNG nor feeds
///     training), fired on the SAME cadence the curve is pushed; the cooperative `should_stop` early
///     break; and NO filesystem traffic (`ckpt_dir`/`resume` stay `None`, so
///     [`super::save_full_state`] writes nothing and returns an empty name list).
#[expect(
    clippy::too_many_lines,
    reason = "runs resident model predictive control, updates, and evaluation"
)]
async fn tdmpc2_resident_body<Env: ResidentDiscreteExt>(
    config: &TdMpc2ResidentConfig,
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
    let (cap, _sequences) = validate_resident_config::<Env>(config, num_envs, config.eval_steps)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    let eval_seed = validation::evaluation_reset_seed(config.seed);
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

    // The optimised nets: latent world model + Q-ensemble, trained under ONE Adam optimiser from
    // the combined 4-term loss (mirrors the CPU `TdMpc2Nets`). Both shapes come from the ENV TYPE's
    // validated metadata, not from module-level CartPole constants; a resident discrete env
    // is a flat vector-obs cell by construction (no pixel).
    let mut nets: TdMpc2Nets = TdMpc2Nets {
        model: LatentModel::new(
            Env::OBS_DIM,
            Env::N_ACTIONS,
            config.latent,
            config.hidden,
            &dev,
            None,
        ),
        q: QEnsemble::new(
            config.num_q,
            config.latent,
            config.hidden,
            Env::N_ACTIONS,
            &dev,
        ),
    };
    let mut optim: TdMpc2Optim = nets::adam_config(config.grad_clip).init();
    if let Some(dir) = resume {
        // Warm-resume the nets + optimiser moments; the EMA target Q is restored below.
        (nets, optim) = super::load_full_state(nets, optim, &dir.join("checkpoints"))?;
    }
    // EMA target Q: the checkpoint's saved target, else a true value-copy of the live Q (not an
    // independent re-draw).
    let mut target_q: QEnsemble = super::checkpoint::resume_ema_target(
        &nets.q,
        resume.map(|dir| dir.join("checkpoints")).as_deref(),
        "target_q.safetensors",
    )?;

    let planner = PlannerTables::new(
        Env::N_ACTIONS,
        config.plan_horizon,
        n,
        config.latent,
        config.hidden,
        config.num_q,
        &dev,
    );
    // The replay is sized from the ENV TYPE's own observation width, not the module const.
    let mut replay = DeviceRing::with_obs_dim(cap, n, Env::OBS_DIM, &dev);
    let mut env = Env::build(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    // Device-only reset (no host read, so the browser runs it too); a provider failure stops the
    // run here.
    exec::reset_discrete_env(&mut env)?;
    let mut eval_curve = Vec::new();

    for iteration in 0..config.iterations {
        let collected_before = iteration * n * config.rollout_steps;
        // the ONLINE steps' executed actions and first-flag handles, kept only while
        // measuring. Forced-random prefill steps are not the agent's decisions, so they stay
        // unmeasured exactly as on the CPU agent (whose tap is armed after prefill).
        let mut measured_actions = Vec::new();
        let mut measured_first_handles: Vec<Handle> = Vec::new();
        // ---- Collect `rollout_steps` on-device: plan on the inference backend → ε-greedy → ring ----
        // Nothing read to host (device RNG via `Tensor::random`; the planner is RNG-free).
        {
            let model_valid = nets.model.valid();
            let q_valid = nets.q.valid();
            for step_i in 0..config.rollout_steps {
                let steps_done = collected_before + step_i * n;
                let eps = collection_epsilon(config, iteration, steps_done);

                let s_t = super::collect_result(exec::resident_discrete_obs(&env, n, &env_device))?;
                // Plan greedily on the inference backend (encode -> enumerated planner -> best action).
                let z0 = model_valid.encode(s_t.clone(), None);
                let greedy_t =
                    plan_batch(&model_valid, &q_valid, &planner, config.gamma, &z0, &dev);
                // Per-lane ε-greedy mix: a uniform random action replaces the greedy one w.p. ε.
                let explore_pick =
                    Tensor::<2>::random([n, Env::N_ACTIONS], Distribution::Uniform(0.0, 1.0), &dev)
                        .argmax(1)
                        .reshape([n]);
                let coin = Tensor::<2>::random([n, 1], Distribution::Uniform(0.0, 1.0), &dev)
                    .lower_elem(eps)
                    .reshape([n]);
                let action_t = greedy_t.mask_where(coin, explore_pick);
                // SAFETY: the greedy plan selects from the first-action table of a planner built
                // for `Env::N_ACTIONS` above, whose entries lie in `[0, Env::N_ACTIONS)`, and the
                // exploration pick is an `argmax` over `[n, Env::N_ACTIONS]`; a lane-wise mix
                // keeps every action in range, and this thread built both `action_t` and `env`.
                let step = super::collect_result(unsafe {
                    exec::step_discrete_in_range(&mut env, &action_t)
                })?;
                let reward_t = super::collect_result(super::step_reward(&step, n, &env_device))?;
                // Raw per-step flags — the window loss builds valid/cmask/done from them on-device.
                let terminated_t =
                    super::collect_result(super::step_terminated(&step, n, &env_device))?.float();
                if action_measurements.is_some() && steps_done >= config.prefill_steps {
                    measured_actions.push(action_t.clone());
                    measured_first_handles
                        .push(super::collect_result(super::step_first_handle(&step))?);
                }
                let first_t =
                    super::collect_result(super::step_first(&step, n, &env_device))?.float();
                replay.push(s_t, action_t, reward_t, terminated_t, first_t);
            }
        }
        // ONE stacked action read plus ONE batched first-flag read per measured iteration
        // (none when off or all-prefill).
        if let Some(measurements) = action_measurements.as_mut() {
            super::collect_result(
                super::record_pending_discrete_actions(
                    "TD-MPC2",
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

        // ---- Update: `updates_per_iter` multi-step window losses, FIXED minibatch (post-prefill) ----
        // `config.update == false` skips it and keeps the weights fixed.
        // Reads NOTHING to host: the loss comes back as a lazy detached device tensor, discarded here.
        let prefilled = collected_before + config.rollout_steps * n >= config.prefill_steps;
        if config.update && prefilled && replay.filled() >= config.batch_size {
            for _ in 0..config.updates_per_iter {
                let Some(w) =
                    replay.sample_windows(config.batch_size, config.train_horizon, &mut rng)
                else {
                    break; // not enough populated rows yet for a length-`train_horizon` window
                };
                let (updated_nets, updated_optim, _loss) =
                    tdmpc2_update::<Env>(nets, &target_q, &w, config, optim, &dev);
                nets = updated_nets;
                optim = updated_optim;
                // EMA the target Q toward the freshly-stepped live Q (Polyak, τ retention).
                target_q = target_q.soft_update(&nets.q, config.q_ema_tau);
            }
        }

        // Kept alongside the push so the tick below can report THIS iteration's eval without
        // re-deriving which iterations evaluated (as `round_loop::run_rounds` does for rounds).
        let mut evaluated = None;
        if super::eval_due(config.eval_every, iteration, config.iterations) {
            let point = super::mean_or_zero(
                &greedy_plan_returns_on::<Env>(
                    &nets.model.valid(),
                    &nets.q.valid(),
                    &planner,
                    config.gamma,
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
            // intervals close on the curve's own cadence, so each event lands at an
            // iteration `wedge_outcome` stamps with a `resident.update` event.
            if let Some(measurements) = action_measurements.as_mut() {
                hooks.close_measurement_interval(measurements, iteration as u64)?;
            }
            if let Some(on_iteration) = hooks.on_iteration.as_mut() {
                // Overlay snapshot (browser adapter only, fired on the SAME cadence the curve is
                // pushed): async-read the collection env's current packed obs and hand the first M
                // lanes ([M, Env::OBS_DIM] row-major) to the callback. An EXTRA read that samples no
                // RNG and feeds no training, so the curve stays bit-for-bit identical. The native
                // adapter attaches no callback, so none of this runs there.
                let snapshot = exec::overlay_snapshot(
                    exec::resident_discrete_obs(&env, n, &env_device)?,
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
            super::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let saved = super::save_full_state(nets, &optim, ckpt_dir)
        .and_then(|mut saved| {
            saved.extend(super::checkpoint::save_ema_target(
                &target_q,
                "target_q.safetensors",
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

/// A single 4-term window update — a faithful DEVICE-SIDE port of `tdmpc2::TdMpc2::update`. Encode
/// `w.obs[:,0]`, then roll the latent dynamics `train_horizon` steps; at each rolled step accumulate
/// the consistency / reward / continuation / TD losses, sum with the coefficients, `/ train_horizon`,
/// backward, and step the optimiser. Returns `(nets, optim, loss_value)`; the caller EMAs the target.
///
/// Masks (built ON-DEVICE from the ring's per-step `terminated`/`first`, matching the CPU
/// `sample_windows` semantics — the resident CartPole never truncates, so a real terminal is the
/// only boundary):
///   * `alive[k]`  — 1 until (and including) the FIRST boundary step; a boundary is a real terminal
///     (`terminated[k]=1`, that step is the episode's last valid transition) or an autoreset start
///     (`first[k]=1`, a spurious cross-episode edge). Steps after the first boundary, and the
///     autoreset step itself, are masked.
///   * `valid[k]  = alive[k] · (1 - first[k])` — the reward / continuation / TD mask (excludes the
///     spurious autoreset transition; the CPU's `valid`).
///   * `cmask[k]  = valid[k] · (1 - terminated[k])` — additionally drops the terminal step from the
///     consistency term (a terminal has no meaningful predicted-next-latent target; the CPU's `cmask`).
///   * `done[k]   = terminated[k]` — zeroes the TD bootstrap at a real terminal (the CPU's `done`).
#[must_use]
fn tdmpc2_update<Env: ResidentDiscreteExt>(
    nets: TdMpc2Nets,
    target_q: &QEnsemble,
    w: &WindowBatch,
    config: &TdMpc2ResidentConfig,
    optim: TdMpc2Optim,
    device: &Device,
) -> (TdMpc2Nets, TdMpc2Optim, Tensor<1>) {
    let b = w.batch;
    let horizon = w.w.max(1);
    // Obs/action widths from the ENV TYPE's validated metadata, not module constants; the
    // ring the window came from was sized from the same `Env::OBS_DIM`.
    let obs_dim = Env::OBS_DIM;
    let n_actions = Env::N_ACTIONS;
    let mut optim = optim;

    // Bridge the window's device tensors from the inference backend into the autodiff backend.
    // obs: [b, horizon+1, Env::OBS_DIM]; per-step columns: [b, horizon].
    let obs = Tensor::<3>::from_inner(w.obs.clone());
    let action_i = Tensor::<2, Int>::from_inner(w.action.clone());
    let reward = Tensor::<2>::from_inner(w.reward.clone());
    let terminated = Tensor::<2>::from_inner(w.terminated.clone());
    let first = Tensor::<2>::from_inner(w.first.clone());

    // Encode the first obs; `z` carries gradient through the dynamics across the whole window.
    let obs0 = obs
        .clone()
        .slice([0..b, 0..1, 0..obs_dim])
        .reshape([b, obs_dim]);
    let mut z = nets.model.encode(obs0, None);

    let mut consistency = Tensor::<1>::zeros([1], device);
    let mut reward_loss = Tensor::<1>::zeros([1], device);
    let mut cont_loss = Tensor::<1>::zeros([1], device);
    let mut td_loss = Tensor::<1>::zeros([1], device);

    // Running "alive at the start of step k" mask, [b, 1], all-ones until the first boundary.
    let mut alive = super::AlivePrefix::new(b, device);
    // The one-hot class axis, built once per update on the action window's device and reused by
    // every rolled step.
    let class_axis = one_hot_class_axis(n_actions, &action_i.device()); // [1, Env::N_ACTIONS]

    for k in 0..horizon {
        // Per-step slices, [b, 1] / [b, Env::N_ACTIONS] / [b, Env::OBS_DIM].
        let term_k = terminated.clone().slice([0..b, k..k + 1]); // [b,1]
        let first_k = first.clone().slice([0..b, k..k + 1]); // [b,1]
        let reward_k = reward.clone().slice([0..b, k..k + 1]); // [b,1]
        let act_idx = action_i.clone().slice([0..b, k..k + 1]); // [b,1] Int
        let act_oh = one_hot(act_idx.clone(), &class_axis); // [b, Env::N_ACTIONS]
        let next_obs = obs
            .clone()
            .slice([0..b, k + 1..k + 2, 0..obs_dim])
            .reshape([b, obs_dim]);

        // Masks (see the doc comment). `valid`/`cmask`/`done` are detached constants.
        let (valid, cmask, done) = window_step_masks(&alive, &first_k, &term_k);

        // Encoder of the real next obs — the consistency target AND the TD bootstrap (detached).
        let z_next_real = nets.model.encode(next_obs, None).detach();
        let z_next_pred = nets.model.step(z.clone(), act_oh.clone());

        // Consistency: mean-squared latent error, per lane, masked by cmask.
        consistency = consistency
            + ((z_next_pred.clone() - z_next_real.clone())
                .powf_scalar(2.0)
                .mean_dim(1)
                * cmask.clone())
            .mean();
        // Reward MSE, masked by valid.
        reward_loss = reward_loss
            + ((nets.model.predict_reward(z.clone(), act_oh.clone()) - reward_k.clone())
                .powf_scalar(2.0)
                * valid.clone())
            .mean();
        // Continuation BCE: target = 1 - done, up-weighting the rare terminal class, masked by valid.
        let cont_target = done.clone().neg().add_scalar(1.0); // 1 - done
        let cont_bce = distributions::continue_bce(
            nets.model.cont_logit(z.clone(), act_oh.clone()),
            cont_target,
            config.continue_pos_weight,
        )
        .reshape([b, 1]);
        cont_loss = cont_loss + (cont_bce * valid.clone()).mean();

        // TD target (device, detached): y = r + γ (1-done) maxₐ minₑ Q_target(enc(obs')).
        let target_min = nets::ensemble_min(&target_q.forward_all(z_next_real)); // [b, Env::N_ACTIONS]
        let vmax = target_min.max_dim(1); // [b, 1]
        let y = (reward_k.clone() + vmax.mul_scalar(config.gamma) * done.neg().add_scalar(1.0))
            .detach();
        for q_m in &nets.q.forward_all(z.clone()) {
            let chosen = q_m.clone().gather(1, act_idx.clone()); // [b, 1]
            td_loss = td_loss + ((chosen - y.clone()).powf_scalar(2.0) * valid.clone()).mean();
        }

        // Advance the alive mask PAST this step: a boundary (terminal or reset-start) here ends the
        // episode, so subsequent steps are masked. boundary = clamp(terminated + first, 0, 1).
        alive = alive.advance(term_k, first_k);
        z = z_next_pred; // roll forward
    }

    let scale = 1.0 / horizon as f32;
    let total = objectives::tdmpc2_weighted_loss(
        consistency,
        reward_loss,
        cont_loss,
        td_loss,
        TdMpc2LossWeights {
            consistency: config.consistency_coef,
            reward: config.reward_coef,
            continuation: config.continue_coef,
            value: config.value_coef,
        },
        Some(scale),
    );

    // Keep the loss as a detached device tensor. Training discards it, so converting it to `f32`
    // here would stall the device on every update. The test reads replay fill once when needed.
    // Native training skips the read, and a browser-side read had no effect; the parity test
    // confirms that both paths can use this cheaper behavior.
    let lazy_loss = total.clone().detach();

    let grads = GradientsParams::from_grads(total.backward(), &nets);
    let nets = optim.step(config.learning_rate, nets, grads);
    (nets, optim, lazy_loss)
}

/// One window step's masks, `(valid, cmask, done)` as documented on [`tdmpc2_update`]: `valid`
/// from the shared [`super::AlivePrefix`], `cmask = valid · (1 - terminated)` and the detached
/// `done = terminated`. The continuous resident's update builds its masks here too.
#[must_use]
pub(super) fn window_step_masks(
    alive: &super::AlivePrefix,
    first_k: &Tensor<2>,
    term_k: &Tensor<2>,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let valid = alive.valid(first_k);
    let cmask = (valid.clone() * (term_k.clone().neg().add_scalar(1.0))).detach();
    let done = term_k.clone().detach();
    (valid, cmask, done)
}

/// The `[1, n_actions]` Int class axis `0..n_actions` that [`one_hot`] compares against, built once
/// per update rather than once per rolled step.
#[must_use]
fn one_hot_class_axis(n_actions: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::<1, Int>::arange(
        0..i64::try_from(n_actions).expect("action axis fits backend arange"),
        device,
    )
    .reshape([1, n_actions])
}

/// One-hot `[b, 1]` Int action indices into `[b, n_actions]` (Float) on the autodiff backend,
/// device-side (keeps the update host-transfer-free). Burn 0.22's `Tensor::one_hot` validates its
/// input with a synchronous `into_scalar` read that panics on wasm, so this compares against the
/// class axis from [`one_hot_class_axis`] on device instead, as `wedge/dreamer.rs`'s
/// `device_one_hot` does. The 0/1 values are identical.
#[must_use]
fn one_hot(idx: Tensor<2, Int>, class_axis: &Tensor<2, Int>) -> Tensor<2> {
    idx.equal(class_axis.clone()).float()
}

/// Load a resident TD-MPC2 checkpoint (`policy.safetensors`, the latent model + Q-ensemble) and run
/// a greedy PLANNED rollout on the resident CartPole, returning the completed-episode returns.
///
/// `config` must match the checkpoint's shape.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` or `eval_steps` fails validation, if the checkpoint at
/// `ckpt_path` cannot be loaded, or if building the resident environment or reading its device
/// state fails.
pub fn eval_tdmpc2_resident(
    config: &TdMpc2ResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // an evaluation context (no owned seed — the caller's config carries it into the family
    // boundary) holds the process-wide runtime lease.
    RuntimeContext::admit_evaluation(|| {
        eval_tdmpc2_resident_admitted(config, ckpt_path, eval_steps, None)
    })
}

pub(crate) fn eval_tdmpc2_resident_admitted(
    config: &TdMpc2ResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    // dispatch through the ONE typed discrete env table, not a hardwired constructor. This
    // family OWNS its checkpoint eval (unlike `dqn`, which routes into `reinforce_eval`): the
    // artefact is a combined `TdMpc2Nets` and the rollout PLANS, so there is no `PolicyNet` for
    // another family's argmax eval to reload.
    (exec::resident_discrete_env(RESIDENT_DISCRETE_ENV)?.tdmpc2_eval)(
        config,
        ckpt_path,
        eval_steps,
        measurement_events,
    )
}

/// [`eval_tdmpc2_resident_admitted`] generalized over the typed discrete env surface — the
/// `tdmpc2_eval` entry each typed env-table row monomorphizes, and the native BLOCKING adapter over
/// the ONE shared greedy planned rollout. The latent model + Q-ensemble are sized from the ENV
/// TYPE's validated metadata, so a checkpoint trained on one shape fails loudly against another
/// instead of silently loading.
///
/// a `Some` sink measures every lane's executed planned action over the whole rollout and
/// receives exactly one `action.smoothness` event plus the per-episode records aligned with the
/// returned episodes ([`super::finish_resident_eval_measurements`]); `None` arms nothing.
pub(crate) fn eval_tdmpc2_resident_admitted_on<Env: ResidentDiscreteExt>(
    config: &TdMpc2ResidentConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    validate_resident_eval_config::<Env>(config, eval_steps)?;
    // The fixed checkpoint-eval width `validate_resident_eval_config` admitted.
    let lanes = RESIDENT_EVAL_LANES;
    let mut measurements = match measurement_events {
        Some(_) => Some(super::resident_eval_measurements(lanes, None)?),
        None => None,
    };
    let eval_seed = validation::evaluation_reset_seed(config.seed);
    let dev = backend::device();
    let mut nets: TdMpc2Nets = TdMpc2Nets {
        model: LatentModel::new(
            Env::OBS_DIM,
            Env::N_ACTIONS,
            config.latent,
            config.hidden,
            &dev,
            None,
        ),
        q: QEnsemble::new(
            config.num_q,
            config.latent,
            config.hidden,
            Env::N_ACTIONS,
            &dev,
        ),
    };
    toolkit::load_module::<_>(&mut nets, ckpt_path)?;
    let planner = PlannerTables::new(
        Env::N_ACTIONS,
        config.plan_horizon,
        lanes,
        config.latent,
        config.hidden,
        config.num_q,
        &dev,
    );
    let returns = future::block_on(greedy_plan_returns_on::<Env>(
        &nets.model.valid(),
        &nets.q.valid(),
        &planner,
        config.gamma,
        ResidentEvalControls {
            lanes,
            steps: eval_steps,
            seed: eval_seed,
        },
        ExecMode::Native,
        measurements.as_mut(),
    ))?;
    if let (Some(measurements), Some(events)) = (measurements, measurement_events) {
        super::finish_resident_eval_measurements(measurements, events)?;
    }
    Ok(returns)
}

/// The ONE greedy PLANNED rollout behind every resident discrete TD-MPC2 surface: an awaited,
/// BATCHED rollout generic over the typed discrete env surface. The
/// model-based analogue of [`super::exec::greedy_episode_returns_on`], planning each action instead
/// of taking a policy argmax; returns each COMPLETED episode's return (a never-terminating lane
/// contributes its full window). Both the periodic training eval and
/// [`eval_tdmpc2_resident_admitted_on`]'s checkpoint eval go through it.
///
/// The env is reset DEVICE-only, and the `2·steps` per-step scalar reads are batched into one
/// `read_async` round-trip (same handles, same order, same bytes as `2·steps` single reads); the
/// oracle test `greedy_planned_rollout_matches_the_sync_oracle` pins that neither moves a return.
/// The plan itself is RNG-free and device-resident, so the rollout stays deterministic per seed.
///
/// `Some(measurements)` records every lane's executed planned action over the WHOLE
/// rollout. Every `MEASURED_READ_STEPS` steps (plus a partial tail) it reads the retained action
/// tensors and the matching first-flag handles once each and records them, so the measured path
/// holds at most one chunk outside the priced host budget. `None` retains nothing and adds no
/// read, so the two-transfer profile is unchanged.
async fn greedy_plan_returns_on<Env: ResidentDiscreteExt>(
    model: &LatentModel,
    q: &QEnsemble,
    planner: &PlannerTables,
    gamma: f32,
    eval: ResidentEvalControls,
    mode: ExecMode,
    mut measurements: Option<&mut ActionMeasurements>,
) -> crate::Result<Vec<f32>> {
    let ResidentEvalControls {
        lanes: n,
        steps,
        seed,
    } = eval;
    // Defense in depth for future internal callers. Production entry points already run the same
    // decision in `validate_resident_config`, before constructing their model or device.
    let host_budget = tdmpc2::planned_eval_host_budget(n, steps).map_err(|detail| {
        crate::OniroError::InvalidConfig(format!("resident.tdmpc2.eval_steps {detail}"))
    })?;
    planner.ensure_actions::<Env>()?;
    let dev = backend::device();
    let mut env = Env::build(n, seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    exec::reset_discrete_env(&mut env)?;
    let mut reward_handles: Vec<Handle> = Vec::with_capacity(steps);
    let mut first_handles: Vec<Handle> = Vec::with_capacity(steps);
    // measured-only state — the not-yet-read action tensors.
    let mut pending_actions: Vec<Tensor<1, Int>> = Vec::new();
    for t in 0..steps {
        let s_t = exec::resident_discrete_obs(&env, n, &env_device)?;
        let z0 = model.encode(s_t, None);
        let action = plan_batch(model, q, planner, gamma, &z0, &dev);
        if measurements.is_some() {
            pending_actions.push(action.clone());
        }
        // SAFETY: the plan selects from the planner's first-action table, whose entries lie in
        // `[0, N_ACTIONS)` (`ensure_actions` checked its action count against `Env` above); this
        // thread built both `action` and `env`.
        let step = unsafe { exec::step_discrete_in_range(&mut env, &action) }?;
        reward_handles.push(super::step_reward_handle(&step)?);
        first_handles.push(super::step_first_handle(&step)?);
        // Row `t` is the action launched into step `t`, so it pairs with step `t`'s first flags;
        // a `first == 1` row is the autoreset launch whose action the env discarded.
        if let Some(measurements) = measurements.as_deref_mut()
            && (pending_actions.len() == super::MEASURED_READ_STEPS || t + 1 == steps)
        {
            let chunk = first_handles[first_handles.len() - pending_actions.len()..].to_vec();
            super::record_pending_discrete_actions(
                "TD-MPC2 evaluation",
                measurements,
                &env_device,
                mem::take(&mut pending_actions),
                chunk,
                n,
                Env::N_ACTIONS,
            )
            .await?;
        }
    }
    // Two transfers total: one batch for every reward handle, one for every `first` handle. The
    // mapped and decoded forms coexist below; `host_budget` prices all four column sets plus the
    // growing result before this operation was admitted.
    tracing::trace!(
        target: "oniro::tdmpc2",
        surface = mode.surface(),
        num_envs = n,
        steps,
        device_to_host_transfers = host_budget.device_to_host_transfers,
        mapped_column_allocations = host_budget.mapped_column_allocations,
        decoded_column_allocations = host_budget.decoded_column_allocations,
        estimated_host_peak_bytes = host_budget.estimated_peak_bytes,
        "planned evaluation host-transfer profile"
    );
    let EpisodeColumns {
        rewards: rew,
        first,
    } = ERRORS
        .read_episode_columns(
            &client,
            mode,
            EpisodeColumnRequest {
                eval: "planned",
                reward_handles,
                first_handles,
                lanes: n,
                steps,
            },
        )
        .await?;
    Ok(super::episode_returns_from(&rew, &first, n, steps))
}

/// Async, wasm-safe discrete TD-MPC2-resident training for the browser uses the SAME
/// `tdmpc2_resident_body` [`train_tdmpc2_resident`] blocks on, with the UI hooks attached.
///
/// Its greedy PLANNED-eval curve comes from `greedy_plan_returns_on` (awaited, batched reads) and
/// the collection env resets device-only — the on-device planned collection + the windowed 4-term
/// update read NOTHING to host (device RNG via `Tensor::random`; the only host RNG is the
/// replay-window draw, whose order is unchanged). The planner is RNG-free, so the eval is
/// deterministic per seed exactly as the native eval.
/// `on_iteration(iter, eval_return, obs_snapshot)` fires once per eval point (the SAME cadence the
/// native adapter pushes its curve) with a `[M, OBS_DIM]` (`M = num_envs.min(64)`, row-major) swarm
/// snapshot of the collection env; stops early if `should_stop()`. No checkpoint IO. On native the
/// shared body's awaited reads resolve on the same wgpu device the blocking adapter uses, so the
/// returned curve equals `train_tdmpc2_resident(&config)` — see the parity test.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run already holds the process-wide runtime
/// lease, an error if `config` fails validation, and any error from building the resident
/// environment or reading its device state during collection or evaluation.
pub async fn train_tdmpc2_resident_browser(
    config: &TdMpc2ResidentConfig,
    ready: &crate::WebGpuReady, // proof the wgpu device was init'd async
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // the runtime context holds the process-wide runtime lease — see `train_tdmpc2_resident`. It is
    // held across the await (the admitted seam below stays the lease-free entry the GPU browser
    // calls under its own externally-held lease).
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_tdmpc2_resident_browser_admitted(config, ready, on_iteration, should_stop, None)
            .await,
    )
    .into_result()
}

/// API policy: `unstable` hidden seam for the lease-holding GPU-browser backend
/// (`hatch:resident-browser-admitted` in `docs/api_policy.md`) — change or remove only in
/// lockstep with the detached `oniro_web_gpu` workspace.
#[doc(hidden)]
pub async fn train_tdmpc2_resident_browser_admitted<'a>(
    config: &TdMpc2ResidentConfig,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // the browser ADAPTER over the ONE shared discrete body — hooks on, no filesystem, no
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
    let ResidentRun { curve, .. } = Box::pin(tdmpc2_resident_body::<WgpuResidentCartPole>(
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

#[cfg(test)]
mod tests;

#[cfg(test)]
mod wedge_tests;
