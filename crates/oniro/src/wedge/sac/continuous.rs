use super::super::exec::{
    BatchedEpisodeColumns, ContinuousGate, EpisodeColumnRequest, EpisodeColumns, ExecMode,
    IterationHooks, overlay_snapshot, step_admitted, step_admitted_on,
};
use super::ERRORS;
use crate::run_metadata::WriteDirectory;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::sac_continuous::SacConfig;
use crate::toolkit::backend::{self, Device};
use crate::toolkit::nets::{GaussianParameters, QSAEnsemble, TanhGaussianPolicy};
use crate::toolkit::objectives::ContinuousSacCriticInputs;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{self, objectives, progress};
use crate::wedge::{ResidentRun, TransitionReplay, sac};
use crate::wedge_algo::RESIDENT_EVAL_LANES;
use crate::{sac_continuous, validation, wedge};
use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Bool, Distribution, Float, Int, Tensor, TensorData, activation};
use cubecl::future;
use cubecl::server::Handle;
use gymnasium::envs::ResidentContinuousEnv;
use rand::RngExt;
use rand::rngs::StdRng;
#[cfg(test)]
use std::cell::RefCell;
use std::mem;
use std::path::Path;

#[must_use]
pub(super) fn sac_c_sample(
    actor: &TanhGaussianPolicy,
    obs: Tensor<2>,
    low: &[f32],
    high: &[f32],
    device: &Device,
) -> objectives::ContinuousSacSample {
    let action_dim = low.len();
    debug_assert_eq!(
        high.len(),
        action_dim,
        "per-dim action bounds must agree in length"
    );
    let mid: Vec<f32> = low.iter().zip(high).map(|(l, h)| (l + h) / 2.0).collect();
    let half: Vec<f32> = low.iter().zip(high).map(|(l, h)| (h - l) / 2.0).collect();
    let mid = Tensor::<2>::from_data(TensorData::new(mid, [1, action_dim]), device);
    let half = Tensor::<2>::from_data(TensorData::new(half, [1, action_dim]), device);
    objectives::sac_c_sample(actor, obs, &mid, &half, action_dim, device)
}

/// Lanes of an iteration that starts `steps_before` environment steps into the run and still take
/// a random warmup action. The CPU collector checks each lane with `total_steps + lane <
/// warmup_steps`, so only the iteration that straddles `warmup_steps` mixes random and policy
/// lanes, its leading lanes random.
#[must_use]
pub(super) fn warmup_lanes(warmup_steps: usize, steps_before: usize, n: usize) -> usize {
    warmup_steps.saturating_sub(steps_before).min(n)
}

/// `[n, width]` mask, true on the first `lanes` rows.
#[must_use]
pub(super) fn leading_lanes(
    lanes: usize,
    n: usize,
    width: usize,
    device: &Device,
) -> Tensor<2, Bool> {
    Tensor::<1, Int>::arange(
        0..i64::try_from(n).expect("lane axis fits backend arange"),
        device,
    )
    .lower_elem(i64::try_from(lanes).expect("warmup lane count fits the lane axis"))
    .reshape([n, 1])
    .repeat_dim(1, width)
}

/// The single shared value of a per-dim bound array when it is uniform across dims (bit-equal),
/// `None` otherwise — lets greedy/warmup paths use exact scalar ops when `action_dim = 1`.
#[must_use]
pub(super) fn uniform_bound(bound: &[f32]) -> Option<f32> {
    let (first, rest) = bound.split_first()?;
    rest.iter()
        .all(|v| v.to_bits() == first.to_bits())
        .then_some(*first)
}

/// Deterministic greedy action from the actor mean on the env's per-dim action box —
/// `mid + half ⊙ tanh(mean)` — flattened to the `[n * ACT_DIM]` bridge layout.
// Uniform `half` uses `mul_scalar`; skip an all-zero midpoint to preserve `-0.0` at `action_dim = 1`.
// Flattening to `[n * action_dim]` retains the scalar `[n]` layout when `action_dim = 1`.
#[must_use]
pub(super) fn greedy_resident_action(
    mean: Tensor<2>,
    low: &[f32],
    high: &[f32],
    n: usize,
) -> Tensor<1> {
    let action_dim = low.len();
    debug_assert_eq!(
        high.len(),
        action_dim,
        "per-dim action bounds must agree in length"
    );
    let device = mean.device();
    let squashed = activation::tanh(mean);
    let half: Vec<f32> = low.iter().zip(high).map(|(l, h)| (h - l) / 2.0).collect();
    let scaled = match uniform_bound(&half) {
        Some(h) => squashed.mul_scalar(h),
        None => squashed * Tensor::<2>::from_data(TensorData::new(half, [1, action_dim]), &device),
    };
    let mid: Vec<f32> = low.iter().zip(high).map(|(l, h)| (l + h) / 2.0).collect();
    let boxed = if mid.iter().all(|m| *m == 0.0) {
        scaled
    } else {
        scaled + Tensor::<2>::from_data(TensorData::new(mid, [1, action_dim]), &device)
    };
    boxed.reshape([n * action_dim])
}

/// The per-lane episode bookkeeping the CONTINUOUS resident SAC collectors carry, and the ONE place
/// their TD `done` mask is built.
///
/// The subtlety it exists for is the TIME LIMIT. Every resident continuous env enforces a step cap
/// on-device, but they report it on the SEPARATE `truncated` channel (see [`crate::wedge::step_truncated`]) —
/// resident Pendulum and PointMass have no terminal state and hard-zero `terminated`, while
/// MountainCarContinuous classifies each done lane as a goal terminal XOR a cap. So the `terminated`
/// this type is handed is ALREADY truncation-free; no host step-count mirror is needed to recover
/// the split. What must NOT happen is a
/// capped transition becoming `done`: it has a genuine next obs (the kernel resets on the FOLLOWING
/// step), and zeroing its bootstrap collapses the critic target to `y = r` at an ordinary
/// in-distribution state. The CPU sibling never does that — `sac_continuous`'s `collect_iter` pushes
/// only `step.terminated` (`let terminal = step.terminated;`), with the truncation merely triggering
/// a reset, and its Pendulum returns `terminated: false` forever.
///
/// `done` is then the discrete replay's `terminated + first` rule ([`transition_done`]) restricted
/// to real terminals: the terminal step itself, plus the AUTORESET step that follows one. The
/// autoreset step (`first == 1`) is a fabricated transition — `s` is the ended episode's last state,
/// `r = 0`, `s'` a fresh init — that the CPU `sac_continuous` never stores at all (it resets between
/// pushes). After a REAL terminal, marking it done is right: `y = 0` teaches `Q(terminal) = 0`
/// instead of a fake cross-episode edge. After a TRUNCATION it must NOT be marked done, or the
/// critic learns `Q(s, a) = 0` at a perfectly ordinary in-distribution state; it is stored as an
/// ordinary bootstrapping row instead (`y = γ·V(s')`, which is the autoreset MDP's own transition).
/// `prev_terminal` IS that carry, because the kernel resets a lane on the step AFTER the one it
/// flagged, so a lane's `first == 1` step is exactly the step after its boundary — and carrying only
/// the REAL terminal forward is what keeps the post-truncation row bootstrapping.
///
/// Why the fabricated row is STORED at all, rather than dropped as the CPU sibling effectively does:
/// the device replay is written one whole `[n, ..]` BATCH per step ([`TransitionReplay::push`]
/// slice-assigns a contiguous `pos..pos+n` block, which is what keeps the ring's capacity a multiple
/// of `n` and its wrap branch-free). Skipping a single lane would need either a per-lane scatter or a
/// compaction pass on device, both of which cost more than the row costs. After a real terminal the
/// row is CORRECT anyway (`y = 0` is exactly `Q(terminal) = 0`); after a truncation it is a real
/// transition of the autoreset MDP the collector actually samples from, so the residual error is the
/// one cross-episode edge `Q(s_cap, a) = γ·V(fresh init)` per episode out of `cap` rows — bounded, and
/// far smaller than the `Q → 0` a raw `clamp(terminated + first, 0, 1)` rule would teach at that same
/// state.
///
/// [`transition_done`]: crate::wedge::device_ring::transition_done
/// [`TransitionReplay::push`]: crate::wedge::device_ring::TransitionReplay::push
pub(super) struct ContinuousEpisodes {
    /// `[n]` the PREVIOUS step's REAL-terminal mask, carried one step so the autoreset row that
    /// follows a real terminal is still marked done.
    prev_terminal: Tensor<1>,
}

/// What [`DONE_PROBE`] records about the calls to [`ContinuousEpisodes::done`].
#[cfg(test)]
#[derive(Clone)]
pub(super) struct DoneProbe {
    /// How many times the collector has called it so far.
    pub(super) calls: usize,
    /// The last `terminated` the collector handed it.
    pub(super) terminated: Tensor<1>,
    /// The TD `done` it derived from that.
    pub(super) done: Tensor<1>,
}

#[cfg(test)]
thread_local! {
    /// Test-only WIRING probe. The derivation below has its own unit test, but that test cannot see
    /// whether a collector uses it: a collect block regressed to the raw `clamp(terminated + first,
    /// 0, 1)` rule would simply stop calling `done` — and the sync/browser parity locks compare the
    /// two collect blocks against EACH OTHER, so they would regress together and still pass. Tensors
    /// (not host floats) are stashed, so the probe adds NO GPU→host read to the collect blocks it
    /// observes; the test reads them once at the end.
    pub(super) static DONE_PROBE: RefCell<Option<DoneProbe>> = const { RefCell::new(None) };
}

impl ContinuousEpisodes {
    /// All lanes with no terminal pending — the state right after `env.reset()`, whose all-lanes
    /// autoreset launch zeroed every lane's `step_count` and cleared `done`.
    pub(super) fn new(n: usize, device: &Device) -> Self {
        Self {
            prev_terminal: Tensor::zeros([n], device),
        }
    }

    /// Carry the bookkeeping over one collected step's `terminated` flag — the env's OWN channel,
    /// the step cap living on `truncated` and so absent from it — and return that step's TD `done`
    /// mask (the derivation, and why it is not just `terminated + first`, is in the type docs).
    /// The derivation uses only `terminated`; `_first` remains available to the comparison tables.
    pub(super) fn done(&mut self, terminated: Tensor<1>) -> Tensor<1> {
        let done = (terminated.clone() + self.prev_terminal.clone()).clamp(0.0, 1.0);
        self.prev_terminal = terminated;
        #[cfg(test)]
        DONE_PROBE.with(|probe| {
            let calls = probe.borrow().as_ref().map_or(0, |recorded| recorded.calls);
            *probe.borrow_mut() = Some(DoneProbe {
                calls: calls + 1,
                terminated: self.prev_terminal.clone(),
                done: done.clone(),
            });
        });
        done
    }
}

/// Greedy (deterministic-mean action) rollout of a resident-SAC actor on ANY resident continuous
/// env `E`; returns the completed-episode returns. The squashed mean is mapped onto the env's
/// per-dim action box ([`greedy_resident_action`]), and the obs is bridged at the env's `OBS_DIM`.
/// A NaN actor output fails the rollout at its next batched read.
pub(super) fn greedy_resident_returns<E: ResidentContinuousEnv + 'static>(
    actor: &TanhGaussianPolicy,
    n: usize,
    steps: usize,
    seed: u64,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    let mut env = wedge::build_continuous_env::<E>(n, seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    // Opt-in only; bounds match continuous SAC collection measurements.
    let mut measurements = match measurement_events.as_ref() {
        Some(_) => {
            let bounds = wedge::action_bounds::<E>();
            Some(wedge::resident_eval_measurements(n, Some(&bounds))?)
        }
        None => None,
    };
    let mut pending_actions = Vec::new();
    env.try_reset().map_err(wedge::bridge_error)?;
    let mut columns = BatchedEpisodeColumns::new(&client, "SAC continuous", n, steps);
    let mut gate = ContinuousGate::new::<E>(n, &backend::device());
    // Each step's attached observation is the next step's input.
    let mut obs = wedge::resident_obs(&env, n, E::OBS_DIM, &env_device)?;
    for step_index in 0..steps {
        let GaussianParameters { mean, .. } = actor.forward(obs);
        // Per-dim greedy actions preserve scalar values when `action_dim = 1`.
        let action = greedy_resident_action(mean, E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM, n);
        if measurements.is_some() {
            pending_actions.push(action.clone().reshape([n, E::ACT_DIM]));
        }
        let action = gate.admit(action)?;
        // SAFETY: this thread built `action` and `env`.
        let step = unsafe { step_admitted(&mut env, action) }?;
        obs = wedge::step_obs(&step, n, E::OBS_DIM, &env_device)?;
        if columns.push_admitted(&step, step_index + 1 == steps, &mut gate)?
            && let Some(measurements) = measurements.as_mut()
        {
            wedge::record_greedy_continuous_actions(
                "SAC continuous evaluation",
                measurements,
                &mut pending_actions,
                columns.first(),
                n,
                E::ACTION_LOW_PER_DIM,
                E::ACTION_HIGH_PER_DIM,
            )?;
        }
    }
    let returns = columns.returns();
    if let (Some(measurements), Some(events)) = (measurements, measurement_events) {
        wedge::finish_resident_eval_measurements(measurements, events)?;
    }
    Ok(returns)
}

/// Off-policy max-entropy SAC on the GPU-resident collector of any [`ResidentContinuousEnv`] `E`.
///
/// A reparameterised tanh-Gaussian actor samples on-device into continuous device replay. The soft
/// twin-`QSAEnsemble` Q(s,a) update, auto-α, and Polyak target mirror CPU `sac_continuous`. Returns
/// the periodic greedy-evaluation curve (mean episode return).
///
/// On Pendulum with 64 resident environments, the auto-tuned temperature oscillates at the default
/// `alpha_lr` of 3e-4: the policy reaches about -465, then degrades. At `alpha_lr` ≈ 1e-4, it
/// converges and holds a best greedy evaluation near -153. That measurement kept the step cap out of
/// TD `done` (see `ContinuousEpisodes`). Treating capped transitions as terminal gave about -173.
/// The CPU `sac_continuous` reaches -193. Prefer increasing the number of parallel environments to
/// increasing the per-step α learning rate.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if the resident
/// environment cannot be built or a collection, update or evaluation step fails.
pub fn train_sac_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &SacConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds the process-wide runtime lease — see [`train_sac_resident`].
    RuntimeContext::admit_family_training(config.seed, || {
        train_sac_resident_continuous_admitted::<E>(config, num_envs)
    })
}

pub(crate) fn train_sac_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &SacConfig,
    num_envs: usize,
) -> crate::Result<Vec<f32>> {
    Ok(run_sac_resident_continuous_admitted::<E>(config, num_envs, None, None, None)?.curve)
}

/// [`train_sac_resident_continuous`] with optional checkpointing.
///
/// Saves the actor and its optimiser, twin Q and its moments, the Polyak target, and the tuned
/// `log_alpha` (see `save_critic_state`). `resume` warm-starts all of these states.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if the resident
/// environment cannot be built, a collection, update or evaluation step fails, or the checkpoint
/// cannot be saved.
pub fn run_sac_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &SacConfig,
    num_envs: usize,
    ckpt_dir: &Path,
    resume: Option<&Path>,
) -> crate::Result<ResidentRun> {
    // The runtime context holds the process-wide runtime lease — see [`train_sac_resident`].
    let _context = RuntimeContext::for_family_training(config.seed)?;
    sac::validate_sac_continuous_config::<E>(config, num_envs, E::MAX_EPISODE_STEPS)?;
    let directory = WriteDirectory::open(ckpt_dir, "resident checkpoint")?;
    RunOutcome::from_result(run_sac_resident_continuous_admitted::<E>(
        config,
        num_envs,
        Some(&directory),
        resume,
        None,
    ))
    .into_result()
}

pub(crate) fn run_sac_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &SacConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<ResidentRun> {
    // A `Some` sink arms the measurement slot over the env's own action box and receives
    // one `action.smoothness` event per evaluation point; `None` is the unmeasured A/B-pinned path.
    let mut measurement_slot = match measurement_events {
        Some(_) => {
            let bounds = wedge::action_bounds::<E>();
            Some(ActionMeasurements::try_new(num_envs, Some(&bounds))?)
        }
        None => None,
    };
    // The native BLOCKING adapter over the ONE shared continuous body — see
    // [`run_sac_resident_admitted_on`] for why `cubecl::future::block_on` awaits exactly the reads
    // synchronous callers expect.
    future::block_on(sac_resident_continuous_body::<E>(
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

/// The ONE async implementation body behind every resident CONTINUOUS SAC cell — the discrete
/// body's sibling ([`sac_resident_body`], whose docs cover the adapter split), generic over
/// gymnasium's `ResidentContinuousEnv` rather than the discrete surface. That trait is ALREADY the
/// production dispatch seam for two real shapes — Pendulum (`OBS_DIM = 3`, box ±2) and
/// MountainCarContinuous (`OBS_DIM = 2`, box ±1), both reachable through
/// `wedge_algo::run_sac_continuous` — so this body's generalization is exercised by production cells,
/// not a test-only adapter.
///
/// Three continuous-only differences from the discrete body:
///   * every step goes through a `ContinuousGate`, which clamps the action into the box on the
///     device and adds its NaN flag to the next `mean_logp` read (or a read at the end of the
///     run), so a step reads nothing back;
///   * the update awaits `mean_logp` on the host (it drives `log_alpha`);
///   * the greedy eval is [`greedy_resident_returns_async`], the batched, awaited counterpart of
///     the sync [`greedy_resident_returns`] the checkpoint eval uses.
///
/// [`sac_resident_body`]: super::discrete::sac_resident_body
#[expect(
    clippy::cast_possible_wrap,
    reason = "Each `0..filled` replay draw becomes a Burn `Int` for resident replay gather; this minibatch loop uses the backend's i32 index representation."
)]
#[expect(
    clippy::too_many_lines,
    reason = "runs continuous resident actor critic collection, updates, and eval"
)]
pub(super) async fn sac_resident_continuous_body<E: ResidentContinuousEnv + 'static>(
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
    let (n, obs_dim, action_dim) = (num_envs, E::OBS_DIM, E::ACT_DIM);
    // REPORT the invalid-config corner rather than panicking on it — this fn is `Result`-typed and
    // its whole caller chain (`wedge_algo::sac_train_resident_continuous` → `Algo::train`) expects a
    // clean `InvalidConfig`, exactly as the discrete twin above delivers. Validating BEFORE any
    // device work also means a rejected config never has to bring a GPU adapter up first.
    let cap = sac::validate_sac_continuous_config::<E>(config, n, E::MAX_EPISODE_STEPS)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    super::arm_sac_measurement(&mut action_measurements, config, n, mode)?;
    let dev = backend::device();
    dev.seed(config.seed);
    let mut rng = StdRng::seed_from_u64(config.seed);
    let target_entropy = config.target_entropy.unwrap_or(-(action_dim as f32));
    let mut log_alpha = config.init_alpha.max(1e-4).ln();

    let mut actor = TanhGaussianPolicy::new(obs_dim, action_dim, config.hidden, &dev);
    let mut q = QSAEnsemble::new(2, obs_dim, action_dim, config.hidden, &dev);
    let mut actor_optim = AdamConfig::new().init();
    let mut q_optim = AdamConfig::new().init();
    let mut q_target = q.clone();
    if let Some(dir) = resume {
        // Warm-resume the whole LEARNER, exactly as the discrete twin does (and for the same reason:
        // the actor loss is backprop THROUGH Q, so a fresh critic drags the restored policy toward a
        // random value function). `require_artefacts` first so an incomplete set names its gap.
        let ck = dir.join("checkpoints");
        sac_continuous::require_artefacts(&ck)?;
        (actor, actor_optim) = wedge::load_full_state(actor, actor_optim, &ck)?;
        (q, q_target, q_optim, log_alpha) = super::load_critic_state(q, q_optim, &ck)?;
    }

    let mut replay: TransitionReplay<2, 2, Float> =
        TransitionReplay::new([cap, obs_dim], [cap, action_dim], &dev);
    let mut env = wedge::build_continuous_env::<E>(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    // Device-only reset (no host read); a provider failure stops the run here.
    env.try_reset().map_err(wedge::bridge_error)?;
    // Only collection steps move this env, so after this lease each step's attached observation is
    // the next step's input.
    let mut obs_c = wedge::collect_result(wedge::resident_obs(&env, n, obs_dim, &env_device))?;
    let mut gate = ContinuousGate::new::<E>(n, &dev);
    let mut eval_curve = Vec::new();
    let mut episodes = ContinuousEpisodes::new(n, &dev);
    // Collection steps awaiting one batched read, kept only while measuring — see the
    // discrete body. The recorded value is `action_c`, the bounded action the env steps on.
    let mut pending_actions: Vec<Tensor<2>> = Vec::new();
    let mut pending_first_handles: Vec<Handle> = Vec::new();

    for iteration in 0..config.iterations {
        // ---- Collect: one on-device reparam sample → f32 torque handle → continuous replay ----
        {
            // WARMUP means RANDOM ACTIONS, not just a delayed update: `warmup_steps` is documented
            // as "Random-action environment steps before learning starts (fills the replay)" and the
            // CPU `sac_continuous` branches its ACTION on the same knob (`S::warmup_action`, a
            // uniform draw over the action box) lane by lane, so the iteration that straddles the
            // threshold mixes random and policy lanes (`warmup_lanes`).
            // Uniform bounds use one `Uniform(low, high)` draw of shape `[n, action_dim]`.
            // At `action_dim = 1`, this preserves the scalar draw and its RNG order.
            // Differing per-dim bounds use a unit-uniform draw followed by per-dim affine mapping.
            let random_lanes = warmup_lanes(config.warmup_steps, iteration * n, n);
            let random = || {
                if let (Some(low), Some(high)) = (
                    uniform_bound(E::ACTION_LOW_PER_DIM),
                    uniform_bound(E::ACTION_HIGH_PER_DIM),
                ) {
                    Tensor::<2>::random(
                        [n, action_dim],
                        Distribution::Uniform(f64::from(low), f64::from(high)),
                        &dev,
                    )
                } else {
                    let low = E::ACTION_LOW_PER_DIM;
                    let high = E::ACTION_HIGH_PER_DIM;
                    let span: Vec<f32> = low.iter().zip(high).map(|(l, h)| h - l).collect();
                    let unit =
                        Tensor::<2>::random([n, action_dim], Distribution::Uniform(0.0, 1.0), &dev);
                    unit * Tensor::<2>::from_data(TensorData::new(span, [1, action_dim]), &dev)
                        + Tensor::<2>::from_data(
                            TensorData::new(low.to_vec(), [1, action_dim]),
                            &dev,
                        )
                }
            };
            let policy = || {
                sac_c_sample(
                    &actor.valid(),
                    obs_c.clone(),
                    E::ACTION_LOW_PER_DIM,
                    E::ACTION_HIGH_PER_DIM,
                    &dev,
                )
                .action
            };
            let action_c = if random_lanes == n {
                random()
            } else if random_lanes == 0 {
                policy()
            } else {
                policy().mask_where(leading_lanes(random_lanes, n, action_dim, &dev), random())
            };
            // Flattening `[n, action_dim]` to `[n * action_dim]` preserves the scalar layout when `action_dim = 1`.
            let executed =
                wedge::collect_result(gate.admit(action_c.clone().reshape([n * action_dim])))?;
            // SAFETY: this thread built `executed` and `env`.
            let step = unsafe { step_admitted_on(&mut env, executed, mode) }.await;
            let step = wedge::collect_result(step)?;
            let next_obs_c =
                wedge::collect_result(wedge::step_obs(&step, n, obs_dim, &env_device))?;
            let reward_c = wedge::collect_result(super::super::step_reward(&step, n, &env_device))?
                .mul_scalar(config.reward_scale);
            // `done` built from the env's TRUNCATION-FREE `terminated` (see `ContinuousEpisodes`):
            // a capped transition keeps its TD bootstrap, exactly as on the CPU `sac_continuous`.
            let done_c = episodes.done(
                wedge::collect_result(super::super::step_terminated(&step, n, &env_device))?
                    .float(),
            );
            if action_measurements.is_some() {
                pending_actions.push(action_c.clone());
                pending_first_handles.push(wedge::collect_result(
                    super::super::step_first_handle(&step),
                )?);
            }
            replay.push(obs_c, action_c, reward_c, next_obs_c.clone(), done_c);
            obs_c = next_obs_c;
        }
        if let Some(measurements) = action_measurements.as_mut()
            && pending_actions.len() >= wedge::MEASURED_READ_STEPS
        {
            wedge::collect_result(
                wedge::record_pending_continuous_actions(wedge::PendingContinuousActionGrid {
                    family: "SAC continuous",
                    measurements,
                    device: &env_device,
                    actions: mem::take(&mut pending_actions),
                    first_handles: mem::take(&mut pending_first_handles),
                    num_envs: n,
                    low: E::ACTION_LOW_PER_DIM,
                    high: E::ACTION_HIGH_PER_DIM,
                })
                .await,
            )?;
        }

        // ---- Update: soft twin-Q(s,a) target + reparam actor + auto-α + Polyak (fixed minibatch) ----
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
                let action = Tensor::<2>::from_inner(action_c);
                let reward = Tensor::<1>::from_inner(reward_c);
                let next_obs = Tensor::<2>::from_inner(next_obs_c);
                let done = Tensor::<1>::from_inner(done_c);

                // Critic: soft twin-Q target from a detached next-state reparam sample.
                // Per-dim sampling preserves scalar values and draw order when `action_dim = 1`.
                let objectives::ContinuousSacSample {
                    action: a2,
                    normalized_log_prob: logp2,
                } = sac_c_sample(
                    &actor,
                    next_obs.clone(),
                    E::ACTION_LOW_PER_DIM,
                    E::ACTION_HIGH_PER_DIM,
                    &dev,
                );
                let (a2, logp2) = (a2.detach(), logp2.detach());
                let critic_loss = objectives::sac_continuous_critic_loss(
                    &q,
                    &q_target,
                    ContinuousSacCriticInputs {
                        observations: obs.clone(),
                        actions: action,
                        rewards: reward,
                        next_observations: next_obs,
                        done,
                        next_actions: a2,
                        normalized_logp_next: logp2,
                        alpha,
                        gamma: config.gamma,
                    },
                );
                let grads = GradientsParams::from_grads(critic_loss.backward(), &q);
                q = q_optim.step(config.learning_rate, q, grads);

                // Actor (reparameterised) + temperature. `mean_logp` comes from the pre-step sample
                // and is AWAITED after the actor step is queued (it drives `log_alpha`); the first
                // read after a collection also carries the gate's NaN flag, which leaves the
                // `mean_logp` bytes as they are.
                // Per-dim sampling preserves scalar values and draw order when `action_dim = 1`.
                let objectives::ContinuousSacSample {
                    action: a_pi,
                    normalized_log_prob: logp_pi,
                } = sac_c_sample(
                    &actor,
                    obs.clone(),
                    E::ACTION_LOW_PER_DIM,
                    E::ACTION_HIGH_PER_DIM,
                    &dev,
                );
                let (mean_logp, flag_folded) = gate.fold(logp_pi.clone().detach().mean());
                let actor_loss =
                    objectives::sac_continuous_actor_loss(&q, obs, a_pi, logp_pi, alpha);
                let grads = GradientsParams::from_grads(actor_loss.backward(), &actor);
                actor = actor_optim.step(config.learning_rate, actor, grads);
                let logp_values = mean_logp
                    .into_data_async()
                    .await
                    .map_err(|error| {
                        ERRORS.backend(mode, "continuous SAC log-prob export failed", error)
                    })
                    .map_err(wedge::update_error)?
                    .try_to_vec::<f32>()
                    .map_err(|error| {
                        ERRORS.component_with(mode, "log-prob data conversion failed", error)
                    })
                    .map_err(wedge::update_error)?;
                // The flag reports collection steps, so its failure is a collection one.
                let mean_logp = ContinuousGate::unfold(&logp_values, flag_folded, ERRORS, mode)
                    .map_err(wedge::collect_error)?
                    .first()
                    .copied()
                    .ok_or_else(|| ERRORS.component(mode, "continuous SAC log-prob is empty"))
                    .map_err(wedge::update_error)?;
                log_alpha =
                    (log_alpha + config.alpha_lr * (mean_logp + target_entropy)).clamp(-10.0, 2.0);

                q_target = q_target.soft_update(&q, 1.0 - config.tau);
            }
        }

        // Kept alongside the push so the tick below can report THIS iteration's eval — see the
        // discrete body [`sac_resident_body`].
        let mut evaluated = None;
        if super::super::eval_due(config.eval_every, iteration, config.iterations) {
            let er = greedy_resident_returns_async::<E>(
                &actor.valid(),
                n.min(RESIDENT_EVAL_LANES),
                E::MAX_EPISODE_STEPS,
                config.seed ^ 0x5ac,
                mode,
            )
            .await
            .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            let point = super::super::mean_or_zero(&er);
            evaluated = Some(point);
            eval_curve.push(point);
            // Intervals close on the curve's own cadence — see the discrete body.
            if let Some(measurements) = action_measurements.as_mut() {
                wedge::collect_result(
                    wedge::record_pending_continuous_actions(wedge::PendingContinuousActionGrid {
                        family: "SAC continuous",
                        measurements,
                        device: &env_device,
                        actions: mem::take(&mut pending_actions),
                        first_handles: mem::take(&mut pending_first_handles),
                        num_envs: n,
                        low: E::ACTION_LOW_PER_DIM,
                        high: E::ACTION_HIGH_PER_DIM,
                    })
                    .await,
                )?;
                hooks.close_measurement_interval(measurements, iteration as u64)?;
            }
            // Overlay snapshot (browser adapter only): async-read the collection env's current
            // packed obs (E::OBS_DIM wide), hand the first M lanes to the callback. An EXTRA read
            // that samples no RNG and feeds no training.
            if let Some(on_iteration) = hooks.on_iteration.as_mut() {
                let snapshot = overlay_snapshot(
                    wedge::resident_obs(&env, n, obs_dim, &env_device)?,
                    ERRORS,
                    mode,
                )
                .await?;
                on_iteration(iteration, point, &snapshot);
            }
            hooks.publish_measurement()?;
        }
        // The run orchestrator's per-iteration seam — see the discrete body. Native only: the
        // browser adapter never ticks (its host is the UI callback above).
        if hooks.tick {
            progress::resident_tick(iteration as u64, evaluated)?;
        }
        if hooks.should_stop.is_some_and(|should_stop| should_stop()) {
            break;
        }
    }

    // Collection steps after the last `mean_logp` read still need their NaN flag checked.
    gate.finish(ERRORS, mode)
        .await
        .map_err(wedge::collect_error)?;
    // Trailing pending steps after an early stop are dropped — see the discrete body.
    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..n {
            wedge::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let mut saved = super::super::save_full_state(actor, &actor_optim, ckpt_dir)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    saved.extend(
        super::save_critic_state(q, &q_optim, &q_target, log_alpha, ckpt_dir)
            .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?,
    );
    *measurement_slot = action_measurements;
    Ok(ResidentRun {
        curve: eval_curve,
        checkpoints: saved,
    })
}

/// Async, wasm-safe counterpart of [`greedy_resident_returns`]: a greedy (deterministic-mean
/// action) rollout of a resident-SAC actor on any resident continuous env `E`, with every GPU→host
/// read AWAITED and the env reset device-only (sync reads / `reset()` panic on wasm). On native the
/// async reads resolve on the same wgpu device the sync path uses, so it returns an identical vec,
/// making it the eval of the ONE shared continuous body. It does not call the sync helper because
/// its reads must be awaited on wasm. The sync [`greedy_resident_returns`] is for checkpoint eval.
pub(super) async fn greedy_resident_returns_async<E: ResidentContinuousEnv + 'static>(
    actor: &TanhGaussianPolicy,
    n: usize,
    steps: usize,
    seed: u64,
    mode: ExecMode,
) -> crate::Result<Vec<f32>> {
    let mut env = wedge::build_continuous_env::<E>(n, seed)?;
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    // Device-only reset (no host read), the same reset the sync `greedy_resident_returns` does.
    env.try_reset().map_err(wedge::bridge_error)?;
    let mut reward_handles: Vec<Handle> = Vec::with_capacity(steps);
    let mut first_handles: Vec<Handle> = Vec::with_capacity(steps);
    let mut gate = ContinuousGate::new::<E>(n, &backend::device());
    // Each step's attached observation is the next step's input.
    let mut obs = wedge::resident_obs(&env, n, E::OBS_DIM, &env_device)?;
    for _ in 0..steps {
        let GaussianParameters { mean, .. } = actor.forward(obs);
        // Per-dim greedy actions preserve scalar values when `action_dim = 1`.
        let action = greedy_resident_action(mean, E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM, n);
        let action = gate.admit(action)?;
        // SAFETY: this thread built `action` and `env`.
        let step = unsafe { step_admitted_on(&mut env, action, mode) }.await?;
        obs = wedge::step_obs(&step, n, E::OBS_DIM, &env_device)?;
        reward_handles.push(super::super::step_reward_handle(&step)?);
        first_handles.push(super::super::step_first_handle(&step)?);
    }
    // Batch the per-step reward/first reads into ONE round-trip each (see this helper):
    // `2·steps` browser buffer-map round-trips → 2, byte-identical. The reward read also carries
    // the gate's NaN flag.
    let EpisodeColumns {
        rewards: rew,
        first,
    } = ERRORS
        .read_admitted_episode_columns(
            &client,
            mode,
            EpisodeColumnRequest {
                eval: "continuous",
                reward_handles,
                first_handles,
                lanes: n,
                steps,
            },
            &mut gate,
        )
        .await?;
    Ok(super::super::episode_returns_from(&rew, &first, n, steps))
}

/// Async, wasm-safe continuous SAC-resident training for the browser: uses the same
/// `sac_resident_continuous_body` [`train_sac_resident_continuous`] blocks on, with the UI hooks
/// attached.
///
/// Every GPU→host read in that body is `.await`ed (sync reads panic on wasm) and the collection env
/// resets device-only. The eval curve comes from `greedy_resident_returns_async` (the sync
/// `greedy_resident_returns` blocks on its device reads and cannot run on wasm, so it is reserved
/// for the checkpoint-eval path). The one training-affecting host read — `mean_logp` (drives
/// `log_alpha`) — is awaited too; on native `log_alpha` evolves identically.
/// `on_iteration(iter, eval_return, obs_snapshot)` fires once per eval point (the same cadence the
/// native adapter pushes its curve) with a `[M, E::OBS_DIM]` (`M = n.min(64)`, row-major) swarm
/// snapshot of the collection env; stops early if `should_stop()`. No checkpoint IO. On native the
/// returned curve equals `train_sac_resident_continuous::<E>(&config, num_envs)` — see the parity
/// test in this module's `tests`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if the resident
/// environment cannot be built or a collection, update or evaluation step fails.
pub async fn train_sac_resident_continuous_browser<E: ResidentContinuousEnv + 'static>(
    config: &SacConfig,
    num_envs: usize,
    ready: &crate::WebGpuReady, // proof the wgpu device was init'd async
    on_iteration: impl FnMut(usize, f32, &[f32]),
    should_stop: impl Fn() -> bool,
) -> crate::Result<Vec<f32>> {
    // The runtime context holds the process-wide runtime lease — see [`train_sac_resident`]. It is
    // held across the await.
    let _context = RuntimeContext::for_family_training(config.seed)?;
    RunOutcome::from_result(
        train_sac_resident_continuous_browser_admitted::<E>(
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
pub async fn train_sac_resident_continuous_browser_admitted<
    'a,
    E: ResidentContinuousEnv + 'static,
>(
    config: &SacConfig,
    num_envs: usize,
    _ready: &crate::WebGpuReady,
    mut on_iteration: impl FnMut(usize, f32, &[f32]) + 'a,
    should_stop: impl Fn() -> bool + 'a,
    measurement_callback: Option<Box<dyn FnMut(crate::MetricEvent) -> crate::Result<()>>>,
) -> crate::Result<Vec<f32>> {
    // The browser ADAPTER over the ONE shared continuous body — hooks on, no filesystem, no
    // orchestrator tick, the same env type the caller selected.
    let mut action_measurements = if measurement_callback.is_some() {
        let bounds = wedge::action_bounds::<E>();
        Some(ActionMeasurements::try_new(num_envs, Some(&bounds))?)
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
    let ResidentRun { curve, .. } = sac_resident_continuous_body::<E>(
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

/// Load a continuous resident SAC checkpoint (`policy.safetensors`, the `TanhGaussianPolicy` actor)
/// and run a greedy (mean-action) rollout on the resident continuous env `E`, returning episode
/// returns.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `eval_steps` fails validation, an error if the checkpoint at
/// `ckpt_path` cannot be loaded into the configured network shape, and an error if the resident
/// environment cannot be built or the greedy rollout fails.
pub fn eval_sac_resident_continuous<E: ResidentContinuousEnv + 'static>(
    config: &SacConfig,
    ckpt_path: &Path,
    eval_steps: usize,
) -> crate::Result<Vec<f32>> {
    // Evaluation admission uses the runtime context and does not own a seed.
    RuntimeContext::admit_evaluation(|| {
        eval_sac_resident_continuous_admitted::<E>(config, ckpt_path, eval_steps, None)
    })
}

pub(crate) fn eval_sac_resident_continuous_admitted<E: ResidentContinuousEnv + 'static>(
    config: &SacConfig,
    ckpt_path: &Path,
    eval_steps: usize,
    measurement_events: Option<&mut Vec<crate::MetricEvent>>,
) -> crate::Result<Vec<f32>> {
    sac::validate_sac_continuous_eval_config::<E>(config, eval_steps)?;
    let dev = backend::device();
    let mut actor = TanhGaussianPolicy::new(E::OBS_DIM, E::ACT_DIM, config.hidden, &dev);
    toolkit::load_module::<_>(&mut actor, ckpt_path)?;
    greedy_resident_returns::<E>(
        &actor.valid(),
        RESIDENT_EVAL_LANES,
        eval_steps,
        config.seed ^ 0x5ac,
        measurement_events,
    )
}
