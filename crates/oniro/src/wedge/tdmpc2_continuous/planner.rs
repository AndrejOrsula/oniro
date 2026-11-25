use super::super::exec::{
    AdmittedAction, EpisodeColumnRequest, EpisodeColumns, ExecMode, step_admitted_on,
};
use super::super::{AlivePrefix, ContinuousWindowBatch, ResidentEvalControls};
use super::{ContinuousOptim, ERRORS, PolicyOptim, TdMpc2ResidentContinuousConfig};
use crate::toolkit::backend::Device;
use crate::toolkit::nets::{
    ContinuousNets, GaussianParameters, LatentModel, QSAEnsemble, TanhGaussianPolicy,
};
use crate::toolkit::objectives::TdMpc2LossWeights;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{distributions, nets, objectives};
use crate::{tdmpc2, tdmpc2_continuous, wedge};
use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor;
use burn::tensor::{Int, Tensor, TensorData, activation};
use cubecl::server::Handle;
use gymnasium::envs::ResidentContinuousEnv;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use std::mem;

#[must_use]
pub(super) fn box_tensors(
    action_low: &[f32],
    action_high: &[f32],
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    // Width follows per-dim bounds; `action_dim = 1` preserves scalar affine arithmetic.
    let d = action_low.len();
    debug_assert_eq!(
        action_high.len(),
        d,
        "per-dimension action bounds must have matching widths"
    );
    let mid: Vec<f32> = action_low
        .iter()
        .zip(action_high)
        .map(|(&lo, &hi)| 0.5 * (lo + hi))
        .collect();
    let half: Vec<f32> = action_low
        .iter()
        .zip(action_high)
        .map(|(&lo, &hi)| 0.5 * (hi - lo))
        .collect();
    (
        Tensor::<2>::from_data(TensorData::new(mid, [1, d]), device),
        Tensor::<2>::from_data(TensorData::new(half, [1, d]), device),
    )
}

/// The per-env top-`elites` selection by score. Returns `(elite scores, elite indices)`, both
/// `[n_env, elites]` in STRICT DESCENDING score order.
///
/// This choice follows a platform capability difference, like the browser-only `ppo` phase
/// measurement in [`ExecMode`]:
///   * `Native` keeps `topk_with_indices`, which on burn-wgpu (no GPU sort) hits burn's host-sort
///     fallback — a SYNCHRONOUS device→host read of the score matrix, a host `sort_unstable_by`,
///     and an upload of the sorted values + indices. That sync read PANICS on wasm.
///   * `Browser` selects by ITERATED MASKED ARGMAX: argmax is a pure device reduction (no
///     readback) returning the FIRST index on ties. Each round records the per-row max index, then
///     masks that column to `NEG_INFINITY` so the next round finds the next-largest. Both emit the
///     k largest in the same descending order, so for distinct finite scores the index list, the
///     gathered scores and their order all match — which is what the order-dependent `sum_dim`
///     refit downstream needs. (Sanitized `f32::MIN` floor ties sit below the top-k; the residual
///     tie-order ambiguity is the same measure-zero class the host sort already carried.)
///
/// Keep the native selector because the wasm-safe selector changes a measured curve point.
/// On the sealed A/B cell, top-k returns `-1494.7667236328125` and masked argmax returns
/// `-1494.7669677734375`, a deterministic 2-ULP shift; the other point and eleven other cells
/// match. A full device sync may change the autotuned reduction kernel used by the refit.
#[must_use]
pub(super) fn select_elites(
    score: Tensor<2>,
    elites: usize,
    n: usize,
    n_env: usize,
    device: &Device,
    mode: ExecMode,
) -> (Tensor<2>, Tensor<2, Int>) {
    match mode {
        ExecMode::Native => score.topk_with_indices(elites, 1),
        ExecMode::Browser => {
            let cols = Tensor::<1, Int>::arange(
                0..i64::try_from(n).expect("candidate axis fits backend arange"),
                device,
            )
            .reshape([1, n])
            .repeat_dim(0, n_env); // [n_env, n] column indices
            let mut work = score.clone(); // masked scratch; pristine `score` keeps the elite values
            let mut idx_cols: Vec<Tensor<2, Int>> = Vec::with_capacity(elites);
            for _ in 0..elites {
                let amax = work.clone().argmax(1); // [n_env, 1] running per-row max
                let picked = cols.clone().equal(amax.clone().repeat_dim(1, n)); // [n_env, n] Bool
                work = work.mask_fill(picked, f32::NEG_INFINITY); // exclude it from the next round
                idx_cols.push(amax);
            }
            let elite_idx = Tensor::cat(idx_cols, 1); // [n_env, elites] Int, descending by score
            let elite_score = score.gather(1, elite_idx.clone()); // [n_env, elites] f32, descending
            (elite_score, elite_idx)
        }
    }
}

/// Inputs shared by the resident continuous planner across its native and browser adapters.
pub(super) struct ResidentPlanRequest<'a> {
    pub(super) model: &'a LatentModel,
    pub(super) q: &'a QSAEnsemble,
    pub(super) policy: &'a TanhGaussianPolicy,
    pub(super) initial_latent: &'a Tensor<2>,
    pub(super) config: &'a TdMpc2ResidentContinuousConfig,
    pub(super) midpoint: &'a Tensor<2>,
    pub(super) half_width: &'a Tensor<2>,
    pub(super) action_low: &'a [f32],
    pub(super) action_high: &'a [f32],
    pub(super) device: &'a Device,
    pub(super) mode: ExecMode,
}

/// The shared on-device MPPI planner behind every resident continuous TD-MPC2 surface.
///
/// Every stage but the elite selection runs on the GPU identically for both adapters: the candidate
/// action sequences are drawn with DEVICE rng (`Tensor::random`, whose stream `Backend::seed` seeds
/// — not the host `StdRng` the CPU planner threads), the fixed policy-prior rollouts are sampled
/// and rolled on device, scoring (discounted survival-weighted reward + terminal ensemble-min Q at
/// the policy mean) is a device reduction, and the refit off the gathered elites is device ops.
/// Neither selector draws RNG, so the device stream advances identically on both surfaces. The only
/// EXPLICIT device→host transfer is the final first-step `(mean, std)` read, AWAITED here because a
/// synchronous read panics on wasm. env-major `[N·n]` layout (env
/// `e`, candidate `i` at row `e·n + i`), so at `N == 1` the device draw shapes match a single-env
/// plan. Because the candidate draws come from the device stream rather than the CPU agent's host
/// `StdRng`, this is the same ALGORITHM on a different random stream — resident numbers are not
/// expected to reproduce the CPU agent's step for step.
///
/// The one per-adapter difference, [`select_elites`], stays per adapter because it is NOT
/// bit-neutral (the measurement is recorded there).
/// `the_shared_planner_reproduces_the_sync_planner` pins the shared planner against a
/// synchronous implementation kept verbatim as a test-only oracle, on top of the sealed A/B.
#[expect(
    clippy::many_single_char_names,
    reason = "names follow the TD-MPC2 MPPI planner notation (horizon h, action dim d, latent z, action a, Q-ensemble q)"
)]
#[expect(
    clippy::too_many_lines,
    reason = "plans resident continuous actions through rollout and elite refitting"
)]
pub(super) async fn plan_batch_resident_on(
    request: ResidentPlanRequest<'_>,
) -> crate::Result<Vec<(Vec<f32>, Vec<f32>)>> {
    let ResidentPlanRequest {
        model,
        q,
        policy,
        initial_latent: z0,
        config,
        midpoint: mid,
        half_width: half_t,
        action_low,
        action_high,
        device,
        mode,
    } = request;
    let h = config.plan_horizon;
    // Bound slices match `E::ACT_DIM`; scalar bounds preserve their behavior when `action_dim = 1`.
    let d = action_low.len();
    debug_assert_eq!(
        action_high.len(),
        d,
        "per-dimension action bounds must have matching widths"
    );
    let n_sample = config.plan_samples;
    let n_pi = config.plan_pi_samples;
    let n = n_sample + n_pi;
    let [n_env, latent] = z0.dims();
    let half: Vec<f32> = action_low
        .iter()
        .zip(action_high)
        .map(|(&lo, &hi)| 0.5 * (hi - lo))
        .collect();
    let center: Vec<f32> = action_low
        .iter()
        .zip(action_high)
        .map(|(&lo, &hi)| 0.5 * (lo + hi))
        .collect();
    // Per-dim bound rows broadcast over `[n_env, ·, d]`.
    // Uniform bounds at `d = 1` match scalar clamp.
    let low_b = Tensor::<3>::from_data(TensorData::new(action_low.to_vec(), [1, 1, d]), device);
    let high_b = Tensor::<3>::from_data(TensorData::new(action_high.to_vec(), [1, 1, d]), device);
    let min_std_b = Tensor::<3>::from_data(
        TensorData::new(
            half.iter()
                .map(|&hf| config.plan_min_std * hf)
                .collect::<Vec<f32>>(),
            [1, 1, d],
        ),
        device,
    );
    if n < 2 {
        // A typed refusal on both surfaces. Unreachable through either public entry:
        // `validate_resident_config` requires `plan_samples + plan_pi_samples >= 2` first.
        return Err(crate::OniroError::Component(
            "resident continuous TD-MPC2 planner requires at least two candidates".into(),
        ));
    }
    let elites = config.plan_elites.min(n - 1).max(1);

    // Per-dim init rows repeat over `[n_env, h, d]`; `d = 1` uploads the scalar values.
    let mut mean = Tensor::<3>::from_data(
        TensorData::new(center.repeat(n_env * h), [n_env, h, d]),
        device,
    );
    let init_std: Vec<f32> = half.iter().map(|&hf| config.plan_init_std * hf).collect();
    let mut std = Tensor::<3>::from_data(
        TensorData::new(init_std.repeat(n_env * h), [n_env, h, d]),
        device,
    );

    let expand = |k: usize| {
        z0.clone()
            .reshape([n_env, 1, latent])
            .repeat_dim(1, k)
            .reshape([n_env * k, latent])
    };

    let mut pi_acts: Vec<Tensor<3>> = Vec::with_capacity(h);
    if n_pi > 0 {
        let mut z = expand(n_pi); // [N·n_pi, latent]
        for _ in 0..h {
            let GaussianParameters { mean: mu, log_std } = policy.forward(z.clone());
            let eps = Tensor::<2>::random(
                [n_env * n_pi, d],
                tensor::Distribution::Normal(0.0, 1.0),
                device,
            );
            let a = tdmpc2_continuous::squash_action(mu + log_std.exp().mul(eps), mid, half_t); // [N·n_pi, d]
            pi_acts.push(a.clone().reshape([n_env, n_pi, d]));
            z = model.step(z, a);
        }
    }

    let z_init = expand(n); // [N·n, latent]

    for _ in 0..config.plan_iters {
        let mut acts: Vec<Tensor<3>> = Vec::with_capacity(h);
        #[expect(
            clippy::needless_range_loop,
            reason = "The loop index selects aligned timestep slices from rollout tensors."
        )]
        for t in 0..h {
            let mean_t = mean.clone().slice([0..n_env, t..t + 1, 0..d]); // [n_env, 1, d]
            let std_t = std.clone().slice([0..n_env, t..t + 1, 0..d]);
            let eps = Tensor::<3>::random(
                [n_env, n_sample, d],
                tensor::Distribution::Normal(0.0, 1.0),
                device,
            );
            // Per-dim clamp keeps scalar max-then-min order when `action_dim = 1`.
            let a_sample = (mean_t + std_t.mul(eps))
                .max_pair(low_b.clone())
                .min_pair(high_b.clone()); // [n_env,n_sample,d]
            acts.push(if n_pi > 0 {
                Tensor::cat(vec![a_sample, pi_acts[t].clone()], 1) // [n_env, n, d]
            } else {
                a_sample
            });
        }

        let mut z = z_init.clone();
        let mut score = Tensor::<2>::zeros([n_env * n, 1], device);
        let mut survival = Tensor::<2>::ones([n_env * n, 1], device);
        let mut discount = 1.0f32;
        for a_t in &acts {
            let a = a_t.clone().reshape([n_env * n, d]);
            let reward = model.predict_reward(z.clone(), a.clone());
            let cont = activation::sigmoid(model.cont_logit(z.clone(), a.clone()));
            score = score + survival.clone().mul(reward).mul_scalar(discount);
            survival = survival.mul(cont);
            z = model.step(z, a);
            // MPPI advances one latent step at a time, so each step uses `gamma`.
            discount *= config.gamma;
        }
        let a_term = tdmpc2_continuous::policy_mean_squashed(policy, z.clone(), mid, half_t);
        let vterm = nets::ensemble_min(&q.forward_all(z, a_term));
        score = score + survival.mul(vterm).mul_scalar(discount);

        let score = score.reshape([n_env, n]);
        let score = score.clone().mask_fill(score.clone().is_nan(), f32::MIN);
        let score = score
            .clone()
            .mask_fill(score.abs().greater_equal_elem(f32::INFINITY), f32::MIN);

        // Top-`elites` per env — the ONE stage whose OPS differ per adapter (see [`select_elites`]).
        let (elite_score, elite_idx) = select_elites(score, elites, n, n_env, device, mode);
        let best = elite_score.clone().slice([0..n_env, 0..1]); // [n_env, 1] (max: elites are descending)
        let w = (elite_score - best)
            .mul_scalar(config.plan_temperature)
            .exp(); // [n_env, elites]
        let w = w.clone() / w.sum_dim(1).clamp_min(1e-9); // normalised weights [n_env, elites]

        let idx3 = elite_idx.reshape([n_env, elites, 1]).repeat_dim(2, d); // [n_env, elites, d]
        let w3 = w.reshape([n_env, elites, 1]); // [n_env, elites, 1]
        let (mut mean_steps, mut std_steps) = (Vec::with_capacity(h), Vec::with_capacity(h));
        for a_t in &acts {
            let elite_a = a_t.clone().gather(1, idx3.clone()); // [n_env, elites, d]
            let m = elite_a.clone().mul(w3.clone()).sum_dim(1); // [n_env, 1, d] (weights sum to 1)
            let delta = elite_a - m.clone(); // [n_env, elites, d]
            let v = delta.clone().mul(delta).mul(w3.clone()).sum_dim(1); // [n_env, 1, d]

            // Per-dim std floor preserves the scalar `clamp_min` when `action_dim = 1`.
            std_steps.push(v.sqrt().max_pair(min_std_b.clone()));
            mean_steps.push(m);
        }
        // Per-dim clamp keeps scalar max-then-min order when `action_dim = 1`.
        mean = Tensor::cat(mean_steps, 1)
            .max_pair(low_b.clone())
            .min_pair(high_b.clone()); // [n_env, h, d]
        std = Tensor::cat(std_steps, 1);
    }

    // Read the first-step (mean, std) per env to host AWAITED, in one transfer — the ONLY
    // device->host transfer, and the sole reason this twin exists (the sync `into_data().to_vec`
    // panics on wasm).
    let first = |t: Tensor<3>| t.slice([0..n_env, 0..1, 0..d]).reshape([n_env, d]);
    let mut mean0 = Tensor::cat(vec![first(mean), first(std)], 0)
        .into_data_async()
        .await
        .map_err(|error| ERRORS.backend(mode, "planner mean and std export failed", error))?
        .try_to_vec::<f32>()
        .map_err(|error| ERRORS.component_with(mode, "planner output conversion failed", error))?;
    let std0 = mean0.split_off(mean0.len() / 2);
    let expected = n_env
        .checked_mul(d)
        .ok_or_else(|| ERRORS.component(mode, "planner output shape overflowed"))?;
    if mean0.len() != expected || std0.len() != expected {
        return Err(ERRORS.component(mode, "planner output has an unexpected shape"));
    }
    Ok((0..n_env)
        .map(|e| {
            (
                mean0[e * d..(e + 1) * d].to_vec(),
                std0[e * d..(e + 1) * d].to_vec(),
            )
        })
        .collect())
}

/// One continuous TD-MPC2 update on a device window batch — the hybrid of the discrete resident
/// [`crate::wedge::tdmpc2`]'s window loss (device masks from the ring's `terminated`/`first`) and the
/// CPU continuous [`crate::tdmpc2_continuous`]'s learning rule (Q(z,a) ensemble, TD target at the
/// policy MEAN next action, plus the separate SAC-style policy-prior step). Returns `(nets, policy,
/// optim, pi_optim, loss)`, where `loss` is a LAZY detached device tensor (not read to host per
/// update — the training caller discards it); the caller EMAs the target Q.
pub(super) struct ContinuousUpdateRequest<'a> {
    pub(super) nets: ContinuousNets,
    pub(super) policy: TanhGaussianPolicy,
    pub(super) target_q: &'a QSAEnsemble,
    pub(super) window: &'a ContinuousWindowBatch,
    pub(super) config: &'a TdMpc2ResidentContinuousConfig,
    pub(super) optim: ModuleOptimizer,
    pub(super) policy_optim: ModuleOptimizer,
    pub(super) midpoint: &'a Tensor<2>,
    pub(super) half_width: &'a Tensor<2>,
    pub(super) rng: &'a mut StdRng,
    pub(super) device: &'a Device,
}

#[expect(
    clippy::too_many_lines,
    reason = "keeps one device update's ordered loss and optimizer steps together"
)]
#[must_use]
pub(super) fn tdmpc2_continuous_update(
    request: ContinuousUpdateRequest<'_>,
) -> (
    ContinuousNets,
    TanhGaussianPolicy,
    ContinuousOptim,
    PolicyOptim,
    Tensor<1>,
) {
    let ContinuousUpdateRequest {
        nets,
        policy,
        target_q,
        window: w,
        config,
        optim,
        policy_optim: pi_optim,
        midpoint: mid,
        half_width: half,
        rng,
        device,
    } = request;
    let b = w.batch;
    let action_dim = w.act_dim;
    let horizon = w.w.max(1);
    // Obs width from the window itself (the ring bakes the env's obs_dim), so the update is
    // env-agnostic — Pendulum's 3 and MountainCarContinuous's 2 both flow through unchanged.
    let obs_dim = w.obs.dims()[2];
    let mut optim = optim;
    let mut pi_optim = pi_optim;

    // Bridge the window's device tensors from the inference backend into the autodiff backend.
    let obs = Tensor::<3>::from_inner(w.obs.clone());
    let action = Tensor::<3>::from_inner(w.action.clone()); // [b, horizon, act_dim] Float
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

    // The last step's post-detach `z` (the encoder of obs[:,0]) feeds the policy-prior step; the
    // CPU trains the policy on the SAME first-obs latent it bootstraps the model from.
    let z_pi_source = z.clone().detach();

    // Running "alive at the start of step k" mask, [b, 1], all-ones until the first boundary.
    let mut alive = AlivePrefix::new(b, device);

    for k in 0..horizon {
        let term_k = terminated.clone().slice([0..b, k..k + 1]); // [b,1]
        let first_k = first.clone().slice([0..b, k..k + 1]); // [b,1]
        let reward_k = reward.clone().slice([0..b, k..k + 1]); // [b,1]
        let act_k = action
            .clone()
            .slice([0..b, k..k + 1, 0..action_dim])
            .reshape([b, action_dim]); // [b, act_dim] Float
        let next_obs = obs
            .clone()
            .slice([0..b, k + 1..k + 2, 0..obs_dim])
            .reshape([b, obs_dim]);

        // Masks (shared with the discrete resident): valid/cmask/done are detached constants.
        let (valid, cmask, done) = wedge::tdmpc2::window_step_masks(&alive, &first_k, &term_k);

        // Encoder of the real next obs — consistency target AND the TD bootstrap latent (detached).
        let z_next_real = nets.model.encode(next_obs, None).detach();
        let z_next_pred = nets.model.step(z.clone(), act_k.clone());

        // Consistency: mean-squared latent error per lane, masked by cmask.
        consistency = consistency
            + ((z_next_pred.clone() - z_next_real.clone())
                .powf_scalar(2.0)
                .mean_dim(1)
                * cmask.clone())
            .mean();
        // Reward MSE, masked by valid.
        reward_loss = reward_loss
            + ((nets.model.predict_reward(z.clone(), act_k.clone()) - reward_k.clone())
                .powf_scalar(2.0)
                * valid.clone())
            .mean();
        // Continuation BCE: target = 1 - done, up-weighting the rare terminal class, masked by valid.
        let cont_target = done.clone().neg().add_scalar(1.0);
        let cont_bce = distributions::continue_bce(
            nets.model.cont_logit(z.clone(), act_k.clone()),
            cont_target,
            config.continue_pos_weight,
        )
        .reshape([b, 1]);
        cont_loss = cont_loss + (cont_bce * valid.clone()).mean();

        // TD target (device, detached): y = r + γ (1 - done) minₑ Q_target(z', π_mean(z')).
        let a_next =
            tdmpc2_continuous::policy_mean_squashed(&policy, z_next_real.clone(), mid, half)
                .detach();
        let target_min = nets::ensemble_min(&target_q.forward_all(z_next_real, a_next)).detach();
        let y = (reward_k.clone()
            + target_min.mul_scalar(config.gamma) * done.neg().add_scalar(1.0))
        .detach();
        for q_m in &nets.q.forward_all(z.clone(), act_k.clone()) {
            td_loss = td_loss + ((q_m.clone() - y.clone()).powf_scalar(2.0) * valid.clone()).mean();
        }

        // Advance the alive mask PAST this step (a boundary here ends the episode).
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
    let grads = GradientsParams::from_grads(total.backward(), &nets);
    let nets = optim.step(config.learning_rate, nets, grads);

    // Policy step: maximise minₑ Q(z, π(z)) with the reparameterised sample (z detached — the
    // policy must not steer the encoder), plus the entropy proxy. `from_grads` extracts only the
    // policy's params, so the Q gradients this backward also produces are discarded, not applied.
    let z_pi = z_pi_source;
    let GaussianParameters { mean: mu, log_std } = policy.forward(z_pi.clone());
    let noise: Vec<f32> = (0..b * action_dim)
        .map(|_| <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng))
        .collect();
    let eps = Tensor::<2>::from_data(TensorData::new(noise, [b, action_dim]), device);
    let a_pi = tdmpc2_continuous::squash_action(mu + log_std.clone().exp().mul(eps), mid, half);
    let q_pi = nets::ensemble_min(&nets.q.forward_all(z_pi, a_pi));
    let entropy_proxy = log_std.mean();
    let pi_loss = q_pi.mean().neg() - entropy_proxy.mul_scalar(config.entropy_coef);
    let pi_grads = GradientsParams::from_grads(pi_loss.backward(), &policy);
    let policy = pi_optim.step(config.policy_lr, policy, pi_grads);

    // Return the loss LAZILY (a detached device tensor) instead of a host `f32`: the training path
    // discards it, so reading it here would force a device->host stall on EVERY update, serialising
    // the `updates_per_iter` gradient steps. Callers that want it (a test) read it once.
    (nets, policy, optim, pi_optim, total.detach())
}

/// The shared greedy (plan-mean) MPPI rollout behind every resident continuous TD-MPC2 surface.
/// It executes the plan MEAN on a fresh resident continuous env `E` for `steps` and returns each
/// COMPLETED episode's return. Obs and the latent stay device-resident through the plan; only the
/// per-step reward/`first` scalars, batched into one `read_async` transfer instead of `2·steps`
/// reads. The continuous trait's `reset()` is device-only. Planning uses
/// [`plan_batch_resident_on`], so
/// device RNG advances deterministically per seed.
///
/// `Some(measurements)` records every lane's executed plan mean over the whole rollout.
/// The planner already reads that mean to host to build the action column, so the measured path
/// keeps a host copy of each step's row and, every `MEASURED_READ_STEPS` steps (plus a partial
/// tail), reads the matching first-flag handles once and records the chunk, holding at most one
/// chunk outside the priced host budget. `None` keeps nothing, so the two-transfer profile is
/// unchanged.
pub(super) async fn greedy_plan_returns_on<E: ResidentContinuousEnv + 'static>(
    planner: ResidentContinuousPlanner<'_>,
    eval: ResidentEvalControls,
    device: &Device,
    mode: ExecMode,
    mut measurements: Option<&mut ActionMeasurements>,
) -> crate::Result<Vec<f32>> {
    let ResidentContinuousPlanner {
        model,
        q,
        policy,
        config,
    } = planner;
    let ResidentEvalControls {
        lanes: n,
        steps,
        seed,
    } = eval;
    // Defense in depth for future internal callers. Production entry points already run the same
    // decision in `validate_resident_config`, before constructing their model or device.
    let host_budget = tdmpc2::planned_eval_host_budget(n, steps).map_err(|detail| {
        crate::OniroError::InvalidConfig(format!("resident.tdmpc2_continuous.eval_steps {detail}"))
    })?;
    // Width comes from E::ACT_DIM and bounds are per-dimension; action_dim = 1 preserves behavior.
    let (mid, half) = box_tensors(E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM, device);
    let mut env = wedge::build_continuous_env::<E>(n, seed)?;
    let env_device = env.device().clone();
    // Device-only reset (no host read); a provider failure stops the rollout here.
    env.try_reset().map_err(wedge::bridge_error)?;
    let mut reward_handles: Vec<Handle> = Vec::with_capacity(steps);
    let mut first_handles: Vec<Handle> = Vec::with_capacity(steps);
    // Keep measured host copies of executed `[n * action_dim]` action rows until they are recorded.
    let mut measured_actions: Vec<Vec<f32>> = Vec::new();
    // Each step's attached observation is the next step's input.
    let mut s_t = wedge::resident_obs(&env, n, E::OBS_DIM, &env_device)?;
    for t in 0..steps {
        let z0 = model.encode(s_t, None);
        let plans = plan_batch_resident_on(ResidentPlanRequest {
            model,
            q,
            policy,
            initial_latent: &z0,
            config,
            midpoint: &mid,
            half_width: &half,
            action_low: E::ACTION_LOW_PER_DIM,
            action_high: E::ACTION_HIGH_PER_DIM,
            device,
            mode,
        })
        .await?;
        // Execute the plan mean per env (greedy, no exploration).
        // Flatten actions to `[n * action_dim]`; `action_dim = 1` retains the scalar column layout.
        let flat: Vec<f32> = plans.iter().flat_map(|(m, _)| m.iter().copied()).collect();
        if measurements.is_some() {
            measured_actions.push(flat.clone());
        }
        let action = AdmittedAction::from_host::<E>(flat, device)?;
        // SAFETY: this thread built `action` and `env`.
        let step = unsafe { step_admitted_on(&mut env, action, mode) }.await?;
        s_t = wedge::step_obs(&step, n, E::OBS_DIM, &env_device)?;
        reward_handles.push(super::super::step_reward_handle(&step)?);
        first_handles.push(super::super::step_first_handle(&step)?);
        // Row `t` is the plan mean launched into step `t`, so it pairs with step `t`'s first
        // flags; a `first == 1` row is the autoreset launch whose action the env discarded. The
        // planner clamps its mean into the box, so the grid's clamp is the identity and the
        // recorded value is exactly what was stepped.
        if let Some(measurements) = measurements.as_deref_mut()
            && (measured_actions.len() == wedge::MEASURED_READ_STEPS || t + 1 == steps)
        {
            let k = measured_actions.len();
            let firsts = wedge::read_first_flags(
                "TD-MPC2 continuous evaluation",
                &env_device,
                first_handles[first_handles.len() - k..].to_vec(),
            )
            .await?;
            wedge::record_resident_continuous_action_grid(wedge::ContinuousActionGrid {
                family: "TD-MPC2 continuous evaluation",
                measurements,
                actions: &mem::take(&mut measured_actions),
                firsts: &firsts,
                rollout_steps: k,
                num_envs: n,
                low: E::ACTION_LOW_PER_DIM,
                high: E::ACTION_HIGH_PER_DIM,
            })?;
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
        "continuous planned evaluation host-transfer profile"
    );
    let EpisodeColumns {
        rewards: rew,
        first,
    } = ERRORS
        .read_episode_columns(
            &wedge::wgpu_client(&env_device),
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
    Ok(super::super::episode_returns_from(&rew, &first, n, steps))
}

/// Learned model and policy state used by resident continuous planned evaluation.
pub(super) struct ResidentContinuousPlanner<'a> {
    pub(super) model: &'a LatentModel,
    pub(super) q: &'a QSAEnsemble,
    pub(super) policy: &'a TanhGaussianPolicy,
    pub(super) config: &'a TdMpc2ResidentContinuousConfig,
}
