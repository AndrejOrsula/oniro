use burn::module::Module;
use burn::optim::{GradientsParams, ModuleOptimizer, OptimizerRecord};
use burn::tensor::{Tensor, TensorData, activation};
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use std::path::Path;

use crate::run_metadata::WriteDirectory;
use crate::toolkit;
use crate::toolkit::backend::Device;
// Keep by-name import: `health` parameter in `optimise*` shadows `crate::toolkit::health`.
use crate::toolkit::health::{DeviceMean, Health, grad_norm_tensor};
// Keep by-name import: local `nets` bindings shadow `crate::toolkit::nets`.
use crate::toolkit::nets::{
    ContinuousNets, GaussianParameters, LatentModel, LatentStep, PixelShape, QEnsemble,
    QSAEnsemble, TanhGaussianPolicy, TdMpc2Nets, adam_config, ensemble_min,
};
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::{backend, checkpoint};
use burn::optim::AdamConfig;
use std::mem;

/// The health of a span of TD-MPC2 updates, averaged on the device and read once
/// by [`Self::take`]: the consistency, reward, continuation and value (TD, summed over the Q heads)
/// losses per training-horizon step before their coefficients, and the global gradient norm of the
/// model + value step and, on the continuous face, of the policy step, each before any clipping.
#[derive(Default)]
pub(crate) struct UpdateHealth {
    pub(crate) consistency: DeviceMean,
    pub(crate) reward: DeviceMean,
    pub(crate) continuation: DeviceMean,
    pub(crate) value: DeviceMean,
    grad_norm: DeviceMean,
    policy_grad_norm: DeviceMean,
}

impl UpdateHealth {
    /// The span's values, resetting it for the next span.
    pub(crate) fn take(&mut self) -> crate::Result<Health> {
        let span = mem::take(self);
        let mut health = Health::default();
        health.push_device_mean("consistency", span.consistency)?;
        health.push_device_mean("reward", span.reward)?;
        health.push_device_mean("continuation", span.continuation)?;
        health.push_device_mean("value", span.value)?;
        health.push_device_mean("grad_norm", span.grad_norm)?;
        health.push_device_mean("policy_grad_norm", span.policy_grad_norm)?;
        Ok(health)
    }
}

/// Adam over the discrete parameter set (latent model + per-action Q ensemble).
type TmOptim = ModuleOptimizer;
/// Adam over the continuous parameter set (latent model + Q(z, a) ensemble).
type ModelOptim = ModuleOptimizer;
/// Adam over the continuous policy prior — the paper's second optimiser.
type PolicyOptim = ModuleOptimizer;

// --- Q-ensemble reductions and the enumerated planner core ----------------------------------

use super::planner;

// --- the immutable knob records ------------------------------------------------------------

/// The knobs the DISCRETE parameter set reads, as one immutable `Copy` record built at exactly one
/// mapping point ([`crate::tdmpc2::TdMpc2Config::model_spec`]). The model never names the public
/// `TdMpc2Config`, so no collection, evaluation or browser path can reach a learning rate through
/// it — the `reinforce` / `ppo` / `sac` / `dreamer` `hyper()` idiom, in the model layer's shape.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TdMpc2ModelSpec {
    pub latent: usize,
    pub hidden: usize,
    pub num_q: usize,
    pub horizon: usize,
    pub pixel: Option<PixelShape>,
    pub gamma: f32,
    pub grad_clip: Option<f32>,
    pub q_ema_tau: f32,
}

/// The knobs the CONTINUOUS parameter set reads — construction, the EMA rate, and the whole MPPI
/// planner block (the search IS this face's forward surface). Built at exactly one mapping point,
/// [`crate::tdmpc2_continuous::TdMpc2ContinuousConfig::model_spec`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct TdMpc2ContinuousModelSpec {
    pub latent: usize,
    pub hidden: usize,
    pub num_q: usize,
    pub horizon: usize,
    pub gamma: f32,
    pub grad_clip: Option<f32>,
    pub q_ema_tau: f32,
    pub plan_samples: usize,
    pub plan_pi_samples: usize,
    pub plan_elites: usize,
    pub plan_iters: usize,
    pub plan_temperature: f32,
    pub plan_init_std: f32,
    pub plan_min_std: f32,
}

// --- the discrete parameter set --------------------------------------------------------------

/// Discrete TD-MPC2's parameters: the live latent model + per-action Q ensemble, the EMA target Q,
/// the single Adam that steps them, and the enumerated planner tables that search them.
///
/// The `Option` slots are an implementation detail of burn's consuming `Optimizer::step` and are
/// NOT visible in the interface.
pub(crate) struct TdMpc2Model {
    nets: Option<TdMpc2Nets>,
    target_q: Option<QEnsemble>,
    optim: TmOptim,
    spec: TdMpc2ModelSpec,
    device: Device,
    obs_dim: usize,
    plan_actions: Vec<Vec<usize>>,
    /// Per-horizon-step one-hot action tensors `[n_sequences, n_actions]`, precomputed
    /// once from `plan_actions` so the on-device planner never rebuilds them from host
    /// data each step.
    plan_onehots: Vec<Tensor<2>>,
}

impl TdMpc2Model {
    /// Build the parameter set and its planner tables.
    ///
    /// The init ORDER is load-bearing and is the reason this is one constructor rather than a
    /// handful of field initialisers at the call site: burn inits params lazily, so the Q ensemble
    /// is forced with a throwaway forward BEFORE the EMA target is cloned off it — otherwise the
    /// "target" is an independent re-draw rather than a value-copy of the live Q, which silently
    /// changes every training trace. Net construction also advances the process-global weight-init
    /// RNG, so `LatentModel` before `QEnsemble` is fixed, not incidental.
    pub(crate) fn new(
        spec: &TdMpc2ModelSpec,
        obs_dim: usize,
        n_actions: usize,
        device: &Device,
    ) -> Self {
        if let Some(PixelShape {
            channels,
            height,
            width,
        }) = spec.pixel
        {
            assert_eq!(
                channels * height * width,
                obs_dim,
                "pixel shape {channels}x{height}x{width} must match the env obs_dim {obs_dim}"
            );
        }
        let nets = TdMpc2Nets {
            model: LatentModel::new(
                obs_dim,
                n_actions,
                spec.latent,
                spec.hidden,
                device,
                spec.pixel,
            ),
            q: QEnsemble::new(spec.num_q, spec.latent, spec.hidden, n_actions, device),
        };
        // Burn inits params lazily; force the Q-ensemble's init now (a throwaway
        // forward, no RNG beyond its own seeded draws), then clone — so the EMA target
        // is a true value-copy of the live Q, not an independent re-draw.
        let _ = nets
            .q
            .forward_all(Tensor::<2>::zeros([1, spec.latent], device));
        let target_q = nets.q.clone();
        let optim = adam_config(spec.grad_clip).init();
        let (plan_actions, plan_onehots) = planner::plan_tables(n_actions, spec.horizon, device);
        Self {
            nets: Some(nets),
            target_q: Some(target_q),
            optim,
            spec: *spec,
            device: device.clone(),
            obs_dim,
            plan_actions,
            plan_onehots,
        }
    }

    #[must_use]
    const fn nets(&self) -> &TdMpc2Nets {
        self.nets.as_ref().expect("nets present between updates")
    }

    /// Plan over `horizon` from now on (an in-run population member's, or a live update's),
    /// rebuilding the enumeration tables when it changes. The caller has validated the planner
    /// budget for it.
    pub(crate) fn set_horizon(&mut self, horizon: usize) {
        if horizon != self.spec.horizon {
            let n_actions = self
                .plan_onehots
                .first()
                .map_or(0, |onehots| onehots.dims()[1]);
            (self.plan_actions, self.plan_onehots) =
                planner::plan_tables(n_actions, horizon, &self.device);
            self.spec.horizon = horizon;
        }
    }

    /// Plan greedily for `rows` flat observations at once and return each row's chosen action.
    ///
    /// The family's ONE greedy-plan implementation: encode on the NON-autodiff inner backend
    /// (`.valid()`), roll every enumerated sequence through `enumerated_plan_batch`, and map each
    /// row's winning sequence to its first action. `rows == 1` is the single-observation plan. The
    /// batched path's `f32` index export is backend-agnostic (argmax's integer width differs across
    /// backends) and represents these small non-negative indices exactly, so collapsing the two is
    /// index-for-index identical.
    ///
    /// Inference-only: planning does thousands of forward passes with no backward, so on the
    /// autodiff backend every op's graph node would accumulate and never be freed. `.valid()` drops
    /// the graph entirely — the leak fix, and the reason the snapshot is taken here and not by the
    /// caller. RNG-free → deterministic.
    pub(crate) fn plan_from_obs(
        &self,
        observations: &[f32],
        rows: usize,
    ) -> crate::Result<Vec<usize>> {
        // Without autodiff, like the `valid()` networks: planning registers no graph step.
        let obs = Tensor::<2>::from_data(
            TensorData::new(observations.to_vec(), [rows, self.obs_dim]),
            &backend::inference_device(&self.device),
        );
        let nets = self.nets();
        let model = nets.model.valid();
        let q = nets.q.valid();
        let z0 = model.encode(obs, self.spec.pixel);
        self.first_actions(&model, &q, &z0)
    }

    /// [`Self::plan_from_obs`] from ALREADY-ENCODED latents `[rows, latent]`. `pub(crate)` for the
    /// family's planner tests, which drive the search from a synthetic latent so they need no
    /// encoder and no env.
    #[cfg(test)]
    pub(crate) fn plan_latents(&self, z0: &Tensor<2>) -> crate::Result<Vec<usize>> {
        let nets = self.nets();
        self.first_actions(&nets.model.valid(), &nets.q.valid(), z0)
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "Device argmax exports exact f32 sequence indices in [0, plan_actions.len()), selecting the corresponding first action."
    )]
    fn first_actions(
        &self,
        model: &LatentModel,
        q: &QEnsemble,
        z0: &Tensor<2>,
    ) -> crate::Result<Vec<usize>> {
        let onehots: Vec<Tensor<2>> = self
            .plan_onehots
            .iter()
            .map(|o| o.clone().inner())
            .collect();
        let best = planner::enumerated_plan_batch(
            model,
            q,
            &onehots,
            z0,
            self.spec.gamma,
            self.plan_actions.len(),
        );
        // Export the best-sequence indices `[rows]` through f32 so the host read is
        // backend-agnostic: argmax's integer width is the backend's (i32 on Flex and wgpu, i64 on
        // the former NdArray), so a fixed-width `to_vec` fails on some backend. The indices are
        // small and non-negative, so f32 represents them exactly. Map each row's best sequence to
        // its first action.
        let best = backend::host_vec::<f32, _, _>(best.float(), "plan argmax")?;
        Ok(best
            .iter()
            .map(|&j| self.plan_actions[j as usize][0])
            .collect())
    }

    /// `obs:[b, obs_dim] -> z:[b, latent]` on the AUTODIFF backend, with the encoder shape the
    /// spec pins (the `pixel` shape travels with the parameters, not with the caller).
    #[must_use]
    pub(crate) fn encode(&self, obs: Tensor<2>) -> Tensor<2> {
        self.nets().model.encode(obs, self.spec.pixel)
    }

    /// `(z, one-hot a)` through the dynamics, reward and continuation heads at once
    /// ([`LatentModel::predict`]).
    #[must_use]
    pub(crate) fn predict(&self, z: Tensor<2>, action_onehot: Tensor<2>) -> LatentStep {
        self.nets().model.predict(z, action_onehot)
    }

    /// Per-member LIVE action values for a latent batch (the TD prediction side).
    #[must_use]
    pub(crate) fn q_values(&self, z: Tensor<2>) -> Vec<Tensor<2>> {
        self.nets().q.forward_all(z)
    }

    /// The maximum over actions of the EMA TARGET ensemble's clipped-double-Q minimum, host-side
    /// as one value per row (`[rows]`) — the discrete TD target is assembled host-side. The target
    /// itself never leaves this module.
    pub(crate) fn target_q_max_min_host(&self, z: Tensor<2>) -> crate::Result<Vec<f32>> {
        planner::ensemble_min_max_host(
            &self
                .target_q
                .as_ref()
                .expect("target critic remains installed between Polyak updates")
                .forward_all(z),
        )
    }

    /// Apply one Adam step of `loss` to the parameter set at learning rate `lr`.
    ///
    /// `GradientsParams::from_grads` needs the very net bundle the tape was built against and
    /// `Optimizer::step` consumes it, which is precisely why the parameter step is a method here
    /// rather than a caller responsibility: the alternative hands `TdMpc2Nets` out and back across
    /// the boundary on every update.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the loss by value releases its autodiff graph when the step returns"
    )]
    pub(crate) fn optimise(&mut self, loss: Tensor<1>, lr: f64, health: &mut UpdateHealth) {
        let nets = self.nets.take().expect("nets present at update");
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &nets);
        health
            .grad_norm
            .add_some(grad_norm_tensor::<_>(&nets, &grads));
        self.nets = Some(self.optim.step(lr, nets, grads));
    }

    /// Polyak (EMA) the target Q-ensemble toward the live one at the spec's rate. Separate from
    /// [`Self::optimise`] because the continuous face runs its policy step between the two, and the
    /// EMA must stay after it.
    pub(crate) fn polyak_target(&mut self) {
        let target = self
            .target_q
            .take()
            .expect("target critic remains installed between Polyak updates");
        let live = &self.nets().q;
        self.target_q = Some(target.soft_update(live, self.spec.q_ema_tau));
    }

    /// Write the parameter set's checkpoint artefacts into `ckpt_dir/`; `false` means the replay
    /// exceeded the JSON limit and was not written (see [`save_common`]). The discrete face has no
    /// space-specific extras. Consumes the live nets (the id-preserving record needs them by value),
    /// which is why the caller only ever does this once, at the end of a run.
    pub(crate) fn save(
        &mut self,
        ckpt_dir: &WriteDirectory,
        replay: &[EpisodeData],
        round: usize,
    ) -> crate::Result<bool> {
        let nets = self.nets.take().expect("nets present after training");
        save_common(
            ckpt_dir,
            nets,
            |n: &TdMpc2Nets| &n.model,
            |n: &TdMpc2Nets| &n.q,
            self.target_q.as_ref(),
            self.optim.to_record(),
            replay,
            round,
            |_ckpt_dir| Ok(()),
        )
    }

    /// Restore the FULL parameter set from `ckpt_dir/` — model + Q (shape-guarded, then re-applied
    /// from the id-preserving record so the optimiser's `ParamId` keys align), the EMA target in its
    /// own right, and the Adam moments — plus the caller's `replay` and cumulative `round`.
    pub(crate) fn resume(
        &mut self,
        ckpt_dir: &Path,
        device: &Device,
        replay: &mut Vec<EpisodeData>,
        round: &mut usize,
    ) -> crate::Result<()> {
        let record = resume_common::<_, QEnsemble, _, _, _, _>(
            ckpt_dir,
            device,
            &mut self.nets,
            |n: &mut TdMpc2Nets| &mut n.model,
            |n: &mut TdMpc2Nets| &mut n.q,
            |n: &TdMpc2Nets| n.q.clone(),
            &mut self.target_q,
            replay,
            round,
            |_ck, _device| Ok(()),
        )?;
        // Optimiser moments (Adam m/v) — the momentum a cold restart would lose. Rebuilt with the
        // SAME clip setting the fresh construction used, from the one spec.
        self.optim = adam_config(self.spec.grad_clip).init().load_record(record);
        Ok(())
    }

    /// Warm-load ONLY the portable inference artefacts (`latent_model.safetensors` + `q.safetensors`)
    /// — the checkpoint-eval path, which touches no optimiser, no EMA target and no replay.
    pub(crate) fn load_inference(&mut self, ckpt_dir: &Path) -> crate::Result<()> {
        let nets = self.nets.as_mut().expect("nets present after construction");
        toolkit::load_module::<_>(&mut nets.model, &ckpt_dir.join("latent_model.safetensors"))?;
        toolkit::load_module::<_>(&mut nets.q, &ckpt_dir.join("q.safetensors"))?;
        Ok(())
    }
}

// --- the continuous parameter set ------------------------------------------------------------

/// Continuous TD-MPC2's parameters: the live latent model + Q(z, a) ensemble under one Adam, the
/// tanh-Gaussian policy prior under a SECOND Adam (the paper's layout), the EMA target Q, and the
/// action box the policy's pre-tanh output is squashed into.
///
/// The action box lives here because it PARAMETERISES the model's output: `squash_action` maps every
/// policy sample and every planner candidate through it, and the MPPI refit clamps to it.
pub(crate) struct TdMpc2ContinuousModel {
    nets: Option<ContinuousNets>,
    policy: Option<TanhGaussianPolicy>,
    target_q: Option<QSAEnsemble>,
    optim: ModelOptim,
    pi_optim: PolicyOptim,
    spec: TdMpc2ContinuousModelSpec,
    device: Device,
    obs_dim: usize,
    act_dim: usize,
    action_low: Vec<f32>,
    action_high: Vec<f32>,
    // Action-box affine for `squash`, precomputed as `[1, act_dim]` tensors and
    // broadcast over the batch every call — the planning hot loop calls `squash`
    // ~h times per iteration, so rebuilding these from host Vecs there was pure
    // per-step overhead (cf. the discrete planner's precomputed `plan_onehots`).
    action_mid: Tensor<2>,
    action_half: Tensor<2>,
}

impl TdMpc2ContinuousModel {
    /// Build the parameter set. Same load-bearing init order as the discrete face (force the Q
    /// ensemble's lazy init, THEN clone the EMA target off it), plus the policy prior and its own
    /// optimiser, plus the precomputed action-box affine.
    pub(crate) fn new(
        spec: &TdMpc2ContinuousModelSpec,
        obs_dim: usize,
        act_dim: usize,
        action_low: Vec<f32>,
        action_high: Vec<f32>,
        device: &Device,
    ) -> Self {
        let nets = ContinuousNets {
            model: LatentModel::new(obs_dim, act_dim, spec.latent, spec.hidden, device, None),
            q: QSAEnsemble::new(spec.num_q, spec.latent, act_dim, spec.hidden, device),
        };
        // Force lazy init before cloning so the EMA target is a true value-copy
        // (same trick as the discrete agent).
        let _ = nets.q.forward_all(
            Tensor::<2>::zeros([1, spec.latent], device),
            Tensor::<2>::zeros([1, act_dim], device),
        );
        let target_q = nets.q.clone();
        let policy = TanhGaussianPolicy::new(spec.latent, act_dim, spec.hidden, device);
        let optim = adam_config(spec.grad_clip).init();
        let pi_optim = AdamConfig::new().init();
        let mid: Vec<f32> = action_low
            .iter()
            .zip(&action_high)
            .map(|(lo, hi)| 0.5 * (lo + hi))
            .collect();
        let half: Vec<f32> = action_low
            .iter()
            .zip(&action_high)
            .map(|(lo, hi)| 0.5 * (hi - lo))
            .collect();
        let action_mid = Tensor::<2>::from_data(TensorData::new(mid, [1, act_dim]), device);
        let action_half = Tensor::<2>::from_data(TensorData::new(half, [1, act_dim]), device);
        Self {
            nets: Some(nets),
            policy: Some(policy),
            target_q: Some(target_q),
            optim,
            pi_optim,
            spec: *spec,
            device: device.clone(),
            obs_dim,
            act_dim,
            action_low,
            action_high,
            action_mid,
            action_half,
        }
    }

    #[must_use]
    const fn nets(&self) -> &ContinuousNets {
        self.nets.as_ref().expect("nets present")
    }

    #[must_use]
    const fn policy_net(&self) -> &TanhGaussianPolicy {
        self.policy.as_ref().expect("policy present")
    }

    /// Plan with `spec`'s horizon and MPPI settings from now on (an in-run population member's, or
    /// a live update's). Every other knob is construction or update state, which stays.
    pub(crate) const fn set_planner(&mut self, planner: &TdMpc2ContinuousModelSpec) {
        let kept = self.spec;
        self.spec = TdMpc2ContinuousModelSpec {
            latent: kept.latent,
            hidden: kept.hidden,
            num_q: kept.num_q,
            gamma: kept.gamma,
            grad_clip: kept.grad_clip,
            q_ema_tau: kept.q_ema_tau,
            ..*planner
        };
    }

    /// The env's action box — the one thing about the model's OUTPUT that collection needs (it
    /// clamps its exploration sample to it) and prefill needs (it draws uniformly inside it).
    #[must_use]
    pub(crate) fn action_low(&self) -> &[f32] {
        &self.action_low
    }

    #[must_use]
    pub(crate) fn action_high(&self) -> &[f32] {
        &self.action_high
    }

    /// MPPI planning for `rows` flat observations at once: encode on the inner backend, then run
    /// the family's ONE MPPI implementation. Returns each row's refitted first-step Gaussian
    /// `(mean, std)` per action dim, IN ACTION UNITS; the caller executes the mean (eval) or a
    /// clamped sample around it (collection).
    ///
    /// `rows == 1` is the single-observation plan. The batched body's per-env loops are entered
    /// exactly once at `rows == 1` and its host RNG draw order is identical there, as pinned by
    /// `plan_batch_matches_plan_at_n1` against an independent oracle.
    ///
    /// Inference-only on the `.valid()` snapshots — see [`TdMpc2Model::plan_from_obs`].
    pub(crate) fn plan_from_obs(
        &self,
        observations: &[f32],
        rows: usize,
        rng: &mut StdRng,
    ) -> crate::Result<Vec<(Vec<f32>, Vec<f32>)>> {
        // Without autodiff, like the `valid()` networks: planning registers no graph step.
        let obs = Tensor::<2>::from_data(
            TensorData::new(observations.to_vec(), [rows, self.obs_dim]),
            &backend::inference_device(&self.device),
        );
        let model = self.nets().model.valid();
        let z0 = model.encode(obs, None);
        self.plan_batch(&model, &z0, rng)
    }

    /// [`Self::plan_from_obs`] from ALREADY-ENCODED latents `[n_env, latent]`. `pub(crate)` for the
    /// family's planner tests, which drive MPPI from a synthetic latent so they need no encoder and
    /// no env.
    #[cfg(test)]
    pub(crate) fn plan_latents(
        &self,
        z0: &Tensor<2>,
        rng: &mut StdRng,
    ) -> crate::Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let model = self.nets().model.valid();
        self.plan_batch(&model, z0, rng)
    }

    /// The MPPI core. `model` is the caller's already-taken inner-backend snapshot (so the encode
    /// and the rollout share one), `z0` is `[n_env, latent]`.
    #[expect(
        clippy::many_single_char_names,
        reason = "names follow the TD-MPC2 MPPI planner notation (horizon h, action dim d, latent z, action a, Q-ensemble q)"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "keeps batched mppi sampling and refitting together"
    )]
    fn plan_batch(
        &self,
        model: &LatentModel,
        z0: &Tensor<2>,
        rng: &mut StdRng,
    ) -> crate::Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let spec = &self.spec;
        let h = spec.horizon;
        let d = self.act_dim;
        let n_sample = spec.plan_samples;
        let n_pi = spec.plan_pi_samples;
        let n = n_sample + n_pi;
        let device = &backend::inference_device(&self.device);
        let policy = self.policy_net().valid();
        let q = self.nets().q.valid();
        let mid = self.action_mid.clone().inner();
        let half_t = self.action_half.clone().inner();
        let [n_env, latent] = z0.dims();

        let half: Vec<f32> = self
            .action_low
            .iter()
            .zip(&self.action_high)
            .map(|(lo, hi)| 0.5 * (hi - lo))
            .collect();
        // Per-env mean/std `[n_env][h][d]`, initialised to the box centre + init std.
        let mut mean = vec![vec![vec![0.0f32; d]; h]; n_env];
        let mut std = vec![vec![vec![0.0f32; d]; h]; n_env];
        for e in 0..n_env {
            for t in 0..h {
                for k in 0..d {
                    mean[e][t][k] = 0.5 * (self.action_low[k] + self.action_high[k]);
                    std[e][t][k] = spec.plan_init_std * half[k];
                }
            }
        }

        // Expand `z0 [N, latent]` -> `[N·k, latent]` env-major (env e's k copies
        // contiguous), matching the env-major candidate layout below.
        let expand = |k: usize| {
            z0.clone()
                .reshape([n_env, 1, latent])
                .repeat_dim(1, k)
                .reshape([n_env * k, latent])
                .detach()
        };

        // Policy-prior rollouts: `pi_actions[e][t] = [n_pi · d]` (the TD-MPC2 prior). The noise of
        // every step is drawn up front in step order and uploaded once; the actions stay on the
        // device until one read after the rollout.
        let mut pi_actions: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(h); n_env];
        if n_pi > 0 {
            let rows = n_env * n_pi;
            let noise: Vec<f32> = (0..h * rows * d)
                .map(|_| <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng))
                .collect();
            let noise = Tensor::<2>::from_data(TensorData::new(noise, [h * rows, d]), device);
            let mut z = expand(n_pi); // [N·n_pi, latent]
            let mut steps = Vec::with_capacity(h);
            for t in 0..h {
                let GaussianParameters { mean: mu, log_std } = policy.forward(z.clone());
                let eps = noise.clone().slice([t * rows..(t + 1) * rows, 0..d]);
                let a = planner::squash_action(mu + log_std.exp().mul(eps), &mid, &half_t);
                z = model.step(z, a.clone()).detach();
                steps.push(a);
            }
            // [h·N·n_pi·d], step-major.
            let a_host = backend::host_vec::<f32, _, _>(Tensor::cat(steps, 0), "pi action")?;
            for step in a_host.chunks_exact(rows * d) {
                for (e, actions) in pi_actions.iter_mut().enumerate() {
                    actions.push(step[e * n_pi * d..(e + 1) * n_pi * d].to_vec());
                }
            }
        }

        let z_init = expand(n); // [N·n, latent]

        for _ in 0..spec.plan_iters {
            // Candidate action sequences, env-major host-side: `acts[t] = [N·n·d]`.
            let mut acts: Vec<Vec<f32>> = (0..h).map(|_| vec![0.0f32; n_env * n * d]).collect();
            for e in 0..n_env {
                for (t, step) in acts.iter_mut().enumerate() {
                    for i in 0..n_sample {
                        for k in 0..d {
                            let eps: f32 =
                                <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng);
                            step[(e * n + i) * d + k] = (mean[e][t][k] + std[e][t][k] * eps)
                                .clamp(self.action_low[k], self.action_high[k]);
                        }
                    }
                    if n_pi > 0 {
                        let dst = (e * n + n_sample) * d..(e * n + n) * d;
                        step[dst].copy_from_slice(&pi_actions[e][t]);
                    }
                }
            }

            // Roll all N·n candidates through the latent model on-device and score. One upload
            // carries every step's candidates, step-major.
            let rows = n_env * n;
            let candidates =
                Tensor::<2>::from_data(TensorData::new(acts.concat(), [h * rows, d]), device);
            let mut z = z_init.clone();
            let mut score = Tensor::<2>::zeros([rows, 1], device);
            let mut survival = Tensor::<2>::ones([rows, 1], device);
            let mut discount = 1.0f32;
            for t in 0..h {
                let a = candidates.clone().slice([t * rows..(t + 1) * rows, 0..d]);
                let reward = model.predict_reward(z.clone(), a.clone()).detach();
                let cont = activation::sigmoid(model.cont_logit(z.clone(), a.clone())).detach();
                score = score + survival.clone().mul(reward).mul_scalar(discount);
                survival = survival.mul(cont);
                z = model.step(z, a).detach();
                discount *= spec.gamma;
            }
            let a_term = planner::policy_mean_squashed(&policy, z.clone(), &mid, &half_t);
            let vterm = ensemble_min(&q.forward_all(z, a_term));
            score = score + survival.mul(vterm).mul_scalar(discount);
            // Sanitize before ranking: if the model diverges, a candidate's
            // score can go NaN/±inf, which would (a) make the comparator violate a total order —
            // a hard panic in std's sort since Rust 1.81 — and (b) poison the softmax refit into
            // NaN actions that get committed to the env and stored in replay. Non-finite scores
            // sink to the bottom (they never become elites), so a partially diverged plan degrades
            // to the finite, box-clamped MPPI samples instead of crashing or emitting NaN.
            let scores: Vec<f32> = backend::host_vec::<f32, _, _>(score, "score")?
                .into_iter()
                .map(|s| if s.is_finite() { s } else { f32::MIN })
                .collect(); // [N·n]

            // Per-env elite selection + softmax-weighted refit.
            for e in 0..n_env {
                let base = e * n;
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&i, &j| scores[base + j].total_cmp(&scores[base + i]));
                let elites = &order[..spec.plan_elites.min(n)];
                let best = scores[base + elites[0]];
                let weights: Vec<f32> = elites
                    .iter()
                    .map(|&i| ((scores[base + i] - best) * spec.plan_temperature).exp())
                    .collect();
                let wsum = weights.iter().sum::<f32>().max(1e-9);
                for t in 0..h {
                    for k in 0..d {
                        let mut m = 0.0f32;
                        for (w, &i) in weights.iter().zip(elites) {
                            m += w * acts[t][(base + i) * d + k];
                        }
                        m /= wsum;
                        let mut v = 0.0f32;
                        for (w, &i) in weights.iter().zip(elites) {
                            let delta = acts[t][(base + i) * d + k] - m;
                            v += w * delta * delta;
                        }
                        v /= wsum;
                        mean[e][t][k] = m.clamp(self.action_low[k], self.action_high[k]);
                        std[e][t][k] = v.sqrt().max(spec.plan_min_std * half[k]);
                    }
                }
            }
        }

        Ok((0..n_env)
            .map(|e| (mean[e][0].clone(), std[e][0].clone()))
            .collect())
    }

    /// `obs:[b, obs_dim] -> z:[b, latent]` on the AUTODIFF backend (the continuous face has no
    /// pixel encoder).
    #[must_use]
    pub(crate) fn encode(&self, obs: Tensor<2>) -> Tensor<2> {
        self.nets().model.encode(obs, None)
    }

    /// `(z, a)` through the dynamics, reward and continuation heads at once
    /// ([`LatentModel::predict`]).
    #[must_use]
    pub(crate) fn predict(&self, z: Tensor<2>, action: Tensor<2>) -> LatentStep {
        self.nets().model.predict(z, action)
    }

    /// Per-member LIVE values `(z, a) -> num × [b, 1]`.
    #[must_use]
    pub(crate) fn q_values(&self, z: Tensor<2>, action: Tensor<2>) -> Vec<Tensor<2>> {
        self.nets().q.forward_all(z, action)
    }

    /// The EMA TARGET ensemble's clipped-double-Q minimum, on-tape. The target itself never leaves
    /// this module.
    #[must_use]
    pub(crate) fn target_q_min(&self, z: Tensor<2>, action: Tensor<2>) -> Tensor<2> {
        ensemble_min(
            &self
                .target_q
                .as_ref()
                .expect("target critic remains installed between Polyak updates")
                .forward_all(z, action),
        )
    }

    /// The policy prior's Gaussian parameters for a latent batch, on the autodiff backend.
    #[must_use]
    pub(crate) fn policy_forward(&self, z: Tensor<2>) -> GaussianParameters {
        self.policy_net().forward(z)
    }

    /// Squash a pre-tanh action into the env action box, broadcasting the precomputed
    /// `[1, act_dim]` box tensors over the batch.
    #[must_use]
    pub(crate) fn squash(&self, x: Tensor<2>) -> Tensor<2> {
        planner::squash_action(x, &self.action_mid, &self.action_half)
    }

    /// The policy's squashed MEAN action for a latent batch (the TD target's next action).
    #[must_use]
    pub(crate) fn policy_mean_action(&self, z: Tensor<2>) -> Tensor<2> {
        planner::policy_mean_squashed(self.policy_net(), z, &self.action_mid, &self.action_half)
    }

    /// Apply one Adam step of the combined model + value `loss` — see
    /// [`TdMpc2Model::optimise`] for why this is a method rather than a caller responsibility.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the loss by value releases its autodiff graph when the step returns"
    )]
    pub(crate) fn optimise(&mut self, loss: Tensor<1>, lr: f64, health: &mut UpdateHealth) {
        let nets = self.nets.take().expect("nets present at update");
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &nets);
        health
            .grad_norm
            .add_some(grad_norm_tensor::<_>(&nets, &grads));
        self.nets = Some(self.optim.step(lr, nets, grads));
    }

    /// Apply one Adam step of the policy-prior `loss` under the SECOND optimiser.
    /// `from_grads` extracts ONLY the policy's params, so the Q gradients the same backward also
    /// produces are discarded, not applied.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the loss by value releases its autodiff graph when the step returns"
    )]
    pub(crate) fn optimise_policy(&mut self, loss: Tensor<1>, lr: f64, health: &mut UpdateHealth) {
        let policy = self.policy.take().expect("policy present at update");
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &policy);
        health
            .policy_grad_norm
            .add_some(grad_norm_tensor::<_>(&policy, &grads));
        self.policy = Some(self.pi_optim.step(lr, policy, grads));
    }

    /// Polyak (EMA) the target Q-ensemble toward the live one, AFTER the policy step.
    pub(crate) fn polyak_target(&mut self) {
        let target = self
            .target_q
            .take()
            .expect("target critic remains installed between Polyak updates");
        let live = &self.nets().q;
        self.target_q = Some(target.soft_update(live, self.spec.q_ema_tau));
    }

    /// Write the parameter set's checkpoint artefacts into `ckpt_dir/` (`false`: the replay was
    /// not written; see [`save_common`]), including the continuous-only policy trio (`policy.safetensors`, `pi_optim`, `policy_state`) at the same
    /// relative point the hand-written block placed them.
    pub(crate) fn save(
        &mut self,
        ckpt_dir: &WriteDirectory,
        replay: &[EpisodeData],
        round: usize,
    ) -> crate::Result<bool> {
        let nets = self.nets.take().expect("nets present after training");
        let pi_optim_record = self.pi_optim.to_record();
        let policy = self.policy.take().expect("policy present after training");
        save_common(
            ckpt_dir,
            nets,
            |n: &ContinuousNets| &n.model,
            |n: &ContinuousNets| &n.q,
            self.target_q.as_ref(),
            self.optim.to_record(),
            replay,
            round,
            |ckpt_dir| {
                // Portable policy inference artefact (what `eval` reloads).
                toolkit::save_module_to(&policy, &ckpt_dir.file("policy.safetensors")?)?;
                // Policy optimiser moments (Adam m/v).
                checkpoint::save_record_to(pi_optim_record, &ckpt_dir.file("pi_optim.bpk")?)?;
                // id-preserving record of the SAME policy the optimiser stepped, so resume can
                // align pi_optim's ParamId keys and actually restore its moments.
                checkpoint::save_module_record_to(policy, &ckpt_dir.file("policy_state.bpk")?)?;
                Ok(())
            },
        )
    }

    /// Restore the FULL parameter set — model + Q + policy + EMA target + BOTH optimisers' moments
    /// — plus the caller's `replay` and cumulative `round`.
    pub(crate) fn resume(
        &mut self,
        ckpt_dir: &Path,
        device: &Device,
        replay: &mut Vec<EpisodeData>,
        round: &mut usize,
    ) -> crate::Result<()> {
        // Split the disjoint slots the closure needs (policy + pi_optim) from the ones the shared
        // engine borrows (nets + target_q), so the closure and the engine never overlap-borrow
        // `self`.
        let policy_slot = &mut self.policy;
        let pi_optim = &mut self.pi_optim;
        let record = resume_common::<_, QSAEnsemble, _, _, _, _>(
            ckpt_dir,
            device,
            &mut self.nets,
            |n: &mut ContinuousNets| &mut n.model,
            |n: &mut ContinuousNets| &mut n.q,
            |n: &ContinuousNets| n.q.clone(),
            &mut self.target_q,
            replay,
            round,
            |ck, _device| {
                // Shape-guard the policy from its safetensors, then re-apply the SAME
                // weights from the id-preserving record so pi_optim's ParamId keys align.
                toolkit::load_module::<_>(
                    policy_slot.as_mut().expect("policy present"),
                    &ck.join("policy.safetensors"),
                )?;
                let policy = policy_slot.take().expect("policy present");
                *policy_slot = Some(checkpoint::load_module_record(
                    policy,
                    &ck.join("policy_state"),
                )?);
                // Policy optimiser moments.
                *pi_optim = AdamConfig::new()
                    .init()
                    .load_record(checkpoint::load_record(&ck.join("pi_optim"))?);
                Ok(())
            },
        )?;
        // Model+value optimiser moments (Adam m/v).
        self.optim = adam_config(self.spec.grad_clip).init().load_record(record);
        Ok(())
    }

    /// Warm-load ONLY the portable inference artefacts (latent model + Q + policy) — the
    /// checkpoint-eval path, which touches no optimiser, no EMA target and no replay.
    pub(crate) fn load_inference(&mut self, ckpt_dir: &Path) -> crate::Result<()> {
        {
            let nets = self.nets.as_mut().expect("nets present after construction");
            toolkit::load_module::<_>(&mut nets.model, &ckpt_dir.join("latent_model.safetensors"))?;
            toolkit::load_module::<_>(&mut nets.q, &ckpt_dir.join("q.safetensors"))?;
        }
        toolkit::load_module::<_>(
            self.policy
                .as_mut()
                .expect("policy present after construction"),
            &ckpt_dir.join("policy.safetensors"),
        )?;
        Ok(())
    }
}

// --- the shared checkpoint engine (PRIVATE to this module) ------------------------------------
//
// The discrete and continuous TD-MPC2 parameter sets persist the SAME core artefacts —
// the latent model + Q ensemble (portable `latent_model.safetensors` + `q.safetensors`,
// plus the id-preserving `nets_state` record), the EMA `target_q`, the primary optimiser's
// Adam moments (`optim`), the replay buffer (`replay.json`), and the training progress
// (`progress.json`, the cumulative round). Only the continuous side adds a `policy` module +
// its own `pi_optim`. These two helpers own that shared sequence; the space-specific extras
// ride in as closures. The ARTEFACT NAMES and per-file contents stay byte-identical to the
// hand-written blocks they replace, so the on-disk checkpoint format is UNCHANGED (resident
// GPU checkpoints depend on it). The helpers are generic over the nets/target modules (their
// Q types — `QEnsemble` vs `QSAEnsemble` — differ, but every `save_module`/`load_module`/record
// call is already module-generic), with a couple of tiny accessor closures where the seam would
// otherwise need the concrete struct. The optimiser stays in the caller-supplied types; the
// caller passes the `to_record()` / `load_record(...)` results so no optimiser trait is invented
// here.

/// Save the SHARED TD-MPC2 checkpoint artefacts into `ckpt_dir/`: the latent model +
/// Q safetensors, the id-preserving `nets_state` record, the EMA `target_q`, the
/// primary `optim_record`, `replay.json` (only when its JSON fits the limit; the returned flag
/// says whether it was written), and `progress.json`. `extra` runs the
/// space-specific saves (continuous: `policy.safetensors` + `pi_optim` + `policy_state`;
/// discrete: a no-op) at the same relative point the hand-written continuous block did.
/// `model_of`/`q_of` borrow the two submodules out of `nets` (their Q types differ);
/// `nets` is then consumed to write the id-preserving record. Draws no RNG — the save
/// path never touches the agent's RNG.
#[expect(
    clippy::too_many_arguments,
    reason = "Serializes models, optimizer moments, and metadata in a shared checkpoint."
)]
fn save_common<N, Q, T, MFn, QFn, EFn>(
    ckpt_dir: &WriteDirectory,
    nets: N,
    model_of: MFn,
    q_of: QFn,
    target_q: Option<&T>,
    optim_record: OptimizerRecord,
    replay: &[EpisodeData],
    round: usize,
    extra: EFn,
) -> crate::Result<bool>
where
    N: Module,
    Q: Module,
    T: Module,
    MFn: Fn(&N) -> &LatentModel,
    QFn: Fn(&N) -> &Q,
    EFn: FnOnce(&WriteDirectory) -> crate::Result<()>,
{
    {
        // Portable, name-keyed inference artefacts (what `eval` reloads).
        toolkit::save_module_to(model_of(&nets), &ckpt_dir.file("latent_model.safetensors")?)?;
        toolkit::save_module_to(q_of(&nets), &ckpt_dir.file("q.safetensors")?)?;
    }
    // id-preserving record of the SAME nets the optimiser stepped, so resume can align
    // the optimiser record's ParamId keys and actually restore the Adam moments.
    checkpoint::save_module_record_to(nets, &ckpt_dir.file("nets_state.bpk")?)?;
    // Full-state resume artefacts (EMA target, optimiser moments, replay, round).
    if let Some(target) = target_q {
        toolkit::save_module_to(target, &ckpt_dir.file("target_q.safetensors")?)?;
    }
    checkpoint::save_record_to(optim_record, &ckpt_dir.file("optim.bpk")?)?;
    // Space-specific extras (continuous: policy + pi_optim + policy_state).
    extra(ckpt_dir)?;
    let replay_saved =
        checkpoint::save_replay_if_within_limit(replay, &ckpt_dir.file("replay.json")?)?;
    checkpoint::save_progress_to(
        checkpoint::Progress {
            round,
            ..checkpoint::Progress::default()
        },
        &ckpt_dir.file("progress.json")?,
    )?;
    Ok(replay_saved)
}

/// Restore the SHARED TD-MPC2 checkpoint artefacts from `ckpt_dir/`, mutating the pieces
/// borrowed out of the caller's parameter set: the latent model + Q are shape-guarded from
/// safetensors then re-loaded from the id-preserving `nets_state` record (so the
/// optimiser record's `ParamIds` align), the EMA `target_q` is restored from its own
/// checkpoint (preserving its lag vs the live Q), and `replay` + `round` are read back.
/// The primary optimiser record is returned to the caller (as an `OptimizerRecord`), which rebuilds its
/// concrete optimiser + `load_record`s it — that step stays at the call site so no
/// optimiser trait is invented. `extra` runs the space-specific loads (continuous:
/// policy safetensors + `policy_state` record + `pi_optim`); it is handed the same dir +
/// device. The caller keeps ownership of the RNG: the `StdRng::seed_from_u64`
/// continuation reseed happens at the call site, OUTSIDE this helper.
#[expect(
    clippy::too_many_arguments,
    reason = "Restores model, critics, optimizers, and RNG state through shared resume code."
)]
fn resume_common<N, Q, MFn, QFn, GFn, EFn>(
    ckpt_dir: &Path,
    device: &Device,
    nets_slot: &mut Option<N>,
    model_mut: MFn,
    q_mut: QFn,
    clone_q: GFn,
    target_slot: &mut Option<Q>,
    replay: &mut Vec<EpisodeData>,
    round: &mut usize,
    extra: EFn,
) -> crate::Result<OptimizerRecord>
where
    N: Module,
    Q: Module,
    MFn: Fn(&mut N) -> &mut LatentModel,
    QFn: Fn(&mut N) -> &mut Q,
    GFn: Fn(&N) -> Q,
    EFn: FnOnce(&Path, &Device) -> crate::Result<()>,
{
    // Shape guard: the name-keyed safetensors load validates every expected tensor and
    // fails loudly on a config/shape mismatch (the record loads below do not).
    {
        let nets = nets_slot.as_mut().expect("nets present");
        toolkit::load_module::<_>(model_mut(nets), &ckpt_dir.join("latent_model.safetensors"))?;
        toolkit::load_module::<_>(q_mut(nets), &ckpt_dir.join("q.safetensors"))?;
    }
    // Space-specific extras (continuous loads its policy safetensors + policy_state
    // record + pi_optim here).
    extra(ckpt_dir, device)?;
    // Then re-apply the SAME weights from the id-preserving record, so the optimiser
    // record (keyed by ParamId) aligns and its Adam moments actually restore —
    // safetensors is name-keyed and drops ParamIds, which would silently no-op it.
    let nets = nets_slot.take().expect("nets present");
    *nets_slot = Some(checkpoint::load_module_record(
        nets,
        &ckpt_dir.join("nets_state"),
    )?);
    // EMA target from its OWN checkpoint — preserves its lag vs the live Q (re-syncing
    // from Q would throw the lag away).
    let mut target = clone_q(nets_slot.as_ref().expect("nets present"));
    toolkit::load_module::<_>(&mut target, &ckpt_dir.join("target_q.safetensors"))?;
    *target_slot = Some(target);
    // Optimiser moments (Adam m/v) — the momentum a cold restart would lose. The caller
    // rebuilds its concrete optimiser and `load_record`s this.
    let optim_record = checkpoint::load_record(&ckpt_dir.join("optim"))?;
    // Replay buffer — continue from the collected data (so prefill is skipped).
    *replay = checkpoint::load_replay(&ckpt_dir.join("replay.json"))?;
    // Cumulative round → the schedule continues (a converged policy stays converged).
    *round = checkpoint::load_progress(&ckpt_dir.join("progress.json"))?.round;
    Ok(optim_record)
}

#[cfg(test)]
mod tests;
