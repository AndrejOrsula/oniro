//! PPO **learner state**: the actor-critic parameters, the optimiser moments, and the K-epoch
//! clipped-surrogate update that consumes them.
//!
//! [`crate::ppo`] keeps collection, evaluation, the browser stepper, the family checkpoint adapter,
//! and the registry mapping; this module owns the mutable learner. Everything that reads or writes
//! the net and the Adam state is here, so a correctness fix to the PPO update rule (GAE, the
//! advantage normalisation, the minibatch split, the clipped surrogate, the optimiser step) changes
//! exactly one implementation site for the whole CPU family: discrete and continuous, the generic
//! run, the checkpointing run, the checkpoint eval, and the browser stepper all reach this type.
//! The boundary is pinned by `tests/ppo_learner.rs`.
//!
//! The interface is deliberately narrow — `pub(super)` methods plus one `pub(super)` free
//! function, and no trait: build from one immutable [`PpoHyper`] record, read the derived
//! action-space configuration, run one batched policy forward with or without the value, apply
//! one update over a collected rollout, and save/load/resume the state. Collection data
//! ([`Rollout`]) still belongs to the parent module — the learner only consumes it — and so does
//! the family's checkpoint ADAPTER (which artefacts a run reports, the normalisation statistics,
//! the manifest ledger). The learner owns serialization of its parameters and moments.
//!
//! The resident PPO trainers (`crate::wedge::ppo`) keep their own on-device learner, but they share
//! [`minibatch_size`], because the split rule is part of the update rule and two copies of it could
//! drift apart.
//!
//! Both traces in `tests/ppo_golden.rs` remain byte-exact.

use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Tensor, TensorData};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use std::collections::BTreeSet;
use std::path::Path;

use crate::space::{ActionSpace, HostPolicyParameters};
use crate::toolkit::backend::Device;
// Keep by-name import: local `health` bindings shadow `crate::toolkit::health`.
use crate::toolkit::health::{Health, Mean, explained_variance, grad_norm_tensor};
use crate::toolkit::{checkpoint, returns};

use super::Rollout;
use crate::run_metadata::WriteDirectory;
use crate::space::AcNet;
use crate::toolkit::backend;
use crate::{space, toolkit, validation};
use std::fs;
use std::io::ErrorKind;

/// The immutable PPO learner knobs, as ONE value.
///
/// These knobs are fixed for the whole run, so they are data, not a config the learner keeps
/// re-querying: the family config maps onto this record at exactly one point — the parent module's
/// `hyper` mapper — and the record is what travels. The learner never names the public config type.
///
/// The three knobs that are NOT here — `rollout_steps`, `max_episode_steps`, `eval_max_steps` —
/// belong to collection and evaluation, which stay in the parent module. That is the boundary this
/// record draws: everything in it is read by the update rule below, and nothing else is.
#[derive(Clone, Copy, Debug)]
pub(super) struct PpoHyper {
    /// Actor/critic hidden width — consumed once, at net construction.
    pub hidden: usize,
    /// Adam step size.
    pub learning_rate: f64,
    /// Return discount for GAE.
    pub gamma: f32,
    /// GAE-λ (advantage bias/variance trade-off).
    pub gae_lambda: f32,
    /// Clipped-surrogate ε.
    pub clip: f32,
    /// Value-loss weight in the combined objective.
    pub value_coef: f32,
    /// Entropy-bonus weight in the combined objective.
    pub entropy_coef: f32,
    /// Optimisation epochs over each rollout.
    pub epochs: usize,
    /// Minibatches each rollout is split into per epoch (see [`minibatch_size`]).
    pub minibatches: usize,
    /// The KL target of the opt-in adaptive learning rate ([`kl_adapted_learning_rate`]); `None`
    /// keeps `learning_rate` fixed.
    pub kl_target: Option<f32>,
    /// The learning-rate schedule, applied through [`PpoLearner::schedule_at`].
    pub lr_schedule: crate::ScheduleFamily,
    /// The entropy-coefficient schedule, applied the same way.
    pub entropy_schedule: crate::ScheduleFamily,
}

/// The bounds [`kl_adapted_learning_rate`] clamps the adapted learning rate to.
pub(crate) const KL_ADAPTIVE_LEARNING_RATE_RANGE: (f64, f64) = (1.0e-6, 1.0e-2);

/// The KL-targeted learning-rate rule, applied after each update: an update
/// whose mean approximate KL from the rollout policy exceeded twice `target` divides the rate by
/// 1.5, one below half of it multiplies the rate by 1.5, and the result is clamped to
/// [`KL_ADAPTIVE_LEARNING_RATE_RANGE`].
#[must_use]
pub(crate) fn kl_adapted_learning_rate(learning_rate: f64, kl: f64, target: f64) -> f64 {
    let adapted = if kl > 2.0 * target {
        learning_rate / 1.5
    } else if kl < 0.5 * target {
        learning_rate * 1.5
    } else {
        learning_rate
    };
    adapted.clamp(
        KL_ADAPTIVE_LEARNING_RATE_RANGE.0,
        KL_ADAPTIVE_LEARNING_RATE_RANGE.1,
    )
}

/// `checkpoints/ppo_state.json`: the adapted learning rate a run with `kl_target` carries across
/// a resume. Written only by such a run, so a run without one keeps its three-file checkpoint.
pub(crate) const PPO_STATE_FILE: &str = "ppo_state.json";

const PPO_STATE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PpoScalars {
    schema_version: u32,
    learning_rate: f64,
}

/// Minibatch SIZE for splitting a `batch`-sample rollout into `minibatches` pieces per epoch —
/// `div_ceil`, deliberately NOT `batch / minibatches`. Flooring makes `indices.chunks(size)` emit
/// `minibatches + 1` pieces whenever the split is uneven (batch 128 into 5 → 25,25,25,25,25,**3**),
/// so the epoch does one EXTRA full optimizer step on the `batch % minibatches` remainder — and
/// because Adam normalises per parameter, that step is ~`lr` large however few samples backed its
/// gradient, on top of advantages that were normalised over the WHOLE batch. Rounding up keeps the
/// step count at (or below) the configured `minibatches` with only the last piece smaller
/// (128 into 5 → 26,26,26,26,24). Even splits — including every shipped default, where
/// `rollout_steps = 128` is divisible by `minibatches = 4` for any `num_envs` — split evenly.
///
/// The GPU-resident PPO trainers (`crate::wedge::ppo`) share this helper, where the hazard is the
/// RULE rather than the uneven-config exception: their batch is not `rollout_steps · num_envs` but
/// `wedge::training_rows`' autoreset-filtered row count (that product MINUS one row per episode
/// boundary in the window), a data-dependent number no config can make divisible. They reach it
/// through the parent module's re-export, so the split rule has one definition on both tiers.
#[must_use]
pub(crate) fn minibatch_size(batch: usize, minibatches: usize) -> usize {
    batch.div_ceil(minibatches).max(1)
}

/// Normalize PPO's flattened GAE advantages. A singleton batch has no variance estimate, so its
/// advantage is explicitly defined as the finite value `0.0` rather than relying on the epsilon in
/// [`returns::normalize_in_place`] to produce that result.
fn normalize_ppo_advantages(advantages: &mut [f32]) {
    if advantages.len() <= 1 {
        advantages.fill(0.0);
    } else {
        returns::normalize_in_place(advantages);
    }
}

/// The mutable PPO learner: the combined actor+critic module, its Adam state, the device they live
/// on, the derived action-space configuration, and the immutable knobs the update rule reads.
///
/// The net is an `Option` because Burn's optimiser step CONSUMES the module and returns the stepped
/// one; it is `Some` at every observable point (between updates), which is what the `expect`s below
/// assert.
pub(super) struct PpoLearner<S: ActionSpace> {
    net: Option<AcNet<S::Head>>,
    optim: ModuleOptimizer,
    device: Device,
    cfg: S::Cfg,
    hyper: PpoHyper,
    /// The Adam step size the next update uses: `hyper.learning_rate`, or with `kl_target` the
    /// rate [`kl_adapted_learning_rate`] has adapted it to.
    learning_rate: f64,
    /// The schedule multipliers of the learning rate and entropy coefficient at the current
    /// iteration ([`Self::schedule_at`]); exactly `1` without schedules.
    lr_scale: f64,
    entropy_scale: f32,
    /// The most recent [`Self::update`]'s health diagnostics.
    last_health: Health,
}

/// One minibatch step's device values, without autodiff, which [`PpoLearner::update`] reads
/// together after its last step.
struct MinibatchValues {
    loss: Tensor<1>,
    entropy: Tensor<1>,
    grad_norm: Tensor<1>,
    /// `log π_new(a|s) - log π_old(a|s)` per sample.
    log_ratio: Tensor<1>,
}

impl<S: ActionSpace> PpoLearner<S> {
    /// Build the actor-critic and a fresh Adam state on `device`. The net draws from the
    /// PROCESS-GLOBAL init RNG, so callers seed the backend before constructing (see
    /// [`crate::ppo::ppo_run`]); the construction order is shared with the other run paths.
    pub(super) fn try_new(
        hyper: &PpoHyper,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> crate::Result<Self> {
        let cfg = S::try_build_cfg(obs_dim, hyper.hidden, meta, device)?;
        Ok(Self {
            net: Some(S::build_net(&cfg, device)),
            optim: AdamConfig::new().init(),
            device: device.clone(),
            cfg,
            hyper: *hyper,
            learning_rate: hyper.learning_rate,
            lr_scale: 1.0,
            entropy_scale: 1.0,
            last_health: Health::default(),
        })
    }

    /// The most recent update's health diagnostics: the means over its minibatch steps of the
    /// approximate KL `E[(r - 1) - ln r]` from the rollout policy, the fraction of ratios `r`
    /// outside the clip range, the policy entropy and the global gradient norm, plus the explained
    /// variance of the rollout's value predictions for its GAE returns. With `kl_target`, also the
    /// learning rate the update used.
    #[must_use]
    pub(super) const fn health(&self) -> &Health {
        &self.last_health
    }

    /// Become a copy of `donor`'s learning state: its net, Adam state, knobs,
    /// adapted learning rate and schedule position. The action-space configuration and device are
    /// the run's, shared by every member. Every parameter of `donor` must already be initialized
    /// (it has run an update): burn initializes parameters lazily, and each copy of an
    /// uninitialized one would draw its own weights.
    pub(super) fn copy_learning_state_from(&mut self, donor: &Self) {
        self.net.clone_from(&donor.net);
        self.optim = donor.optim.clone();
        self.hyper = donor.hyper;
        self.learning_rate = donor.learning_rate;
        self.lr_scale = donor.lr_scale;
        self.entropy_scale = donor.entropy_scale;
        self.last_health = Health::default();
    }

    /// Re-read the live-updatable knobs from `hyper`: the clip range, loss
    /// weights and GAE-λ, and, when `keys` updated it, the learning rate, which also restarts a
    /// `kl_target` adaptation from the new rate.
    pub(super) fn apply_live(&mut self, hyper: &PpoHyper, keys: &BTreeSet<&'static str>) {
        if keys.contains("ppo.learning_rate") {
            self.learning_rate = hyper.learning_rate;
        }
        self.hyper.learning_rate = hyper.learning_rate;
        self.hyper.clip = hyper.clip;
        self.hyper.entropy_coef = hyper.entropy_coef;
        self.hyper.value_coef = hyper.value_coef;
        self.hyper.gae_lambda = hyper.gae_lambda;
    }

    /// Position the learning-rate and entropy schedules for the next update at
    /// schedule `position` of `horizon`. Without schedules both multipliers stay exactly `1`.
    pub(super) fn schedule_at(&mut self, position: usize, horizon: usize) {
        self.lr_scale = self.hyper.lr_schedule.multiplier(position, horizon);
        self.entropy_scale = self.hyper.entropy_schedule.multiplier(position, horizon) as f32;
    }

    /// The derived action-space configuration — what the parent module's collector and evaluator
    /// hand to [`ActionSpace::sample_row`] / [`ActionSpace::greedy`].
    #[must_use]
    pub(super) const fn cfg(&self) -> &S::Cfg {
        &self.cfg
    }

    #[must_use]
    const fn net(&self) -> &AcNet<S::Head> {
        self.net.as_ref().expect("net present")
    }

    /// Batched forward for collection: `N` observations → (flat per-row policy params, `params_width`,
    /// value host `[N]`) from one batched forward pass over all N observations.
    pub(super) fn forward_collect(
        &self,
        obs: &[Vec<f32>],
    ) -> crate::Result<(Vec<f32>, usize, Vec<f32>)> {
        let input = self.policy_input(obs)?;
        let (params, width) = self.policy_parameters(input.clone())?;
        let value = self.values(input, obs.len())?;
        Ok((params, width, value))
    }

    /// [`Self::forward_collect`] without the value: the actor alone, for greedy evaluation and
    /// display.
    pub(super) fn forward_policy(&self, obs: &[Vec<f32>]) -> crate::Result<(Vec<f32>, usize)> {
        self.policy_parameters(self.policy_input(obs)?)
    }

    /// [`Self::forward_collect`] without the actor: the value head alone, for the truncation and
    /// rollout-end bootstraps.
    pub(super) fn forward_value(&self, obs: &[Vec<f32>]) -> crate::Result<Vec<f32>> {
        self.values(self.policy_input(obs)?, obs.len())
    }

    /// The `[N, obs_dim]` input of `N` observations, each checked for width.
    fn policy_input(&self, obs: &[Vec<f32>]) -> crate::Result<Tensor<2>> {
        let obs_dim = S::obs_dim(&self.cfg);
        let mut flat = Vec::with_capacity(obs.len() * obs_dim);
        for (lane, o) in obs.iter().enumerate() {
            validation::validate_observation_width(
                o,
                obs_dim,
                format_args!("PPO policy lane {lane}"),
            )?;
            flat.extend_from_slice(o);
        }
        Ok(Tensor::<2>::from_data(
            TensorData::new(flat, [obs.len(), obs_dim]),
            &self.device,
        ))
    }

    /// The actor's flat per-row policy parameters for `input` and their row width; a non-finite
    /// value is an error.
    fn policy_parameters(&self, input: Tensor<2>) -> crate::Result<(Vec<f32>, usize)> {
        let HostPolicyParameters {
            parameters,
            row_width,
        } = S::collect_policy_host(&self.net().actor, input, &self.cfg)?;
        validation::validate_policy_values(&parameters, "PPO")?;
        Ok((parameters, row_width))
    }

    /// The value head's host values for the `rows` observations in `input`. Inner backend, like
    /// the policy head: no autodiff graph nodes for a host-only value.
    fn values(&self, input: Tensor<2>, rows: usize) -> crate::Result<Vec<f32>> {
        backend::host_vec::<f32, _, _>(
            self.net().valid().value(input.inner()).reshape([rows]),
            "value",
        )
    }

    /// K-epoch minibatch PPO update over one rollout. Returns the last minibatch loss.
    pub(super) fn update(&mut self, roll: &Rollout<S>, rng: &mut StdRng) -> crate::Result<f32> {
        let returns::AdvantageEstimates {
            advantages: adv2,
            returns: ret2,
        } = returns::gae(
            &roll.reward,
            &roll.value,
            &roll.boundary,
            &roll.bootstrap,
            self.hyper.gamma,
            self.hyper.gae_lambda,
        );
        // Flatten [T][N] → [T·N] in the SAME step-major order as `roll.obs`/`action`.
        let batch = roll.old_logprob.len();
        let mut adv: Vec<f32> = adv2.into_iter().flatten().collect();
        let ret: Vec<f32> = ret2.into_iter().flatten().collect();
        normalize_ppo_advantages(&mut adv); // advantage normalisation (variance reduction)
        let minibatch = minibatch_size(batch, self.hyper.minibatches);
        let mut indices: Vec<usize> = (0..batch).collect();
        let mut steps = Vec::new();
        for _ in 0..self.hyper.epochs {
            indices.shuffle(rng);
            for mb in indices.chunks(minibatch) {
                steps.push(self.minibatch_step(mb, roll, &adv, &ret));
            }
        }
        // One device read for every step's loss and health values.
        let widths: Vec<usize> = steps.iter().map(|step| step.log_ratio.dims()[0]).collect();
        let tensors: Vec<Tensor<1>> = steps
            .into_iter()
            .flat_map(|step| [step.loss, step.entropy, step.grad_norm, step.log_ratio])
            .collect();
        let host = if tensors.is_empty() {
            Vec::new()
        } else {
            backend::host_vec::<f32, _, _>(Tensor::cat(tensors, 0), "PPO update health")?
        };
        let mut last_loss = 0.0f32;
        let (mut approx_kl, mut clip_fraction, mut entropy, mut norm) = (
            Mean::default(),
            Mean::default(),
            Mean::default(),
            Mean::default(),
        );
        let clip = f64::from(self.hyper.clip);
        let mut remaining = host.as_slice();
        for width in widths {
            let (step, tail) = remaining.split_at(3 + width);
            remaining = tail;
            last_loss = step[0];
            let (mut kl_sum, mut clipped) = (0.0f64, 0usize);
            for log_ratio in &step[3..] {
                let log_ratio = f64::from(*log_ratio);
                let ratio = log_ratio.exp();
                kl_sum += (ratio - 1.0) - log_ratio;
                clipped += usize::from((ratio - 1.0).abs() > clip);
            }
            let samples = width.max(1) as f64;
            approx_kl.add(kl_sum / samples);
            clip_fraction.add(clipped as f64 / samples);
            entropy.add(f64::from(step[1]));
            norm.add(f64::from(step[2]));
        }
        let values: Vec<f32> = roll.value.iter().flatten().copied().collect();
        let mut health = Health::default();
        health.push_mean("approx_kl", approx_kl);
        health.push_mean("clip_fraction", clip_fraction);
        health.push_mean("entropy", entropy);
        if let Some(explained) = explained_variance(&values, &ret) {
            health.push("explained_variance", explained);
        }
        health.push_mean("grad_norm", norm);
        if self.hyper.kl_target.is_some() || !self.hyper.lr_schedule.is_constant() {
            health.push("learning_rate", self.learning_rate * self.lr_scale);
        }
        if !self.hyper.entropy_schedule.is_constant() {
            health.push(
                "entropy_coef",
                f64::from(self.hyper.entropy_coef * self.entropy_scale),
            );
        }
        if let Some(target) = self.hyper.kl_target
            && let Some(kl) = approx_kl.value()
        {
            self.learning_rate =
                kl_adapted_learning_rate(self.learning_rate, kl, f64::from(target));
        }
        self.last_health = health;
        Ok(last_loss)
    }

    /// One clipped-surrogate + value + entropy gradient step on a minibatch of rollout indices.
    fn minibatch_step(
        &mut self,
        mb: &[usize],
        roll: &Rollout<S>,
        adv: &[f32],
        ret: &[f32],
    ) -> MinibatchValues {
        let m = mb.len();
        let obs_dim = S::obs_dim(&self.cfg);
        let w = roll.act_width;
        let mut obs: Vec<f32> = Vec::with_capacity(m * obs_dim);
        let mut act: Vec<S::Stored> = Vec::with_capacity(m * w);
        let mut oldlp: Vec<f32> = Vec::with_capacity(m);
        let mut adv_mb: Vec<f32> = Vec::with_capacity(m);
        let mut ret_mb: Vec<f32> = Vec::with_capacity(m);
        for &j in mb {
            obs.extend_from_slice(&roll.obs[j * obs_dim..(j + 1) * obs_dim]);
            act.extend_from_slice(&roll.action[j * w..(j + 1) * w]);
            oldlp.push(roll.old_logprob[j]);
            adv_mb.push(adv[j]);
            ret_mb.push(ret[j]);
        }
        let dev = self.device.clone();
        let obs_t = Tensor::<2>::from_data(TensorData::new(obs, [m, obs_dim]), &dev);
        let act_t = S::act_batch(&act, m, w, &dev);
        let oldlp_t = Tensor::<1>::from_data(TensorData::new(oldlp, [m]), &dev);
        let adv_t = Tensor::<1>::from_data(TensorData::new(adv_mb, [m]), &dev);
        let ret_t = Tensor::<1>::from_data(TensorData::new(ret_mb, [m]), &dev);

        let net = self
            .net
            .as_ref()
            .expect("net is installed between optimizer steps");
        let (loss, stats) = space::ppo_loss_with_stats::<S>(space::PpoLossInput {
            head: &net.actor,
            critic: &net.critic,
            meta: S::loss_meta(&self.cfg),
            obs: obs_t,
            actions: act_t,
            old_logprob: oldlp_t,
            advantages: adv_t,
            returns: ret_t,
            clip: self.hyper.clip,
            value_coef: self.hyper.value_coef,
            entropy_coef: self.hyper.entropy_coef * self.entropy_scale,
        });
        let loss_value = loss.clone().inner();
        let grads = GradientsParams::from_grads(loss.backward(), net);
        let values = MinibatchValues {
            loss: loss_value,
            entropy: stats.entropy.inner().mean(),
            // A net without a gradient leaves no norm; it reads as zero.
            grad_norm: grad_norm_tensor::<_>(net, &grads)
                .unwrap_or_else(|| Tensor::<1>::zeros([1], &dev).inner()),
            log_ratio: stats.log_ratio.inner(),
        };
        let learning_rate = self.learning_rate * self.lr_scale;
        let net = self
            .net
            .take()
            .expect("net remains installed until the optimizer step");
        self.net = Some(self.optim.step(learning_rate, net, grads));
        values
    }

    /// Warm-load the portable `policy.safetensors` from `ckpt_dir` into the net (inference
    /// warm-load; errors on a shape mismatch — never evaluates random weights).
    pub(super) fn load_policy(&mut self, ckpt_dir: &Path) -> crate::Result<()> {
        toolkit::load_module::<_>(
            self.net.as_mut().expect("net present"),
            &ckpt_dir.join("policy.safetensors"),
        )
    }

    pub(super) fn load_policy_bytes(&mut self, bytes: &[u8]) -> crate::Result<()> {
        toolkit::load_module_from_bytes::<_>(
            &mut self.net.as_mut().expect("net present").actor,
            bytes,
        )
    }

    /// Save the full training state: portable `policy.safetensors` + id-preserving `policy_state` +
    /// optimiser `policy_optim`, plus [`PPO_STATE_FILE`] with `kl_target`. Returns the checkpoint
    /// filenames in save order.
    pub(super) fn save_checkpoint(&self, ckpt_dir: &WriteDirectory) -> crate::Result<Vec<String>> {
        self.save_checkpoint_prefixed(ckpt_dir, "")
    }

    /// [`Self::save_checkpoint`] with every artefact name prefixed by `prefix` (an in-run
    /// population member's [`checkpoint::member_prefix`]).
    pub(super) fn save_checkpoint_prefixed(
        &self,
        ckpt_dir: &WriteDirectory,
        prefix: &str,
    ) -> crate::Result<Vec<String>> {
        let name = |name: &str| format!("{prefix}{name}");
        let scalars = self.hyper.kl_target.map(|_| PpoScalars {
            schema_version: PPO_STATE_SCHEMA_VERSION,
            learning_rate: self.learning_rate,
        });
        // Portable inference artefact (the combined actor+critic; eval uses the actor).
        toolkit::save_module_to(self.net(), &ckpt_dir.file(name("policy.safetensors"))?)?;
        checkpoint::save_module_record_to(
            self.net().clone(),
            &ckpt_dir.file(name("policy_state.bpk"))?,
        )?;
        checkpoint::save_record_to(
            self.optim.to_record(),
            &ckpt_dir.file(name("policy_optim.bpk"))?,
        )?;
        let mut files = vec![
            name("policy.safetensors"),
            name("policy_state.bpk"),
            name("policy_optim.bpk"),
        ];
        if let Some(scalars) = scalars {
            let bytes = serde_json::to_vec(&scalars).map_err(|error| {
                crate::OniroError::Component(format!("ppo scalars serialize failed: {error}"))
            })?;
            ckpt_dir
                .file(name(PPO_STATE_FILE))?
                .atomic_write(&bytes, "ppo scalars")?;
            files.push(name(PPO_STATE_FILE));
        }
        Ok(files)
    }
}

/// Restore a PPO learner's weights + Adam moments from a `resume` checkpoint dir: portable weights
/// (shape-checked) → id record (aligns the optimiser's `ParamId` keys) → Adam moments. PPO is
/// on-policy — no replay or target network to restore; the RNG reseeds. No-op when `resume` is
/// `None`. With `kl_target`, the adapted learning rate is restored from [`PPO_STATE_FILE`]; a
/// checkpoint without one (written without `kl_target`) starts from `learning_rate`.
///
/// The device is the learner's own.
pub(super) fn load_ppo_resume<S: ActionSpace>(
    learner: &mut PpoLearner<S>,
    resume: Option<&Path>,
) -> crate::Result<()> {
    match resume {
        Some(dir) => load_ppo_state(learner, &dir.join("checkpoints"), ""),
        None => Ok(()),
    }
}

/// [`load_ppo_resume`] of the artefacts in checkpoint directory `ck` that
/// [`PpoLearner::save_checkpoint_prefixed`] wrote under `prefix`.
pub(super) fn load_ppo_state<S: ActionSpace>(
    learner: &mut PpoLearner<S>,
    ck: &Path,
    prefix: &str,
) -> crate::Result<()> {
    let path = |name: &str| ck.join(format!("{prefix}{name}"));
    toolkit::load_module::<_>(
        learner.net.as_mut().expect("net present"),
        &path("policy.safetensors"),
    )?;
    let net = learner.net.take().expect("net present");
    learner.net = Some(checkpoint::load_module_record(net, &path("policy_state"))?);
    learner.optim = AdamConfig::new()
        .init()
        .load_record(checkpoint::load_record(&path("policy_optim"))?);
    if learner.hyper.kl_target.is_some()
        && let Some(learning_rate) = load_adapted_learning_rate(&path(PPO_STATE_FILE))?
    {
        learner.learning_rate = learning_rate;
    }
    Ok(())
}

/// The adapted learning rate in `path`, `None` when the file does not exist. A file of another
/// schema, or a rate outside [`KL_ADAPTIVE_LEARNING_RATE_RANGE`], is refused.
fn load_adapted_learning_rate(path: &Path) -> crate::Result<Option<f64>> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(crate::OniroError::Component(format!(
                "ppo scalars read failed: {error}"
            )));
        }
        Ok(_) => {}
    }
    let bytes = checkpoint::read_small_json(path, "ppo scalars")?;
    let scalars: PpoScalars = serde_json::from_slice(&bytes).map_err(|error| {
        crate::OniroError::ArtifactCompatibility(format!("ppo scalars deserialize failed: {error}"))
    })?;
    if scalars.schema_version != PPO_STATE_SCHEMA_VERSION {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "ppo state schema version {} is not supported (expected {PPO_STATE_SCHEMA_VERSION})",
            scalars.schema_version
        )));
    }
    let (low, high) = KL_ADAPTIVE_LEARNING_RATE_RANGE;
    if !(low..=high).contains(&scalars.learning_rate) {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "ppo state learning rate {} is outside [{low}, {high}]",
            scalars.learning_rate
        )));
    }
    Ok(Some(scalars.learning_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Divide by 1.5 above twice the target; multiply by 1.5 below half of
    /// it, hold in between (the band edges included), and clamp.
    #[test]
    fn the_kl_targeted_learning_rate_rule() {
        let target = 0.01;
        assert_eq!(kl_adapted_learning_rate(3e-4, 0.03, target), 3e-4 / 1.5);
        assert_eq!(kl_adapted_learning_rate(3e-4, 0.001, target), 3e-4 * 1.5);
        for kl in [0.005, 0.01, 0.02] {
            assert_eq!(kl_adapted_learning_rate(3e-4, kl, target), 3e-4);
        }
        assert_eq!(kl_adapted_learning_rate(1e-2, 0.0, target), 1e-2);
        assert_eq!(kl_adapted_learning_rate(1e-6, 1.0, target), 1e-6);
    }
    use crate::ppo::{Ppo, PpoConfig};
    use crate::space::Discrete;
    use crate::toolkit::backend;
    use crate::toolkit::env::{DiscreteEnv, EnvStep};
    use crate::toolkit::lanes::Lanes;
    use burn::module::{Module, ModuleMapper, Param};
    use burn::tensor::{Tensor, TensorData};
    use rand::RngExt;
    use rand::rngs::StdRng;
    use std::cell::Cell;
    use std::rc::Rc;

    struct ExtremePolicyParams;

    impl ModuleMapper for ExtremePolicyParams {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            let dims = tensor.dims();
            let value = match dims.as_slice() {
                [1, 8] => 2.0,               // actor/critic first layer
                [8, 2] => 1.0,               // actor output layer
                [8, 1] | [8 | 2 | 1] => 0.0, // critic output layer and biases
                other => panic!("unexpected PPO parameter shape {other:?}"),
            };
            let device = tensor.device();
            Param::from_mapped_value(id, Tensor::full(dims, value, &device), mapper)
        }
    }

    struct ExtremeObservationEnv {
        steps: Rc<Cell<usize>>,
    }

    impl DiscreteEnv for ExtremeObservationEnv {
        fn obs_dim(&self) -> usize {
            1
        }

        fn n_actions(&self) -> usize {
            2
        }

        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            Ok(vec![f32::MAX])
        }

        fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
            self.steps.set(self.steps.get() + 1);
            Ok(EnvStep {
                observation: vec![f32::MAX],
                reward: 0.0,
                terminated: true,
                truncated: false,
            })
        }
    }

    #[test]
    fn discrete_collection_rejects_non_finite_logits_before_sampling_or_stepping() {
        use rand::SeedableRng;
        let _guard = crate::test_rng_guard();
        let config = PpoConfig {
            hidden: 8,
            rollout_steps: 1,
            max_episode_steps: 1,
            ..PpoConfig::default()
        };
        let mut agent = Ppo::<Discrete>::new(&config, 1, 2, &backend::device());
        let net = agent.learner.net.take().expect("PPO net present");
        agent.learner.net = Some(net.map(&mut ExtremePolicyParams));

        let input = Tensor::<2>::from_data(
            TensorData::new(vec![f32::MAX], [1, 1]),
            &agent.learner.device,
        );
        let raw_logits = agent
            .learner
            .net()
            .actor
            .forward(input)
            .into_data()
            .try_to_vec::<f32>()
            .expect("policy logits export");
        assert_eq!(raw_logits, [f32::INFINITY, f32::INFINITY]);

        let steps = Rc::new(Cell::new(0));
        let mut lanes = Lanes::<Discrete>::native(
            vec![ExtremeObservationEnv {
                steps: steps.clone(),
            }],
            None,
        )
        .expect("one valid lane");
        let mut observations = lanes.reset_all().expect("reset lane");
        let mut episode_steps = [0];
        let mut episode_returns = [0.0];
        let mut rng = StdRng::seed_from_u64(0xb0);
        let mut untouched_rng = StdRng::seed_from_u64(0xb0);

        let result = agent.collect(
            &mut lanes,
            &mut observations,
            &mut episode_steps,
            &mut episode_returns,
            &mut rng,
            None,
        );
        let Err(error) = result else {
            panic!("non-finite discrete logits must abort PPO collection");
        };
        assert!(matches!(
            &error,
            crate::OniroError::Component(message)
                if message.contains("PPO") && message.contains("non-finite")
        ));
        assert_eq!(steps.get(), 0, "invalid logits must not reach a lane step");
        assert_eq!(
            rng.random::<u64>(),
            untouched_rng.random::<u64>(),
            "invalid logits must not consume action RNG"
        );
    }
    /// PPO defines a one-sample advantage batch as zero: there is no variance to estimate, and the
    /// normalized value must stay finite instead of depending on a divide-by-zero epsilon.
    #[test]
    fn singleton_ppo_advantage_is_exactly_zero_and_finite() {
        let mut advantage = [7.25f32];
        normalize_ppo_advantages(&mut advantage);
        assert_eq!(advantage[0].to_bits(), 0.0f32.to_bits());
        assert!(advantage[0].is_finite());
    }

    /// The rollout split must never hand the optimiser MORE steps than `minibatches` configures,
    /// including when `minibatches` does not divide `rollout_steps · num_envs`. Flooring the size
    /// emitted `minibatches + 1` chunks (128 into 5 → 25,25,25,25,25,3), i.e. an extra full Adam step
    /// per epoch driven by the tiny remainder; `div_ceil` keeps the count at or below the configured
    /// one, and leaves the even splits (every shipped default) exactly as they were.
    #[test]
    fn minibatch_split_never_exceeds_the_configured_step_count() {
        for (batch, minibatches) in [
            (128, 5),
            (128, 4),
            (128, 64),
            (32, 2),
            (100, 7),
            (17, 5),
            (10, 6),
            (5, 5),
            (1, 4),
        ] {
            let size = minibatch_size(batch, minibatches);
            let chunks = batch.div_ceil(size);
            assert!(
                chunks <= minibatches,
                "batch {batch} into {minibatches} minibatches split into {chunks} chunks of {size} \
                 — one optimizer step per chunk, so the configured schedule is exceeded"
            );
            if batch % minibatches == 0 {
                assert_eq!(
                    chunks, minibatches,
                    "an even split must still be exactly {minibatches} minibatches"
                );
            }
        }
    }
}
