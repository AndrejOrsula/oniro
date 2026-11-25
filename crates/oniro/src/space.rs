//! `ActionSpace` provides shared action-type-specific pieces (the policy head, batched-action
//! tensor, and policy statistics) while space-agnostic steps such as the PPO clipped surrogate,
//! value regression, and entropy bonus stay shared across discrete and continuous trainers.
//!
//! The seam is the single source of truth. `ppo_loss` is called by both CPU and
//! resident PPO trainers, and the seam likewise carries the shared SAC and TD-MPC2 action-type
//! pieces (hence the `sac` / `sac_continuous` / `tdmpc2` / `tdmpc2_continuous` imports below).
//! The inline-parity tests prove that `ppo_loss::<Discrete>` and
//! `ppo_loss::<Continuous>` match the inline formulas bit for bit (values and gradients).

use burn::module::{Module, ModuleDisplay};
use burn::tensor::{Device, Int, Tensor, TensorData, activation};
use rand::RngExt;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

pub(crate) use crate::action_spec::ActionSpec;
use crate::action_spec::ContinuousActionSpecParts;
use crate::toolkit::distributions::LN_2PI;
use crate::toolkit::env::{ContinuousEnv, DiscreteEnv, EnvStep};
use crate::toolkit::nets::{
    Critic, GaussianParameters, GaussianPolicy, PolicyNet, QEnsemble, QSAEnsemble,
    TanhGaussianPolicy,
};
use crate::toolkit::objectives::{
    ContinuousSacCriticInputs, ContinuousSacSample, DiscreteSacCriticInputs, SacActorLoss,
};
use crate::toolkit::{backend, distributions, objectives};
use crate::validation;
use std::borrow::Cow;

/// The action-space seam: ONE `impl` per action kind supplies every action-type-specific piece the
/// shared trainers need.
///
/// Those pieces are the policy head type, the batched-action tensor type, the per-loss metadata,
/// the per-run config, the collection sampling, the greedy-eval action, and the minibatch tensor
/// build — so PPO / REINFORCE / SAC can be written once, generic over `S`.
// `ActionSpace` (and `EnvFor` below) are declared `pub` — in a PRIVATE module, so they stay
// crate-internal in every practical sense — only so the `#[doc(hidden)] lanes_support` shim can
// re-export them for `tests/lanes_conformance.rs`: calling `Lanes::step_all`/`space_meta` from an
// integration test (a separate crate) requires this trait's associated types to be nameable. The
// seam's own vocabulary (`DiscreteCfg`/`ContinuousCfg`/`AcNet`) deliberately stays private, which
// is exactly what `private_interfaces` reports here; widening it too would publish oniro's whole
// trainer generics for a test-visibility reason.
#[expect(
    private_interfaces,
    reason = "Keep the private trainer types hidden behind the public action-space seam."
)]
pub trait ActionSpace: 'static {
    /// The policy head module — a concrete EXISTING net (`crate::toolkit::nets::PolicyNet` for
    /// discrete logits, [`crate::reinforce_continuous::GaussianPolicy`] for a continuous Gaussian)
    /// so the safetensors record keys are that net's own. The `ModuleDisplay` bounds (on the head
    /// and its autodiff inner module) are what a `#[derive(Module)]` net always satisfies; they are
    /// required so the shared `AcNet` can be driven by a Burn `Optimizer` generically.
    type Head: Module + ModuleDisplay;
    /// The batched sampled action for a minibatch: `[m, 1]` `Int` indices (discrete) or `[m,
    /// act_dim]` floats (continuous).
    type ActBatch: Clone;
    /// Per-loss constants: `()` (discrete) or the `[1, act_dim]` action-box affine `(mid, half)`
    /// (continuous).
    type LossMeta;
    /// Per-run space config (observation dim, hidden width, action count / bounds + affine), built
    /// once from the probe env.
    type Cfg;
    /// The action metadata the env reports: `n_actions` (discrete) or `ContinuousHostMeta`
    /// (continuous).
    type HostMeta;
    /// The action handed to the env: `usize` (discrete index) or `Vec<f32>` (continuous, clipped to
    /// the box).
    type Act;
    /// One rollout-stored action element: `i32` (discrete index) or `f32` (`act_dim` per row,
    /// continuous).
    type Stored: Copy;

    // ---- loss ----
    /// Log probabilities and entropy for the sampled `actions` under the current policy `head`
    /// on `obs`. Computes the shared policy distribution exactly ONCE, so both statistics come from
    /// one autodiff graph.
    fn policy_stats(
        head: &Self::Head,
        obs: Tensor<2>,
        actions: Self::ActBatch,
        meta: &Self::LossMeta,
    ) -> PolicyStats;

    // ---- setup ----
    /// Validate environment metadata before any Burn tensor or model allocation (`ActionSpec`).
    ///
    /// # Errors
    ///
    /// Returns an error if the space refuses `obs_dim`, `hidden` or `meta`.
    fn validate_action_spec(
        obs_dim: usize,
        hidden: usize,
        meta: &Self::HostMeta,
    ) -> crate::Result<()>;

    /// Validate equivalent action metadata across native lanes: equal action counts (discrete),
    /// or equal dimensions and bounds (continuous).
    ///
    /// # Errors
    ///
    /// Returns an error if `actual` is not equivalent to `expected`.
    fn validate_matching_action_metadata(
        expected: &Self::HostMeta,
        actual: &Self::HostMeta,
    ) -> crate::Result<()>;

    /// Build the per-run config from the probe env's [`Self::HostMeta`] (+ the training device, for
    /// the continuous affine tensors), validating the metadata before any tensor exists.
    ///
    /// # Errors
    ///
    /// Returns the [`Self::validate_action_spec`] error if the metadata is refused.
    fn try_build_cfg(
        obs_dim: usize,
        hidden: usize,
        meta: Self::HostMeta,
        device: &Device,
    ) -> crate::Result<Self::Cfg>;
    /// Build the actor+critic net for this space from its config (PPO / actor-critic trainers).
    fn build_net(cfg: &Self::Cfg, device: &Device) -> AcNet<Self::Head>;
    /// Build the bare policy head from its config (REINFORCE — actor-only, no value critic). The
    /// actor-only consumer is the generic `Reinforce<S>` trainer (`crate::reinforce`), which builds a
    /// head without a critic.
    fn build_head(cfg: &Self::Cfg, device: &Device) -> Self::Head;
    /// The per-loss metadata (the action-box affine, or `()`), borrowed from the config.
    fn loss_meta(cfg: &Self::Cfg) -> &Self::LossMeta;
    /// The observation dimensionality (for staging collection tensors).
    fn obs_dim(cfg: &Self::Cfg) -> usize;
    /// Rollout-stored elements per row (`1` discrete, `act_dim` continuous).
    fn stored_width(cfg: &Self::Cfg) -> usize;

    /// Bounds for optional executed-action measurement. `None` denotes one discrete label.
    ///
    /// # Errors
    ///
    /// Returns an error if the configured actions cannot be measured.
    fn measurement_bounds(cfg: &Self::Cfg) -> crate::Result<Option<Vec<(f32, f32)>>>;

    /// Coordinates of the action handed to the environment, never the rollout's raw sample.
    /// Called only when measurement is enabled; it must not draw RNG or perform policy work.
    ///
    /// # Errors
    ///
    /// Returns an error if the action cannot be measured.
    fn measurement_values(action: &Self::Act) -> crate::Result<Cow<'_, [f32]>>;

    // ---- collection ----
    /// Policy forward for a batch of observations → flat per-row policy params (`[n * params_width]`)
    /// plus `params_width`: `n_actions` logits (discrete) or `2*act_dim` = mean‖std per row
    /// (continuous, bounded mean).
    ///
    /// # Errors
    /// Returns an error if a device read or element conversion fails.
    fn collect_policy_host(
        head: &Self::Head,
        obs: Tensor<2>,
        cfg: &Self::Cfg,
    ) -> crate::Result<HostPolicyParameters>;
    /// Sample one row from its policy params: append the stored action element(s) to `stored`, and
    /// return the environment action and its log probability. Draws from `rng` in a fixed order:
    /// one categorical draw, or one Gaussian draw per action dimension.
    fn sample_row(
        cfg: &Self::Cfg,
        params_row: &[f32],
        rng: &mut StdRng,
        stored: &mut Vec<Self::Stored>,
    ) -> SampledAction<Self::Act>;
    /// Greedy (eval) action from a policy-params row: `argmax` logits (discrete) or clipped mean
    /// (continuous). Draws no RNG.
    fn greedy(cfg: &Self::Cfg, params_row: &[f32]) -> Self::Act;

    // ---- update ----
    /// Build the minibatch action tensor from `m` rows of `width` stored elements each.
    fn act_batch(
        stored: &[Self::Stored],
        m: usize,
        width: usize,
        device: &Device,
    ) -> Self::ActBatch;
}

/// Statistics for a batch of sampled actions under the current policy.
#[derive(Debug)]
#[non_exhaustive]
pub struct PolicyStats {
    /// Log probability of each action in the batch.
    pub log_probabilities: Tensor<1>,
    /// Mean entropy over the batch, as a scalar tensor.
    pub entropy: Tensor<1>,
}

impl PolicyStats {
    /// Construct the batch statistics from the per-action log probabilities and mean entropy.
    #[must_use]
    pub const fn new(log_probabilities: Tensor<1>, entropy: Tensor<1>) -> Self {
        Self {
            log_probabilities,
            entropy,
        }
    }
}

/// A batch of action-policy parameters copied to the host for collection.
#[derive(Debug)]
#[non_exhaustive]
pub struct HostPolicyParameters {
    /// Parameters stored contiguously in observation-row order.
    pub parameters: Vec<f32>,
    /// Number of parameters per observation row.
    pub row_width: usize,
}

impl HostPolicyParameters {
    /// Construct a batch from flat parameters and the width of each row.
    #[must_use]
    pub const fn new(parameters: Vec<f32>, row_width: usize) -> Self {
        Self {
            parameters,
            row_width,
        }
    }
}

/// The result of sampling one action-policy row during collection.
#[derive(Debug)]
#[non_exhaustive]
pub struct SampledAction<A> {
    /// Action to execute in the environment.
    pub action: A,
    /// Log probability of the rollout-stored sample under the collection policy.
    pub log_probability: f32,
}

impl<A> SampledAction<A> {
    /// Construct a sample from the environment action and the rollout sample's log probability.
    #[must_use]
    pub const fn new(action: A, log_probability: f32) -> Self {
        Self {
            action,
            log_probability,
        }
    }
}

/// Discrete (categorical) per-run config: obs dim, hidden width, action count.
#[derive(Debug)]
pub struct DiscreteCfg {
    obs_dim: usize,
    hidden: usize,
    n_actions: usize,
    loss_meta: (),
}

/// Continuous (Gaussian) per-run config: obs dim, hidden width, action dim + box bounds, and the
/// per-loss action-box affine transform.
#[derive(Debug)]
pub struct ContinuousCfg {
    obs_dim: usize,
    hidden: usize,
    act_dim: usize,
    action_low: Vec<f32>,
    action_high: Vec<f32>,
    loss_meta: ContinuousLossMeta,
}

/// Affine transform from a unit box to the continuous action box.
#[derive(Debug)]
#[non_exhaustive]
pub struct ContinuousLossMeta {
    /// Midpoint of each action interval, shaped `[1, act_dim]`.
    pub midpoint: Tensor<2>,
    /// Half-width of each action interval, shaped `[1, act_dim]`.
    pub half_range: Tensor<2>,
}

/// Host action metadata reported by a continuous environment (`act_dim` and box bounds).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ContinuousHostMeta {
    /// Number of continuous action dimensions.
    pub act_dim: usize,
    /// Inclusive lower bound for each action dimension.
    pub action_low: Vec<f32>,
    /// Inclusive upper bound for each action dimension.
    pub action_high: Vec<f32>,
}

impl ContinuousHostMeta {
    /// Construct continuous host action metadata from the action dimension and box bounds.
    #[must_use]
    pub const fn new(act_dim: usize, action_low: Vec<f32>, action_high: Vec<f32>) -> Self {
        Self {
            act_dim,
            action_low,
            action_high,
        }
    }
}

/// Discrete (categorical) action space — logits head, `Int` action indices.
#[derive(Debug)]
pub struct Discrete;
/// Continuous (Gaussian) action space — bounded-mean Gaussian head, float action vectors.
#[derive(Debug)]
pub struct Continuous;

#[expect(
    private_interfaces,
    reason = "Keep the private trainer types hidden behind the public action-space seam."
)]
impl ActionSpace for Discrete {
    type Head = PolicyNet;
    type ActBatch = Tensor<2, Int>;
    type LossMeta = ();
    type Cfg = DiscreteCfg;
    type HostMeta = usize;
    type Act = usize;
    type Stored = i32;

    fn validate_action_spec(
        obs_dim: usize,
        hidden: usize,
        n_actions: &Self::HostMeta,
    ) -> crate::Result<()> {
        ActionSpec::discrete(obs_dim, hidden, *n_actions).map(|_| ())
    }

    fn validate_matching_action_metadata(
        expected: &Self::HostMeta,
        actual: &Self::HostMeta,
    ) -> crate::Result<()> {
        if expected != actual {
            return Err(crate::OniroError::InvalidConfig(format!(
                "action count {actual} differs from lane 0 count {expected}"
            )));
        }
        Ok(())
    }

    fn try_build_cfg(
        obs_dim: usize,
        hidden: usize,
        n_actions: Self::HostMeta,
        _device: &Device,
    ) -> crate::Result<DiscreteCfg> {
        let (obs_dim, hidden, n_actions) =
            ActionSpec::discrete(obs_dim, hidden, n_actions)?.into_discrete()?;
        Ok(DiscreteCfg {
            obs_dim,
            hidden,
            n_actions,
            loss_meta: (),
        })
    }

    fn policy_stats(
        head: &Self::Head,
        obs: Tensor<2>,
        actions: Self::ActBatch,
        _meta: &Self::LossMeta,
    ) -> PolicyStats {
        // The categorical log-prob and entropy.
        let m = actions.dims()[0];
        let logp_all = activation::log_softmax(head.forward(obs), 1); // [m, na]
        let new_lp = logp_all.clone().gather(1, actions).reshape([m]);
        let entropy = logp_all.clone().exp().mul(logp_all).sum_dim(1).neg().mean();
        PolicyStats::new(new_lp, entropy)
    }

    fn build_net(cfg: &DiscreteCfg, device: &Device) -> AcNet<Self::Head> {
        AcNet::<PolicyNet>::new(cfg.obs_dim, cfg.hidden, cfg.n_actions, device)
    }

    fn build_head(cfg: &DiscreteCfg, device: &Device) -> Self::Head {
        PolicyNet::new(cfg.obs_dim, cfg.hidden, cfg.n_actions, device)
    }

    fn loss_meta(cfg: &DiscreteCfg) -> &() {
        &cfg.loss_meta
    }

    fn obs_dim(cfg: &DiscreteCfg) -> usize {
        cfg.obs_dim
    }

    fn stored_width(_cfg: &DiscreteCfg) -> usize {
        1
    }

    fn measurement_bounds(_cfg: &DiscreteCfg) -> crate::Result<Option<Vec<(f32, f32)>>> {
        Ok(None)
    }

    fn measurement_values(action: &usize) -> crate::Result<Cow<'_, [f32]>> {
        if *action > (1 << 24) {
            return Err(crate::OniroError::InvalidConfig(
                "discrete measurement label exceeds exact f32 integer range".into(),
            ));
        }
        Ok(Cow::Owned(vec![*action as f32]))
    }

    fn collect_policy_host(
        head: &Self::Head,
        obs: Tensor<2>,
        cfg: &DiscreteCfg,
    ) -> crate::Result<HostPolicyParameters> {
        // Logits `[n, na]` → flat host, one `na`-wide row per env.
        // On the inner backend: an Autodiff forward registers graph nodes that only a later
        // `backward()` frees, which evaluation never runs. Same ops, same values.
        let logits = backend::host_vec::<f32, _, _>(head.valid().forward(obs.inner()), "logits")?;
        Ok(HostPolicyParameters::new(logits, cfg.n_actions))
    }

    fn sample_row(
        _cfg: &DiscreteCfg,
        params_row: &[f32],
        rng: &mut StdRng,
        stored: &mut Vec<i32>,
    ) -> SampledAction<usize> {
        // Host categorical sample over the row's softmax.
        let probs = distributions::host_softmax(params_row);
        let a = distributions::sample_categorical(&probs, rng);
        stored.push(i32::try_from(a).expect("sampled action fits stored action index"));
        SampledAction::new(a, distributions::sampled_log_prob(params_row, &probs, a))
    }

    fn greedy(_cfg: &DiscreteCfg, params_row: &[f32]) -> usize {
        distributions::argmax(params_row)
    }

    fn act_batch(stored: &[i32], m: usize, _width: usize, device: &Device) -> Tensor<2, Int> {
        Tensor::<1, Int>::from_ints(stored, device).reshape([m, 1])
    }
}

#[expect(
    private_interfaces,
    reason = "Keep the private trainer types hidden behind the public action-space seam."
)]
impl ActionSpace for Continuous {
    type Head = GaussianPolicy;
    type ActBatch = Tensor<2>;
    type LossMeta = ContinuousLossMeta;
    type Cfg = ContinuousCfg;
    type HostMeta = ContinuousHostMeta;
    type Act = Vec<f32>;
    type Stored = f32;

    fn validate_action_spec(
        obs_dim: usize,
        hidden: usize,
        meta: &Self::HostMeta,
    ) -> crate::Result<()> {
        ActionSpec::continuous(
            obs_dim,
            hidden,
            meta.act_dim,
            &meta.action_low,
            &meta.action_high,
        )
        .map(|_| ())
    }

    fn validate_matching_action_metadata(
        expected: &Self::HostMeta,
        actual: &Self::HostMeta,
    ) -> crate::Result<()> {
        if expected != actual {
            return Err(crate::OniroError::InvalidConfig(
                "continuous action dimensions or bounds differ from lane 0".to_string(),
            ));
        }
        Ok(())
    }

    fn try_build_cfg(
        obs_dim: usize,
        hidden: usize,
        meta: Self::HostMeta,
        device: &Device,
    ) -> crate::Result<ContinuousCfg> {
        let ContinuousActionSpecParts {
            obs_dim,
            hidden,
            act_dim,
            action_low,
            action_high,
        } = ActionSpec::continuous(
            obs_dim,
            hidden,
            meta.act_dim,
            &meta.action_low,
            &meta.action_high,
        )?
        .into_continuous()?;
        // Action-box affine: mid = ½(lo+hi), half = ½(hi−lo), `[1, act_dim]`.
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
        Ok(ContinuousCfg {
            obs_dim,
            hidden,
            act_dim,
            action_low,
            action_high,
            loss_meta: ContinuousLossMeta {
                midpoint: Tensor::from_data(TensorData::new(mid, [1, act_dim]), device),
                half_range: Tensor::from_data(TensorData::new(half, [1, act_dim]), device),
            },
        })
    }

    fn policy_stats(
        head: &Self::Head,
        obs: Tensor<2>,
        actions: Self::ActBatch,
        meta: &Self::LossMeta,
    ) -> PolicyStats {
        // The Gaussian log-density and differential entropy.
        let m = actions.dims()[0];
        let ContinuousLossMeta {
            midpoint: action_mid,
            half_range: action_half,
        } = meta;
        let GaussianParameters {
            mean: mean_raw,
            log_std,
        } = head.forward(obs);
        let mean = action_mid.clone() + action_half.clone().mul(activation::tanh(mean_raw));
        let inv_std = log_std.clone().neg().exp();
        let diff = actions - mean;
        let new_lp =
            distributions::gaussian_log_density(diff.mul(inv_std), log_std.clone()).reshape([m]);
        let entropy = distributions::gaussian_entropy(log_std).mean();
        PolicyStats::new(new_lp, entropy)
    }

    fn build_net(cfg: &ContinuousCfg, device: &Device) -> AcNet<Self::Head> {
        AcNet::<GaussianPolicy>::new(cfg.obs_dim, cfg.act_dim, cfg.hidden, device)
    }

    fn build_head(cfg: &ContinuousCfg, device: &Device) -> Self::Head {
        GaussianPolicy::new(cfg.obs_dim, cfg.act_dim, cfg.hidden, device)
    }

    fn loss_meta(cfg: &ContinuousCfg) -> &ContinuousLossMeta {
        &cfg.loss_meta
    }

    fn obs_dim(cfg: &ContinuousCfg) -> usize {
        cfg.obs_dim
    }

    fn stored_width(cfg: &ContinuousCfg) -> usize {
        cfg.act_dim
    }

    fn measurement_bounds(cfg: &ContinuousCfg) -> crate::Result<Option<Vec<(f32, f32)>>> {
        Ok(Some(
            cfg.action_low
                .iter()
                .copied()
                .zip(cfg.action_high.iter().copied())
                .collect(),
        ))
    }

    fn measurement_values(action: &Vec<f32>) -> crate::Result<Cow<'_, [f32]>> {
        Ok(Cow::Borrowed(action))
    }

    fn collect_policy_host(
        head: &Self::Head,
        obs: Tensor<2>,
        cfg: &ContinuousCfg,
    ) -> crate::Result<HostPolicyParameters> {
        // Bounded mean and std concatenated per row, so each env's `[mean(action_dim) ‖
        // std(action_dim)]` is one contiguous `2*action_dim`-wide row for `sample_row`, read in
        // one transfer.
        let action_dim = cfg.act_dim;
        // Inner backend, as for the discrete head.
        let GaussianParameters {
            mean: mean_raw,
            log_std,
        } = head.valid().forward(obs.inner());
        let ContinuousLossMeta {
            midpoint: mid,
            half_range: half,
        } = &cfg.loss_meta;
        let mean = mid.clone().inner() + half.clone().inner().mul(activation::tanh(mean_raw));
        let params = backend::host_vec::<f32, _, _>(
            Tensor::cat(vec![mean, log_std.exp()], 1),
            "mean and std",
        )?;
        Ok(HostPolicyParameters::new(params, 2 * action_dim))
    }

    fn sample_row(
        cfg: &ContinuousCfg,
        params_row: &[f32],
        rng: &mut StdRng,
        stored: &mut Vec<f32>,
    ) -> SampledAction<Vec<f32>> {
        // Per-dim Gaussian sample + log-density (env-major, dim-in-order RNG); the env gets the
        // CLIPPED action, the rollout stores the RAW value.
        let action_dim = cfg.act_dim;
        let (mean, std) = (
            &params_row[0..action_dim],
            &params_row[action_dim..2 * action_dim],
        );
        let mut raw = vec![0.0f32; action_dim];
        let mut logp = 0.0f32;
        for (k, slot) in raw.iter_mut().enumerate() {
            let eps: f32 = <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng);
            let a = mean[k] + std[k] * eps;
            *slot = a;
            let z = (a - mean[k]) / std[k].max(1e-8);
            logp += -0.5 * z * z - std[k].max(1e-8).ln() - 0.5 * LN_2PI;
        }
        stored.extend_from_slice(&raw);
        let env_action: Vec<f32> = raw
            .iter()
            .enumerate()
            .map(|(k, a)| a.clamp(cfg.action_low[k], cfg.action_high[k]))
            .collect();
        SampledAction::new(env_action, logp)
    }

    fn greedy(cfg: &ContinuousCfg, params_row: &[f32]) -> Vec<f32> {
        // Greedy = the (already bounded) mean, clipped to the box.
        let action_dim = cfg.act_dim;
        params_row[0..action_dim]
            .iter()
            .enumerate()
            .map(|(k, a)| a.clamp(cfg.action_low[k], cfg.action_high[k]))
            .collect()
    }

    fn act_batch(stored: &[f32], m: usize, width: usize, device: &Device) -> Tensor<2> {
        Tensor::<2>::from_data(TensorData::new(stored.to_vec(), [m, width]), device)
    }
}

/// Bridge trait letting the generic PPO / REINFORCE trainer drive either env family for action
/// space `S`.
///
/// It is blanket-implemented over [`crate::env::DiscreteEnv`] (for [`Discrete`]) and
/// [`crate::env::ContinuousEnv`] (for [`Continuous`]) — so ONE collect loop steps both without the
/// env traits knowing about each other. The adapter keeps the separate environment traits usable by
/// generic trainers. Its two impls target distinct `EnvFor<S>` traits (disjoint `S`).
pub trait EnvFor<S: ActionSpace> {
    /// Return the number of values in one environment observation.
    fn obs_dim(&self) -> usize;
    /// Return the action-space metadata used to configure the trainer.
    ///
    /// Discrete spaces report their action count; continuous spaces report the action dimension
    /// and per-dimension bounds.
    fn space_meta(&self) -> S::HostMeta;
    /// Reset the environment and return its first observation.
    ///
    /// # Errors
    ///
    /// Returns the environment's reset error.
    fn reset(&mut self) -> crate::Result<Vec<f32>>;
    /// Step the environment with `action`.
    ///
    /// # Errors
    ///
    /// Returns the environment's step error.
    fn step(&mut self, action: &S::Act) -> crate::Result<EnvStep>;
}

impl<E: DiscreteEnv> EnvFor<Discrete> for E {
    fn obs_dim(&self) -> usize {
        DiscreteEnv::obs_dim(self)
    }
    fn space_meta(&self) -> usize {
        self.n_actions()
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        DiscreteEnv::reset(self)
    }
    fn step(&mut self, action: &usize) -> crate::Result<EnvStep> {
        DiscreteEnv::step(self, *action)
    }
}

impl<E: ContinuousEnv> EnvFor<Continuous> for E {
    fn obs_dim(&self) -> usize {
        ContinuousEnv::obs_dim(self)
    }
    fn space_meta(&self) -> ContinuousHostMeta {
        ContinuousHostMeta::new(self.act_dim(), self.action_low(), self.action_high())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        ContinuousEnv::reset(self)
    }
    fn step(&mut self, action: &Vec<f32>) -> crate::Result<EnvStep> {
        ContinuousEnv::step(self, action)
    }
}

/// The PPO clipped-surrogate objective, generic over the action space. The clipped policy
/// surrogate, the value regression, and the entropy bonus are identical across spaces; the
/// only space-specific input is [`ActionSpace::policy_stats`]. This is the single definition
/// the discrete and continuous PPO trainers share.
///
/// The discrete objective takes `meta = ()` and the continuous one a [`ContinuousLossMeta`] (the
/// action box midpoint and half-range); independent reference implementations in the tests pin
/// their values and gradients.
pub(crate) struct PpoLossInput<'a, S: ActionSpace> {
    pub(crate) head: &'a S::Head,
    pub(crate) critic: &'a Critic,
    pub(crate) meta: &'a S::LossMeta,
    pub(crate) obs: Tensor<2>,
    pub(crate) actions: S::ActBatch,
    pub(crate) old_logprob: Tensor<1>,
    pub(crate) advantages: Tensor<1>,
    pub(crate) returns: Tensor<1>,
    pub(crate) clip: f32,
    pub(crate) value_coef: f32,
    pub(crate) entropy_coef: f32,
}

// The resident trainers use this compatibility signature; keep its inputs stable and delegate to
// the grouped CPU/test implementation below.
#[expect(
    clippy::too_many_arguments,
    reason = "Resident wedge trainers call this stable compatibility entry point."
)]
// The CPU learner calls `ppo_loss_with_stats`; only the resident trainers call this directly.
#[cfg_attr(
    not(any(feature = "wedge", test)),
    expect(dead_code, reason = "only the `wedge` feature and tests use this item")
)]
#[must_use]
pub(crate) fn ppo_loss<S: ActionSpace>(
    head: &S::Head,
    critic: &Critic,
    meta: &S::LossMeta,
    obs: Tensor<2>,
    actions: S::ActBatch,
    old_logprob: Tensor<1>,
    advantages: Tensor<1>,
    returns: Tensor<1>,
    clip: f32,
    value_coef: f32,
    entropy_coef: f32,
) -> Tensor<1> {
    ppo_loss_from_input(PpoLossInput::<S> {
        head,
        critic,
        meta,
        obs,
        actions,
        old_logprob,
        advantages,
        returns,
        clip,
        value_coef,
        entropy_coef,
    })
}

#[must_use]
fn ppo_loss_from_input<S: ActionSpace>(input: PpoLossInput<'_, S>) -> Tensor<1> {
    let PpoLossInput {
        head,
        critic,
        meta,
        obs,
        actions,
        old_logprob,
        advantages,
        returns,
        clip,
        value_coef,
        entropy_coef,
    } = input;
    // Kept textually separate from `ppo_loss_with_stats`, which the CPU learner uses: the resident
    // trainers' fused graphs (and their immutable A/B fixtures) see exactly this sequence.
    // A unit test pins the two to the same bits.
    let m = advantages.dims()[0];
    let PolicyStats {
        log_probabilities: new_lp,
        entropy,
    } = S::policy_stats(head, obs.clone(), actions, meta);
    let ratio = (new_lp - old_logprob).exp();
    let surr1 = ratio.clone().mul(advantages.clone());
    let surr2 = ratio.clamp(1.0 - clip, 1.0 + clip).mul(advantages);
    let policy_loss = surr1.min_pair(surr2).mean().neg();
    let value_loss = (critic.raw(obs).reshape([m]) - returns)
        .powf_scalar(2.0)
        .mean();
    policy_loss + value_loss.mul_scalar(value_coef) - entropy.mul_scalar(entropy_coef)
}

/// Intermediates of [`ppo_loss_with_stats`] that the health diagnostics read: handles on tensors
/// the loss computes anyway, so returning them adds no operation to the loss.
pub(crate) struct PpoLossStats {
    /// `log π_new(a|s) - log π_old(a|s)` per sample.
    pub(crate) log_ratio: Tensor<1>,
    /// The policy entropy term the bonus scales.
    pub(crate) entropy: Tensor<1>,
}

/// [`ppo_loss`] plus its [`PpoLossStats`].
#[must_use]
pub(crate) fn ppo_loss_with_stats<S: ActionSpace>(
    input: PpoLossInput<'_, S>,
) -> (Tensor<1>, PpoLossStats) {
    let PpoLossInput {
        head,
        critic,
        meta,
        obs,
        actions,
        old_logprob,
        advantages,
        returns,
        clip,
        value_coef,
        entropy_coef,
    } = input;
    let m = advantages.dims()[0];
    let PolicyStats {
        log_probabilities: new_lp,
        entropy,
    } = S::policy_stats(head, obs.clone(), actions, meta);
    let log_ratio = new_lp - old_logprob;
    let ratio = log_ratio.clone().exp();
    let surr1 = ratio.clone().mul(advantages.clone());
    let surr2 = ratio.clamp(1.0 - clip, 1.0 + clip).mul(advantages);
    let policy_loss = surr1.min_pair(surr2).mean().neg();
    let value_loss = (critic.raw(obs).reshape([m]) - returns)
        .powf_scalar(2.0)
        .mean();
    let loss =
        policy_loss + value_loss.mul_scalar(value_coef) - entropy.clone().mul_scalar(entropy_coef);
    (loss, PpoLossStats { log_ratio, entropy })
}

/// The REINFORCE policy-gradient objective, generic over the action space. `−E[log π(a|s)·G]`
/// (a return-weighted log-prob) minus an entropy bonus, sharing the space's [`ActionSpace::policy_stats`]
/// with PPO. `entropy_coef` is `0.0` for the discrete trainer (no bonus — the term vanishes exactly)
/// and the continuous trainer's configured coefficient.
#[must_use]
pub(crate) fn reinforce_loss<S: ActionSpace>(
    head: &S::Head,
    meta: &S::LossMeta,
    obs: Tensor<2>,
    actions: S::ActBatch,
    returns: Tensor<1>,
    entropy_coef: f32,
) -> Tensor<1> {
    let PolicyStats {
        log_probabilities: new_lp,
        entropy,
    } = S::policy_stats(head, obs, actions, meta);
    // REINFORCE: maximise E[log π(a|s)·G] → minimise its negation; optional entropy bonus.
    let pg_loss = (new_lp * returns).mean().neg();
    pg_loss - entropy.mul_scalar(entropy_coef)
}

/// Combined actor + scalar-value critic as ONE Burn module (one optimiser, one checkpoint set),
/// generic over the policy head `H` — discrete `crate::toolkit::nets::PolicyNet` logits or
/// continuous [`crate::reinforce_continuous::GaussianPolicy`]. `ActorCritic` / `ActorCriticC` are
/// its per-space type aliases (the `wedge` feature's names).
///
/// Generic over a DIRECT `H: Module` (not an `S::Head` GAT projection) because
/// `#[derive(Module)]` rejects a projection field, while a direct param works. The field names
/// `actor` / `critic` are the safetensors record key prefixes, so renaming either breaks resume.
#[derive(Module, Debug)]
pub(crate) struct AcNet<H> {
    pub(crate) actor: H,
    pub(crate) critic: Critic,
}

impl<H: Module> AcNet<H> {
    /// The scalar value head `V(s)` → `[batch, 1]` (space-agnostic).
    #[must_use]
    pub(crate) fn value(&self, obs: Tensor<2>) -> Tensor<2> {
        self.critic.raw(obs)
    }
}

impl AcNet<PolicyNet> {
    pub(crate) fn new(obs_dim: usize, hidden: usize, n_actions: usize, device: &Device) -> Self {
        Self {
            actor: PolicyNet::new(obs_dim, hidden, n_actions, device),
            critic: Critic::new(obs_dim, hidden, 1, device),
        }
    }

    // The `wedge` resident PPO uses this; the CPU trainer reads `actor.forward` via [`ActionSpace`].
    #[cfg_attr(
        not(feature = "wedge"),
        expect(dead_code, reason = "only the `wedge` feature uses this item")
    )]
    #[must_use]
    pub(crate) fn logits(&self, obs: Tensor<2>) -> Tensor<2> {
        self.actor.forward(obs)
    }
}

impl AcNet<GaussianPolicy> {
    pub(crate) fn new(obs_dim: usize, act_dim: usize, hidden: usize, device: &Device) -> Self {
        Self {
            actor: GaussianPolicy::new(obs_dim, act_dim, hidden, device),
            critic: Critic::new(obs_dim, hidden, 1, device),
        }
    }
}

/// The discrete PPO net: a [`PolicyNet`] logits actor + a scalar-value `Critic` as ONE module
/// (one optimiser, one checkpoint). The space-agnostic value head and neutral constructor live on
/// `AcNet`; the discrete-specific `logits` adapter is on `AcNet<PolicyNet>`. Field names (`actor` /
/// `critic`) are unchanged, so checkpoint record keys are byte-stable. Owned here, beside
/// [`AcNet`], so the resident PPO names it without importing the CPU `ppo` trainer module.
#[cfg(feature = "wedge")]
pub(crate) type ActorCritic = AcNet<PolicyNet>;

/// The continuous PPO net: a bounded-mean [`GaussianPolicy`] actor + a scalar-value `Critic` as
/// ONE module (one optimiser, one checkpoint); field names (`actor` / `critic`) unchanged, so
/// checkpoint keys are byte-stable. Owned here for the same reason as [`ActorCritic`].
#[cfg(feature = "wedge")]
pub(crate) type ActorCriticC = AcNet<GaussianPolicy>;

/// The SAC strategy seam, layered on [`ActionSpace`]: it supplies the SAC-specific actor + Q-critic
/// net pair and the off-policy update pieces that fork by action kind, so ONE generic `Sac<S>`
/// trainer shares initialization, collection, update, α-update, target-EMA, and evaluation across
/// discrete and continuous action spaces.
///
/// SAC deliberately does NOT reuse [`ActionSpace::Head`]: its actor differs from the on-policy
/// PPO/REINFORCE head (continuous SAC squashes with a tanh-Gaussian [`TanhGaussianPolicy`], not the
/// bounded-mean [`crate::reinforce_continuous::GaussianPolicy`]), and it adds a Q-critic the
/// on-policy trainers lack — hence a dedicated [`Actor`](SacSpace::Actor) / [`Critic`](SacSpace::Critic)
/// GAT pair. Everything space-shared is INHERITED from [`ActionSpace`]: the [`Cfg`](ActionSpace::Cfg)
/// (obs dim + `n_actions` / `act_dim` + action-box affine), the env action type [`Act`](ActionSpace::Act),
/// the batched action tensor [`ActBatch`](ActionSpace::ActBatch), [`stored_width`](ActionSpace::stored_width),
/// [`try_build_cfg`](ActionSpace::try_build_cfg), and the [`EnvFor`] env bridge.
///
/// The loss methods delegate to the `sac_*_loss` free fns in [`objectives`], which the
/// `crate::wedge` resident trainers share. The unified [`crate::sac_continuous::Sac`] trainer
/// consumes this seam; `tests/sac_golden.rs` pins both action-space instantiations byte-for-byte.
///
/// The actor-facing methods ([`build_actor`](SacSpace::build_actor),
/// [`policy_row`](SacSpace::policy_row), the losses, …) serve CPU trainer nets on the autodiff
/// training device ([`device`](crate::toolkit::backend::device)). The resident on-device collector
/// samples without autodiff; this seam serves CPU trainers on the autodiff device.
pub(crate) trait SacSpace: ActionSpace {
    /// The SAC actor: [`PolicyNet`] (discrete categorical logits) or [`TanhGaussianPolicy`]
    /// (continuous tanh-squash Gaussian). Distinct from [`ActionSpace::Head`] — continuous SAC's
    /// tanh-squash actor is not the bounded-mean PPO/REINFORCE Gaussian.
    type Actor: Module + ModuleDisplay;
    /// The SAC twin-Q critic: [`QEnsemble`] `Q(s) → [b, na]` (discrete) or [`QSAEnsemble`]
    /// `Q(s, a) → [b, 1]` (continuous), with `ensemble_min` giving the clipped double-Q.
    type Critic: Module + ModuleDisplay;
    /// One observation's admitted host-side policy row: the action probabilities (discrete) or
    /// the per-dim Gaussian mean and standard deviation (continuous). The collector admits every
    /// lane's row before its first draw, so a refused row leaves the caller's RNG untouched.
    type PolicyRow;

    // ---- setup ----
    /// Build the SAC actor from the config.
    fn build_actor(cfg: &Self::Cfg, device: &Device) -> Self::Actor;
    /// Build the (live) twin-Q critic ensemble from the config; the target is a `.clone()` of it.
    fn build_critic(cfg: &Self::Cfg, device: &Device) -> Self::Critic;
    /// The SAC target-entropy heuristic (used when `override_` is `None`): `0.98·ln|A|` (discrete) or
    /// `-act_dim` (continuous).
    fn target_entropy(cfg: &Self::Cfg, override_: Option<f32>) -> f32;

    // ---- collection ----
    /// A uniform-random warmup action (fills the replay before learning): a random index (discrete)
    /// or a per-dim uniform draw from the action box (continuous), in dimension order from `rng`.
    fn warmup_action(cfg: &Self::Cfg, rng: &mut StdRng) -> Self::Act;
    /// The admitted policy row for one observation ([`Self::PolicyRow`]). Draws no RNG. A
    /// non-finite policy output is an error.
    fn policy_row(
        actor: &Self::Actor,
        cfg: &Self::Cfg,
        obs: &[f32],
        device: &Device,
    ) -> crate::Result<Self::PolicyRow>;
    /// A stochastic on-policy collection action from an admitted row, host-side: a categorical
    /// sample (discrete) or a tanh-Gaussian sample (continuous), drawn from `rng` (clipped to the
    /// box).
    fn sample_policy_row(cfg: &Self::Cfg, row: &Self::PolicyRow, rng: &mut StdRng) -> Self::Act;
    /// The greedy (eval) action: `argmax` logits (discrete) or the clipped deterministic mean
    /// (continuous). Draws no RNG. A non-finite policy output is an error, as for
    /// [`Self::policy_row`]: an argmax over NaN picks action 0 and a clamp keeps NaN, so a
    /// diverged actor would otherwise report a finite evaluation return.
    fn greedy_action(
        actor: &Self::Actor,
        cfg: &Self::Cfg,
        obs: &[f32],
        device: &Device,
    ) -> crate::Result<Self::Act>;
    /// The replay-stored action payload for one env action: `[idx as f32]` (discrete, width 1) or the
    /// action vector (continuous, width `act_dim`). Width matches [`ActionSpace::stored_width`].
    fn store_action(action: &Self::Act) -> Vec<f32>;

    // ---- update ----
    /// Build the minibatch action tensor from `batch` rows of the replay's flat f32 action column:
    /// `[b, 1]` `Int` indices (discrete, `f32 → i32`) or `[b, act_dim]` floats (continuous).
    fn replay_act(act: Vec<f32>, batch: usize, cfg: &Self::Cfg, device: &Device) -> Self::ActBatch;
    /// The SAC critic loss (soft twin-Q target) and every critic member's value of the replayed
    /// actions, member-major and without autodiff. Discrete uses the EXACT action expectation
    /// (self-contained); continuous samples a DETACHED next action internally (via
    /// [`objectives::sac_c_sample`]) then delegates.
    fn critic_loss(input: SacCriticInput<'_, Self>) -> (Tensor<1>, Vec<Tensor<1>>)
    where
        Self: Sized;
    /// The SAC actor loss plus the pre-step `E[logπ] = -H` host scalar (the analytic α gradient).
    /// Discrete: exact expectation; continuous: a reparameterised [`objectives::sac_c_sample`].
    /// Delegates to the `sac_*_actor_loss` free functions.
    fn actor_loss(
        q: &Self::Critic,
        actor: &Self::Actor,
        cfg: &Self::Cfg,
        s: Tensor<2>,
        alpha: f32,
        device: &Device,
    ) -> crate::Result<SacActorLoss<f32>>;
    /// Polyak (EMA) soft update of the target critic toward `live`; `retention` is the target
    /// keep-fraction (`1 - tau`, matching the per-space `soft_update` call).
    fn soft_update(target: Self::Critic, live: &Self::Critic, retention: f32) -> Self::Critic;
}

/// The complete replay minibatch and learner state required by a SAC critic update.
pub(crate) struct SacCriticInput<'a, S: SacSpace> {
    pub(crate) q: &'a S::Critic,
    pub(crate) q_target: &'a S::Critic,
    pub(crate) actor: &'a S::Actor,
    pub(crate) cfg: &'a S::Cfg,
    pub(crate) observations: Tensor<2>,
    pub(crate) actions: S::ActBatch,
    pub(crate) rewards: Tensor<1>,
    pub(crate) next_observations: Tensor<2>,
    pub(crate) done: Tensor<1>,
    pub(crate) alpha: f32,
    pub(crate) gamma: f32,
    pub(crate) device: &'a Device,
}

impl SacSpace for Discrete {
    type Actor = PolicyNet;
    type Critic = QEnsemble;
    type PolicyRow = Vec<f32>;

    fn build_actor(cfg: &DiscreteCfg, device: &Device) -> PolicyNet {
        PolicyNet::new(cfg.obs_dim, cfg.hidden, cfg.n_actions, device)
    }

    fn build_critic(cfg: &DiscreteCfg, device: &Device) -> QEnsemble {
        // A 2-member Q(s) ensemble over `n_actions` outputs.
        QEnsemble::new(2, cfg.obs_dim, cfg.hidden, cfg.n_actions, device)
    }

    fn target_entropy(cfg: &DiscreteCfg, override_: Option<f32>) -> f32 {
        // A fraction of the maximum (uniform) entropy `ln|A|`.
        override_.unwrap_or_else(|| 0.98 * (cfg.n_actions as f32).ln())
    }

    fn warmup_action(cfg: &DiscreteCfg, rng: &mut StdRng) -> usize {
        rng.random_range(0..cfg.n_actions)
    }

    fn policy_row(
        actor: &PolicyNet,
        cfg: &DiscreteCfg,
        obs: &[f32],
        device: &Device,
    ) -> crate::Result<Vec<f32>> {
        // The host action probabilities.
        // Network and input without autodiff, so acting registers no graph step.
        let probs = objectives::policy_probs(&actor.valid(), obs, cfg.obs_dim, device)?;
        validation::validate_policy_values(&probs, "SAC")?;
        Ok(probs)
    }

    fn sample_policy_row(_cfg: &DiscreteCfg, probs: &Vec<f32>, rng: &mut StdRng) -> usize {
        // A categorical sample of the host action probabilities.
        distributions::sample_categorical(probs, rng)
    }

    fn greedy_action(
        actor: &PolicyNet,
        cfg: &DiscreteCfg,
        obs: &[f32],
        device: &Device,
    ) -> crate::Result<usize> {
        // The argmax of the host action probabilities.
        let probs = objectives::policy_probs(&actor.valid(), obs, cfg.obs_dim, device)?;
        validation::validate_policy_values(&probs, "SAC")?;
        Ok(distributions::argmax(&probs))
    }

    fn store_action(action: &usize) -> Vec<f32> {
        vec![*action as f32]
    }

    fn replay_act(
        act: Vec<f32>,
        batch: usize,
        _cfg: &DiscreteCfg,
        device: &Device,
    ) -> Tensor<2, Int> {
        // The stored f32 action column re-cast to `i32` indices, `[b, 1]`.
        let a_idx: Vec<i32> = act.iter().map(|x| *x as i32).collect();
        Tensor::<1, Int>::from_ints(a_idx.as_slice(), device).reshape([batch, 1])
    }

    fn critic_loss(input: SacCriticInput<'_, Self>) -> (Tensor<1>, Vec<Tensor<1>>) {
        let SacCriticInput {
            q,
            q_target,
            actor,
            observations,
            actions,
            rewards,
            next_observations,
            done,
            alpha,
            gamma,
            ..
        } = input;
        objectives::sac_discrete_critic_loss_with_values(
            q,
            q_target,
            actor,
            DiscreteSacCriticInputs {
                observations,
                actions,
                rewards,
                next_observations,
                done,
                alpha,
                gamma,
            },
        )
    }

    fn actor_loss(
        q: &QEnsemble,
        actor: &PolicyNet,
        _cfg: &DiscreteCfg,
        s: Tensor<2>,
        alpha: f32,
        _device: &Device,
    ) -> crate::Result<SacActorLoss<f32>> {
        objectives::sac_discrete_actor_loss(q, actor, s, alpha)
    }

    fn soft_update(target: QEnsemble, live: &QEnsemble, retention: f32) -> QEnsemble {
        target.soft_update(live, retention)
    }
}

/// Continuous SAC's admitted policy row: the per-dim Gaussian mean and standard deviation before
/// the tanh squash.
pub(crate) struct TanhGaussianRow {
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl SacSpace for Continuous {
    type Actor = TanhGaussianPolicy;
    type Critic = QSAEnsemble;
    type PolicyRow = TanhGaussianRow;

    fn build_actor(cfg: &ContinuousCfg, device: &Device) -> TanhGaussianPolicy {
        TanhGaussianPolicy::new(cfg.obs_dim, cfg.act_dim, cfg.hidden, device)
    }

    fn build_critic(cfg: &ContinuousCfg, device: &Device) -> QSAEnsemble {
        // A 2-member Q(s, a) ensemble.
        QSAEnsemble::new(2, cfg.obs_dim, cfg.act_dim, cfg.hidden, device)
    }

    fn target_entropy(cfg: &ContinuousCfg, override_: Option<f32>) -> f32 {
        // The SAC heuristic `-act_dim`.
        override_.unwrap_or(-(cfg.act_dim as f32))
    }

    fn warmup_action(cfg: &ContinuousCfg, rng: &mut StdRng) -> Vec<f32> {
        (0..cfg.act_dim)
            .map(|k| rng.random_range(cfg.action_low[k]..=cfg.action_high[k]))
            .collect()
    }

    fn policy_row(
        actor: &TanhGaussianPolicy,
        cfg: &ContinuousCfg,
        obs: &[f32],
        device: &Device,
    ) -> crate::Result<TanhGaussianRow> {
        // SAC's host-side Gaussian parameters for a stochastic action.
        // Network and input without autodiff, so acting registers no graph step.
        let device = backend::inference_device(device);
        let input =
            Tensor::<2>::from_data(TensorData::new(obs.to_vec(), [1, cfg.obs_dim]), &device);
        let GaussianParameters { mean, log_std } = actor.valid().forward(input);
        // Mean then std, read in one transfer.
        let mut mean = backend::host_vec::<f32, _, _>(
            Tensor::cat(vec![mean, log_std.exp()], 0),
            "mean and std",
        )?;
        let std = mean.split_off(cfg.act_dim);
        validation::validate_policy_values(&mean, "SAC")?;
        validation::validate_policy_values(&std, "SAC")?;
        Ok(TanhGaussianRow { mean, std })
    }

    fn sample_policy_row(cfg: &ContinuousCfg, row: &TanhGaussianRow, rng: &mut StdRng) -> Vec<f32> {
        // SAC's stochastic action: host-side per-dim tanh-Gaussian sample, box-clipped.
        // The env-major, dim-in-order RNG draw is preserved so the collection stream is
        // byte-identical.
        let TanhGaussianRow { mean, std } = row;
        let raw: Vec<f32> = (0..cfg.act_dim)
            .map(|k| {
                let eps: f32 = <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng);
                let pre = mean[k] + std[k] * eps;
                let mid = 0.5 * (cfg.action_low[k] + cfg.action_high[k]);
                let half = 0.5 * (cfg.action_high[k] - cfg.action_low[k]);
                mid + half * pre.tanh()
            })
            .collect();
        raw.iter()
            .enumerate()
            .map(|(k, a)| a.clamp(cfg.action_low[k], cfg.action_high[k]))
            .collect()
    }

    fn greedy_action(
        actor: &TanhGaussianPolicy,
        cfg: &ContinuousCfg,
        obs: &[f32],
        device: &Device,
    ) -> crate::Result<Vec<f32>> {
        // The deterministic (tanh-squashed) mean, box-clipped.
        // Network and input without autodiff, so acting registers no graph step.
        let device = backend::inference_device(device);
        let input =
            Tensor::<2>::from_data(TensorData::new(obs.to_vec(), [1, cfg.obs_dim]), &device);
        let GaussianParameters { mean, .. } = actor.valid().forward(input);
        let ContinuousLossMeta {
            midpoint: mid,
            half_range: half,
        } = &cfg.loss_meta;
        let action = mid.clone().inner() + half.clone().inner().mul(activation::tanh(mean));
        let action = backend::host_vec::<f32, _, _>(action, "action")?;
        validation::validate_policy_values(&action, "SAC")?;
        Ok(action
            .iter()
            .enumerate()
            .map(|(k, a)| a.clamp(cfg.action_low[k], cfg.action_high[k]))
            .collect())
    }

    fn store_action(action: &Vec<f32>) -> Vec<f32> {
        action.clone()
    }

    fn replay_act(act: Vec<f32>, batch: usize, cfg: &ContinuousCfg, device: &Device) -> Tensor<2> {
        // The stored f32 action column as `[b, act_dim]`.
        Tensor::<2>::from_data(TensorData::new(act, [batch, cfg.act_dim]), device)
    }

    fn critic_loss(input: SacCriticInput<'_, Self>) -> (Tensor<1>, Vec<Tensor<1>>) {
        let SacCriticInput {
            q,
            q_target,
            actor,
            cfg,
            observations,
            actions,
            rewards,
            next_observations,
            done,
            alpha,
            gamma,
            device,
        } = input;
        // A DETACHED next-state policy sample feeds the free fn (the sample is drawn here so the
        // target carries no gradient).
        let ContinuousLossMeta {
            midpoint: mid,
            half_range: half,
        } = &cfg.loss_meta;
        let ContinuousSacSample {
            action: a2,
            normalized_log_prob: logp2,
        } = objectives::sac_c_sample(
            actor,
            next_observations.clone(),
            mid,
            half,
            cfg.act_dim,
            device,
        );
        let (a2, logp2) = (a2.detach(), logp2.detach());
        objectives::sac_continuous_critic_loss_with_values(
            q,
            q_target,
            ContinuousSacCriticInputs {
                observations,
                actions,
                rewards,
                next_observations,
                done,
                next_actions: a2,
                normalized_logp_next: logp2,
                alpha,
                gamma,
            },
        )
    }

    fn actor_loss(
        q: &QSAEnsemble,
        actor: &TanhGaussianPolicy,
        cfg: &ContinuousCfg,
        s: Tensor<2>,
        alpha: f32,
        device: &Device,
    ) -> crate::Result<SacActorLoss<f32>> {
        // A reparameterised sample (gradient flows), with the pre-step mean log-prob read off a
        // detached copy for the α update.
        let ContinuousLossMeta {
            midpoint: mid,
            half_range: half,
        } = &cfg.loss_meta;
        let ContinuousSacSample {
            action: a_pi,
            normalized_log_prob: logp_pi,
        } = objectives::sac_c_sample(actor, s.clone(), mid, half, cfg.act_dim, device);
        let mean_logp = backend::host_vec::<f32, _, _>(logp_pi.clone().detach().mean(), "logp")?[0];
        let loss = objectives::sac_continuous_actor_loss(q, s, a_pi, logp_pi, alpha);
        Ok(SacActorLoss {
            loss,
            mean_log_prob: mean_logp,
        })
    }

    fn soft_update(target: QSAEnsemble, live: &QSAEnsemble, retention: f32) -> QSAEnsemble {
        target.soft_update(live, retention)
    }
}

#[cfg(test)]
mod tests;
