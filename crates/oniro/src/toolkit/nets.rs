//! Reusable network building blocks: a two-layer MLP, a hand-built GRU cell,
//! the policy / actor / critic heads used by the agents, and shared model-free/model-based
//! building blocks ([`LatentModel`], [`QEnsemble`], [`QSAEnsemble`], `GaussianPolicy`,
//! [`TanhGaussianPolicy`], [`adam_config`]). Algorithm families depend on these neutral types;
//! the toolkit never imports a family module.

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::AdamConfig;
use burn::tensor::{Device, Tensor, activation};

// Re-export the producer modules directly: a wrapper field would change checkpoint paths.
pub use world_model::unstable::{ConvEncoder, GruCell, LatentEncoder, Mlp};

/// Polyak (EMA) update of each target member toward its live counterpart.
#[must_use]
fn soft_update_members(targets: Vec<Mlp>, live: &[Mlp], tau: f32) -> Vec<Mlp> {
    assert_eq!(targets.len(), live.len(), "ensemble sizes differ");
    targets
        .into_iter()
        .zip(live)
        .map(|(target, live)| {
            target
                .soft_update(live, tau)
                .expect("matching target and live MLPs with tau in [0, 1]")
        })
        .collect()
}

/// A per-action Q-ensemble (`z -> [n_actions]` value heads). Shared by discrete SAC and TD-MPC2;
/// the ensemble minimum curbs value over-estimation (clipped double-Q).
#[derive(Module, Debug)]
pub struct QEnsemble {
    members: Vec<Mlp>,
}

impl QEnsemble {
    #[must_use]
    /// # Panics
    ///
    /// Panics if network dimensions or parameter sizes are not representable.
    pub fn new(
        num: usize,
        latent: usize,
        hidden: usize,
        n_actions: usize,
        device: &Device,
    ) -> Self {
        Self {
            members: (0..num)
                .map(|_| {
                    Mlp::try_new_compat(latent, hidden, n_actions, device)
                        .expect("validated network dimensions")
                })
                .collect(),
        }
    }

    /// Per-member action values for a latent batch: `z:[batch, latent] ->
    /// num × [batch, n_actions]`.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "Burn module `forward` methods take their input tensor by value by convention"
    )]
    #[must_use]
    pub fn forward_all(&self, z: Tensor<2>) -> Vec<Tensor<2>> {
        self.members.iter().map(|m| m.forward(z.clone())).collect()
    }

    /// Polyak (EMA) update of this (target) ensemble toward `live`, member-wise.
    ///
    /// # Panics
    ///
    /// Panics if the ensembles differ in size, or if the producer rejects tau,
    /// layer shapes, devices or autodiff modes.
    #[must_use]
    pub fn soft_update(self, live: &Self, tau: f32) -> Self {
        Self {
            members: soft_update_members(self.members, &live.members, tau),
        }
    }
}

/// Element-wise minimum over an ensemble's per-member `[rows, outputs]` tensors.
///
/// The min is over all members. TD-MPC2's tuned default has two; larger ensembles therefore become
/// progressively more pessimistic rather than sampling a canonical random two-member subset.
#[must_use]
pub(crate) fn ensemble_min(members: &[Tensor<2>]) -> Tensor<2> {
    members
        .iter()
        .cloned()
        .reduce(Tensor::min_pair)
        .expect("ensemble is non-empty")
}

/// Discrete policy network: observations/states -> action logits.
#[derive(Module, Debug)]
pub struct PolicyNet {
    fc1: Linear,
    fc2: Linear,
}

impl PolicyNet {
    pub fn new(d_in: usize, hidden: usize, n_actions: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(d_in, hidden).init(device),
            fc2: LinearConfig::new(hidden, n_actions).init(device),
        }
    }

    /// `[batch, d_in] -> [batch, n_actions]` logits.
    #[must_use]
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        self.fc2.forward(activation::relu(self.fc1.forward(x)))
    }
}

/// Policy network over the latent state `cat(h, z)` -> action logits.
#[derive(Module, Debug)]
pub struct Actor {
    net: Mlp,
}

impl Actor {
    /// # Panics
    ///
    /// Panics if network dimensions or parameter sizes are not representable.
    pub fn new(state_dim: usize, hidden: usize, n_actions: usize, device: &Device) -> Self {
        Self {
            net: Mlp::try_new_compat(state_dim, hidden, n_actions, device)
                .expect("validated network dimensions"),
        }
    }
    #[must_use]
    pub fn logits(&self, state: Tensor<2>) -> Tensor<2> {
        self.net.forward(state)
    }
}

/// Value network over the latent state. `n_outputs` is `1` for a scalar value head
/// (regression) or the bin count for a DreamerV3 two-hot categorical head, in which
/// case [`Critic::raw`] returns per-bin logits.
#[derive(Module, Debug)]
pub struct Critic {
    net: Mlp,
}

impl Critic {
    /// # Panics
    ///
    /// Panics if network dimensions or parameter sizes are not representable.
    pub fn new(state_dim: usize, hidden: usize, n_outputs: usize, device: &Device) -> Self {
        Self {
            net: Mlp::try_new_compat(state_dim, hidden, n_outputs, device)
                .expect("validated network dimensions"),
        }
    }
    /// Head outputs: `[batch, 1]` scalar value, or `[batch, bins]` logits (two-hot).
    #[must_use]
    pub fn raw(&self, state: Tensor<2>) -> Tensor<2> {
        self.net.forward(state)
    }

    /// Polyak (EMA) update of this (target) critic toward `live`:
    /// `self <- τ·self + (1-τ)·live`, detached. `τ == 0` copies `live` exactly.
    ///
    /// # Panics
    ///
    /// Panics if tau is outside `[0, 1]` or the networks have incompatible shapes or devices.
    pub fn soft_update(self, live: &Self, tau: f32) -> Self {
        Self {
            net: self
                .net
                .soft_update(&live.net, tau)
                .expect("matching critic MLPs with tau in [0, 1]"),
        }
    }
}

/// The TD-MPC2 latent world model: encoder + latent dynamics + reward + continuation
/// heads, all sharing a tanh-bounded latent space (bounding keeps multi-step rollouts
/// numerically stable).
#[derive(Module, Debug)]
pub struct LatentModel {
    encoder: LatentEncoder,
    dynamics: Mlp,
    reward: Mlp,
    cont: Mlp,
}

/// One latent step through all three heads, from [`LatentModel::predict`].
pub(crate) struct LatentStep {
    /// `z'`, tanh-bounded.
    pub(crate) next: Tensor<2>,
    /// `[batch, 1]` reward.
    pub(crate) reward: Tensor<2>,
    /// `[batch, 1]` continuation logit.
    pub(crate) cont_logit: Tensor<2>,
}

/// Channel-first dimensions of a stacked pixel observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct PixelShape {
    /// Number of stacked image channels.
    pub channels: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Image width in pixels.
    pub width: usize,
}

impl PixelShape {
    /// Build a shape from its channel count, height, and width.
    #[must_use]
    pub const fn new(channels: usize, height: usize, width: usize) -> Self {
        Self {
            channels,
            height,
            width,
        }
    }
}

impl LatentModel {
    /// A `pixel` shape builds a convolutional encoder over a
    /// stacked image observation (`channels*height*width == obs_dim`); `None` builds an
    /// MLP encoder over a flat vector observation.
    #[must_use]
    /// # Panics
    ///
    /// Panics if network dimensions or parameter sizes are not representable.
    pub fn new(
        obs_dim: usize,
        n_actions: usize,
        latent: usize,
        hidden: usize,
        device: &Device,
        pixel: Option<PixelShape>,
    ) -> Self {
        let encoder = match pixel {
            None => LatentEncoder::Vector(
                Mlp::try_new_compat(obs_dim, hidden, latent, device)
                    .expect("validated network dimensions"),
            ),
            Some(PixelShape {
                channels,
                height,
                width,
            }) => LatentEncoder::Pixel(
                ConvEncoder::try_new_compat(channels, height, width, latent, device)
                    .expect("validated network dimensions"),
            ),
        };
        Self {
            encoder,
            dynamics: Mlp::try_new_compat(latent + n_actions, hidden, latent, device)
                .expect("validated network dimensions"),
            reward: Mlp::try_new_compat(latent + n_actions, hidden, 1, device)
                .expect("validated network dimensions"),
            cont: Mlp::try_new_compat(latent + n_actions, hidden, 1, device)
                .expect("validated network dimensions"),
        }
    }

    /// `obs:[batch, obs_dim] -> z:[batch, latent]` (tanh-bounded). For the pixel
    /// encoder, the supplied `pixel` shape reshapes the flat obs.
    ///
    /// # Panics
    ///
    /// Panics if the encoder is the pixel encoder and `pixel` is `None`.
    #[must_use]
    pub fn encode(&self, obs: Tensor<2>, pixel: Option<PixelShape>) -> Tensor<2> {
        let z = match &self.encoder {
            LatentEncoder::Vector(mlp) => mlp.forward(obs),
            LatentEncoder::Pixel(conv) => {
                let [b, _] = obs.dims();
                let PixelShape {
                    channels,
                    height,
                    width,
                } = pixel.expect("pixel encoder needs the image shape");
                conv.forward(obs.reshape([b, channels, height, width]))
            }
            // The mixed encoder carries its own layout offsets — the
            // out-of-band `pixel` shape hint is not consulted.
            LatentEncoder::Mixed(mixed) => mixed.forward(obs),
        };
        activation::tanh(z)
    }

    /// Latent transition `(z, one-hot a) -> z'` (tanh-bounded).
    #[must_use]
    pub fn step(&self, z: Tensor<2>, action_onehot: Tensor<2>) -> Tensor<2> {
        activation::tanh(
            self.dynamics
                .forward(Tensor::cat(vec![z, action_onehot], 1)),
        )
    }

    /// Predicted reward `(z, one-hot a) -> [batch, 1]`.
    #[must_use]
    pub fn predict_reward(&self, z: Tensor<2>, action_onehot: Tensor<2>) -> Tensor<2> {
        self.reward.forward(Tensor::cat(vec![z, action_onehot], 1))
    }

    /// Continuation LOGIT `(z, one-hot a) -> [batch, 1]` (sigmoid → P(not terminal)).
    #[must_use]
    pub fn cont_logit(&self, z: Tensor<2>, action_onehot: Tensor<2>) -> Tensor<2> {
        self.cont.forward(Tensor::cat(vec![z, action_onehot], 1))
    }

    /// One `(z, a)` step through the dynamics, reward and continuation heads, in that order.
    ///
    /// Each head takes its own `[z, a]` concatenation, as in [`Self::step`],
    /// [`Self::predict_reward`] and [`Self::cont_logit`], so gradients accumulate in the same
    /// order as the per-head calls.
    #[must_use]
    pub(crate) fn predict(&self, z: Tensor<2>, action: Tensor<2>) -> LatentStep {
        LatentStep {
            next: self.step(z.clone(), action.clone()),
            reward: self.predict_reward(z.clone(), action.clone()),
            cont_logit: self.cont_logit(z, action),
        }
    }
}

/// Build the Adam optimiser config, applying optional per-parameter gradient L2-norm clipping.
/// Shared by fresh construction and resume so the clip setting stays consistent.
#[must_use]
pub(crate) fn adam_config(grad_clip: Option<f32>) -> AdamConfig {
    AdamConfig::new().with_grad_clipping(grad_clip.map(GradientClippingConfig::Norm))
}

/// Parameters of a diagonal Gaussian policy before the action transform.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GaussianParameters {
    /// Unsquashed mean, shaped `[batch, act_dim]`.
    pub mean: Tensor<2>,
    /// Clamped log standard deviation, shaped `[batch, act_dim]`.
    pub log_std: Tensor<2>,
}

/// Unsquashed Gaussian policy used by continuous REINFORCE and PPO. The mean is squashed by the
/// caller into the environment action box; `log_std` is clamped to `[-2, 2]`.
#[derive(Module, Debug)]
pub struct GaussianPolicy {
    net: Mlp,
    act_dim: usize,
}

impl GaussianPolicy {
    #[must_use]
    /// # Panics
    ///
    /// Panics if network dimensions or parameter sizes are not representable.
    pub fn new(obs_dim: usize, act_dim: usize, hidden: usize, device: &Device) -> Self {
        Self {
            net: Mlp::try_new_compat(obs_dim, hidden, 2 * act_dim, device)
                .expect("validated network dimensions"),
            act_dim,
        }
    }

    /// Compute the Gaussian parameters for a batch of observations.
    #[must_use]
    pub fn forward(&self, obs: Tensor<2>) -> GaussianParameters {
        let out = self.net.forward(obs);
        let mean = out.clone().narrow(1, 0, self.act_dim);
        let log_std = out.narrow(1, self.act_dim, self.act_dim).clamp(-2.0, 2.0);
        GaussianParameters { mean, log_std }
    }
}

/// Q(z, a) ensemble: each member is a scalar head over `cat(z, a)`. The
/// ensemble minimum curbs value over-estimation (clipped double-Q), exactly as
/// in the discrete agent — only the head shape differs.
#[derive(Module, Debug)]
pub struct QSAEnsemble {
    members: Vec<Mlp>,
}

impl QSAEnsemble {
    #[must_use]
    /// # Panics
    ///
    /// Panics if network dimensions or parameter sizes are not representable.
    pub fn new(num: usize, latent: usize, act_dim: usize, hidden: usize, device: &Device) -> Self {
        Self {
            members: (0..num)
                .map(|_| {
                    Mlp::try_new_compat(latent + act_dim, hidden, 1, device)
                        .expect("validated network dimensions")
                })
                .collect(),
        }
    }

    /// Per-member values: `(z:[b, latent], a:[b, act_dim]) -> num × [b, 1]`.
    #[must_use]
    pub fn forward_all(&self, z: Tensor<2>, a: Tensor<2>) -> Vec<Tensor<2>> {
        let za = Tensor::cat(vec![z, a], 1);
        self.members.iter().map(|m| m.forward(za.clone())).collect()
    }

    /// Polyak (EMA) update of this (target) ensemble toward `live`, member-wise.
    ///
    /// # Panics
    ///
    /// Panics if the ensembles differ in size, or if the producer rejects tau,
    /// layer shapes, devices or autodiff modes.
    #[must_use]
    pub fn soft_update(self, live: &Self, tau: f32) -> Self {
        Self {
            members: soft_update_members(self.members, &live.members, tau),
        }
    }
}

/// Tanh-Gaussian policy prior: `z -> (mean, log_std)` with `log_std` clamped to
/// `[-5, 2]` (the SAC convention), squashed by `tanh` and affinely mapped into
/// the env's action box.
#[derive(Module, Debug)]
pub struct TanhGaussianPolicy {
    net: Mlp,
    act_dim: usize,
}

impl TanhGaussianPolicy {
    #[must_use]
    /// # Panics
    ///
    /// Panics if network dimensions or parameter sizes are not representable.
    pub fn new(latent: usize, act_dim: usize, hidden: usize, device: &Device) -> Self {
        Self {
            net: Mlp::try_new_compat(latent, hidden, 2 * act_dim, device)
                .expect("validated network dimensions"),
            act_dim,
        }
    }

    /// Compute the Gaussian parameters for a batch of latent states.
    #[must_use]
    pub fn forward(&self, z: Tensor<2>) -> GaussianParameters {
        let out = self.net.forward(z);
        let mean = out.clone().narrow(1, 0, self.act_dim);
        let log_std = out.narrow(1, self.act_dim, self.act_dim).clamp(-5.0, 2.0);
        GaussianParameters { mean, log_std }
    }
}

/// The full set of optimised TD-MPC2 parameters (latent model + Q-ensemble), trained under ONE
/// optimiser from the combined multi-term loss.
///
/// The EMA target Q-ensemble is held separately (it is not optimised).
#[derive(Module, Debug)]
#[non_exhaustive]
pub struct TdMpc2Nets {
    /// Trainable latent dynamics and reward model, optimized with the Q-ensemble.
    pub model: LatentModel,
    /// Trainable per-action Q-ensemble; the EMA target copy is stored separately.
    pub q: QEnsemble,
}

/// The jointly-optimised continuous TD-MPC2 parameters (latent model + Q
/// ensemble). The policy trains under its own optimiser and the EMA target Q is
/// held separately (not optimised) — the paper's layout.
#[derive(Module, Debug)]
#[non_exhaustive]
pub struct ContinuousNets {
    /// Trainable latent dynamics and reward model, optimized with the Q-ensemble.
    pub model: LatentModel,
    /// Trainable state-action Q-ensemble; its EMA target copy is stored separately.
    pub q: QSAEnsemble,
}

#[cfg(test)]
mod tests;
