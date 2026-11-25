//! DreamerV3-style recurrent state-space model (RSSM).
//!
//! The GRU state `h` predicts the grouped categorical latent `z`. The posterior also uses the
//! encoded observation. The decoder reads `[h,z]`. Reward and continuation depend on `[h,z,a]`.
//! Training uses teacher-forced reconstruction, KL(posterior‖prior) and latent overshooting.
//!
//! All RSSM recursions start with `h_0 = 0`: [`run_sequence`], its async twin, the
//! [`model_horizon_error`] diagnostic, `Dreamer::act`/`act_batch`, replay-prefix recovery, and
//! GPU-resident collection read the first posterior at zero, then advance
//! `h_{t+1} = GRU(z_t, a_t; h_t)`. Imagination still starts from its recovered mid-episode state
//! at depth `min(t, imag_root_prefix)`; replay the prefix from episode start instead of rooting
//! that row at zero. Resident collectors use `h.mul(keep)` to reset to zero.

use burn::module::Module;
use burn::tensor::{Device, Tensor};
use rand::RngExt;
use rand::rngs::StdRng;

use crate::toolkit::backend;
use crate::toolkit::nets::{ConvEncoder, GruCell, LatentEncoder, Mlp, PixelShape};
use world_model::unstable::{self, Twohot};

/// CartPole integration step (`tau`) — used ONLY by the CartPole-layout-specific
/// velocity-extrapolation diagnostic [`baseline_curves`].
const DT: f32 = 0.02;

#[derive(Clone, Debug)]
pub struct RssmConfig {
    pub hidden: usize,
    pub groups: usize,
    pub classes: usize,
    pub feature: usize,
    /// Free-bits floor applied to the KL SUMMED over groups (a single budget for
    /// the whole latent, as in DreamerV3 — not per group).
    pub free_bits: f64,
    pub kl_balance: f64,
    pub kl_scale: f64,
    /// Observation / action dimensionality. These are ENV-derived runtime shapes
    /// (set from the env spec by the trainer, not hand-tuned); the defaults match
    /// CartPole (4 / 2) so `..RssmConfig::default()` stays convenient.
    pub obs_dim: usize,
    pub n_actions: usize,
    /// `Some(shape)` uses a Conv2d encoder over a flat stacked-image observation
    /// (`obs_dim == channels * height * width`); `None` (the default) uses the MLP vector
    /// encoder. The decoder still reconstructs the flat `obs_dim` either way.
    pub pixel: Option<PixelShape>,

    // --- DreamerV3 options, off by default ----------------------------------------
    /// Unimix: mix this fraction of a uniform categorical into the latent's softmax
    /// (`(1-u)·softmax + u/classes`), à la DreamerV3, to keep the prior from collapsing.
    /// `0.0` (default) keeps the plain softmax.
    pub unimix: f32,
    /// Reward head: `0` (default) or `1` selects scalar-MSE reward prediction; `>= 2` selects a
    /// DreamerV3 symlog two-hot categorical reward head with this many bins.
    pub reward_bins: usize,
    /// Symlog-space half-range for the two-hot reward bins (ignored for the scalar head).
    pub reward_symlog_range: f32,
}

impl Default for RssmConfig {
    fn default() -> Self {
        Self {
            hidden: 128,
            groups: 8,
            classes: 8,
            feature: 128,
            free_bits: 0.1,
            kl_balance: 0.8,
            kl_scale: 0.2,
            obs_dim: 4,
            n_actions: 2,
            pixel: None,
            unimix: 0.0,
            reward_bins: 0,
            reward_symlog_range: 6.0,
        }
    }
}

impl RssmConfig {
    /// Translate the sequence configuration without changing Oniro's public config.
    #[must_use]
    fn sequence_config(&self) -> unstable::DynamicsConfig {
        let mut out = unstable::DynamicsConfig::default();
        out.hidden = self.hidden;
        out.groups = self.groups;
        out.classes = self.classes;
        out.feature = self.feature;
        out.free_bits = self.free_bits;
        out.kl_balance = self.kl_balance;
        out.kl_scale = self.kl_scale;
        out.obs_dim = self.obs_dim;
        out.n_actions = self.n_actions;
        out.pixel = self
            .pixel
            .map(|shape| (shape.channels, shape.height, shape.width));
        out.unimix = self.unimix;
        out.reward_bins = self.reward_bins;
        out.reward_symlog_range = self.reward_symlog_range;
        out
    }

    #[must_use]
    pub const fn latent_dim(&self) -> usize {
        self.groups * self.classes
    }

    /// Reward-head output width: `1` for the scalar-MSE head (`reward_bins` 0 or 1), or
    /// `reward_bins` for the DreamerV3 symlog two-hot categorical head.
    #[must_use]
    pub const fn reward_out_dim(&self) -> usize {
        if self.reward_bins >= 2 {
            self.reward_bins
        } else {
            1
        }
    }

    /// The symlog two-hot reward codec when the categorical head is enabled
    /// (`reward_bins >= 2`), else `None` (the scalar head). Cheap + deterministic +
    /// host-side, so each call site builds it once per call, outside its timestep loop,
    /// rather than storing it in the `#[derive(Module)]` [`Rssm`]. Consumed by the
    /// CONTINUOUS Dreamer training loss ([`run_sequence`]) and imagination decode; the
    /// discrete path keeps the scalar head.
    #[must_use]
    pub fn reward_twohot(&self) -> Option<Twohot> {
        (self.reward_bins >= 2).then(|| Twohot::new(self.reward_bins, self.reward_symlog_range))
    }

    /// Applicability check for the symlog two-hot reward head. `reward_bins`
    /// became TOML-reachable with the rest of the DreamerV3 recipe, but exactly ONE trainer can
    /// decode a `[batch, bins]` reward head: the CPU CONTINUOUS Dreamer
    /// (`world_model::continuous`, which builds the codec in both its imagination branches). Every
    /// other Dreamer entry point — the discrete CPU imagination, both GPU-resident imaginations
    /// (they reuse the discrete/continuous CPU loss bodies but pass `reward_bins` through their own
    /// `..default()`-shaped resident config), and the browser async world-model recursion — reads
    /// the head as a scalar column. Feeding those a wide head does NOT fail loudly on its own: the
    /// bulk `sync_columns` split would silently reinterpret `horizon × bins` rows as horizon rows
    /// and train on garbage λ-returns. So the unsupported combinations are refused here, by name,
    /// before any allocation or device work — the same fail-closed ingress rule the rest of the
    /// config surface follows. `context` names the refusing trainer.
    pub(crate) fn require_scalar_reward_head(&self, context: &str) -> crate::Result<()> {
        if self.reward_bins < 2 {
            return Ok(());
        }
        Err(crate::OniroError::InvalidConfig(format!(
            "{context}: world_model.rssm.reward_bins = {} selects the DreamerV3 symlog two-hot \
             reward head, which only the CPU continuous Dreamer decodes; this trainer reads the \
             reward head as a scalar. Set world_model.rssm.reward_bins to 0 or 1, or run the \
             continuous Dreamer on the CPU tier.",
            self.reward_bins
        )))
    }
}

/// Recurrent state-space world model (deterministic GRU state + grouped
/// categorical stochastic latent).
#[derive(Module, Debug)]
#[non_exhaustive]
pub struct Rssm {
    pub encoder: LatentEncoder,
    pub gru: GruCell,
    pub prior: Mlp,
    pub posterior: Mlp,
    pub decoder: Mlp,
    /// Predicts reward from the current latent state and the action leaving it: `[h, z, a]`.
    pub reward: Mlp,
    /// Predicts P(continue) = sigmoid(logit) from `[h, z, a]` — the
    /// action-conditioned termination signal that carries CartPole's control reward.
    pub continue_head: Mlp,
}

impl Rssm {
    /// Share the existing parameters and `ParamId`s; never initialize a second model.
    #[must_use]
    fn sequence_model(&self) -> unstable::Dynamics {
        unstable::Dynamics {
            encoder: self.encoder.clone(),
            gru: self.gru.clone(),
            prior: self.prior.clone(),
            posterior: self.posterior.clone(),
            decoder: self.decoder.clone(),
            reward: self.reward.clone(),
            continue_head: self.continue_head.clone(),
        }
    }

    pub fn new(config: &RssmConfig, device: &Device) -> Self {
        let latent = config.latent_dim();
        let h = config.hidden;
        Self {
            encoder: match config.pixel {
                Some(shape) => LatentEncoder::Pixel(
                    ConvEncoder::try_new_compat(
                        shape.channels,
                        shape.height,
                        shape.width,
                        config.feature,
                        device,
                    )
                    .expect("validated network dimensions"),
                ),
                None => LatentEncoder::Vector(
                    Mlp::try_new_compat(config.obs_dim, config.feature, config.feature, device)
                        .expect("validated network dimensions"),
                ),
            },
            gru: GruCell::try_new_compat(latent + config.n_actions, h, device)
                .expect("validated network dimensions"),
            prior: Mlp::try_new_compat(h, h, latent, device).expect("validated network dimensions"),
            posterior: Mlp::try_new_compat(h + config.feature, h, latent, device)
                .expect("validated network dimensions"),
            decoder: Mlp::try_new_compat(h + latent, h, config.obs_dim, device)
                .expect("validated network dimensions"),
            // Reward and continuation are paired with the current replay tuple `(s_t, a_t, r_t,
            // c_t)`, so their input includes the action executed from the current latent state.
            reward: Mlp::try_new_compat(
                h + latent + config.n_actions,
                h,
                config.reward_out_dim(),
                device,
            )
            .expect("validated network dimensions"),
            continue_head: Mlp::try_new_compat(h + latent + config.n_actions, h, 1, device)
                .expect("validated network dimensions"),
        }
    }

    /// Predict the reward and continuation logit for the current replay/imagination tuple.
    /// Keeping the concatenation here makes it impossible for sequence and imagination callers to
    /// accidentally return to a state-only head input.
    #[must_use]
    pub(crate) fn reward_continue(
        &self,
        state: Tensor<2>,
        action: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let state_action = Tensor::cat(vec![state, action], 1);
        (
            self.reward.forward(state_action.clone()),
            self.continue_head.forward(state_action),
        )
    }
}

/// The five masked sequence losses `world_model`'s sequence objective returns.
pub use unstable::SeqLosses;

/// `world_model`'s view of `model` and `config`. The encoder must match the config: a pixel
/// encoder needs `config.pixel` and a vector encoder needs none.
fn sequence_parts(
    model: &Rssm,
    config: &RssmConfig,
) -> crate::Result<(unstable::Dynamics, unstable::DynamicsConfig)> {
    match (&model.encoder, config.pixel) {
        (LatentEncoder::Vector(_), None) | (LatentEncoder::Pixel(_), Some(_)) => {
            Ok((model.sequence_model(), config.sequence_config()))
        }
        _ => Err(crate::OniroError::InvalidConfig(
            "the RSSM encoder does not match its config: a pixel encoder needs `pixel` and a \
             vector encoder none"
                .to_string(),
        )),
    }
}

/// Run the RSSM over one batch of (padded) sequences through `world_model`'s sequence objective
/// and return the masked, valid-step-normalised losses. Two passes share the model params:
/// 1. **teacher-forced** (posterior every step): recon + reward + KL — learns the
///    representation and the 1-step dynamics.
/// 2. **free-running overshoot**: `overshoot_warmup` posterior steps, then roll
///    the PRIOR (soft latent) and reconstruct against truth — learns multi-step
///    open-loop prediction, closing the teacher-forcing/free-running gap.
///
/// Both passes follow the module's `h_0 = 0` start-state convention (see the module docs): the
/// first posterior is read at `h = 0` and the GRU advance that produces `h_{t+1}` sits at the END
/// of each loop body.
#[expect(
    clippy::too_many_arguments,
    reason = "Processes aligned RSSM obs, actions, rewards, continuations, and masks."
)]
pub fn run_sequence(
    model: &Rssm,
    config: &RssmConfig,
    observations: &Tensor<3>, // [batch, seq, OBS_DIM]
    actions: &Tensor<3>,      // [batch, seq, N_ACTIONS] one-hot
    rewards: &Tensor<3>,      // [batch, seq, 1]
    continues: &Tensor<3>,    // [batch, seq, 1] {0 = fall at this step, 1 = survive}
    mask: &Tensor<2>,         // [batch, seq] {0,1}
    overshoot_warmup: usize,
    rng: &mut StdRng,
    device: &Device,
) -> crate::Result<SeqLosses> {
    let (dynamics, dynamics_config) = sequence_parts(model, config)?;
    unstable::run_sequence(
        &dynamics,
        &dynamics_config,
        unstable::SequenceInputs {
            observations,
            actions,
            rewards,
            continues,
            mask,
        },
        overshoot_warmup,
        || rng.random::<f32>(),
        device,
    )
    .map_err(|error| crate::OniroError::Component(error.to_string()))
}

/// Async-readback twin of [`run_sequence`] for backends without synchronous reads, including
/// browser WebGPU: the same losses, draws and device operations, with every host read awaited.
/// Its errors carry the `UpdateWorldModel` phase.
#[cfg(feature = "wedge")]
#[expect(
    clippy::too_many_arguments,
    reason = "Processes aligned RSSM obs, actions, rewards, continuations, and masks."
)]
pub async fn run_sequence_async(
    model: &Rssm,
    config: &RssmConfig,
    observations: &Tensor<3>, // [batch, seq, OBS_DIM]
    actions: &Tensor<3>,      // [batch, seq, N_ACTIONS] one-hot
    rewards: &Tensor<3>,      // [batch, seq, 1]
    continues: &Tensor<3>,    // [batch, seq, 1] {0 = fall at this step, 1 = survive}
    mask: &Tensor<2>,         // [batch, seq] {0,1}
    overshoot_warmup: usize,
    rng: &mut StdRng,
    device: &Device,
) -> crate::Result<SeqLosses> {
    let (dynamics, dynamics_config) = sequence_parts(model, config)?;
    // Boxed: the producer's future would otherwise be inlined into every awaiting caller's.
    Box::pin(unstable::run_sequence_async(
        &dynamics,
        &dynamics_config,
        unstable::SequenceInputs {
            observations,
            actions,
            rewards,
            continues,
            mask,
        },
        overshoot_warmup,
        || rng.random::<f32>(),
        device,
    ))
    .await
    .map_err(|error| {
        crate::OniroError::Component(error.to_string())
            .at_phase(crate::TrainerPhase::UpdateWorldModel)
    })
}

/// Open-loop dynamics evaluation through `world_model`'s `model_horizon_error`: `warmup`
/// posterior steps (observing), then for each horizon `1..=horizon` two predictions, BOTH decoded
/// through the same model so they pay the same autoencoding floor:
/// - **rolled**: roll the PRIOR forward (dynamics ON), decode, score vs truth.
/// - **frozen**: hold the last warmup latent+state fixed (dynamics OFF) — the
///   model's own "predict-no-change" ablation.
///
/// `rolled < frozen` isolates exactly "did the learned dynamics help", free of
/// the autoencoding floor that a raw-obs baseline (velocity/persistence) dodges.
/// Both curves report mean squared error at each horizon; returns `(rolled, frozen)`.
///
/// Uses the module's `h_0 = 0` start-state convention, i.e. the SAME recursion
/// [`run_sequence`] trains: the diagnostic measures the model at the states the loss
/// actually fit, not one GRU application away from them.
///
/// # Errors
///
/// Returns [`crate::OniroError::InvalidConfig`] when the encoder does not match `config`, and
/// [`crate::OniroError::Component`] for a zero `warmup`, a `warmup + horizon` past the sequence
/// length, mismatched shapes, or a failed read.
pub(crate) fn model_horizon_error(
    model: &Rssm,
    config: &RssmConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    warmup: usize,
    horizon: usize,
    device: &Device,
) -> crate::Result<(Vec<f32>, Vec<f32>)> {
    let (dynamics, dynamics_config) = sequence_parts(model, config)?;
    unstable::model_horizon_error(
        &dynamics,
        &dynamics_config,
        observations,
        actions,
        warmup,
        horizon,
        device,
    )
    .map_err(|error| crate::OniroError::Component(error.to_string()))
}

/// CartPole prediction error curves for the two held-out baselines.
pub(crate) struct BaselineCurves {
    /// Error from extrapolating with constant velocity.
    pub(crate) velocity: Vec<f32>,
    /// Error from holding the last observed state fixed.
    pub(crate) persistence: Vec<f32>,
}

/// Two naive baselines on the held-out eval set, per horizon:
/// - **velocity**: integrate the current velocities forward holding them
///   constant (`x += dt·h·x_dot`, `theta += dt·h·theta_dot`) — the real "did
///   you learn the accelerations" bar.
/// - **persistence**: predict the last observed obs for every horizon.
///
/// CartPole-SPECIFIC: hard-wired to CartPole's `[x, x_dot, theta, theta_dot]`
/// 4-lane observation (positions in lanes 0/2 extrapolated by the velocities in
/// lanes 1/3) and its `tau` step `DT`. Used only by the CartPole world-model
/// diagnostic; meaningless for other observation layouts.
///
/// `warmup >= 1` is REQUIRED: both baselines extrapolate from the last OBSERVED
/// step, which does not exist when nothing has been observed.
#[expect(
    clippy::needless_range_loop,
    reason = "The loop index selects aligned timestep slices from rollout tensors."
)]
pub(crate) fn baseline_curves(
    observations: &Tensor<3>,
    warmup: usize,
    horizon: usize,
) -> crate::Result<BaselineCurves> {
    const CARTPOLE_OBS: usize = 4;
    // Enforced, not assumed: `warmup - 1` below is usize arithmetic, so `warmup == 0` underflows —
    // a subtract-overflow panic in debug, and in RELEASE a wrapped `usize::MAX` base index whose
    // flat-buffer offset wraps back INTO the buffer for every lane but the first, silently scoring
    // the baselines against a neighbouring row's bytes.
    assert!(
        warmup >= 1,
        "baseline_curves needs warmup >= 1 (both baselines extrapolate the last OBSERVED step)"
    );
    let [batch, seq_len, _] = observations.dims();
    let data = backend::host_vec::<f32, _, _>(observations.clone(), "obs")?; // row-major [batch, seq, CARTPOLE_OBS]
    let at = |b: usize, t: usize, k: usize| data[(b * seq_len + t) * CARTPOLE_OBS + k];
    let base = warmup - 1; // last observed step

    let mut velocity = vec![0.0f32; horizon];
    let mut persistence = vec![0.0f32; horizon];
    for h_idx in 0..horizon {
        let t = warmup + h_idx; // target step
        let steps_ahead = (h_idx + 1) as f32; // = t - base
        let mut vel_err = 0.0f32;
        let mut per_err = 0.0f32;
        for b in 0..batch {
            // CartPole obs = [x, x_dot, theta, theta_dot]
            let pred = [
                at(b, base, 0) + DT * steps_ahead * at(b, base, 1),
                at(b, base, 1),
                at(b, base, 2) + DT * steps_ahead * at(b, base, 3),
                at(b, base, 3),
            ];
            for k in 0..CARTPOLE_OBS {
                let truth = at(b, t, k);
                let dv = pred[k] - truth;
                vel_err += dv * dv;
                let dp = at(b, base, k) - truth;
                per_err += dp * dp;
            }
        }
        let norm = (batch * CARTPOLE_OBS) as f32;
        velocity[h_idx] = vel_err / norm;
        persistence[h_idx] = per_err / norm;
    }
    Ok(BaselineCurves {
        velocity,
        persistence,
    })
}

#[cfg(test)]
mod tests;
