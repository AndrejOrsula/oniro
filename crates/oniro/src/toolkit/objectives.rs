//! Pure, backend-generic objective and sampling primitives shared across algorithm families and
//! execution tiers. This layer owns tensor math only: no run configuration, collection, learner
//! state, checkpoint, registry, or environment policy.

use burn::tensor::{Device, Distribution, Int, Tensor, TensorData, activation};

use crate::toolkit::nets::{
    GaussianParameters, PolicyNet, QEnsemble, QSAEnsemble, TanhGaussianPolicy,
};
use crate::toolkit::{backend, distributions, nets};
use std::f32::consts;

/// `log(1 - tanh²(x))` in the stable form
/// `2·(ln2 - x - softplus(-2x))`, elementwise.
///
/// Burn 0.22's `softplus` is already stable: `log1p(e^y)` up to its threshold `y = 20`, `y`
/// itself above it, with the discarded branch's `exp` input capped so the backward pass never
/// multiplies by an infinite `e^y`. Both infinite inputs map to the limit `-∞`; NaNs remain NaN.
#[must_use]
pub(crate) fn log_one_minus_tanh_sq(pre: Tensor<2>) -> Tensor<2> {
    let softplus_y = activation::softplus(pre.clone().mul_scalar(-2.0), 1.0);
    let result = (pre.clone().neg().add_scalar(consts::LN_2) - softplus_y).mul_scalar(2.0);
    result.mask_fill(pre.is_inf(), f32::NEG_INFINITY)
}

/// An executed continuous SAC action and its normalized-coordinate log-probability.
pub(crate) struct ContinuousSacSample {
    /// Sampled action mapped into the environment action box.
    pub(crate) action: Tensor<2>,
    /// Log-probability of the normalized action, one per batch row.
    pub(crate) normalized_log_prob: Tensor<1>,
}

/// Reparameterised tanh-Gaussian sample plus normalized-coordinate log-probability. The affine
/// action-box transform changes the executed action only; it does not enter `log π_u`.
#[must_use]
pub(crate) fn sac_c_sample(
    actor: &TanhGaussianPolicy,
    obs: Tensor<2>,
    env_action_mid: &Tensor<2>,
    env_action_half: &Tensor<2>,
    act_dim: usize,
    device: &Device,
) -> ContinuousSacSample {
    let b = obs.dims()[0];
    let GaussianParameters { mean, log_std } = actor.forward(obs);
    let std = log_std.clone().exp();
    let eps = Tensor::<2>::random([b, act_dim], Distribution::Normal(0.0, 1.0), device);
    let pre_tanh = mean + std.mul(eps.clone());
    sac_c_from_pre_tanh(pre_tanh, eps, log_std, env_action_mid, env_action_half)
}

/// Deterministic tail of [`sac_c_sample`] for fixed-input numerical tests.
#[must_use]
pub(crate) fn sac_c_from_pre_tanh(
    pre_tanh: Tensor<2>,
    standardized_noise: Tensor<2>,
    log_std: Tensor<2>,
    env_action_mid: &Tensor<2>,
    env_action_half: &Tensor<2>,
) -> ContinuousSacSample {
    let b = pre_tanh.dims()[0];
    let tanh_pre = activation::tanh(pre_tanh.clone());
    let gaussian = distributions::gaussian_log_density(standardized_noise, log_std);
    let normalized_log_prob = (gaussian - log_one_minus_tanh_sq(pre_tanh).sum_dim(1)).reshape([b]);
    let action = env_action_mid.clone() + env_action_half.clone().mul(tanh_pre);
    ContinuousSacSample {
        action,
        normalized_log_prob,
    }
}

/// Discrete-SAC soft twin-Q critic objective with an exact action expectation.
pub(crate) struct DiscreteSacCriticInputs {
    pub(crate) observations: Tensor<2>,
    pub(crate) actions: Tensor<2, Int>,
    pub(crate) rewards: Tensor<1>,
    pub(crate) next_observations: Tensor<2>,
    pub(crate) done: Tensor<1>,
    pub(crate) alpha: f32,
    pub(crate) gamma: f32,
}

#[cfg_attr(
    not(feature = "wedge"),
    expect(dead_code, reason = "only the resident SAC trainers call it")
)]
#[must_use]
pub(crate) fn sac_discrete_critic_loss(
    q: &QEnsemble,
    q_target: &QEnsemble,
    actor: &PolicyNet,
    inputs: DiscreteSacCriticInputs,
) -> Tensor<1> {
    discrete_critic_loss(q, q_target, actor, inputs, None)
}

/// [`sac_discrete_critic_loss`] and every critic member's value of the replayed actions,
/// member-major and without autodiff: the values the loss computes anyway.
#[must_use]
pub(crate) fn sac_discrete_critic_loss_with_values(
    q: &QEnsemble,
    q_target: &QEnsemble,
    actor: &PolicyNet,
    inputs: DiscreteSacCriticInputs,
) -> (Tensor<1>, Vec<Tensor<1>>) {
    let mut values = Vec::new();
    let loss = discrete_critic_loss(q, q_target, actor, inputs, Some(&mut values));
    (loss, values)
}

#[expect(
    clippy::many_single_char_names,
    reason = "names follow the SAC (s, a, r, s') transition and target-`y` notation"
)]
fn discrete_critic_loss(
    q: &QEnsemble,
    q_target: &QEnsemble,
    actor: &PolicyNet,
    inputs: DiscreteSacCriticInputs,
    mut replayed: Option<&mut Vec<Tensor<1>>>,
) -> Tensor<1> {
    let DiscreteSacCriticInputs {
        observations: s,
        actions: a,
        rewards: r,
        next_observations: s2,
        done,
        alpha,
        gamma,
    } = inputs;
    let batch = r.dims()[0];
    let logp2 = activation::log_softmax(actor.forward(s2.clone()), 1).detach();
    let pi2 = logp2.clone().exp();
    let qt2 = nets::ensemble_min(&q_target.forward_all(s2));
    let soft_v2 = (pi2 * (qt2 - logp2.mul_scalar(alpha)))
        .sum_dim(1)
        .reshape([batch]);
    let one_minus_d = done.neg().add_scalar(1.0);
    let y = (r + soft_v2.mul(one_minus_d).mul_scalar(gamma)).detach();
    q.forward_all(s)
        .iter()
        .map(|qi| {
            let q_sa = qi.clone().gather(1, a.clone()).reshape([batch]);
            if let Some(values) = replayed.as_mut() {
                values.push(q_sa.clone().inner());
            }
            (q_sa - y.clone()).powf_scalar(2.0).mean()
        })
        .reduce(|acc, loss| acc + loss)
        .expect("q ensemble non-empty")
}

/// SAC actor objective and its pre-step temperature statistic, on the host or device.
pub(crate) struct SacActorLoss<MeanLogProb> {
    /// Differentiable actor loss.
    pub(crate) loss: Tensor<1>,
    /// Pre-step expectation of the policy's log-probability.
    pub(crate) mean_log_prob: MeanLogProb,
}

/// Discrete-SAC exact actor objective and its pre-step `E[log π]` temperature statistic.
pub(crate) fn sac_discrete_actor_loss(
    q: &QEnsemble,
    actor: &PolicyNet,
    s: Tensor<2>,
    alpha: f32,
) -> crate::Result<SacActorLoss<f32>> {
    let SacActorLoss {
        loss,
        mean_log_prob,
    } = sac_discrete_actor_loss_lazy(q, actor, s, alpha);
    let mean_log_prob = backend::host_vec::<f32, _, _>(mean_log_prob, "logp")?[0];
    Ok(SacActorLoss {
        loss,
        mean_log_prob,
    })
}

/// [`sac_discrete_actor_loss`] with the `E[log π]` statistic left on device as a one-element
/// tensor, so the resident trainer can await its read: a synchronous read panics on wasm.
#[must_use]
pub(crate) fn sac_discrete_actor_loss_lazy(
    q: &QEnsemble,
    actor: &PolicyNet,
    s: Tensor<2>,
    alpha: f32,
) -> SacActorLoss<Tensor<1>> {
    let logp = activation::log_softmax(actor.forward(s.clone()), 1);
    let pi = logp.clone().exp();
    let q_min = nets::ensemble_min(&q.forward_all(s)).detach();
    let actor_loss = (pi.clone() * (logp.clone().mul_scalar(alpha) - q_min))
        .sum_dim(1)
        .mean();
    let mean_logp = (pi * logp).sum_dim(1).mean().detach();
    SacActorLoss {
        loss: actor_loss,
        mean_log_prob: mean_logp,
    }
}

/// Continuous-SAC soft twin-Q critic objective.
pub(crate) struct ContinuousSacCriticInputs {
    pub(crate) observations: Tensor<2>,
    pub(crate) actions: Tensor<2>,
    pub(crate) rewards: Tensor<1>,
    pub(crate) next_observations: Tensor<2>,
    pub(crate) done: Tensor<1>,
    pub(crate) next_actions: Tensor<2>,
    pub(crate) normalized_logp_next: Tensor<1>,
    pub(crate) alpha: f32,
    pub(crate) gamma: f32,
}

#[cfg_attr(
    not(feature = "wedge"),
    expect(dead_code, reason = "only the resident SAC trainers call it")
)]
#[must_use]
pub(crate) fn sac_continuous_critic_loss(
    q: &QSAEnsemble,
    q_target: &QSAEnsemble,
    inputs: ContinuousSacCriticInputs,
) -> Tensor<1> {
    continuous_critic_loss(q, q_target, inputs, None)
}

/// [`sac_continuous_critic_loss`] and every critic member's value of the replayed actions,
/// member-major and without autodiff: the values the loss computes anyway.
#[must_use]
pub(crate) fn sac_continuous_critic_loss_with_values(
    q: &QSAEnsemble,
    q_target: &QSAEnsemble,
    inputs: ContinuousSacCriticInputs,
) -> (Tensor<1>, Vec<Tensor<1>>) {
    let mut values = Vec::new();
    let loss = continuous_critic_loss(q, q_target, inputs, Some(&mut values));
    (loss, values)
}

#[expect(
    clippy::many_single_char_names,
    reason = "names follow the SAC (s, a, r, s') transition and target-`y` notation"
)]
fn continuous_critic_loss(
    q: &QSAEnsemble,
    q_target: &QSAEnsemble,
    inputs: ContinuousSacCriticInputs,
    mut replayed: Option<&mut Vec<Tensor<1>>>,
) -> Tensor<1> {
    let ContinuousSacCriticInputs {
        observations: s,
        actions: a,
        rewards: r,
        next_observations: s2,
        done,
        next_actions: a2,
        normalized_logp_next: normalized_logp2,
        alpha,
        gamma,
    } = inputs;
    let batch = r.dims()[0];
    let q2 = nets::ensemble_min(&q_target.forward_all(s2, a2)).reshape([batch]);
    let soft_next = q2 - normalized_logp2.mul_scalar(alpha);
    let one_minus_d = done.neg().add_scalar(1.0);
    let y = (r + soft_next.mul(one_minus_d).mul_scalar(gamma)).detach();
    q.forward_all(s, a)
        .iter()
        .map(|qi| {
            let q_sa = qi.clone().reshape([batch]);
            if let Some(values) = replayed.as_mut() {
                values.push(q_sa.clone().inner());
            }
            (q_sa - y.clone()).powf_scalar(2.0).mean()
        })
        .reduce(|acc, loss| acc + loss)
        .expect("q ensemble non-empty")
}

/// Continuous-SAC reparameterised actor objective in normalized action coordinates.
#[must_use]
pub(crate) fn sac_continuous_actor_loss(
    q: &QSAEnsemble,
    s: Tensor<2>,
    a_pi: Tensor<2>,
    normalized_logp_pi: Tensor<1>,
    alpha: f32,
) -> Tensor<1> {
    let batch = normalized_logp_pi.dims()[0];
    let q_pi = nets::ensemble_min(&q.forward_all(s, a_pi)).reshape([batch]);
    (normalized_logp_pi.mul_scalar(alpha) - q_pi).mean()
}

/// Host-side categorical probabilities for one observation from a bare policy net. `net` is a
/// `valid()` copy and the input carries no autodiff, so acting registers no graph step.
pub(crate) fn policy_probs(
    net: &PolicyNet,
    obs: &[f32],
    obs_dim: usize,
    device: &Device,
) -> crate::Result<Vec<f32>> {
    let device = backend::inference_device(device);
    let input = Tensor::<2>::from_data(TensorData::new(obs.to_vec(), [1, obs_dim]), &device);
    let logits = backend::host_vec::<f32, _, _>(net.forward(input), "logits")?;
    Ok(distributions::host_softmax(&logits))
}

/// Coefficients for the four TD-MPC2 model losses. The value coefficient is per Q head because
/// callers pass the already-summed ensemble TD loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TdMpc2LossWeights {
    pub consistency: f32,
    pub reward: f32,
    pub continuation: f32,
    pub value: f32,
}

/// Assemble the TD-MPC2 model objective in the one operation order shared by CPU and resident,
/// discrete and continuous trainers. `post_scale` is `Some(1 / horizon)` for windowed updates and
/// `None` for the CPU continuous one-transition update, preserving its pre-shared graph exactly.
#[must_use]
pub(crate) fn tdmpc2_weighted_loss(
    consistency: Tensor<1>,
    reward: Tensor<1>,
    continuation: Tensor<1>,
    td: Tensor<1>,
    weights: TdMpc2LossWeights,
    post_scale: Option<f32>,
) -> Tensor<1> {
    let total = consistency.mul_scalar(weights.consistency)
        + reward.mul_scalar(weights.reward)
        + continuation.mul_scalar(weights.continuation)
        + td.mul_scalar(weights.value);
    match post_scale {
        Some(scale) => total.mul_scalar(scale),
        None => total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toolkit::backend;
    use std::f32::consts;

    #[must_use]
    fn scalar(value: f32, device: &Device) -> Tensor<1> {
        Tensor::<1>::from_floats([value], device).require_grad()
    }

    #[must_use]
    fn value(tensor: Tensor<1>) -> f32 {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("scalar export")[0]
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn tanh_log_jacobian_maps_both_infinities_to_limit_and_preserves_finite_formula() {
        let device = backend::cpu_device().autodiff();
        let input = Tensor::<2>::from_floats(
            [[
                f32::NEG_INFINITY,
                -50.0,
                -1.0,
                0.0,
                1.0,
                50.0,
                f32::INFINITY,
                f32::NAN,
            ]],
            &device,
        );
        let actual = log_one_minus_tanh_sq(input.clone())
            .into_data()
            .try_to_vec::<f32>()
            .expect("Jacobian export");

        assert_eq!(actual[0], f32::NEG_INFINITY);
        assert_eq!(actual[6], f32::NEG_INFINITY);
        assert!(actual[7].is_nan());

        // The Burn 0.21 hand-masked overflow form this function replaced keeps every finite bit.
        let y = input.clone().mul_scalar(-2.0);
        let overflow = y.clone().exp().is_inf();
        let softplus_y = activation::softplus(y.clone().mask_fill(overflow.clone(), 0.0), 1.0)
            .mask_where(overflow, y);
        let previous = (input.neg().add_scalar(consts::LN_2) - softplus_y)
            .mul_scalar(2.0)
            .into_data()
            .try_to_vec::<f32>()
            .expect("reference export");
        for index in 1..6 {
            assert_eq!(actual[index].to_bits(), previous[index].to_bits());
        }
    }

    #[test]
    fn tdmpc2_weighted_loss_pins_value_gradient_and_optional_window_scale() {
        let device = backend::cpu_device().autodiff();
        let consistency = scalar(2.0, &device);
        let reward = scalar(-3.0, &device);
        let continuation = scalar(4.0, &device);
        let td = scalar(5.0, &device);
        let weights = TdMpc2LossWeights {
            consistency: 0.5,
            reward: -2.0,
            continuation: 0.25,
            value: 3.0,
        };

        let loss = tdmpc2_weighted_loss(
            consistency.clone(),
            reward.clone(),
            continuation.clone(),
            td.clone(),
            weights,
            Some(0.2),
        );
        assert_close(value(loss.clone()), 4.6);
        let gradients = loss.backward();
        assert_close(
            value(consistency.grad(&gradients).expect("consistency grad")),
            0.1,
        );
        assert_close(value(reward.grad(&gradients).expect("reward grad")), -0.4);
        assert_close(
            value(continuation.grad(&gradients).expect("continuation grad")),
            0.05,
        );
        assert_close(value(td.grad(&gradients).expect("td grad")), 0.6);

        let unscaled = tdmpc2_weighted_loss(
            scalar(2.0, &device),
            scalar(-3.0, &device),
            scalar(4.0, &device),
            scalar(5.0, &device),
            weights,
            None,
        );
        assert_close(value(unscaled), 23.0);
    }
}
