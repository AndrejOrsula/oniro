use crate::toolkit::nets::GaussianParameters;
use burn::tensor::{Distribution, Tensor, TensorData, activation};
use rand::rngs::StdRng;

use super::super::learner::DreamerHyper;
use crate::reinforce_continuous::GaussianPolicy;
use crate::toolkit::backend::Device;
use crate::toolkit::nets::Critic;
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::{distributions, returns};
use world_model::unstable::Twohot;

/// The two intentionally distinct continuous imagination objectives have the SAME
/// seventeen-parameter shape and [`super::DreamerContinuous::ac_round`] picks between them per run. The
/// score-function/pathwise choice changes the actor gradient estimator, so cross-mode objective
/// equality is neither promised nor tested. The shared signature uses the learner's immutable
/// [`DreamerHyper`] record.
pub(super) type ContinuousBehaviourLosses = fn(
    &Rssm,
    &GaussianPolicy,
    &Critic,
    &Critic,
    Option<&Twohot>,
    &DreamerHyper,
    f32,
    &mut f32,
    &RssmConfig,
    &Tensor<2>,
    &Tensor<2>,
    &Tensor<2>,
    &Tensor<2>,
    Tensor<2>,
    Tensor<2>,
    &Device,
    &mut StdRng,
) -> crate::Result<(Tensor<1>, Tensor<1>, f32)>;

/// Continuous imagination actor+critic loss — the Gaussian sibling of
/// [`super::super::behaviour_losses`], sharing its λ-return / critic / advantage /
/// REINFORCE-actor finish (`finish_behaviour`); ONLY the imagined action block differs: a bounded-mean
/// Gaussian is reparam-sampled on-device (`mean + std·ε`), the CLIPPED sample feeds the
/// GRU (staying in the world model's training distribution), and the log-prob / entropy
/// are the Gaussian's (density on the unclipped sample; no tanh Jacobian — matches
/// `crate::space::Continuous`). The actor gradient is score-function (every latent
/// detached; the world model is frozen during imagination).
#[expect(
    clippy::too_many_arguments,
    reason = "Combines RSSM imagination, Gaussian policy, reward, and actor-critic inputs."
)]
pub(crate) fn behaviour_losses_continuous(
    model: &Rssm,
    actor: &GaussianPolicy,
    critic: &Critic,
    target_critic: &Critic,
    twohot: Option<&Twohot>,
    hyper: &DreamerHyper,
    entropy_coef: f32,
    return_range_ema: &mut f32,
    rssm: &RssmConfig,
    action_mid: &Tensor<2>,
    action_half: &Tensor<2>,
    action_low: &Tensor<2>,
    action_high: &Tensor<2>,
    h0: Tensor<2>,
    z0: Tensor<2>,
    device: &Device,
    rng: &mut StdRng,
) -> crate::Result<(Tensor<1>, Tensor<1>, f32)> {
    let [batch, _] = h0.dims();
    let act_dim = rssm.n_actions; // == act_dim (the GRU action-input width)
    let latent = rssm.latent_dim();
    let horizon = hyper.imag_horizon;
    // Scalar reward head (`None`, the default) or the DreamerV3 symlog two-hot head.
    let reward_codec = rssm.reward_twohot();
    let mut h = h0;
    let mut z = z0;

    let mut logps: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut entropies: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut crit_preds: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut value_raw: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut reward_cols: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut cont_cols: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    for _ in 0..horizon {
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1).detach();

        // --- continuous action block (the only divergence from the discrete twin) ---
        // SCORE-FUNCTION objective (like the discrete path): the sampled action is a
        // DETACHED constant, and its Gaussian log-density under the CURRENT (live) policy
        // gives `∂logp/∂mean = (a-mean)/std² ≠ 0` — the policy gradient. (Computing logp
        // from `eps` would cancel the mean-dependence and leave the mean ungradiented.)
        let GaussianParameters {
            mean: mean_raw,
            log_std,
        } = actor.forward(state.clone());
        let mean = action_mid.clone() + action_half.clone() * mean_raw.tanh();
        let std = log_std.clone().exp();
        let eps = Tensor::<2>::random([batch, act_dim], Distribution::Normal(0.0, 1.0), device);
        let a = (mean.clone() + std.clone() * eps).detach();
        // logp = Σ_k [-0.5·((a_k - mean_k)/std_k)² - log_std_k - 0.5·ln(2π)] (matches
        // `space::Continuous`).
        let z_score = (a.clone() - mean) / std;
        let logp = super::super::behaviour::inject_non_finite_actor_log_probability(
            distributions::gaussian_log_density(z_score, log_std.clone()),
        );
        let entropy = distributions::gaussian_entropy(log_std);
        // Executed action fed to the GRU: the detached sample, clipped to the box.
        let action = a.min_pair(action_high.clone()).max_pair(action_low.clone());
        // The clipped action is also the current action consumed by the reward and continuation
        // heads. It is the same executed value used by the replay/training path and the GRU.
        let (reward, continue_logit) = model.reward_continue(state.clone(), action.clone());
        // ---------------------------------------------------------------------------

        value_raw.push(target_critic.raw(state.clone()));
        let crit_pred = super::super::behaviour::inject_non_finite_live_critic_prediction(
            super::super::critic_pred(critic.raw(state.clone()), twohot),
        );

        reward_cols.push(reward);
        cont_cols.push(activation::sigmoid(continue_logit));

        logps.push(logp);
        entropies.push(entropy);
        crit_preds.push(crit_pred);

        let gru_in = Tensor::cat(vec![z.clone(), action], 1);
        h = model.gru.step(gru_in, h).detach();
        let prior = model
            .prior
            .forward(h.clone())
            .reshape([batch, rssm.groups, rssm.classes]);
        z = if hyper.imagine_hard_latent {
            // Match the world-model TRAINING distribution (reward/continue heads are trained
            // on hard posterior samples) instead of the softer expected latent.
            distributions::straight_through_unimix(prior, rng, device, rssm.unimix)?
                .reshape([batch, latent])
                .detach()
        } else {
            distributions::soft_latent_unimix(prior, rssm.unimix).detach()
        };
    }

    // The discrete objective's one packed read of the value, reward and continuation traces and
    // the bootstrap, with the reward head decoded by its own codec.
    let final_state = Tensor::cat(vec![h, z], 1).detach();
    let super::super::BehaviourReads {
        value: value_host,
        reward: reward_host,
        cont: cont_host,
        boot: boot_host,
    } = super::super::PackedBehaviourReads::new(
        &value_raw,
        &reward_cols,
        &cont_cols,
        target_critic.raw(final_state),
        twohot,
        reward_codec.as_ref(),
    )
    .read(twohot, reward_codec.as_ref(), batch)?;

    // Unclipped λ-returns (an infinite bound): the discrete path's `±reward_bound/(1-γ)` clip needs
    // the per-step bound its environment declares, which `ContinuousEnv` does not carry, and
    // Pendulum's per-step cost reaches ~-16, so the unit bound would truncate the true return to a
    // fraction of it.
    let returns = returns::lambda_returns(
        &reward_host,
        &cont_host,
        &value_host,
        &boot_host,
        hyper.gamma,
        hyper.lambda,
        f32::INFINITY,
    );
    Ok(super::super::finish_behaviour(
        &returns,
        &value_host,
        &cont_host,
        &crit_preds,
        &logps,
        &entropies,
        twohot,
        hyper,
        entropy_coef,
        return_range_ema,
        batch,
        device,
    ))
}

/// On-tape scalar from a two-hot categorical head — the differentiable sibling of
/// `super::super::decode_value_host`. Scalar head (`twohot None`): identity. Two-hot head: `symexp`
/// of the softmax-expected symlog coordinate over `bins` bins spanning `[-range, range]`
/// (matching the `Twohot` the head was built with). Kept on the tape so the pathwise actor
/// gradient flows. Shared by the value head (value range) and the reward head (reward range).
#[must_use]
fn twohot_scalar_ontape(
    raw: Tensor<2>,
    twohot: Option<&Twohot>,
    range: f32,
    device: &Device,
) -> Tensor<2> {
    match twohot {
        None => raw,
        Some(codec) => {
            let bins = codec.bins();
            let lo = -range;
            let step = (2.0 * range) / (bins as f32 - 1.0);
            let coords: Vec<f32> = (0..bins).map(|i| lo + step * i as f32).collect();
            let coords_t = Tensor::<2>::from_data(TensorData::new(coords, [1, bins]), device);
            let expected = (activation::softmax(raw, 1) * coords_t).sum_dim(1); // [batch, 1]
            expected.clone().sign() * expected.abs().exp().sub_scalar(1.0) // symexp
        }
    }
}

/// On-tape scalar VALUE from a critic head (thin wrapper over [`twohot_scalar_ontape`] with
/// the value codec's symlog range).
#[must_use]
fn value_scalar_ontape(
    raw: Tensor<2>,
    twohot: Option<&Twohot>,
    hyper: &DreamerHyper,
    device: &Device,
) -> Tensor<2> {
    twohot_scalar_ontape(raw, twohot, hyper.value_symlog_range, device)
}

/// Dynamics-backprop (reparameterized / pathwise) continuous actor loss — the DreamerV2
/// continuous actor. Unlike the score-function twin, the imagined dynamics are NOT
/// detached: the reparameterized action carries the actor gradient THROUGH the GRU unroll and the
/// frozen world-model heads, so the actor directly maximizes the on-tape λ-return — far lower
/// variance than REINFORCE-in-imagination, and the swing-up credit assignment the learning wall
/// needs. Works with either critic head (scalar or on-tape two-hot).
///
/// The action itself is constructed IDENTICALLY to `behaviour_losses_continuous` and to
/// `DreamerContinuous::act_batch` — `clip(mid + half·tanh(mean_raw) + std·ε, low, high)` — so
/// `log_std` means one thing everywhere; only the gradient path differs between the two branches.
#[expect(
    clippy::too_many_arguments,
    reason = "Combines RSSM imagination, Gaussian policy, reward, and pathwise inputs."
)]
#[expect(
    clippy::too_many_lines,
    reason = "backpropagates actor gradients through imagined rssm dynamics"
)]
pub(crate) fn behaviour_losses_continuous_pathwise(
    model: &Rssm,
    actor: &GaussianPolicy,
    critic: &Critic,
    target_critic: &Critic,
    twohot: Option<&Twohot>,
    hyper: &DreamerHyper,
    entropy_coef: f32,
    return_range_ema: &mut f32,
    rssm: &RssmConfig,
    action_mid: &Tensor<2>,
    action_half: &Tensor<2>,
    action_low: &Tensor<2>,
    action_high: &Tensor<2>,
    h0: Tensor<2>,
    z0: Tensor<2>,
    device: &Device,
    rng: &mut StdRng,
) -> crate::Result<(Tensor<1>, Tensor<1>, f32)> {
    let [batch, _] = h0.dims();
    let act_dim = rssm.n_actions;
    let latent = rssm.latent_dim();
    let horizon = hyper.imag_horizon;
    // Scalar reward head (`None`, the default) or the DreamerV3 symlog two-hot head.
    let reward_codec = rssm.reward_twohot();
    let mut h = h0;
    let mut z = z0;

    let mut states: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut rewards: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut conts: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut entropies: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut values_tgt: Vec<Tensor<2>> = Vec::with_capacity(horizon);

    for _ in 0..horizon {
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1); // NOT detached
        let GaussianParameters {
            mean: mean_raw,
            log_std,
        } = actor.forward(state.clone());
        let std = log_std.clone().exp();
        let eps = Tensor::<2>::random([batch, act_dim], Distribution::Normal(0.0, 1.0), device);
        // Reparameterized action, constructed EXACTLY as `DreamerContinuous::act_batch` executes it
        // at collection and as the score-function path feeds it to the GRU: bound the mean into the
        // box with tanh, add `std·ε` in action units, then clip to the box. The clip zeros
        // `∂action/∂mean_raw` for every sample that leaves the box, and at a mean parked near the
        // edge — where swing-up wants it — about half the noise excursions are clipped and
        // contribute nothing. What it never does is zero the gradient IDENTICALLY the way a hard
        // clamp on the MEAN would: the tanh keeps the mean strictly interior, so the unclipped half
        // always passes gradient and the max-torque region stays reachable, which motivates
        // bounding the mean with tanh. Sampling in action units also makes the entropy below EXACT
        // rather than approximate: `Σ log_std + 0.5(1+ln2π)` IS the differential entropy of
        // `N(mean, std²)`, the distribution now drawn — no tanh Jacobian is missing, and it is the
        // same expression the score-function twin uses for the same distribution.
        let mean = action_mid.clone() + action_half.clone() * mean_raw.tanh();
        let sample = mean + std * eps;
        let action = sample
            .min_pair(action_high.clone())
            .max_pair(action_low.clone());
        let entropy = distributions::gaussian_entropy(log_std);
        // Feed the clipped executed action to both action-conditioned heads and the GRU.
        let (reward, continue_logit) = model.reward_continue(state.clone(), action.clone());

        rewards.push(twohot_scalar_ontape(
            reward,
            reward_codec.as_ref(),
            rssm.reward_symlog_range,
            device,
        ));
        conts.push(activation::sigmoid(continue_logit));
        values_tgt.push(value_scalar_ontape(
            target_critic.raw(state.clone()),
            twohot,
            hyper,
            device,
        ));
        states.push(state);
        entropies.push(entropy);

        let gru_in = Tensor::cat(vec![z.clone(), action], 1);
        h = model.gru.step(gru_in, h); // NOT detached
        let prior = model
            .prior
            .forward(h.clone())
            .reshape([batch, rssm.groups, rssm.classes]);
        z = if hyper.imagine_hard_latent {
            // Match the world-model TRAINING distribution (hard posterior samples); the
            // straight-through gradient still flows to the actor through the pathwise unroll.
            distributions::straight_through_unimix(prior, rng, device, rssm.unimix)?
                .reshape([batch, latent])
        } else {
            distributions::soft_latent_unimix(prior, rssm.unimix)
        }; // NOT detached
    }
    let final_state = Tensor::cat(vec![h, z], 1);
    let boot = value_scalar_ontape(target_critic.raw(final_state), twohot, hyper, device);

    // On-tape λ-return recursion: R_t = r_t + γ·c_t·[(1-λ)·v_{t+1} + λ·R_{t+1}], R_H = boot.
    let (gamma, lambda) = (hyper.gamma, hyper.lambda);
    // Built from the last step back, then reversed into step order.
    let mut lam_returns: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut next_return = boot.clone();
    for t in (0..horizon).rev() {
        let v_next = if t + 1 < horizon {
            values_tgt[t + 1].clone()
        } else {
            boot.clone()
        };
        let blend = v_next.mul_scalar(1.0 - lambda) + next_return.clone().mul_scalar(lambda);
        let r_t = rewards[t].clone() + conts[t].clone().mul_scalar(gamma) * blend;
        lam_returns.push(r_t.clone());
        next_return = r_t;
    }
    lam_returns.reverse();

    let returns_host = super::super::sync_columns(
        &lam_returns
            .iter()
            .map(|r| r.clone().detach())
            .collect::<Vec<_>>(),
        batch,
    )?;
    if super::super::validate_imagined_returns(&returns_host).is_err() {
        return Ok(super::super::non_finite_behaviour_result(device));
    }
    super::super::behaviour::mark_finite_imagined_returns_validated();

    // Critic: regress the LIVE critic at each imagined state to sg(λ-return). State DETACHED here
    // (critic maps sg(state)→value; only the actor keeps the on-tape dynamics path) — this also
    // keeps the critic's autodiff graph DISJOINT from the actor's so the two `.backward()` calls
    // in `ac_round` don't free each other's nodes.
    // DreamerV3's alive weights, `c_0 · … · c_{t-1}` of the detached predicted continuations.
    let alive = hyper.continuation_weighted.then(|| {
        let mut alive = Tensor::<2>::ones([batch, 1], device);
        let mut columns = Vec::with_capacity(horizon);
        for cont in &conts {
            columns.push(alive.clone());
            alive = alive * cont.clone().detach();
        }
        columns
    });
    let mut critic_loss = Tensor::<1>::zeros([1], device);
    for t in 0..horizon {
        let weight = alive.as_ref().map(|alive| &alive[t]);
        let crit_pred = super::super::critic_pred(critic.raw(states[t].clone().detach()), twohot);
        critic_loss = critic_loss
            + super::super::critic_step_loss(
                &crit_pred,
                &returns_host[t],
                twohot,
                weight,
                batch,
                device,
            );
    }

    // Actor: maximize the on-tape λ-return (pathwise) + entropy, return-normalized for stability.
    let return_scale = if hyper.adv_return_ema {
        let Ok(spread) = super::super::return_spread(&returns_host) else {
            return Ok(super::super::non_finite_behaviour_result(device));
        };
        *return_range_ema =
            hyper.return_ema_decay * *return_range_ema + (1.0 - hyper.return_ema_decay) * spread;
        return_range_ema.max(1.0)
    } else {
        1.0
    };
    let mut actor_obj = Tensor::<1>::zeros([1], device);
    let mut entropy_term = Tensor::<1>::zeros([1], device);
    for t in 0..horizon {
        let weight = alive.as_ref().map(|alive| alive[t].clone());
        actor_obj =
            actor_obj + super::super::weighted(lam_returns[t].clone(), weight.as_ref()).mean();
        entropy_term =
            entropy_term + super::super::weighted(entropies[t].clone(), weight.as_ref()).mean();
    }
    let scale = 1.0 / horizon as f32;
    let actor_loss = (actor_obj.mul_scalar(scale / return_scale)
        + entropy_term.mul_scalar(scale * entropy_coef))
    .neg();

    let imagined_return = returns_host[0].iter().sum::<f32>() / batch as f32;
    Ok((actor_loss, critic_loss, imagined_return))
}
