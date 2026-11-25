//! Distribution machinery shared by the discrete and continuous agents:
//! categorical straight-through / soft grouped-categorical sampling for the RSSM
//! latent and the discrete policies, a numerically-stable continuation BCE, host-side action samplers, and the
//! diagonal-Gaussian log-density / entropy helpers (including the shared [`LN_2PI`] constant)
//! used by continuous PPO, continuous SAC, the GPU-resident wedge twins, and the model-based
//! Gaussian actor.

#[cfg(test)]
use burn::tensor::TensorData;
use burn::tensor::{Device, Tensor};
use rand::RngExt;
use rand::rngs::StdRng;

use world_model::unstable;
pub use world_model::unstable::{continue_bce, soft_latent_unimix};

/// Keep Oniro's RNG and error types at the consumer seam.
pub fn straight_through_unimix(
    logits: Tensor<3>,
    rng: &mut StdRng,
    device: &Device,
    unimix: f32,
) -> crate::Result<Tensor<3>> {
    unstable::straight_through_unimix(logits, || rng.random::<f32>(), device, unimix)
        .map_err(|error| crate::OniroError::Component(error.to_string()))
}

#[cfg(test)]
fn straight_through(
    logits: Tensor<3>,
    rng: &mut StdRng,
    device: &Device,
) -> crate::Result<Tensor<3>> {
    straight_through_unimix(logits, rng, device, 0.0)
}

#[cfg(test)]
#[must_use]
fn soft_latent(logits: Tensor<3>) -> Tensor<2> {
    soft_latent_unimix(logits, 0.0)
}

/// `ln(2π)`, the Gaussian log-density normaliser.
pub const LN_2PI: f32 = 1.837_877_1;

/// Diagonal-Gaussian log-density term for a standardized residual
/// `z = (a - mean)/std`: `Σ_k [-0.5·z_k² - log_std_k - 0.5·ln(2π)]`, reduced over
/// dim 1. Term-for-term identical to the expression at every call site this
/// helper replaces — callers apply any further reshape/mean themselves.
#[must_use]
pub fn gaussian_log_density(z: Tensor<2>, log_std: Tensor<2>) -> Tensor<2> {
    (z.powf_scalar(2.0).mul_scalar(-0.5) - log_std - 0.5 * LN_2PI).sum_dim(1)
}

/// Diagonal-Gaussian differential entropy `Σ_k [log_std_k + 0.5·(1 + ln(2π))]`,
/// reduced over dim 1. Term-for-term identical to the expression at every
/// call site this helper replaces — callers apply any further `.mean()`
/// themselves.
#[must_use]
pub fn gaussian_entropy(log_std: Tensor<2>) -> Tensor<2> {
    log_std.add_scalar(0.5 * (1.0 + LN_2PI)).sum_dim(1)
}

/// Sample an index from a categorical given its probabilities (inverse-CDF with a uniform draw).
/// Falls back to the last index for numerical slack.
///
/// # Panics
///
/// Panics if `probabilities` is empty.
pub fn sample_categorical(probabilities: &[f32], rng: &mut StdRng) -> usize {
    assert!(!probabilities.is_empty(), "no weights to sample");
    let threshold: f32 = rng.random::<f32>();
    let mut cumulative = 0.0f32;
    for (index, p) in probabilities.iter().enumerate() {
        cumulative += *p;
        if threshold < cumulative {
            return index;
        }
    }
    probabilities.len() - 1
}

/// Log-probability of the sampled `index` under `softmax(logits)`, given `probabilities =
/// host_softmax(logits)`. Where `p >= 1e-8` this is `ln p`, the value the collector always stored.
/// Below that, a near-zero action or the sampler's last-index fallback when the probabilities sum
/// short of the draw, it is the log-softmax of the logits, Burn's `log_softmax` formula: finite,
/// and equal to what the learner recomputes, so the first PPO ratio starts at 1 rather than from a
/// log-probability floored at `ln 1e-8`.
///
/// # Panics
///
/// Panics if `index` is out of bounds for `probabilities`, or if `probabilities[index]` is
/// below `1e-8` (or `NaN`) and `index` is out of bounds for `logits`. In normal use `logits` and
/// `probabilities` have the same length and `index < logits.len()`.
#[must_use]
pub fn sampled_log_prob(logits: &[f32], probabilities: &[f32], index: usize) -> f32 {
    let p = probabilities[index];
    if p >= 1e-8 {
        return p.ln();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum = logits.iter().map(|l| (l - max).exp()).sum::<f32>();
    (logits[index] - max) - sum.ln()
}

/// Index of the maximum weight (greedy action selection).
#[must_use]
pub fn argmax(weights: &[f32]) -> usize {
    let mut best = 0usize;
    for k in 1..weights.len() {
        if weights[k] > weights[best] {
            best = k;
        }
    }
    best
}

/// Numerically-stable host-side softmax (for sampling exploration actions).
#[must_use]
pub fn host_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::MIN, f32::max);
    let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum = exps.iter().sum::<f32>().max(1e-8);
    exps.iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toolkit::backend;
    use burn::tensor::activation;
    use rand::SeedableRng;

    #[test]
    fn producer_sampler_preserves_host_samples_and_rng_draw_order() {
        let device = backend::cpu_device();
        let (groups, classes) = (32, 5);
        let values: Vec<f32> = (0..groups * classes)
            .map(|i| (i % 11) as f32 * 0.7 - 3.0)
            .collect();
        for unimix in [0.0, 0.01] {
            let input = logits(&values, groups, classes, &device);
            let probabilities = host(soft_latent_unimix(input.clone(), unimix));
            let mut expected_rng = StdRng::seed_from_u64(71);
            let mut actual_rng = StdRng::seed_from_u64(71);
            let mut expected = vec![0.0; groups * classes];
            for (row, weights) in probabilities.chunks_exact(classes).enumerate() {
                expected[row * classes + sample_categorical(weights, &mut expected_rng)] = 1.0;
            }
            let actual = straight_through_unimix(input, &mut actual_rng, &device, unimix)
                .expect("valid categorical logits");
            assert_eq!(host(actual), expected, "unimix={unimix}");
            assert_eq!(actual_rng.random::<u64>(), expected_rng.random::<u64>());
        }
    }

    #[test]
    #[should_panic(expected = "no weights to sample")]
    fn sampling_no_weights_names_the_mistake() {
        let _ = sample_categorical(&[], &mut StdRng::seed_from_u64(0));
    }

    /// The stored log-probability is the learner's: `ln p` bit for bit at ordinary
    /// probabilities, and the log-softmax, not an `ln 1e-8` floor, at near-zero ones,
    /// including a probability that underflowed to zero.
    #[test]
    fn sampled_log_prob_matches_the_learners_log_softmax() {
        let ordinary = [0.3f32, -1.2, 0.8];
        let probabilities = host_softmax(&ordinary);
        for (index, p) in probabilities.iter().enumerate() {
            assert_eq!(
                sampled_log_prob(&ordinary, &probabilities, index).to_bits(),
                p.ln().to_bits(),
                "an ordinary probability keeps the stored value"
            );
        }

        let device = backend::cpu_device();
        for rare in [[0.0f32, -30.0], [0.0, -200.0]] {
            let probabilities = host_softmax(&rare);
            assert!(probabilities[1] < 1e-8, "{rare:?} makes action 1 near-zero");
            let learner = activation::log_softmax(
                Tensor::<2>::from_data(TensorData::new(rare.to_vec(), [1, 2]), &device),
                1,
            )
            .into_data()
            .try_to_vec::<f32>()
            .expect("log-softmax export");
            let stored = sampled_log_prob(&rare, &probabilities, 1);
            assert!(stored.is_finite(), "{rare:?}: {stored}");
            assert_eq!(stored, learner[1], "{rare:?}: the first ratio starts at 1");
            assert!(stored < 1e-8f32.ln(), "{rare:?}: no floor at ln 1e-8");
        }
    }

    #[must_use]
    fn logits(values: &[f32], groups: usize, classes: usize, device: &Device) -> Tensor<3> {
        Tensor::<3>::from_data(
            TensorData::new(values.to_vec(), [1, groups, classes]),
            device,
        )
    }

    #[must_use]
    fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().expect("tensor export")
    }

    /// The straight-through estimator's whole point: the VALUE is a hard one-hot sample (no
    /// gradient of its own), while the gradient that flows back is the SOFTMAX's. For two classes,
    /// `d/dl [w·p] = (w₀ - w₁)·p₀·p₁·[1, -1]`; at `p = [0.5, 0.5]` with `w = [1, 0]` that is
    /// exactly `[0.25, -0.25]`. If the `probs - probs.detach()` term were dropped the gradient
    /// would be zero and the latent would stop training.
    #[test]
    fn straight_through_is_a_hard_sample_with_the_softmax_gradient() {
        let device = backend::cpu_device().autodiff();
        let mut rng = StdRng::seed_from_u64(4);
        let l = logits(&[0.0, 0.0], 1, 2, &device).require_grad();
        let sample =
            straight_through(l.clone(), &mut rng, &device).expect("test tensor read succeeds");

        let values = host(sample.clone());
        assert_eq!(
            values.iter().sum::<f32>(),
            1.0,
            "exactly one class is selected"
        );
        assert!(
            values.iter().all(|v| *v == 0.0 || *v == 1.0),
            "the VALUE must be a hard one-hot, got {values:?}"
        );

        let weight = Tensor::<3>::from_data(TensorData::new(vec![1.0f32, 0.0], [1, 1, 2]), &device);
        let grads = (sample * weight).sum().backward();
        let g = host(
            l.grad(&grads)
                .expect("straight-through must carry a gradient"),
        );
        assert!(
            (g[0] - 0.25).abs() < 1e-6 && (g[1] + 0.25).abs() < 1e-6,
            "expected the softmax gradient [0.25, -0.25], got {g:?}"
        );
    }

    /// Unimix is the prior's anti-collapse floor: `(1-u)·softmax + u/classes` keeps every class at
    /// `u/classes` however peaked the logits are, and stays a distribution. `u <= 0` short-circuits
    /// to the plain softmax path VERBATIM (byte-identical), for both the soft
    /// latent and the straight-through sampler.
    #[test]
    fn unimix_floors_every_class_and_is_a_verbatim_no_op_at_zero() {
        let device = backend::cpu_device().autodiff();
        let peaked = logits(&[10.0, -10.0], 1, 2, &device);

        assert_eq!(
            host(soft_latent_unimix(peaked.clone(), 0.0)),
            host(soft_latent(peaked.clone())),
            "u <= 0 must reproduce soft_latent byte-for-byte"
        );
        let (mut a, mut b) = (StdRng::seed_from_u64(9), StdRng::seed_from_u64(9));
        assert_eq!(
            host(
                straight_through_unimix(peaked.clone(), &mut a, &device, 0.0)
                    .expect("test tensor read succeeds")
            ),
            host(
                straight_through(peaked.clone(), &mut b, &device)
                    .expect("test tensor read succeeds")
            ),
            "u <= 0 must reproduce straight_through byte-for-byte (same RNG draws)"
        );

        let mixed = host(soft_latent_unimix(peaked, 0.1));
        assert!(
            (mixed.iter().sum::<f32>() - 1.0).abs() < 1e-6,
            "unimix must stay a distribution: {mixed:?}"
        );
        for p in &mixed {
            assert!(
                *p >= 0.05 - 1e-6,
                "u/classes = 0.05 is the floor for every class, got {mixed:?}"
            );
        }
        assert!(
            (mixed[0] - 0.95).abs() < 1e-4,
            "the peaked class keeps (1-u)·1 + u/classes = 0.95, got {mixed:?}"
        );
    }

    /// The continuation head's loss is the analytic BCE-with-logits, with the RARE terminal class
    /// (target 0) upweighted by `pos_weight` — that asymmetry is what stops the many surviving
    /// steps from drowning the fall. Hand-computed at logits where the arithmetic is exact by
    /// inspection, including a confidently-wrong logit that the stable `max(l,0) - l·t + log(1 +
    /// e^-|l|)` form must keep finite.
    #[test]
    fn continue_bce_is_the_analytic_bce_with_the_terminal_class_upweighted() {
        let device = backend::cpu_device().autodiff();
        let bce = |logit: f32, target: f32, pos_weight: f64| {
            let l = Tensor::<2>::from_data(TensorData::new(vec![logit], [1, 1]), &device);
            let t = Tensor::<2>::from_data(TensorData::new(vec![target], [1, 1]), &device);
            host(continue_bce(l, t, pos_weight))[0]
        };
        let ln2 = 2f32.ln();
        // logit 0 → p = 0.5 → the raw BCE is ln 2 for either target; only the weight differs.
        assert!(
            (bce(0.0, 1.0, 15.0) - ln2).abs() < 1e-6,
            "survival at p=0.5 costs ln 2"
        );
        assert!(
            (bce(0.0, 0.0, 15.0) - 15.0 * ln2).abs() < 1e-5,
            "the terminal class costs pos_weight × the same BCE"
        );
        // Confident and right: log(1 + e^-2).
        let expected = (1.0 + (-2.0f32).exp()).ln();
        assert!((bce(2.0, 1.0, 15.0) - expected).abs() < 1e-6);
        // Confident and WRONG: grows linearly in |logit| rather than overflowing to inf/NaN.
        assert!(
            (bce(-30.0, 1.0, 15.0) - 30.0).abs() < 1e-4,
            "a large-magnitude logit must stay finite and linear"
        );
    }
}
