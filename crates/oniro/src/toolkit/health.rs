//! Per-update training-health diagnostics.
//!
//! A CPU trainer that computes these attaches them to its per-iteration (or per-round) metric
//! event as `health.<name>` values, in `metrics.jsonl` and on the matching
//! [`crate::RunEvent::Progress`]. They are observations of the update, never inputs to it: reading
//! them changes no tensor, RNG draw or loss, and nothing in Oniro or its tuner folds them into a
//! fitness value.

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::tensor::Tensor;

use crate::MetricEvent;
use crate::toolkit::backend;

/// The health values of one update, in emission order. Non-finite values are dropped, since a
/// metric event carries only finite numbers.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Health(Vec<(&'static str, f64)>);

impl Health {
    pub(crate) fn push(&mut self, name: &'static str, value: f64) {
        if value.is_finite() {
            self.0.push((name, value));
        }
    }

    /// Record the mean of `mean`, when it saw any sample.
    pub(crate) fn push_mean(&mut self, name: &'static str, mean: Mean) {
        if let Some(value) = mean.value() {
            self.push(name, value);
        }
    }

    /// Record the mean of a [`DeviceMean`], when it saw any sample.
    pub(crate) fn push_device_mean(
        &mut self,
        name: &'static str,
        mean: DeviceMean,
    ) -> crate::Result<()> {
        if let Some(value) = mean.value()? {
            self.push(name, value);
        }
        Ok(())
    }

    /// `event` with every value added as `health.<name>`.
    #[must_use]
    pub(crate) fn annotate(&self, event: MetricEvent) -> MetricEvent {
        self.0.iter().fold(event, |event, (name, value)| {
            event.with_value(format!("health.{name}"), *value)
        })
    }
}

/// A running mean over the minibatch steps of one update.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mean {
    sum: f64,
    count: u64,
}

impl Mean {
    pub(crate) fn add(&mut self, value: f64) {
        self.sum += value;
        self.count += 1;
    }

    #[must_use]
    pub(crate) fn value(self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }
}

/// The global L2 norm of `grads` over `module`'s float parameters: the gradient the optimizer is
/// about to apply, before any clipping it performs. It stays on the device, for a caller that
/// reads many steps at once; `None` when no parameter of `module` has a gradient.
#[must_use]
pub(crate) fn grad_norm_tensor<M>(module: &M, grads: &GradientsParams) -> Option<Tensor<1>>
where
    M: Module,
{
    struct SquaredNorm<'a> {
        grads: &'a GradientsParams,
        total: Option<Tensor<1>>,
    }
    impl ModuleVisitor for SquaredNorm<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(grad) = self.grads.get::<D>(param.id) {
                let squares = grad.powi_scalar(2).sum();
                self.total = Some(match self.total.take() {
                    Some(total) => total + squares,
                    None => squares,
                });
            }
        }
    }
    let mut visitor = SquaredNorm { grads, total: None };
    module.visit(&mut visitor);
    visitor.total.map(Tensor::sqrt)
}

/// A running mean of device scalars, read once by [`Self::value`] (one device read however many
/// steps it averaged).
#[derive(Clone, Debug, Default)]
pub(crate) struct DeviceMean {
    sum: Option<Tensor<1>>,
    count: u64,
}

impl DeviceMean {
    /// Add one sample: a one-element tensor, which this detaches from any graph by owning it.
    pub(crate) fn add(&mut self, value: Tensor<1>) {
        self.sum = Some(match self.sum.take() {
            Some(sum) => sum + value,
            None => value,
        });
        self.count += 1;
    }

    /// [`Self::add`] for an optional sample; `None` adds nothing.
    pub(crate) fn add_some(&mut self, value: Option<Tensor<1>>) {
        if let Some(value) = value {
            self.add(value);
        }
    }

    pub(crate) fn value(self) -> crate::Result<Option<f64>> {
        let count = self.count as f64;
        self.sum
            .map(|sum| backend::host_scalar(sum, "device mean").map(|sum| sum / count))
            .transpose()
    }
}

/// The mean and population standard deviation of `values` (`(0, 0)` when empty).
#[must_use]
pub(crate) fn mean_and_std(values: &[f32]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().map(|value| f64::from(*value)).sum::<f64>() / n;
    let variance = values
        .iter()
        .map(|value| (f64::from(*value) - mean).powi(2))
        .sum::<f64>()
        / n;
    (mean, variance.sqrt())
}

/// `1 - Var(target - prediction) / Var(target)`: how much of the return variance the value
/// predictions explain. `None` when the targets do not vary.
#[must_use]
pub(crate) fn explained_variance(prediction: &[f32], target: &[f32]) -> Option<f64> {
    #[must_use]
    fn variance(values: impl Iterator<Item = f64> + Clone) -> f64 {
        let n = values.clone().count() as f64;
        let mean = values.clone().sum::<f64>() / n;
        values.map(|value| (value - mean).powi(2)).sum::<f64>() / n
    }
    if target.is_empty() || prediction.len() != target.len() {
        return None;
    }
    let target_variance = variance(target.iter().map(|value| f64::from(*value)));
    if target_variance <= 0.0 {
        return None;
    }
    let residual_variance = variance(
        prediction
            .iter()
            .zip(target)
            .map(|(prediction, target)| f64::from(*target) - f64::from(*prediction)),
    );
    Some(1.0 - residual_variance / target_variance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toolkit::backend;
    use burn::nn::LinearConfig;
    use burn::tensor::TensorData;

    #[test]
    fn health_drops_non_finite_values_and_prefixes_its_keys() {
        let mut health = Health::default();
        health.push("approx_kl", 0.25);
        health.push("entropy", f64::NAN);
        health.push_mean("clip_fraction", Mean::default());
        let event = health.annotate(MetricEvent::new(3, "train", "ppo.update"));
        assert_eq!(event.values().len(), 1);
        assert_eq!(event.values()["health.approx_kl"], 0.25);
    }

    #[test]
    fn a_device_mean_averages_its_samples_and_is_empty_without_any() {
        let device = backend::device();
        let mut mean = DeviceMean::default();
        assert_eq!(mean.clone().value().expect("device mean read"), None);
        for value in [1.0f32, 2.0, 6.0] {
            mean.add(Tensor::from_data(
                TensorData::new(vec![value], [1]),
                &device,
            ));
        }
        mean.add_some(None);
        assert_eq!(mean.value().expect("device mean read"), Some(3.0));
    }

    #[test]
    fn explained_variance_is_one_for_perfect_predictions_and_none_for_flat_targets() {
        assert_eq!(
            explained_variance(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]),
            Some(1.0)
        );
        assert_eq!(explained_variance(&[0.0, 0.0], &[1.0, 3.0]), Some(0.0));
        assert_eq!(explained_variance(&[1.0, 2.0], &[2.0, 2.0]), None);
    }

    /// The norm is the L2 norm over every parameter's gradient: for `y = w·x + b` with loss `y`,
    /// the gradients are `x` and `1`.
    #[test]
    fn grad_norm_is_the_global_l2_norm_of_the_parameter_gradients() {
        // The layer's lazy init draws from Burn's process-global RNG.
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let layer = LinearConfig::new(2, 1).init(&device);
        let x = Tensor::<2>::from_data(TensorData::new(vec![3.0f32, 4.0], [1, 2]), &device);
        let loss = layer.forward(x).sum();
        let grads = GradientsParams::from_grads::<_>(loss.backward(), &layer);
        let norm = backend::host_scalar(
            grad_norm_tensor::<_>(&layer, &grads).expect("the layer has gradients"),
            "gradient norm",
        )
        .expect("gradient norm read");
        assert!((norm - 26f64.sqrt()).abs() < 1e-5, "norm {norm}");
    }
}
