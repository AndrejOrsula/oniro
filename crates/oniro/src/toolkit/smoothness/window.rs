//! Bounded per-window smoothness metrics and spectral measurement.

use std::f64::consts;
pub(crate) const MAX_DECISIONS: usize = 256;
pub(crate) const MAX_SCALARS: usize = 65_536;
pub(crate) const MAX_LANES: usize = 1_024;
pub(crate) const MAX_TOTAL_SCALARS: usize = 1_048_576;

#[must_use]
pub(super) fn invalid_window(message: &str) -> crate::OniroError {
    crate::OniroError::Component(format!("invalid smoothness window: {message}"))
}

pub(super) fn validate_bounds(
    dimensions: usize,
    bounds: Option<&[(f32, f32)]>,
) -> crate::Result<()> {
    if let Some(bounds) = bounds
        && (bounds.len() != dimensions
            || bounds
                .iter()
                .any(|&(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo >= hi))
    {
        return Err(invalid_window(
            "expected one finite, ordered bound per dimension",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DimensionMetrics {
    pub(crate) spectral_sm: Option<f64>,
    pub(crate) mean_abs_first_difference: Option<f64>,
    pub(crate) mean_abs_third_difference: Option<f64>,
    pub(crate) saturation_fraction: Option<f64>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct WindowMetrics {
    pub(crate) samples: usize,
    pub(crate) dimensions: Vec<DimensionMetrics>,
    pub(crate) mean: DimensionMetrics,
}

/// Measure a time-major action window; `bounds = None` denotes labels without an action box.
pub(crate) fn measure_window(
    actions: &[f32],
    dimensions: usize,
    bounds: Option<&[(f32, f32)]>,
) -> crate::Result<WindowMetrics> {
    let invalid = invalid_window;
    if dimensions == 0 || actions.is_empty() || !actions.len().is_multiple_of(dimensions) {
        return Err(invalid("expected nonempty, complete action vectors"));
    }
    let samples = actions.len() / dimensions;
    if samples > MAX_DECISIONS || actions.len() > MAX_SCALARS {
        return Err(invalid("exceeds 256 decisions or 65536 scalars"));
    }
    if actions.iter().any(|action| !action.is_finite()) {
        return Err(invalid("actions must be finite"));
    }
    validate_bounds(dimensions, bounds)?;
    if let Some(bounds) = bounds
        && actions.iter().enumerate().any(|(i, &action)| {
            let (lo, hi) = bounds[i % dimensions];
            action < lo || action > hi
        })
    {
        return Err(invalid("executed action outside its bounds"));
    }

    let spectral = (samples >= 2).then(|| spectral_smoothness(actions, samples, dimensions));
    let metrics: Vec<_> = (0..dimensions)
        .map(|dimension| {
            let action = |t: usize| f64::from(actions[t * dimensions + dimension]);
            let mean_abs_first_difference = (samples >= 2).then(|| {
                (1..samples)
                    .map(|t| (action(t) - action(t - 1)).abs())
                    .sum::<f64>()
                    / (samples - 1) as f64
            });
            let mean_abs_third_difference = (samples >= 4).then(|| {
                (3..samples)
                    .map(|t| {
                        (action(t) - 3.0 * action(t - 1) + 3.0 * action(t - 2) - action(t - 3))
                            .abs()
                    })
                    .sum::<f64>()
                    / (samples - 3) as f64
            });
            let spectral_sm = spectral.as_ref().map(|spectral| spectral[dimension]);
            let saturation_fraction = bounds.map(|bounds| {
                let (lo, hi) = bounds[dimension];
                (0..samples)
                    .filter(|&t| {
                        let value = actions[t * dimensions + dimension];
                        value == lo || value == hi
                    })
                    .count() as f64
                    / samples as f64
            });
            DimensionMetrics {
                spectral_sm,
                mean_abs_first_difference,
                mean_abs_third_difference,
                saturation_fraction,
            }
        })
        .collect();
    let mean = |field: fn(&DimensionMetrics) -> Option<f64>| {
        metrics
            .iter()
            .map(field)
            .sum::<Option<f64>>()
            .map(|sum| sum / dimensions as f64)
    };
    Ok(WindowMetrics {
        samples,
        mean: DimensionMetrics {
            spectral_sm: mean(|m| m.spectral_sm),
            mean_abs_first_difference: mean(|m| m.mean_abs_first_difference),
            mean_abs_third_difference: mean(|m| m.mean_abs_third_difference),
            saturation_fraction: mean(|m| m.saturation_fraction),
        },
        dimensions: metrics,
    })
}

/// Spectral smoothness of every dimension of a time-major window of at least two samples.
///
/// Each twiddle `(sin, cos)` of `2πkt/N` depends on the bin and the time only, so it is evaluated
/// once per window and shared by every dimension, not once per dimension (a 256-decision,
/// 256-dimension window needed about 8.4 million evaluations). Every dimension still accumulates
/// its terms in the same order as a per-dimension DFT, so the result is bit-identical to it.
#[must_use]
fn spectral_smoothness(actions: &[f32], samples: usize, dimensions: usize) -> Vec<f64> {
    let bins = samples / 2 + 1;
    let first = &actions[..dimensions];
    let mut real = vec![0.0f64; dimensions];
    let mut imaginary = vec![0.0f64; dimensions];
    // Weighted amplitude of bin `k` of dimension `d` at `d * (bins - 1) + k - 1`.
    let mut terms = vec![0.0f64; dimensions * (bins - 1)];
    for k in 1..bins {
        real.fill(0.0);
        imaginary.fill(0.0);
        for (t, row) in actions.chunks_exact(dimensions).enumerate() {
            let phase = consts::TAU * (k * t) as f64 / samples as f64;
            let (sin, cos) = phase.sin_cos();
            let action_slots = real.iter_mut().zip(&mut imaginary).zip(row).zip(first);
            for (((real, imaginary), &action), &start) in action_slots {
                // DC has zero weight. Centering preserves non-DC coefficients and makes
                // constant traces exactly zero, including constants near f32::MAX.
                let centered = f64::from(action) - f64::from(start);
                *real += centered * cos;
                *imaginary -= centered * sin;
            }
        }
        let multiplier = if samples.is_multiple_of(2) && k == samples / 2 {
            1.0
        } else {
            2.0
        };
        let coefficients = real.iter().zip(&imaginary).enumerate();
        for (dimension, (real, imaginary)) in coefficients {
            let amplitude = multiplier * real.hypot(*imaginary) / samples as f64;
            terms[dimension * (bins - 1) + k - 1] = amplitude * (2.0 * k as f64 / samples as f64);
        }
    }
    terms
        .chunks_exact(bins - 1)
        .map(|terms| terms.iter().sum::<f64>() / bins as f64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts;

    /// The per-dimension DFT that `spectral_smoothness` replaced, kept as its bit-level oracle.
    #[must_use]
    fn spectral_reference(actions: &[f32], dimensions: usize, dimension: usize) -> f64 {
        let samples = actions.len() / dimensions;
        let action = |t: usize| f64::from(actions[t * dimensions + dimension]);
        let bins = samples / 2 + 1;
        (1..bins)
            .map(|k| {
                let (mut real, mut imaginary) = (0.0, 0.0);
                for t in 0..samples {
                    let phase = consts::TAU * (k * t) as f64 / samples as f64;
                    let (sin, cos) = phase.sin_cos();
                    let centered = action(t) - action(0);
                    real += centered * cos;
                    imaginary -= centered * sin;
                }
                let multiplier = if samples.is_multiple_of(2) && k == samples / 2 {
                    1.0
                } else {
                    2.0
                };
                let amplitude = multiplier * real.hypot(imaginary) / samples as f64;
                amplitude * (2.0 * k as f64 / samples as f64)
            })
            .sum::<f64>()
            / bins as f64
    }

    #[test]
    fn shared_twiddles_match_the_per_dimension_dft_bit_for_bit() {
        // A fixed LCG spreads values over several magnitudes and both signs; the shapes cover
        // the shortest window, odd and even lengths, a single dimension and the decision cap.
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit - 0.5) * 10f32.powi(((state >> 32) % 7) as i32 - 3)
        };
        for (samples, dimensions) in [(2, 1), (3, 2), (8, 3), (17, 5), (255, 7), (256, 16)] {
            let actions: Vec<f32> = (0..samples * dimensions).map(|_| next()).collect();
            let measured =
                measure_window(&actions, dimensions, None).expect("measure_window succeeds");
            for (dimension, metrics) in measured.dimensions.iter().enumerate() {
                let expected = spectral_reference(&actions, dimensions, dimension);
                assert_eq!(
                    metrics.spectral_sm.map(f64::to_bits),
                    Some(expected.to_bits()),
                    "{samples} samples, {dimensions} dimensions, dimension {dimension}"
                );
            }
        }
    }

    fn close(actual: Option<f64>, expected: f64) {
        let actual = actual.expect("metric has enough samples");
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn quarter_rate_sine_has_analytic_metrics() {
        // Unit sine, N=8, bin k=2: one-sided amplitude 1, normalized frequency 1/2,
        // K=5 bins. Sm=0.1. Every first difference has magnitude 1, every third 2.
        let measured = measure_window(
            &[0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0],
            1,
            Some(&[(-2.0, 2.0)]),
        )
        .expect("measure_window succeeds");
        assert_eq!(measured.samples, 8);
        assert_eq!(measured.dimensions.len(), 1);
        close(measured.mean.spectral_sm, 0.1);
        close(measured.mean.mean_abs_first_difference, 1.0);
        close(measured.mean.mean_abs_third_difference, 2.0);
        close(measured.mean.saturation_fraction, 0.0);
        assert_eq!(measured.mean, measured.dimensions[0]);
    }

    #[test]
    fn analytic_signals_cover_dc_nyquist_and_odd_length_spectra() {
        for (constant, saturation) in [(0.25, 0.0), (1.0, 1.0), (-1.0, 1.0)] {
            let measured = measure_window(&[constant; 8], 1, Some(&[(-1.0, 1.0)]))
                .expect("measure_window succeeds");
            close(measured.mean.spectral_sm, 0.0);
            close(measured.mean.mean_abs_first_difference, 0.0);
            close(measured.mean.mean_abs_third_difference, 0.0);
            close(measured.mean.saturation_fraction, saturation);
        }

        // Nyquist must appear once, not be dropped or doubled. N=8, K=5, amplitude=1.
        let square = measure_window(&[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], 1, None)
            .expect("measure_window succeeds");
        close(square.mean.spectral_sm, 0.2);
        close(square.mean.mean_abs_first_difference, 2.0);
        close(square.mean.mean_abs_third_difference, 8.0);
        assert_eq!(square.mean.saturation_fraction, None);

        // N=5 impulse: both non-DC amplitudes=2/5; weights=2/5,4/5; K=3.
        let impulse =
            measure_window(&[1.0, 0.0, 0.0, 0.0, 0.0], 1, None).expect("measure_window succeeds");
        close(impulse.mean.spectral_sm, 0.16);
        close(impulse.mean.mean_abs_first_difference, 0.25);
        close(impulse.mean.mean_abs_third_difference, 0.5);

        let ramp =
            measure_window(&[0.0, 1.0, 2.0, 3.0, 4.0], 1, None).expect("measure_window succeeds");
        close(ramp.mean.mean_abs_first_difference, 1.0);
        close(ramp.mean.mean_abs_third_difference, 0.0);
    }

    #[test]
    fn short_windows_and_independent_dimensions_keep_missing_values_explicit() {
        let one = measure_window(&[0.0, 4.0], 2, Some(&[(-1.0, 1.0), (2.0, 4.0)]))
            .expect("measure_window succeeds");
        assert_eq!(one.samples, 1);
        assert_eq!(one.mean.spectral_sm, None);
        assert_eq!(one.mean.mean_abs_first_difference, None);
        assert_eq!(one.mean.mean_abs_third_difference, None);
        close(one.mean.saturation_fraction, 0.5);

        let two = measure_window(&[-1.0, 1.0], 1, None).expect("measure_window succeeds");
        close(two.mean.spectral_sm, 0.5);
        close(two.mean.mean_abs_first_difference, 2.0);
        assert_eq!(two.mean.mean_abs_third_difference, None);
        let three = measure_window(&[0.0, 1.0, 0.0], 1, None).expect("measure_window succeeds");
        assert_eq!(three.mean.mean_abs_third_difference, None);

        // A constant coordinate and a Nyquist coordinate, interleaved by decision.
        // Crossing coordinates or averaging actions first would change these answers.
        let multi = measure_window(
            &[4.0, -1.0, 4.0, 1.0, 4.0, -1.0, 4.0, 1.0],
            2,
            Some(&[(2.0, 4.0), (-2.0, 2.0)]),
        )
        .expect("measure_window succeeds");
        close(multi.dimensions[0].spectral_sm, 0.0);
        close(multi.dimensions[1].spectral_sm, 1.0 / 3.0);
        close(multi.mean.spectral_sm, 1.0 / 6.0);
        close(multi.mean.mean_abs_first_difference, 1.0);
        close(multi.mean.mean_abs_third_difference, 4.0);
        close(multi.mean.saturation_fraction, 0.5);
    }

    #[test]
    fn invalid_windows_are_refused_and_resource_limits_are_inclusive() {
        for (actions, dimensions) in [
            (vec![], 1),
            (vec![0.0], 0),
            (vec![0.0], usize::MAX),
            (vec![0.0; 3], 2),
            (vec![f32::NAN], 1),
            (vec![f32::INFINITY], 1),
            (vec![f32::NEG_INFINITY], 1),
            (vec![0.0; 257], 1),
            (vec![0.0; 65_537], 65_537),
        ] {
            measure_window(&actions, dimensions, None).expect_err("measure_window is refused");
        }
        for bounds in [
            vec![],
            vec![(-1.0, 1.0); 2],
            vec![(1.0, 1.0)],
            vec![(1.0, -1.0)],
            vec![(f32::NAN, 1.0)],
            vec![(-1.0, f32::NAN)],
            vec![(f32::NEG_INFINITY, 1.0)],
            vec![(-1.0, f32::INFINITY)],
            vec![(0.5, 1.0)],
            vec![(-1.0, -0.5)],
        ] {
            measure_window(&[0.0], 1, Some(&bounds)).expect_err("measure_window is refused");
        }
        let largest_window = measure_window(&[0.0; 256], 1, None).expect("measure_window succeeds");
        assert_eq!(largest_window.samples, 256);
        close(largest_window.mean.spectral_sm, 0.0);
        let largest_input =
            measure_window(&vec![0.0; 65_536], 65_536, None).expect("measure_window succeeds");
        assert_eq!(largest_input.dimensions.len(), 65_536);
        assert_eq!(largest_input.mean.spectral_sm, None);
    }

    #[test]
    fn finite_extremes_do_not_overflow_and_translation_preserves_differences() {
        let constant = measure_window(&[f32::MAX; 4], 1, None).expect("measure_window succeeds");
        close(constant.mean.spectral_sm, 0.0);
        close(constant.mean.mean_abs_first_difference, 0.0);
        close(constant.mean.mean_abs_third_difference, 0.0);

        let extreme = measure_window(&[-f32::MAX, f32::MAX, -f32::MAX, f32::MAX], 1, None)
            .expect("measure_window succeeds");
        let magnitude = f64::from(f32::MAX);
        close(extreme.mean.spectral_sm.map(|x| x / magnitude), 1.0 / 3.0);
        close(
            extreme
                .mean
                .mean_abs_first_difference
                .map(|x| x / magnitude),
            2.0,
        );
        close(
            extreme
                .mean
                .mean_abs_third_difference
                .map(|x| x / magnitude),
            8.0,
        );

        let original =
            measure_window(&[0.0, 1.0, 0.0, -1.0], 1, None).expect("measure_window succeeds");
        let translated =
            measure_window(&[100.0, 101.0, 100.0, 99.0], 1, None).expect("measure_window succeeds");
        assert_eq!(original, translated);
    }
}
