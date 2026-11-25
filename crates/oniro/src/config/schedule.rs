use crate::validation;
use serde::{Deserialize, Serialize};
use std::f64::consts;

/// Decay shape for a scheduled hyperparameter after warmup.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    Default,
    oniro_derive::ConfigSchemaEnum,
)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ScheduleShape {
    /// Hold the initial value (the final ratio is not read).
    #[default]
    Constant,
    /// Interpolate linearly from the initial value to `initial · final_ratio`.
    Linear,
    /// Half-cosine from the initial value to `initial · final_ratio`.
    Cosine,
}

impl ScheduleShape {
    #[must_use]
    pub(crate) fn is_constant(self) -> bool {
        self == Self::Constant
    }
}

/// Schedule for one hyperparameter, with an optional warmup and decay to a fraction of its initial
/// value.
///
/// The horizon is `[run] schedule_steps` when set, otherwise the run length. Values ramp linearly
/// from zero over the first `warmup` fraction, then follow `shape` from the initial value to
/// `initial · final_ratio`. The default scales every iteration by `1.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduleFamily {
    /// Decay shape after warmup.
    pub shape: ScheduleShape,
    /// The final value as a fraction of the initial one, in `[0, 1]`.
    pub final_ratio: f64,
    /// The warmup's fraction of the horizon, in `[0, 0.5]`.
    pub warmup: f64,
}

impl Default for ScheduleFamily {
    fn default() -> Self {
        Self {
            shape: ScheduleShape::Constant,
            final_ratio: 1.0,
            warmup: 0.0,
        }
    }
}

impl ScheduleFamily {
    /// True when the family scales every iteration by exactly `1.0`.
    #[must_use]
    pub fn is_constant(&self) -> bool {
        self.shape.is_constant() && self.warmup == 0.0
    }

    /// Refuse a final ratio outside `[0, 1]` or a warmup outside `[0, 0.5]`, naming `prefix`'s
    /// keys (`ppo.lr` checks `ppo.lr_final_ratio` and `ppo.lr_warmup`).
    pub(crate) fn validate(&self, prefix: &str) -> crate::Result<()> {
        validation::check_f64(&format!("{prefix}_final_ratio"), self.final_ratio, 0.0, 1.0)?;
        validation::check_f64(&format!("{prefix}_warmup"), self.warmup, 0.0, 0.5)
    }

    /// Multiplier at `position` in a `horizon`-iteration schedule. Warmup reaches `1` on its last
    /// iteration; decay runs from `1` to `final_ratio` at the horizon's last iteration. Positions
    /// past the horizon hold the final value.
    #[must_use]
    pub fn multiplier(&self, position: usize, horizon: usize) -> f64 {
        let horizon = horizon.max(1) as f64;
        let position = (position as f64).min(horizon - 1.0);
        let warmup = if self.warmup > 0.0 {
            ((position + 1.0) / (self.warmup * horizon)).min(1.0)
        } else {
            1.0
        };
        let progress = if horizon > 1.0 {
            position / (horizon - 1.0)
        } else {
            0.0
        };
        let decay_progress = ((progress - self.warmup) / (1.0 - self.warmup)).clamp(0.0, 1.0);
        let ratio = self.final_ratio;
        let decay = match self.shape {
            ScheduleShape::Constant => 1.0,
            ScheduleShape::Linear => 1.0 - (1.0 - ratio) * decay_progress,
            ScheduleShape::Cosine => {
                ratio + (1.0 - ratio) * 0.5 * (1.0 + (consts::PI * decay_progress).cos())
            }
        };
        warmup * decay
    }
}

/// Serde helpers that omit default schedule fields, preserving the evaluation config hash when no
/// schedule is configured.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a reference to the serialized field."
)]
#[must_use]
pub(crate) fn is_constant_shape(shape: &ScheduleShape) -> bool {
    shape.is_constant()
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a reference to the serialized field."
)]
#[must_use]
pub(crate) fn is_one(value: &f64) -> bool {
    *value == 1.0
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a reference to the serialized field."
)]
#[must_use]
pub(crate) fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts;

    #[must_use]
    fn family(shape: ScheduleShape, final_ratio: f64, warmup: f64) -> ScheduleFamily {
        ScheduleFamily {
            shape,
            final_ratio,
            warmup,
        }
    }

    #[test]
    fn the_default_family_scales_every_position_by_exactly_one() {
        let constant = ScheduleFamily::default();
        assert!(constant.is_constant());
        for position in 0..12 {
            assert_eq!(
                constant.multiplier(position, 10).to_bits(),
                1.0f64.to_bits()
            );
        }
        // A constant shape ignores its final ratio.
        assert_eq!(
            family(ScheduleShape::Constant, 0.1, 0.0).multiplier(9, 10),
            1.0
        );
    }

    #[test]
    fn linear_and_cosine_decay_from_one_to_the_final_ratio_over_the_horizon() {
        let linear = family(ScheduleShape::Linear, 0.2, 0.0);
        let cosine = family(ScheduleShape::Cosine, 0.2, 0.0);
        for shape in [linear, cosine] {
            assert_eq!(shape.multiplier(0, 5), 1.0);
            assert!((shape.multiplier(4, 5) - 0.2).abs() < 1e-12);
            assert!((shape.multiplier(2, 5) - 0.6).abs() < 1e-12);
            assert!(
                (shape.multiplier(9, 5) - 0.2).abs() < 1e-12,
                "past the horizon holds"
            );
        }
        assert!((linear.multiplier(1, 5) - 0.8).abs() < 1e-12);
        let quarter = 0.2 + 0.8 * 0.5 * (1.0 + consts::FRAC_PI_4.cos());
        assert!((cosine.multiplier(1, 5) - quarter).abs() < 1e-12);
        // A one-iteration horizon is its own first and last position.
        assert_eq!(linear.multiplier(0, 1), 1.0);
    }

    #[test]
    fn warmup_ramps_to_one_before_the_decay_starts() {
        let warm = family(ScheduleShape::Linear, 0.0, 0.25);
        let multipliers: Vec<f64> = (0..9)
            .map(|position| warm.multiplier(position, 8))
            .collect();
        assert_eq!(multipliers[..2], [0.5, 1.0]);
        assert_eq!(multipliers[7], 0.0);
        assert!(multipliers[2..].windows(2).all(|pair| pair[1] <= pair[0]));
        assert!(!warm.is_constant());
        assert!(!family(ScheduleShape::Constant, 1.0, 0.1).is_constant());
    }

    #[test]
    fn validation_bounds_the_ratio_and_the_warmup() {
        family(ScheduleShape::Cosine, 0.0, 0.5)
            .validate("ppo.lr")
            .expect("validate succeeds");
        let error = family(ScheduleShape::Cosine, 1.5, 0.0)
            .validate("ppo.lr")
            .expect_err("validate is refused");
        assert!(error.to_string().contains("ppo.lr_final_ratio"), "{error}");
        let error = family(ScheduleShape::Linear, 0.5, 0.6)
            .validate("sac.lr")
            .expect_err("validate is refused");
        assert!(error.to_string().contains("sac.lr_warmup"), "{error}");
    }
}
