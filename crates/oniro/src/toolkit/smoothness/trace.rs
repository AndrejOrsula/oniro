//! Collection boundary: independent, bounded executed-action windows for each environment lane.

use super::window;
use super::window::{MAX_DECISIONS, MAX_LANES, MAX_SCALARS, MAX_TOTAL_SCALARS, WindowMetrics};

pub(crate) struct ActionWindows {
    dimensions: usize,
    bounds: Option<Vec<(f32, f32)>>,
    lanes: Vec<Vec<f32>>,
}

impl ActionWindows {
    pub(crate) fn try_new(
        lanes: usize,
        dimensions: usize,
        bounds: Option<&[(f32, f32)]>,
    ) -> crate::Result<Self> {
        if lanes == 0 || lanes > MAX_LANES || dimensions == 0 {
            return Err(window::invalid_window(
                "expected 1..=1024 lanes and nonzero dimensions",
            ));
        }
        let capacity = dimensions
            .checked_mul(MAX_DECISIONS)
            .filter(|&value| value <= MAX_SCALARS)
            .ok_or_else(|| window::invalid_window("lane window exceeds 65536 scalars"))?;
        capacity
            .checked_mul(lanes)
            .filter(|&value| value <= MAX_TOTAL_SCALARS)
            .ok_or_else(|| window::invalid_window("all lane windows exceed 1048576 scalars"))?;
        window::validate_bounds(dimensions, bounds)?;
        Ok(Self {
            dimensions,
            bounds: bounds.map(<[_]>::to_vec),
            lanes: (0..lanes).map(|_| Vec::with_capacity(capacity)).collect(),
        })
    }

    /// Record one successfully executed action. A boundary includes environment termination,
    /// truncation and the caller's episode cap. The returned window must be consumed before
    /// continuing; its final action belongs to that window only.
    pub(crate) fn record(
        &mut self,
        lane: usize,
        action: &[f32],
        boundary: bool,
    ) -> crate::Result<Option<WindowMetrics>> {
        let actions = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| window::invalid_window("lane index outside the collection"))?;
        if action.len() != self.dimensions || action.iter().any(|value| !value.is_finite()) {
            return Err(window::invalid_window(
                "expected one complete, finite action vector",
            ));
        }
        if let Some(bounds) = &self.bounds
            && action
                .iter()
                .zip(bounds)
                .any(|(&value, &(lo, hi))| value < lo || value > hi)
        {
            return Err(window::invalid_window("executed action outside its bounds"));
        }
        actions.extend_from_slice(action);
        if boundary || actions.len() / self.dimensions == MAX_DECISIONS {
            self.flush_lane(lane)
        } else {
            Ok(None)
        }
    }

    /// Close a partial window before interval end or an explicit environment reset.
    pub(crate) fn flush_lane(&mut self, lane: usize) -> crate::Result<Option<WindowMetrics>> {
        let actions = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| window::invalid_window("lane index outside the collection"))?;
        if actions.is_empty() {
            return Ok(None);
        }
        let result = window::measure_window(actions, self.dimensions, self.bounds.as_deref())?;
        actions.clear();
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_boundaries_and_vector_lanes_never_create_differences() {
        let mut traces = ActionWindows::try_new(2, 1, Some(&[(-1.0, 1.0)]))
            .expect("ActionWindows::try_new succeeds");
        for _ in 0..3 {
            assert!(
                traces
                    .record(0, &[-1.0], false)
                    .expect("record succeeds")
                    .is_none()
            );
            assert!(
                traces
                    .record(1, &[1.0], false)
                    .expect("record succeeds")
                    .is_none()
            );
        }
        let first = traces
            .record(0, &[-1.0], true)
            .expect("record succeeds")
            .expect("the inner value is present");
        assert_eq!(first.samples, 4);
        assert_eq!(first.mean.spectral_sm, Some(0.0));
        assert_eq!(first.mean.mean_abs_first_difference, Some(0.0));
        assert_eq!(first.mean.mean_abs_third_difference, Some(0.0));
        assert_eq!(first.mean.saturation_fraction, Some(1.0));
        let other_lane = traces
            .record(1, &[1.0], true)
            .expect("record succeeds")
            .expect("the inner value is present");
        assert_eq!(first, other_lane);

        // After reset the same lane switches sign. No difference may span the reset.
        assert!(
            traces
                .record(0, &[1.0], false)
                .expect("record succeeds")
                .is_none()
        );
        let second = traces
            .record(0, &[1.0], true)
            .expect("record succeeds")
            .expect("the inner value is present");
        assert_eq!(second.samples, 2);
        assert_eq!(second.mean.mean_abs_first_difference, Some(0.0));
        assert_eq!(second.mean.mean_abs_third_difference, None);
    }

    #[test]
    fn full_windows_flush_without_repeating_or_bridging_endpoints() {
        let mut traces =
            ActionWindows::try_new(1, 1, None).expect("ActionWindows::try_new succeeds");
        for _ in 0..255 {
            assert!(
                traces
                    .record(0, &[-1.0], false)
                    .expect("record succeeds")
                    .is_none()
            );
        }
        let full = traces
            .record(0, &[-1.0], false)
            .expect("record succeeds")
            .expect("full window flushes");
        assert_eq!(full.samples, 256);
        assert_eq!(full.mean.mean_abs_first_difference, Some(0.0));
        let next = traces
            .record(0, &[1.0], true)
            .expect("record succeeds")
            .expect("the inner value is present");
        assert_eq!(next.samples, 1);
        assert_eq!(next.mean.mean_abs_first_difference, None);
        assert_eq!(next.mean.spectral_sm, None);
    }

    #[test]
    fn explicit_flush_keeps_partial_windows_and_is_idempotent() {
        let mut traces =
            ActionWindows::try_new(2, 1, None).expect("ActionWindows::try_new succeeds");
        assert!(traces.flush_lane(0).expect("flush_lane succeeds").is_none());
        traces.record(0, &[0.0], false).expect("record succeeds");
        traces.record(1, &[10.0], false).expect("record succeeds");
        traces.record(0, &[2.0], false).expect("record succeeds");
        let partial = traces
            .flush_lane(0)
            .expect("flush_lane succeeds")
            .expect("partial window retained");
        assert_eq!(partial.samples, 2);
        assert_eq!(partial.mean.mean_abs_first_difference, Some(2.0));
        assert!(traces.flush_lane(0).expect("flush_lane succeeds").is_none());
        let other = traces
            .flush_lane(1)
            .expect("flush_lane succeeds")
            .expect("the inner value is present");
        assert_eq!(other.samples, 1);
        assert_eq!(other.mean.mean_abs_first_difference, None);
        traces.flush_lane(2).expect_err("flush_lane is refused");
    }

    #[test]
    fn invalid_records_preserve_prior_history() {
        let mut traces = ActionWindows::try_new(1, 2, Some(&[(-1.0, 1.0), (2.0, 4.0)]))
            .expect("ActionWindows::try_new succeeds");
        traces
            .record(0, &[0.0, 2.0], false)
            .expect("record succeeds");
        for bad in [
            vec![],
            vec![0.0],
            vec![0.0, 2.0, 3.0],
            vec![f32::NAN, 2.0],
            vec![0.0, f32::INFINITY],
            vec![-2.0, 2.0],
            vec![0.0, 5.0],
        ] {
            traces.record(0, &bad, true).expect_err("record is refused");
        }
        traces
            .record(1, &[0.0, 2.0], true)
            .expect_err("record is refused");
        let result = traces
            .record(0, &[1.0, 4.0], true)
            .expect("record succeeds")
            .expect("the inner value is present");
        assert_eq!(result.samples, 2);
        assert_eq!(result.dimensions[0].mean_abs_first_difference, Some(1.0));
        assert_eq!(result.dimensions[1].mean_abs_first_difference, Some(2.0));
        assert_eq!(result.mean.saturation_fraction, Some(0.75));
        assert!(traces.flush_lane(0).expect("flush_lane succeeds").is_none());
    }

    #[test]
    fn construction_checks_shape_bounds_and_total_memory_before_allocation() {
        for (lanes, dimensions) in [
            (0, 1),
            (1, 0),
            (1_025, 1),
            (usize::MAX, 1),
            (1, usize::MAX),
            (1, 257),
            (17, 256),
        ] {
            assert!(ActionWindows::try_new(lanes, dimensions, None).is_err());
        }
        for bounds in [
            vec![],
            vec![(-1.0, 1.0); 2],
            vec![(1.0, -1.0)],
            vec![(1.0, 1.0)],
            vec![(f32::NAN, 1.0)],
            vec![(-1.0, f32::INFINITY)],
        ] {
            assert!(ActionWindows::try_new(1, 1, Some(&bounds)).is_err());
        }
        // Exact caps are permitted: 1024 lanes and 4 MiB of action values respectively.
        ActionWindows::try_new(1_024, 1, None).expect("ActionWindows::try_new succeeds");
        ActionWindows::try_new(16, 256, None).expect("ActionWindows::try_new succeeds");
    }
}
