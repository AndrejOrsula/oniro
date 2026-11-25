//! Bounded collection plus sample-weighted aggregation for one measurement interval.

use super::trace::ActionWindows;
use super::window;
use super::window::{DimensionMetrics, MAX_DECISIONS, WindowMetrics};
use std::mem;

/// The pooled interval event's name.
pub(crate) const EVENT: &str = "action.smoothness";
/// One evaluation episode's event: the pooled keys plus its `lane` and `episode` (index within
/// that lane). Emitted only by a collector with episode accounting, never into `metrics.jsonl`.
pub(crate) const EPISODE_EVENT: &str = "action.smoothness.episode";
/// The number of episodes a collector with episode accounting closed (`count`), including those
/// past its retention limit, so a caller can prove its episode stream matches its returns.
pub(crate) const EPISODE_COUNT_EVENT: &str = "action.smoothness.episode_count";

#[derive(Clone, Default)]
struct Counts {
    windows: u64,
    decisions: u64,
    spectral_decisions: u64,
    first_differences: u64,
    third_differences: u64,
    saturation_decisions: u64,
}

/// Sample-weighted sums over the windows of one scope: a whole interval, or one episode.
#[derive(Clone)]
pub(crate) struct Aggregate {
    counts: Counts,
    sums: Vec<DimensionMetrics>,
}

impl Aggregate {
    pub(crate) fn new(dimensions: usize) -> Self {
        Self {
            counts: Counts::default(),
            sums: vec![DimensionMetrics::default(); dimensions],
        }
    }

    fn add(&mut self, window: &WindowMetrics) -> crate::Result<()> {
        let samples = window.samples as u64;
        let spectral = if window.mean.spectral_sm.is_some() {
            samples
        } else {
            0
        };
        let first = samples.saturating_sub(1);
        let third = samples.saturating_sub(3);
        let saturation = if window.mean.saturation_fraction.is_some() {
            samples
        } else {
            0
        };
        // MetricEvent's numeric values are f64. Keep counters exactly representable rather
        // than silently rounding long-running collection counts at the persistence boundary.
        let increment = |count: u64, by: u64| {
            count
                .checked_add(by)
                .filter(|&value| value <= 1 << 53)
                .ok_or_else(|| {
                    window::invalid_window("measurement count exceeds exact f64 integer range")
                })
        };
        let counts = Counts {
            windows: increment(self.counts.windows, 1)?,
            decisions: increment(self.counts.decisions, samples)?,
            spectral_decisions: increment(self.counts.spectral_decisions, spectral)?,
            first_differences: increment(self.counts.first_differences, first)?,
            third_differences: increment(self.counts.third_differences, third)?,
            saturation_decisions: increment(self.counts.saturation_decisions, saturation)?,
        };
        for (sum, metric) in self.sums.iter_mut().zip(&window.dimensions) {
            let add = |sum: &mut Option<f64>, value: Option<f64>, weight: u64| {
                if let Some(value) = value {
                    *sum = Some(sum.unwrap_or(0.0) + value * weight as f64);
                }
            };
            add(&mut sum.spectral_sm, metric.spectral_sm, spectral);
            add(
                &mut sum.mean_abs_first_difference,
                metric.mean_abs_first_difference,
                first,
            );
            add(
                &mut sum.mean_abs_third_difference,
                metric.mean_abs_third_difference,
                third,
            );
            add(
                &mut sum.saturation_fraction,
                metric.saturation_fraction,
                saturation,
            );
        }
        self.counts = counts;
        Ok(())
    }

    /// Merge one already-completed interval using the denominators it recorded. The candidate
    /// clone keeps malformed input and counter overflow from changing the accepted aggregate.
    #[expect(
        clippy::cast_sign_loss,
        reason = "The parser validates finite nonnegative exact-integer f64 counts below the u64 limit before conversion."
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "validates and merges action smoothness metric events"
    )]
    pub(crate) fn add_event(&mut self, event: &crate::MetricEvent) -> crate::Result<()> {
        type MetricField = fn(&mut DimensionMetrics) -> &mut Option<f64>;
        let refuse = |message: &str| {
            crate::OniroError::InvalidConfig(format!("invalid browser smoothness event: {message}"))
        };
        if event.phase() != "train" || event.name() != EVENT {
            return Err(refuse("expected a train action.smoothness event"));
        }
        let values = event.values();
        if values.values().any(|value| !value.is_finite()) {
            return Err(refuse("event contains a non-finite value"));
        }
        let integer = |name: &str| -> crate::Result<u64> {
            let value = values
                .get(name)
                .copied()
                .ok_or_else(|| refuse("missing count"))?;
            if !value.is_finite()
                || value < 0.0
                || value.fract() != 0.0
                || value > (1_u64 << 53) as f64
            {
                return Err(refuse("count is not an exact nonnegative f64 integer"));
            }
            Ok(value as u64)
        };
        let dimensions = integer("dimensions")?;
        if dimensions == 0 || usize::try_from(dimensions).ok() != Some(self.sums.len()) {
            return Err(refuse("dimension count does not match the aggregate"));
        }
        let version = values.get("version").copied();
        let window_decisions = values.get("window_decisions").copied();
        if version != Some(1.0) || window_decisions != Some(MAX_DECISIONS as f64) {
            return Err(refuse("unsupported metric version or window size"));
        }
        let incoming = Counts {
            windows: integer("windows")?,
            decisions: integer("decisions")?,
            spectral_decisions: integer("spectral_decisions")?,
            first_differences: integer("first_differences")?,
            third_differences: integer("third_differences")?,
            saturation_decisions: integer("saturation_decisions")?,
        };
        if incoming.windows > incoming.decisions
            || incoming.spectral_decisions > incoming.decisions
            || incoming.first_differences > incoming.decisions
            || incoming.third_differences > incoming.decisions
            || incoming.saturation_decisions > incoming.decisions
        {
            return Err(refuse("metric denominator exceeds decisions"));
        }
        Self::validate_window_counts(&incoming)
            .map_err(|()| refuse("counts cannot come from windows of 1..=256 decisions"))?;
        let add_count = |a: u64, b: u64| {
            a.checked_add(b)
                .filter(|&count| count <= 1 << 53)
                .ok_or_else(|| refuse("pooled count exceeds the exact f64 integer range"))
        };
        let mut candidate = self.clone();
        let count_pairs = [
            (&mut candidate.counts.windows, incoming.windows),
            (&mut candidate.counts.decisions, incoming.decisions),
            (
                &mut candidate.counts.spectral_decisions,
                incoming.spectral_decisions,
            ),
            (
                &mut candidate.counts.first_differences,
                incoming.first_differences,
            ),
            (
                &mut candidate.counts.third_differences,
                incoming.third_differences,
            ),
            (
                &mut candidate.counts.saturation_decisions,
                incoming.saturation_decisions,
            ),
        ];
        for (count, by) in count_pairs {
            *count = add_count(*count, by)?;
        }

        let metrics: [(&str, u64, MetricField); 4] = [
            ("spectral_sm", incoming.spectral_decisions, |m| {
                &mut m.spectral_sm
            }),
            (
                "mean_abs_first_difference",
                incoming.first_differences,
                |m| &mut m.mean_abs_first_difference,
            ),
            (
                "mean_abs_third_difference",
                incoming.third_differences,
                |m| &mut m.mean_abs_third_difference,
            ),
            ("saturation_fraction", incoming.saturation_decisions, |m| {
                &mut m.saturation_fraction
            }),
        ];
        for (name, weight, field) in metrics {
            let mut dimension_mean = 0.0;
            for index in 0..candidate.sums.len() {
                let key = format!("dimension.{index}.{name}");
                let value = values.get(&key).copied();
                if weight == 0 {
                    if value.is_some() {
                        return Err(refuse("metric is present with a zero denominator"));
                    }
                    continue;
                }
                let value = value
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| refuse("metric is missing or non-finite"))?;
                let sum = field(&mut candidate.sums[index]);
                let next = sum.unwrap_or(0.0) + value * weight as f64;
                if !next.is_finite() {
                    return Err(refuse("pooled metric sum is non-finite"));
                }
                *sum = Some(next);
                dimension_mean += value;
            }
            if weight > 0 {
                let reported = values
                    .get(name)
                    .copied()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| refuse("dimension mean is missing or non-finite"))?;
                if (reported - dimension_mean / candidate.sums.len() as f64).abs() > 1e-10 {
                    return Err(refuse("dimension mean does not match its dimensions"));
                }
            } else if values.contains_key(name) {
                return Err(refuse("dimension mean is present with a zero denominator"));
            }
        }
        *self = candidate;
        Ok(())
    }

    fn validate_window_counts(counts: &Counts) -> Result<(), ()> {
        let windows = i128::from(counts.windows);
        let decisions = i128::from(counts.decisions);
        let spectral = i128::from(counts.spectral_decisions);
        let first = i128::from(counts.first_differences);
        let third = i128::from(counts.third_differences);
        let saturation = i128::from(counts.saturation_decisions);
        if first != decisions - windows || (saturation != 0 && saturation != decisions) {
            return Err(());
        }

        // A length-one window is the only one without spectral output. The difference between
        // decisions and spectral decisions therefore counts length-one windows.
        let length_one = decisions - spectral;
        if !(0..=windows).contains(&length_one) {
            return Err(());
        }

        // Let n2 be the number of length-two windows and r the number of length-3..=256 windows.
        // The third-difference denominator is the sum of max(N - 3, 0), which determines n2;
        // the residual decisions must then fit r bounded windows.
        let length_two = third - decisions + 3 * windows - 2 * length_one;
        let at_least_three = windows - length_one - length_two;
        if !(0..=windows - length_one).contains(&length_two) || at_least_three < 0 {
            return Err(());
        }
        let remaining_decisions = decisions - length_one - 2 * length_two;
        if remaining_decisions < 3 * at_least_three
            || remaining_decisions > i128::from(MAX_DECISIONS as u64) * at_least_three
        {
            return Err(());
        }
        Ok(())
    }

    /// Write this scope's versioned keys (counts, per-dimension and mean metrics) onto `event`.
    pub(crate) fn values(&self, event: crate::MetricEvent) -> crate::Result<crate::MetricEvent> {
        type Field = fn(&DimensionMetrics) -> Option<f64>;
        let mut event = event
            .with_value("version", 1.0)
            .with_value("dimensions", self.sums.len() as f64)
            .with_value("window_decisions", MAX_DECISIONS as f64)
            .with_value("windows", self.counts.windows as f64)
            .with_value("decisions", self.counts.decisions as f64)
            .with_value("spectral_decisions", self.counts.spectral_decisions as f64)
            .with_value("first_differences", self.counts.first_differences as f64)
            .with_value("third_differences", self.counts.third_differences as f64)
            .with_value(
                "saturation_decisions",
                self.counts.saturation_decisions as f64,
            );
        let metrics: [(&str, u64, Field); 4] = [
            ("spectral_sm", self.counts.spectral_decisions, |m| {
                m.spectral_sm
            }),
            (
                "mean_abs_first_difference",
                self.counts.first_differences,
                |m| m.mean_abs_first_difference,
            ),
            (
                "mean_abs_third_difference",
                self.counts.third_differences,
                |m| m.mean_abs_third_difference,
            ),
            (
                "saturation_fraction",
                self.counts.saturation_decisions,
                |m| m.saturation_fraction,
            ),
        ];
        for (name, count, value) in metrics {
            if count == 0 {
                continue;
            }
            let mut mean = 0.0;
            for (index, dimension) in self.sums.iter().enumerate() {
                let metric = value(dimension)
                    .ok_or_else(|| window::invalid_window("inconsistent metric availability"))?
                    / count as f64;
                mean += metric;
                event = event.with_value(format!("dimension.{index}.{name}"), metric);
            }
            event = event.with_value(name, mean / self.sums.len() as f64);
        }
        Ok(event)
    }
}

/// Opt-in per-(lane, episode) accounting for an evaluation tap. Every window of a lane joins that
/// lane's open episode; only [`ActionMeasurements::end_episode`] closes it, never a window cap.
struct Episodes {
    /// Records retained per lane and emitted in total, lane-major.
    limit: usize,
    /// Every episode closed so far, retained or not.
    closed: u64,
    open: Vec<Aggregate>,
    retained: Vec<Vec<Aggregate>>,
    /// Episodes closed per lane, retained or not.
    per_lane: Vec<u64>,
}

impl Episodes {
    /// Close `lane`'s open episode as its next one. A record is retained only while it can
    /// still fall inside the emitted lane-major `limit` prefix: the lanes before it already
    /// retain records that only grow, so anything past `limit` minus their count is dropped.
    fn close(&mut self, lane: usize, dimensions: usize) {
        let mut episode = Some(mem::replace(
            &mut self.open[lane],
            Aggregate::new(dimensions),
        ));
        let mut before = 0;
        for (index, retained) in self.retained.iter_mut().enumerate() {
            let room = self.limit.saturating_sub(before);
            retained.truncate(room);
            if index == lane && retained.len() < room {
                retained.extend(episode.take());
            }
            before += retained.len();
        }
        self.per_lane[lane] += 1;
        self.closed += 1;
    }
}

/// No buffers or coordinate conversion exist on a caller's `None` (disabled) branch.
pub(crate) struct ActionMeasurements {
    windows: ActionWindows,
    lanes: usize,
    bounds: Option<Vec<(f32, f32)>>,
    total: Aggregate,
    episodes: Option<Episodes>,
}

impl ActionMeasurements {
    pub(crate) fn try_new(lanes: usize, bounds: Option<&[(f32, f32)]>) -> crate::Result<Self> {
        let dimensions = bounds.map_or(1, <[_]>::len);
        let windows = ActionWindows::try_new(lanes, dimensions, bounds)?;
        Ok(Self {
            windows,
            lanes,
            bounds: bounds.map(<[_]>::to_vec),
            total: Aggregate::new(dimensions),
            episodes: None,
        })
    }

    /// The greedy-evaluation tap uses one sequential lane and counts at most `episodes`
    /// episodes, armed only when the caller passed a sink. `bounds` runs only then, so a disabled
    /// tap computes no bounds and allocates nothing.
    pub(crate) fn for_evaluation(
        sink: Option<&[crate::MetricEvent]>,
        episodes: usize,
        bounds: impl FnOnce() -> crate::Result<Option<Vec<(f32, f32)>>>,
    ) -> crate::Result<Option<Self>> {
        match sink {
            Some(_) => Ok(Some(
                Self::try_new(1, bounds()?.as_deref())?.with_episodes(episodes),
            )),
            None => Ok(None),
        }
    }

    /// Close a [`Self::for_evaluation`] tap into its sink (no-op when either is absent).
    pub(crate) fn finish_evaluation(
        measurements: Option<Self>,
        sink: Option<&mut Vec<crate::MetricEvent>>,
    ) -> crate::Result<()> {
        if let (Some(measurements), Some(events)) = (measurements, sink) {
            measurements.finish_into(0, events)?;
        }
        Ok(())
    }

    /// Opt in to per-episode accounting (evaluation taps only; training intervals never call it,
    /// so their events and allocations are unchanged). At most `limit` closed episodes are
    /// retained per lane and emitted in total, as the lane-major prefix; every closed episode is
    /// still counted.
    pub(crate) fn with_episodes(mut self, limit: usize) -> Self {
        let dimensions = self.total.sums.len();
        self.episodes = Some(Episodes {
            limit,
            closed: 0,
            open: vec![Aggregate::new(dimensions); self.lanes],
            retained: vec![Vec::new(); self.lanes],
            per_lane: vec![0; self.lanes],
        });
        self
    }

    pub(crate) fn record(
        &mut self,
        lane: usize,
        action: &[f32],
        boundary: bool,
    ) -> crate::Result<()> {
        if let Some(window) = self.windows.record(lane, action, boundary)? {
            self.add(lane, &window)?;
        }
        Ok(())
    }

    /// Record an executed action after clamping it into this collection's box, the clip the
    /// environment applies, so a bounded policy mean rounded one ulp past a bound is measured as
    /// the action the environment ran. In-box values are unchanged (a clamp is an exact
    /// selection), and a non-finite value stays non-finite and is refused by the window.
    pub(crate) fn record_executed(
        &mut self,
        lane: usize,
        action: &[f32],
        boundary: bool,
    ) -> crate::Result<()> {
        match &self.bounds {
            Some(bounds) if bounds.len() == action.len() => {
                let executed: Vec<f32> = action
                    .iter()
                    .zip(bounds)
                    .map(|(&value, &(low, high))| value.clamp(low, high))
                    .collect();
                self.record(lane, &executed, boundary)
            }
            _ => self.record(lane, action, boundary),
        }
    }

    /// Close a lane before an explicit reset, retaining its partial window in this interval.
    pub(crate) fn flush_lane(&mut self, lane: usize) -> crate::Result<()> {
        if let Some(window) = self.windows.flush_lane(lane)? {
            self.add(lane, &window)?;
        }
        Ok(())
    }

    /// Close a lane at an episode end: [`Self::flush_lane`], then, with episode accounting, close
    /// that lane's open episode (possibly empty) as its next episode. Without accounting this is
    /// exactly [`Self::flush_lane`].
    pub(crate) fn end_episode(&mut self, lane: usize) -> crate::Result<()> {
        self.flush_lane(lane)?;
        let dimensions = self.total.sums.len();
        if let Some(episodes) = self.episodes.as_mut() {
            episodes.close(lane, dimensions);
        }
        Ok(())
    }

    /// The resident evaluation return rule: a lane that never closed an episode contributes its
    /// whole window as one episode. Ends that lane's open episode; other lanes' trailing partial
    /// episodes stay open and are dropped at finish, as their returns are. No-op without
    /// accounting.
    #[cfg_attr(
        not(any(feature = "wedge", test)),
        expect(dead_code, reason = "only the `wedge` feature and tests use this item")
    )]
    pub(crate) fn end_lanes_without_episodes(&mut self) -> crate::Result<()> {
        if self.episodes.is_none() {
            return Ok(());
        }
        // Flush every lane first, in lane order, so the pooled sums take the final windows in
        // exactly the order `close` adds them without episode accounting (f64 addition is not
        // associative, so the pooled summary stays bit-identical).
        for lane in 0..self.lanes {
            self.flush_lane(lane)?;
        }
        let dimensions = self.total.sums.len();
        if let Some(episodes) = self.episodes.as_mut() {
            for lane in 0..self.lanes {
                if episodes.per_lane[lane] == 0 {
                    episodes.close(lane, dimensions);
                }
            }
        }
        Ok(())
    }

    fn add(&mut self, lane: usize, window: &WindowMetrics) -> crate::Result<()> {
        self.total.add(window)?;
        // An episode's counts never exceed the interval's, so this cannot fail after the pooled
        // add succeeded.
        if let Some(episodes) = self.episodes.as_mut() {
            episodes.open[lane].add(window)?;
        }
        Ok(())
    }

    /// End the interval in place and re-arm an empty one with the same lanes and bounds, for a
    /// long-lived owner (the model-based agents) that measures one interval per round.
    pub(crate) fn finish_interval(&mut self, step: u64) -> crate::Result<crate::MetricEvent> {
        debug_assert!(
            self.episodes.is_none(),
            "episode accounting is evaluation-only and spans one interval"
        );
        let next = Self::try_new(self.lanes, self.bounds.as_deref())?;
        mem::replace(self, next).finish(step)
    }

    /// End the interval, retaining short tails while never bridging lane or reset boundaries.
    pub(crate) fn finish(self, step: u64) -> crate::Result<crate::MetricEvent> {
        Ok(self.close(step)?.0)
    }

    /// [`Self::finish`] into `events`, followed, with episode accounting, by one
    /// [`EPISODE_COUNT_EVENT`] and the retained [`EPISODE_EVENT`]s in lane-major order (lane,
    /// then episode within lane). Open (trailing partial) episodes are not emitted.
    pub(crate) fn finish_into(
        self,
        step: u64,
        events: &mut Vec<crate::MetricEvent>,
    ) -> crate::Result<()> {
        let (pooled, episodes) = self.close(step)?;
        events.push(pooled);
        let Some(episodes) = episodes else {
            return Ok(());
        };
        events.push(
            crate::MetricEvent::new(step, "train", EPISODE_COUNT_EVENT)
                .with_value("count", episodes.closed as f64),
        );
        let records = episodes
            .retained
            .iter()
            .enumerate()
            .flat_map(|(lane, retained)| {
                retained
                    .iter()
                    .enumerate()
                    .map(move |(index, episode)| (lane, index, episode))
            })
            .take(episodes.limit);
        for (lane, index, episode) in records {
            events.push(
                episode.values(
                    crate::MetricEvent::new(step, "train", EPISODE_EVENT)
                        .with_value("lane", lane as f64)
                        .with_value("episode", index as f64),
                )?,
            );
        }
        Ok(())
    }

    fn close(mut self, step: u64) -> crate::Result<(crate::MetricEvent, Option<Episodes>)> {
        for lane in 0..self.lanes {
            self.flush_lane(lane)?;
        }
        let event = self
            .total
            .values(crate::MetricEvent::new(step, "train", EVENT))?;
        Ok((event, self.episodes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn short_and_long_windows_use_their_valid_sample_weights() {
        let mut measurements = ActionMeasurements::try_new(1, Some(&[(0.0, 2.0)]))
            .expect("ActionMeasurements::try_new succeeds");
        measurements
            .record(0, &[0.0], false)
            .expect("record succeeds");
        measurements
            .record(0, &[2.0], true)
            .expect("record succeeds");
        for _ in 0..4 {
            measurements
                .record(0, &[1.0], false)
                .expect("record succeeds");
        }
        let event = measurements.finish(9).expect("finish succeeds");
        let values = event.values();
        assert_eq!(event.step(), 9);
        assert_eq!(event.phase(), "train");
        assert_eq!(values["windows"], 2.0);
        assert_eq!(values["decisions"], 6.0);
        assert_eq!(values["spectral_decisions"], 6.0);
        assert_eq!(values["first_differences"], 4.0);
        assert_eq!(values["third_differences"], 1.0);
        assert_eq!(values["saturation_decisions"], 6.0);
        // N=2 [0,2] has Sm=1/2, first difference=2 and saturation=1.
        // N=4 [1,1,1,1] has all zero metrics. Their denominators differ.
        assert!((values["spectral_sm"] - 1.0 / 6.0).abs() < 1e-12);
        assert_eq!(values["mean_abs_first_difference"], 0.5);
        assert_eq!(values["mean_abs_third_difference"], 0.0);
        assert!((values["saturation_fraction"] - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(values["dimension.0.spectral_sm"], values["spectral_sm"]);
    }

    #[test]
    fn version_one_multidimensional_output_has_exact_keys_and_a_bounded_window() {
        let bounds = [(-1.0, 1.0), (-1.0, 1.0)];
        let mut measurements = ActionMeasurements::try_new(1, Some(&bounds))
            .expect("ActionMeasurements::try_new succeeds");
        for step in 0..257 {
            let first = if step % 2 == 0 { -1.0 } else { 0.0 };
            measurements
                .record(0, &[first, 0.5], false)
                .expect("record succeeds");
        }
        let event = measurements.finish(0).expect("finish succeeds");
        let values = event.values();
        let mut expected = [
            "version",
            "dimensions",
            "window_decisions",
            "windows",
            "decisions",
            "spectral_decisions",
            "first_differences",
            "third_differences",
            "saturation_decisions",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
        for metric in [
            "spectral_sm",
            "mean_abs_first_difference",
            "mean_abs_third_difference",
            "saturation_fraction",
        ] {
            expected.insert(metric.to_owned());
            for dimension in 0..2 {
                expected.insert(format!("dimension.{dimension}.{metric}"));
            }
        }
        assert_eq!(values.keys().cloned().collect::<BTreeSet<_>>(), expected);
        assert_eq!(values["version"], 1.0);
        assert_eq!(values["dimensions"], 2.0);
        assert_eq!(values["window_decisions"], 256.0);
        assert_eq!(values["windows"], 2.0);
        assert_eq!(values["decisions"], 257.0);
    }

    #[test]
    fn unavailable_metrics_are_omitted_and_empty_collection_is_explicit() {
        let mut measurements =
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
        measurements
            .record(0, &[7.0], true)
            .expect("record succeeds");
        let event = measurements.finish(0).expect("finish succeeds");
        assert_eq!(event.values()["decisions"], 1.0);
        assert_eq!(event.values()["spectral_decisions"], 0.0);
        assert_eq!(event.values()["first_differences"], 0.0);
        assert_eq!(event.values()["third_differences"], 0.0);
        assert_eq!(event.values()["saturation_decisions"], 0.0);
        let always = [
            "version",
            "dimensions",
            "window_decisions",
            "windows",
            "decisions",
            "spectral_decisions",
            "first_differences",
            "third_differences",
            "saturation_decisions",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
        assert_eq!(
            event.values().keys().cloned().collect::<BTreeSet<_>>(),
            always
        );
        for key in [
            "spectral_sm",
            "mean_abs_first_difference",
            "mean_abs_third_difference",
            "saturation_fraction",
        ] {
            assert!(!event.values().contains_key(key));
            assert!(!event.values().contains_key(&format!("dimension.0.{key}")));
        }
        let empty = ActionMeasurements::try_new(1, None)
            .expect("ActionMeasurements::try_new succeeds")
            .finish(0)
            .expect("finish succeeds");
        assert_eq!(empty.values()["windows"], 0.0);
        assert_eq!(empty.values()["decisions"], 0.0);
        assert!(!empty.values().contains_key("spectral_sm"));
    }

    #[test]
    fn finish_interval_cuts_lanes_and_rearms_with_the_same_bounds() {
        let mut measurements = ActionMeasurements::try_new(2, Some(&[(-1.0, 1.0)]))
            .expect("ActionMeasurements::try_new succeeds");
        measurements
            .record(0, &[1.0], false)
            .expect("record succeeds");
        measurements
            .record(1, &[0.0], false)
            .expect("record succeeds");
        let first = measurements
            .finish_interval(4)
            .expect("finish_interval succeeds");
        assert_eq!(first.step(), 4);
        assert_eq!(first.values()["windows"], 2.0);
        assert_eq!(first.values()["decisions"], 2.0);
        // The open windows were flushed into the first interval, never bridged into the next.
        measurements
            .record(0, &[-1.0], false)
            .expect("record succeeds");
        let second = measurements
            .finish_interval(5)
            .expect("finish_interval succeeds");
        assert_eq!(second.step(), 5);
        assert_eq!(second.values()["windows"], 1.0);
        assert_eq!(second.values()["decisions"], 1.0);
        // Same bounds: the re-armed interval still reports saturation, and still has two lanes.
        assert_eq!(second.values()["saturation_fraction"], 1.0);
        measurements
            .record(1, &[0.5], false)
            .expect("record succeeds");
        let third = measurements.finish(6).expect("finish succeeds");
        assert_eq!(third.values()["decisions"], 1.0);
        assert_eq!(third.values()["saturation_fraction"], 0.0);
    }

    /// An episode event's values without its identity keys, for comparison with a pooled event.
    #[must_use]
    fn without_identity(event: &crate::MetricEvent) -> BTreeMap<String, f64> {
        let mut values = event.values().clone();
        values.remove("lane");
        values.remove("episode");
        values
    }

    fn ramp(measurements: &mut ActionMeasurements, lane: usize, length: usize) {
        for step in 0..length {
            let value = ((step * 7) % 5) as f32 * 0.5 - 1.0;
            measurements
                .record(lane, &[value], false)
                .expect("record succeeds");
        }
    }

    #[test]
    fn a_window_cap_never_closes_an_episode_and_its_windows_aggregate() {
        let bounds = [(-1.0, 1.0)];
        let mut measured = ActionMeasurements::try_new(1, Some(&bounds))
            .expect("ActionMeasurements::try_new succeeds")
            .with_episodes(8);
        // 300 decisions cross the 256-decision window cap once: two windows, one episode.
        ramp(&mut measured, 0, 300);
        measured.end_episode(0).expect("end_episode succeeds");
        ramp(&mut measured, 0, 2);
        measured.end_episode(0).expect("end_episode succeeds");
        let mut events = Vec::new();
        measured
            .finish_into(3, &mut events)
            .expect("finish_into succeeds");
        let names: Vec<&str> = events.iter().map(crate::MetricEvent::name).collect();
        assert_eq!(
            names,
            [EVENT, EPISODE_COUNT_EVENT, EPISODE_EVENT, EPISODE_EVENT]
        );
        assert_eq!(events[1].values()["count"], 2.0);
        let first = &events[2];
        assert_eq!(first.step(), 3);
        assert_eq!(first.values()["lane"], 0.0);
        assert_eq!(first.values()["episode"], 0.0);
        assert_eq!(first.values()["windows"], 2.0);
        assert_eq!(first.values()["decisions"], 300.0);
        assert_eq!(events[3].values()["episode"], 1.0);
        assert_eq!(events[3].values()["decisions"], 2.0);

        // Same math as a pooled interval that saw exactly that episode's actions.
        let mut alone = ActionMeasurements::try_new(1, Some(&bounds))
            .expect("ActionMeasurements::try_new succeeds");
        ramp(&mut alone, 0, 300);
        assert_eq!(
            without_identity(first),
            *alone.finish(3).expect("finish succeeds").values()
        );
        assert!(first.values().contains_key("dimension.0.spectral_sm"));
    }

    #[test]
    fn complete_episodes_partition_the_pooled_decisions() {
        let mut measured = ActionMeasurements::try_new(2, None)
            .expect("ActionMeasurements::try_new succeeds")
            .with_episodes(64);
        for (lane, lengths) in [(0usize, [3usize, 260, 1]), (1, [5, 2, 9])] {
            for length in lengths {
                ramp(&mut measured, lane, length);
                measured.end_episode(lane).expect("end_episode succeeds");
            }
        }
        let mut events = Vec::new();
        measured
            .finish_into(0, &mut events)
            .expect("finish_into succeeds");
        let pooled = events[0].values();
        let episodes = &events[2..];
        assert_eq!(episodes.len(), 6);
        for key in [
            "decisions",
            "windows",
            "first_differences",
            "third_differences",
        ] {
            let sum: f64 = episodes.iter().map(|event| event.values()[key]).sum();
            assert_eq!(sum, pooled[key], "{key}");
        }
        let identity: Vec<(f64, f64)> = episodes
            .iter()
            .map(|event| (event.values()["lane"], event.values()["episode"]))
            .collect();
        assert_eq!(
            identity,
            [
                (0.0, 0.0),
                (0.0, 1.0),
                (0.0, 2.0),
                (1.0, 0.0),
                (1.0, 1.0),
                (1.0, 2.0)
            ]
        );
    }

    #[test]
    fn resident_rule_keeps_never_reset_lanes_and_drops_trailing_partials() {
        let mut measured = ActionMeasurements::try_new(3, None)
            .expect("ActionMeasurements::try_new succeeds")
            .with_episodes(256);
        // Lane 0 never resets; lane 1 closes one episode then runs a trailing partial; lane 2
        // closes an empty episode (a reset on its first row) and a later one.
        ramp(&mut measured, 0, 7);
        ramp(&mut measured, 1, 4);
        measured.end_episode(1).expect("end_episode succeeds");
        ramp(&mut measured, 1, 3);
        measured.end_episode(2).expect("end_episode succeeds");
        ramp(&mut measured, 2, 2);
        measured.end_episode(2).expect("end_episode succeeds");
        measured
            .end_lanes_without_episodes()
            .expect("end_lanes_without_episodes succeeds");
        let mut events = Vec::new();
        measured
            .finish_into(0, &mut events)
            .expect("finish_into succeeds");
        assert_eq!(
            events[0].values()["decisions"],
            16.0,
            "pooled keeps partials"
        );
        assert_eq!(events[1].values()["count"], 4.0);
        let rows: Vec<(f64, f64, f64)> = events[2..]
            .iter()
            .map(|event| {
                let values = event.values();
                (values["lane"], values["episode"], values["decisions"])
            })
            .collect();
        assert_eq!(
            rows,
            [
                (0.0, 0.0, 7.0),
                (1.0, 0.0, 4.0),
                (2.0, 0.0, 0.0),
                (2.0, 1.0, 2.0)
            ]
        );
        // The empty episode reports counts only: an unmeasurable metric is absent, never 0.
        assert_eq!(events[4].values()["windows"], 0.0);
        assert!(!events[4].values().contains_key("mean_abs_first_difference"));
    }

    #[test]
    fn the_retention_limit_keeps_the_lane_major_prefix_and_counts_everything() {
        let mut measured = ActionMeasurements::try_new(2, None)
            .expect("ActionMeasurements::try_new succeeds")
            .with_episodes(3);
        for lane in 0..2 {
            for _ in 0..4 {
                ramp(&mut measured, lane, 2);
                measured.end_episode(lane).expect("end_episode succeeds");
            }
        }
        let mut events = Vec::new();
        measured
            .finish_into(0, &mut events)
            .expect("finish_into succeeds");
        assert_eq!(events[1].values()["count"], 8.0);
        let identity: Vec<(f64, f64)> = events[2..]
            .iter()
            .map(|event| (event.values()["lane"], event.values()["episode"]))
            .collect();
        assert_eq!(identity, [(0.0, 0.0), (0.0, 1.0), (0.0, 2.0)]);
    }

    #[test]
    fn the_resident_rule_keeps_the_pooled_summary_bit_identical() {
        // Lane 0 resets and then runs a trailing partial window; lane 1, after it, never resets.
        // Closing lane 1 as an episode must not reorder the pooled sums' final window additions
        // (f64 addition is not associative), across many action sequences.
        let drive = |measurements: &mut ActionMeasurements, variant: usize| {
            let wave = |lane: usize, step: usize| {
                let rate = 0.11 + 0.173 * variant as f32 + 0.29 * lane as f32;
                (step as f32 * rate).sin() * 0.93
            };
            for step in 0..3 + variant % 7 {
                measurements
                    .record(0, &[wave(0, step), -wave(0, step)], false)
                    .expect("record succeeds");
            }
            for step in 0..260 + variant {
                measurements
                    .record(1, &[wave(1, step), wave(1, step + 1)], false)
                    .expect("record succeeds");
            }
            measurements.end_episode(0).expect("end_episode succeeds");
            for step in 0..5 + variant % 11 {
                measurements
                    .record(0, &[wave(2, step), wave(3, step)], false)
                    .expect("record succeeds");
            }
            measurements
                .end_lanes_without_episodes()
                .expect("end_lanes_without_episodes succeeds");
        };
        let bounds = [(-1.0, 1.0), (-1.0, 1.0)];
        for variant in 0..64 {
            let mut plain = ActionMeasurements::try_new(2, Some(&bounds))
                .expect("ActionMeasurements::try_new succeeds");
            let mut accounted = ActionMeasurements::try_new(2, Some(&bounds))
                .expect("ActionMeasurements::try_new succeeds")
                .with_episodes(16);
            drive(&mut plain, variant);
            drive(&mut accounted, variant);
            let pooled = plain.finish(0).expect("finish succeeds");
            let mut events = Vec::new();
            accounted
                .finish_into(0, &mut events)
                .expect("finish_into succeeds");
            assert_eq!(events[0].values(), pooled.values(), "variant {variant}");
            assert_eq!(events[1].values()["count"], 2.0);
        }
    }

    #[test]
    fn records_past_the_emitted_prefix_are_dropped_as_soon_as_they_are_known() {
        let mut measured = ActionMeasurements::try_new(2, None)
            .expect("ActionMeasurements::try_new succeeds")
            .with_episodes(3);
        for _ in 0..2 {
            ramp(&mut measured, 1, 2);
            measured.end_episode(1).expect("end_episode succeeds");
        }
        for _ in 0..3 {
            ramp(&mut measured, 0, 2);
            measured.end_episode(0).expect("end_episode succeeds");
        }
        let episodes = measured.episodes.as_ref().expect("the value is present");
        assert_eq!(episodes.retained[0].len(), 3);
        assert!(
            episodes.retained[1].is_empty(),
            "lane 0 fills the prefix, so lane 1's records can never be emitted"
        );
        ramp(&mut measured, 1, 2);
        measured.end_episode(1).expect("end_episode succeeds");
        let episodes = measured.episodes.as_ref().expect("the value is present");
        assert!(episodes.retained[1].is_empty());
        assert_eq!(episodes.closed, 6);
    }

    #[test]
    fn without_accounting_the_training_path_is_unchanged() {
        let drive = |measurements: &mut ActionMeasurements, episode_end: bool| {
            for lane in 0..2 {
                ramp(measurements, lane, 270);
                if episode_end {
                    measurements
                        .end_episode(lane)
                        .expect("end_episode succeeds");
                } else {
                    measurements.flush_lane(lane).expect("flush_lane succeeds");
                }
                ramp(measurements, lane, 5);
            }
            measurements
                .end_lanes_without_episodes()
                .expect("end_lanes_without_episodes succeeds");
        };
        let mut flushed = ActionMeasurements::try_new(2, Some(&[(-1.0, 1.0)]))
            .expect("ActionMeasurements::try_new succeeds");
        let mut ended = ActionMeasurements::try_new(2, Some(&[(-1.0, 1.0)]))
            .expect("ActionMeasurements::try_new succeeds");
        let mut accounted = ActionMeasurements::try_new(2, Some(&[(-1.0, 1.0)]))
            .expect("ActionMeasurements::try_new succeeds")
            .with_episodes(16);
        drive(&mut flushed, false);
        drive(&mut ended, true);
        drive(&mut accounted, true);
        let pooled = flushed.finish(1).expect("finish succeeds");
        let mut events = Vec::new();
        ended
            .finish_into(1, &mut events)
            .expect("finish_into succeeds");
        assert_eq!(events.len(), 1, "no accounting: one pooled event");
        assert_eq!(events[0], pooled);
        let mut accounted_events = Vec::new();
        accounted
            .finish_into(1, &mut accounted_events)
            .expect("finish_into succeeds");
        assert_eq!(
            accounted_events[0], pooled,
            "accounting never changes the pooled event"
        );
        assert_eq!(accounted_events.len(), 2 + 2);
    }
}
