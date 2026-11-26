//! The learning curve both backends record and the chart draws.

use std::cell::Cell;

/// Most min/max blocks a [`Curve`] keeps before merging neighbours. A plot up to half this many
/// columns wide gets at least one block per column.
const MAX_BLOCKS: usize = 4096;

/// A learning curve with the summaries the chart reads every frame.
///
/// Appending a point updates the running range, the finiteness flag and the min/max of fixed
/// blocks of points in constant time, so a repaint reads at most a few thousand summaries instead
/// of every point. The summaries only shape the display; [`Curve::values`] stays exact.
#[derive(Clone, Debug)]
pub struct Curve {
    values: Vec<f32>,
    /// Min and max over the finite points; `None` before the first finite point.
    range: Option<(f32, f32)>,
    /// Whether every point is finite.
    finite: bool,
    /// Points per block, a power of two.
    block_len: usize,
    /// Min and max over each complete block of `block_len` points.
    blocks: Vec<(f32, f32)>,
    /// Min and max over the points after the last complete block.
    partial: (f32, f32),
    /// How far the search for the first point at or above a threshold has advanced.
    crossing: Cell<CrossingScan>,
}

/// A resumable search for the first point at or above `threshold`.
#[derive(Clone, Copy, Debug)]
struct CrossingScan {
    threshold: f32,
    /// Points already searched.
    scanned: usize,
    found: Option<usize>,
}

impl CrossingScan {
    /// No search yet; a NaN threshold never matches a requested threshold's bits.
    const NONE: Self = Self {
        threshold: f32::NAN,
        scanned: 0,
        found: None,
    };
}

/// What the chart draws for a curve.
#[derive(Debug, PartialEq)]
pub(crate) enum Outline<'a> {
    /// Every point, evenly spaced across the plot.
    Points(&'a [f32]),
    /// One `(min, max)` per plot column over the points that fall in it; `None` for a column no
    /// summary landed in.
    Columns(Vec<Option<(f32, f32)>>),
}

impl Default for Curve {
    fn default() -> Self {
        Self::new()
    }
}

impl From<&[f32]> for Curve {
    fn from(values: &[f32]) -> Self {
        let mut curve = Self::new();
        curve.extend_from_slice(values);
        curve
    }
}

impl Curve {
    /// Most bytes the chart summaries of one curve hold, beyond its [`Curve::capacity`] points.
    pub const SUMMARY_BYTES: u64 = 4096 * 8;

    /// An empty curve.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            values: Vec::new(),
            range: None,
            finite: true,
            block_len: 1,
            blocks: Vec::new(),
            partial: EMPTY_RANGE,
            crossing: Cell::new(CrossingScan::NONE),
        }
    }

    /// Every point, in order.
    #[must_use]
    pub const fn values(&self) -> &[f32] {
        self.values.as_slice()
    }

    /// Number of points.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the curve has no points.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Points the allocation holds without growing, for memory accounting.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Min and max over the finite points; `None` when there are none.
    #[must_use]
    pub const fn range(&self) -> Option<(f32, f32)> {
        self.range
    }

    /// Whether every point is finite.
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        self.finite
    }

    /// Append one point.
    pub fn push(&mut self, value: f32) {
        self.values.push(value);
        let point = (value, value);
        if value.is_finite() {
            self.range = Some(self.range.map_or(point, |range| merge(range, point)));
        } else {
            self.finite = false;
        }
        self.partial = merge(self.partial, point);
        if self.values.len().is_multiple_of(self.block_len) {
            self.blocks.push(self.partial);
            self.partial = EMPTY_RANGE;
            if self.blocks.len() == MAX_BLOCKS {
                // Merge neighbours in place, so the summaries never hold more than `MAX_BLOCKS`.
                for index in 0..MAX_BLOCKS / 2 {
                    if let (Some(&left), Some(&right)) =
                        (self.blocks.get(2 * index), self.blocks.get(2 * index + 1))
                        && let Some(slot) = self.blocks.get_mut(index)
                    {
                        *slot = merge(left, right);
                    }
                }
                self.blocks.truncate(MAX_BLOCKS / 2);
                self.block_len *= 2;
            }
        }
    }

    /// Append points in order.
    pub fn extend_from_slice(&mut self, values: &[f32]) {
        self.values.reserve(values.len());
        for &value in values {
            self.push(value);
        }
    }

    /// Remove every point and its summaries, keeping the allocations.
    pub fn clear(&mut self) {
        self.values.clear();
        self.range = None;
        self.finite = true;
        self.block_len = 1;
        self.blocks.clear();
        self.partial = EMPTY_RANGE;
        self.crossing.set(CrossingScan::NONE);
    }

    /// Index of the first point at or above `threshold`. A repeated query with the same threshold
    /// resumes where the previous one stopped, so polling a growing curve every frame stays cheap.
    #[must_use]
    pub fn first_at_or_above(&self, threshold: f32) -> Option<usize> {
        let mut scan = self.crossing.get();
        if scan.threshold.to_bits() != threshold.to_bits() || scan.scanned > self.values.len() {
            scan = CrossingScan {
                threshold,
                ..CrossingScan::NONE
            };
        }
        if scan.found.is_none() {
            let start = scan.scanned;
            scan.found = self
                .values
                .get(start..)
                .and_then(|rest| rest.iter().position(|&value| value >= threshold))
                .map(|offset| start + offset);
            scan.scanned = self.values.len();
        }
        self.crossing.set(scan);
        scan.found
    }

    /// What to draw on a plot `columns` wide: every point while there are at most two per column,
    /// otherwise each column's min and max.
    pub(crate) fn outline(&self, columns: usize) -> Outline<'_> {
        let columns = columns.max(1);
        let len = self.values.len();
        if len <= columns.saturating_mul(2) {
            return Outline::Points(&self.values);
        }
        let mut ranges = vec![None; columns];
        let mut include = |index: usize, range: (f32, f32)| {
            if range.0 <= range.1
                && let Some(slot) = ranges.get_mut(column_of(index, len, columns))
            {
                *slot = Some(slot.map_or(range, |current| merge(current, range)));
            }
        };
        // Each summary lands in the column of its middle point.
        for (block, &range) in self.blocks.iter().enumerate() {
            include(block * self.block_len + self.block_len / 2, range);
        }
        let covered = self.blocks.len() * self.block_len;
        include(covered + (len - covered) / 2, self.partial);
        Outline::Columns(ranges)
    }
}

/// The range no value has widened yet.
const EMPTY_RANGE: (f32, f32) = (f32::INFINITY, f32::NEG_INFINITY);

/// Widen `a` to cover `b`. `f32::min` and `f32::max` skip NaN.
#[must_use]
const fn merge(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0.min(b.0), a.1.max(b.1))
}

/// The column point `index` of `len` falls in when the points spread evenly over `columns`.
#[must_use]
fn column_of(index: usize, len: usize, columns: usize) -> usize {
    let wide = |count: usize| u128::try_from(count).unwrap_or(u128::MAX);
    let column = wide(index).saturating_mul(wide(columns)) / wide(len).max(1);
    usize::try_from(column)
        .unwrap_or(usize::MAX)
        .min(columns.saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use super::{Curve, MAX_BLOCKS, Outline, column_of};

    /// Min and max of `values` by direct scan.
    fn extremes(values: &[f32]) -> (f32, f32) {
        values
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &value| {
                (low.min(value), high.max(value))
            })
    }

    #[test]
    fn the_summary_bound_matches_the_block_cap() {
        assert_eq!(
            usize::try_from(Curve::SUMMARY_BYTES),
            Ok(MAX_BLOCKS * size_of::<(f32, f32)>()),
            "the published bound must match the block storage"
        );
    }

    #[test]
    fn appending_tracks_the_range_and_finiteness() {
        let mut curve = Curve::from(&[3.0, -1.0, 2.0][..]);
        assert_eq!(curve.values(), &[3.0, -1.0, 2.0], "points stay in order");
        assert_eq!(
            curve.range(),
            Some((-1.0, 3.0)),
            "the range spans the points"
        );
        assert!(curve.is_finite(), "finite points keep the curve finite");

        curve.push(f32::NAN);
        assert!(!curve.is_finite(), "a NaN point makes the curve non-finite");
        assert_eq!(
            curve.range(),
            Some((-1.0, 3.0)),
            "the range covers finite points only"
        );

        curve.clear();
        assert!(curve.is_empty(), "clear removes every point");
        assert_eq!(curve.range(), None, "clear resets the range");
        assert!(curve.is_finite(), "clear resets finiteness");
        curve.push(5.0);
        assert_eq!(
            curve.range(),
            Some((5.0, 5.0)),
            "a cleared curve starts over"
        );
    }

    #[test]
    fn the_first_crossing_resumes_and_restarts() {
        let mut curve = Curve::from(&[1.0, 2.0, 9.0][..]);
        assert_eq!(
            curve.first_at_or_above(2.0),
            Some(1),
            "2.0 first meets index 1"
        );
        assert_eq!(
            curve.first_at_or_above(5.0),
            Some(2),
            "5.0 first meets index 2"
        );
        assert_eq!(curve.first_at_or_above(10.0), None, "nothing reaches 10.0");
        curve.push(11.0);
        assert_eq!(
            curve.first_at_or_above(10.0),
            Some(3),
            "the search resumes over appended points"
        );
        curve.clear();
        curve.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, 12.0]);
        assert_eq!(
            curve.first_at_or_above(10.0),
            Some(4),
            "a cleared curve is searched from the start"
        );
    }

    #[test]
    fn short_curves_draw_every_point() {
        let curve = Curve::from(&[1.0, 2.0, 3.0, 4.0][..]);
        assert_eq!(
            curve.outline(2),
            Outline::Points(&[1.0, 2.0, 3.0, 4.0]),
            "two points per column are drawn exactly"
        );
        assert_eq!(
            Curve::new().outline(0),
            Outline::Points(&[]),
            "an empty curve has nothing to summarize"
        );
    }

    /// Each column's min and max match a direct scan of its points to within one block, and the
    /// union of the columns is the curve's range.
    #[test]
    fn long_curves_draw_per_column_extremes() {
        let len = 3 * MAX_BLOCKS + 17;
        let values: Vec<f32> = (0..len)
            .map(|index| f32::from(u16::try_from(index % 1000).expect("index fits in u16")))
            .collect();
        let curve = Curve::from(values.as_slice());
        assert!(
            curve.blocks.len() < MAX_BLOCKS && curve.block_len.is_power_of_two(),
            "blocks merge before reaching the cap"
        );
        assert_eq!(
            curve.blocks.len() * curve.block_len + len % curve.block_len,
            len,
            "complete blocks and the partial block cover every point"
        );
        let columns = 300;
        let Outline::Columns(ranges) = curve.outline(columns) else {
            panic!("a long curve is summarized per column");
        };
        assert_eq!(ranges.len(), columns, "one entry per column");
        let mut union = (f32::INFINITY, f32::NEG_INFINITY);
        for (column, range) in ranges.iter().enumerate() {
            let (low, high) = range.expect("every column receives a summary");
            union = (union.0.min(low), union.1.max(high));
            // A block straddling a column edge lands in one neighbour, so widen the direct scan by
            // one block on each side.
            let slack = curve.block_len;
            let start = (0..len)
                .find(|&index| column_of(index, len, columns) == column)
                .expect("every column holds a point");
            let end = (start..len)
                .find(|&index| column_of(index, len, columns) != column)
                .unwrap_or(len);
            let window = values
                .get(start.saturating_sub(slack)..(end + slack).min(len))
                .expect("the window lies inside the curve");
            let points = values
                .get(start..end)
                .expect("the column lies inside the curve");
            let (outer_low, outer_high) = extremes(window);
            let (inner_low, inner_high) = extremes(points);
            assert!(
                outer_low <= low && high <= outer_high,
                "column {column}: {low}..{high} exceeds its neighbourhood {outer_low}..{outer_high}"
            );
            assert!(
                low <= inner_high && high >= inner_low,
                "column {column}: {low}..{high} misses its points {inner_low}..{inner_high}"
            );
        }
        assert_eq!(Some(union), curve.range(), "columns cover the whole range");
        assert_eq!(
            Some(extremes(&values)),
            curve.range(),
            "the running range matches a direct scan"
        );
    }

    #[test]
    fn columns_hold_indices_proportionally() {
        assert_eq!(
            column_of(0, 10, 4),
            0,
            "the first point is in the first column"
        );
        assert_eq!(
            column_of(9, 10, 4),
            3,
            "the last point is in the last column"
        );
        assert_eq!(
            column_of(5, 10, 4),
            2,
            "the middle point is in a middle column"
        );
        assert_eq!(
            column_of(usize::MAX, usize::MAX, 4),
            3,
            "huge counts saturate into the last column"
        );
    }
}
