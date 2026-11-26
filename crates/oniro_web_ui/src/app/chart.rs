//! The learning-curve panel: the mean-return curve (or the watched policy's episode returns), the
//! solve threshold, the first threshold crossing, and the prompt an empty panel shows.

use crate::curve::Outline;
use crate::{Curve, PlaygroundBackend, style};
use eframe::egui::{self, Align2, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};

/// Widest plot, in physical pixels, the chart summarizes column by column.
const MAX_COLUMNS: f32 = 16_384.0;

/// The prompt on an empty learning-curve panel. A curve point needs a completed episode, so a short
/// run can finish with none; that case says so and how to get a curve instead of offering Train.
#[must_use]
pub(super) const fn empty_curve_prompt(watching: bool, live: bool, done: bool) -> &'static str {
    if watching {
        "Waiting for the policy's first return"
    } else if done {
        "No episode finished.\nIncrease iterations, then select Restart."
    } else if live {
        "Waiting for the first episode"
    } else {
        "No returns yet"
    }
}

/// Draw the mean-return learning curve, solve threshold, and first threshold crossing.
pub(super) fn draw_plot(ui: &egui::Ui, rect: Rect, backend: &dyn PlaygroundBackend) {
    let painter = ui.painter();
    let bg = ui.visuals().extreme_bg_color;
    painter.rect_filled(rect, 4.0, bg);
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0, style::tokens(ui.visuals()).border),
        StrokeKind::Inside,
    );

    // Watch mode keeps a short window of recent returns, so summarizing it each frame is cheap.
    let watched = backend
        .is_watching()
        .then(|| Curve::from(backend.watch_episode_returns()));
    let curve = watched.as_ref().unwrap_or_else(|| backend.curve());
    let threshold = backend.solved_threshold(backend.render_env());
    if curve.is_empty() {
        draw_empty_plot(ui, rect, backend, threshold);
        return;
    }
    if !curve.is_finite() {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Non-finite return",
            FontId::proportional(13.0),
            ui.visuals().warn_fg_color,
        );
        return;
    }
    draw_curve_plot(ui, rect, curve, threshold, backend);
}

/// The plot's width in physical pixels: one curve column each.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the width is rounded and clamped to [1, MAX_COLUMNS]; `as` maps NaN to 0"
)]
fn plot_columns(ui: &egui::Ui, inner: Rect) -> usize {
    (inner.width() * ui.ctx().pixels_per_point())
        .round()
        .clamp(1.0, MAX_COLUMNS) as usize
}

/// A value rounded to a whole number for an axis label. A small negative value rounds to negative
/// zero, which would print as `-0`.
fn whole(value: f32) -> String {
    let rounded = value.round();
    format!("{:.0}", if rounded == 0.0 { 0.0 } else { rounded })
}

/// Draw a finite, non-empty curve: every point while there are at most two per pixel column,
/// otherwise each column's min and max.
fn draw_curve_plot(
    ui: &egui::Ui,
    rect: Rect,
    curve: &Curve,
    threshold: Option<f32>,
    backend: &dyn PlaygroundBackend,
) {
    let Some((curve_min, curve_max)) = curve.range() else {
        return;
    };
    let crossing = threshold.and_then(|threshold| backend.first_threshold_crossing(threshold));
    let painter = ui.painter();
    let accent = style::accent(ui.visuals());
    let frame = ui.visuals().weak_text_color();

    let plot_min = threshold.map_or(curve_min, |value| curve_min.min(value));
    let plot_max = threshold.map_or(curve_max, |value| curve_max.max(value));
    let span = (plot_max - plot_min).max(1e-6);
    let inner = rect.shrink(8.0);

    painter.text(
        rect.left_top() + Vec2::new(6.0, 4.0),
        Align2::LEFT_TOP,
        "return",
        FontId::proportional(11.0),
        frame,
    );
    painter.text(
        rect.left_top() + Vec2::new(6.0, 20.0),
        Align2::LEFT_TOP,
        format!("max {}", whole(curve_max)),
        FontId::proportional(11.0),
        frame,
    );
    painter.text(
        rect.left_bottom() + Vec2::new(6.0, -6.0),
        Align2::LEFT_BOTTOM,
        format!("min {}", whole(curve_min)),
        FontId::proportional(11.0),
        frame,
    );

    let point_y = |value: f32| inner.bottom() - inner.height() * ((value - plot_min) / span);
    if let Some(threshold) = threshold {
        let y = point_y(threshold);
        draw_threshold(ui, inner, y, threshold);
    }

    match curve.outline(plot_columns(ui, inner)) {
        Outline::Points([only]) => {
            let point = Pos2::new(inner.left(), point_y(*only));
            painter.circle_filled(point, 2.5, accent);
        }
        Outline::Points(values) => {
            let n = values.len();
            let points: Vec<Pos2> = values
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let x = inner.left()
                        + inner.width() * (super::screen_count(i) / super::screen_count(n - 1));
                    Pos2::new(x, point_y(v))
                })
                .collect();
            painter.add(Shape::line(points, Stroke::new(2.0, accent)));
        }
        Outline::Columns(ranges) => {
            let columns = super::screen_count(ranges.len());
            let mut points: Vec<Pos2> = Vec::with_capacity(2 * ranges.len());
            for (column, range) in ranges.iter().enumerate() {
                let Some((low, high)) = *range else {
                    continue;
                };
                let x =
                    inner.left() + inner.width() * ((super::screen_count(column) + 0.5) / columns);
                let (low_y, high_y) = (point_y(low), point_y(high));
                // Enter each column at the end nearer the previous column, so the line only
                // joins neighbours.
                let previous_y = points.last().map_or(low_y, |point| point.y);
                let (first, second) = if (previous_y - low_y).abs() <= (previous_y - high_y).abs() {
                    (low_y, high_y)
                } else {
                    (high_y, low_y)
                };
                points.push(Pos2::new(x, first));
                points.push(Pos2::new(x, second));
            }
            painter.add(Shape::line(points, Stroke::new(2.0, accent)));
        }
    }
    if let Some(crossing) = crossing {
        draw_crossing_marker(ui, rect, inner, curve.values(), crossing, point_y);
    }
}

fn draw_crossing_marker(
    ui: &egui::Ui,
    rect: Rect,
    inner: Rect,
    curve: &[f32],
    crossing: crate::CurveCrossing,
    point_y: impl Fn(f32) -> f32,
) {
    let Some(&value) = curve.get(crossing.point_index) else {
        return;
    };
    let point = Pos2::new(
        inner.left()
            + inner.width()
                * (super::screen_count(crossing.point_index)
                    / super::screen_count(curve.len().saturating_sub(1).max(1))),
        point_y(value),
    );
    let painter = ui.painter();
    let accent = style::accent(ui.visuals());
    let bg = ui.visuals().extreme_bg_color;
    painter.circle_filled(point, 4.0, accent);
    painter.circle_stroke(point, 6.0, Stroke::new(1.5, bg));
    // Right of the point, or left of it when that would leave the plot (a narrow plot, or
    // a crossing late in the run).
    let label = painter.layout_no_wrap(
        format!("goal reached at update {}", crossing.iteration),
        FontId::proportional(11.0),
        accent,
    );
    let fits_right = point.x + 6.0 + label.size().x <= rect.right() - 4.0;
    let anchor = if fits_right {
        Align2::LEFT_BOTTOM
    } else {
        Align2::RIGHT_BOTTOM
    };
    let offset = if fits_right {
        Vec2::new(6.0, -6.0)
    } else {
        Vec2::new(-6.0, -6.0)
    };
    let at = anchor.anchor_size(point + offset, label.size()).min;
    painter.galley(at, label, accent);
}

fn draw_empty_plot(
    ui: &egui::Ui,
    rect: Rect,
    backend: &dyn PlaygroundBackend,
    threshold: Option<f32>,
) {
    let painter = ui.painter();
    let inner = rect.shrink(8.0);
    if let Some(threshold) = threshold {
        draw_threshold(ui, inner, inner.center().y, threshold);
    }

    let watching = backend.is_watching();
    let done = backend.is_done();
    let live = backend.is_running() || backend.is_paused();
    // One centered line each, so the two-line prompt stays inside a phone-width panel.
    let prompt = empty_curve_prompt(watching, live, done);
    let first = -0.5 * super::screen_count(prompt.lines().count().saturating_sub(1));
    let frame = ui.visuals().weak_text_color();
    for (index, line) in prompt.lines().enumerate() {
        painter.text(
            rect.center() + Vec2::new(0.0, 17.0 * (first + super::screen_count(index))),
            Align2::CENTER_CENTER,
            line,
            FontId::proportional(13.0),
            frame,
        );
    }
}

fn draw_threshold(ui: &egui::Ui, inner: Rect, y: f32, threshold: f32) {
    let painter = ui.painter();
    let mut x = inner.left();
    while x < inner.right() {
        let end = (x + 7.0).min(inner.right());
        painter.line_segment(
            [Pos2::new(x, y), Pos2::new(end, y)],
            Stroke::new(1.0, ui.visuals().warn_fg_color),
        );
        x += 12.0;
    }
    painter.text(
        Pos2::new(inner.right() - 4.0, y - 3.0),
        Align2::RIGHT_BOTTOM,
        format!("goal {threshold}"),
        FontId::proportional(11.0),
        ui.visuals().warn_fg_color,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_labels_print_zero_without_a_sign() {
        assert_eq!(whole(-0.3), "0");
        assert_eq!(whole(0.2), "0");
        assert_eq!(whole(-0.6), "-1");
        assert_eq!(whole(499.6), "500");
    }

    #[test]
    fn crossing_markers_handle_both_label_sides_and_a_missing_sample() {
        let ctx = egui::Context::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 100.0));
        let mut width = 0.0;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(viewport),
                ..Default::default()
            },
            |ui| {
                let label = ui.painter().layout_no_wrap(
                    "goal reached at update 1".into(),
                    FontId::proportional(11.0),
                    style::accent(ui.visuals()),
                );
                // The first label fits exactly: 8 px inset, 6 px gap, 4 px right margin.
                width = 18.0 + label.size().x;
                let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 100.0));
                for point_index in 0..=2 {
                    let crossing = crate::CurveCrossing {
                        point_index,
                        iteration: point_index + 1,
                    };
                    draw_crossing_marker(
                        ui,
                        rect,
                        rect.shrink(8.0),
                        &[10.0, 20.0],
                        crossing,
                        |value| 60.0 - value,
                    );
                }
            },
        );
        output.textures_delta.clear();
        let labels: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                Shape::Text(text) => Some((text.galley.text(), text.visual_bounding_rect())),
                _ => None,
            })
            .collect();
        let [right, left] = labels.as_slice() else {
            panic!("expected only the two valid crossing labels: {labels:?}");
        };
        assert_eq!(right.0, "goal reached at update 1");
        assert_eq!(left.0, "goal reached at update 2");
        assert!(
            (right.1.left() - 14.0).abs() < 0.01 && right.1.right() <= width - 4.0 + 0.01,
            "{right:?}"
        );
        assert!(
            left.1.left() >= 0.0 && left.1.right() < width - 8.0,
            "{left:?}"
        );
    }
}
