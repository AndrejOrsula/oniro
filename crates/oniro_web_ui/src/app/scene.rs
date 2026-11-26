//! Draw the live environment from display lanes or the latest observation.

use crate::{PlaygroundBackend, polygon, style};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, Vec2};
use gymnasium::{Primitive, Scene, envs};

/// Larger batches overlay their lanes in one frame.
const GRID_MAX: usize = 16;

/// Letterbox `rect` to the largest centered sub-rect matching `aspect`.
#[must_use]
fn letterbox(rect: Rect, aspect: f32) -> Rect {
    let inner = rect.shrink(8.0);
    let aspect = aspect.max(0.01);
    let (mut w, mut h) = (inner.width(), inner.width() / aspect);
    if h > inner.height() {
        h = inner.height();
        w = h * aspect;
    }
    Rect::from_center_size(inner.center(), Vec2::new(w, h))
}

/// Map normalized scene coordinates to screen pixels, flip y and scale opacity by `alpha`.
fn paint_primitives(painter: &egui::Painter, draw: Rect, scene: &Scene, alpha: f32) {
    let cx = draw.center().x;
    let cy = draw.center().y;
    let half_width = draw.width() * 0.5;
    let half_height = draw.height() * 0.5;
    let map = |nx: f32, ny: f32| Pos2::new(cx + nx * half_width, cy - ny * half_height);
    // Keep the faintest overlaid lanes visible.
    let floor = if alpha >= 1.0 { 0.0 } else { 6.0 };
    let col = |c: [u8; 4]| {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rounding and clamping to [floor, 255] bounds the alpha byte; `as` maps NaN to 0"
        )]
        let a = (f32::from(c[3]) * alpha).round().clamp(floor, 255.0) as u8;
        Color32::from_rgba_unmultiplied(c[0], c[1], c[2], a)
    };
    for prim in &scene.primitives {
        match *prim {
            Primitive::Line {
                x1,
                y1,
                x2,
                y2,
                width,
                color,
            } => {
                let w_px = (width * half_width).max(1.5);
                painter.line_segment([map(x1, y1), map(x2, y2)], Stroke::new(w_px, col(color)));
            }
            Primitive::Circle {
                x,
                y,
                radius,
                color,
            } => {
                painter.circle_filled(map(x, y), (radius * half_width).max(1.0), col(color));
            }
            Primitive::Rect {
                x,
                y,
                width,
                height,
                color,
            } => {
                let size = Vec2::new(width * half_width, height * half_height);
                painter.rect_filled(Rect::from_center_size(map(x, y), size), 0.0, col(color));
            }
            // MountainCar's hill is concave. The shared fill handles it and outlines invalid rings.
            Primitive::Polygon { ref points, color } => {
                let pts: Vec<Pos2> = points.iter().map(|&(px, py)| map(px, py)).collect();
                painter.add(polygon::fill(pts, col(color)));
            }
        }
    }
}

/// Draw a grid for up to `GRID_MAX` lanes and overlay larger batches.
pub(super) fn draw_scene(ui: &egui::Ui, rect: Rect, backend: &dyn PlaygroundBackend) {
    let painter = ui.painter();
    let bg = ui.visuals().extreme_bg_color;
    let frame = ui.visuals().weak_text_color();
    painter.rect_filled(rect, 6.0, bg);
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0, style::tokens(ui.visuals()).border),
        StrokeKind::Inside,
    );

    let env = backend.render_env();
    let lanes = backend.display_lanes();

    if !lanes.is_empty() {
        if lanes.len() <= GRID_MAX {
            let n = lanes.len();
            let root = n.isqrt();
            let cols = if root * root < n { root + 1 } else { root };
            let rows = n.div_ceil(cols).max(1);
            let grid = rect.shrink(6.0);
            let gap = 4.0;
            let cell_w = (grid.width() - gap * super::screen_count(cols.saturating_sub(1)))
                / super::screen_count(cols);
            let cell_h = (grid.height() - gap * super::screen_count(rows.saturating_sub(1)))
                / super::screen_count(rows);
            for (i, obs) in lanes.iter().enumerate() {
                let c = i % cols;
                let r = i / cols;
                let min = grid.min
                    + Vec2::new(
                        super::screen_count(c) * (cell_w + gap),
                        super::screen_count(r) * (cell_h + gap),
                    );
                let cell = Rect::from_min_size(min, Vec2::new(cell_w, cell_h));
                if let Some(scene) = envs::scene_from_obs(env, obs) {
                    paint_primitives(painter, letterbox(cell, scene.aspect_ratio), &scene, 1.0);
                }
            }
        } else {
            let aspect = lanes
                .first()
                .and_then(|obs| envs::scene_from_obs(env, obs))
                .map_or(1.0, |s| s.aspect_ratio.max(0.01));
            let draw = letterbox(rect, aspect);
            let ghost = (12.0 / super::screen_count(lanes.len())).clamp(0.10, 0.18);
            for obs in lanes {
                if let Some(scene) = envs::scene_from_obs(env, obs) {
                    paint_primitives(painter, draw, &scene, ghost);
                }
            }
            painter.text(
                rect.left_top() + Vec2::new(8.0, 6.0),
                Align2::LEFT_TOP,
                format!("{} lanes", lanes.len()),
                FontId::proportional(11.0),
                frame,
            );
        }
        return;
    }

    let scene = backend
        .live_obs()
        .and_then(|obs| envs::scene_from_obs(env, obs));
    match scene {
        Some(scene) => paint_primitives(painter, letterbox(rect, scene.aspect_ratio), &scene, 1.0),
        None => {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "No preview yet",
                FontId::proportional(15.0),
                frame,
            );
        }
    }
}
