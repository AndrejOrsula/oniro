//! Polygon/render contract, checked against Gymnasium render data.
//!
//! `gymnasium_core::env::render::Primitive::Polygon` documents its own contract at the source:
//! *"Point lists are not guaranteed convex — for example, the classic-control MountainCar hill …
//! is a sine-shaped valley emitted as a single concave `Polygon`. Consumers must fill with a rule
//! that supports concave polygons … assuming convex-only fill (e.g. a naive triangle fan) will
//! render these shapes incorrectly."* Convexity/triangulation ownership is therefore the
//! CONSUMER's, and in this repository the sole consumer is
//! `oniro_web_ui::app::PlaygroundApp::paint_primitives`, shared by both browser pages.
//!
//! These tests assert on GEOMETRY, not pixels: they run the shared crate's fill decision through
//! epaint's own `Tessellator` (feathering off, so the triangle list is exactly what ships) and
//! compare triangle coverage against an independent even-odd point-in-polygon oracle. A visual
//! defect is thereby caught as a coverage mismatch rather than by eyeballing a canvas.
//!
//! The tests live in this crate because it has a wasm test target, so the REAL `scene_from_obs`
//! polygons run under the browser target that ships them.
#![cfg(target_arch = "wasm32")]

use eframe::egui::{Color32, Pos2, Rect, Shape, Vec2, epaint};
use epaint::{Mesh, TessellationOptions, Tessellator};
use gymnasium::{Primitive, envs};
use oniro_web_ui::polygon;
use wasm_bindgen_test::wasm_bindgen_test;

/// The fill color every fixture uses; opaque so `fill == TRANSPARENT` stays a meaningful signal.
const FILL: Color32 = Color32::from_rgb(0x88, 0x88, 0x88);

/// The draw rect the fixtures map normalized scene coordinates into — a realistic browser scene
/// panel, so the tessellator sees pixel-scale coordinates rather than a unit square.
#[must_use]
fn draw_rect() -> Rect {
    Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(600.0, 400.0))
}

/// The exact normalized→pixel map `paint_primitives` applies: (nx, ny) ∈ [-1, 1], +y up, mapped to
/// the rect's center ± half extents with **y flipped**.
#[must_use]
fn map_points(points: &[(f32, f32)]) -> Vec<Pos2> {
    let draw = draw_rect();
    let (cx, cy) = (draw.center().x, draw.center().y);
    let (half_width, half_height) = (draw.width() * 0.5, draw.height() * 0.5);
    points
        .iter()
        .map(|&(nx, ny)| Pos2::new(cx + nx * half_width, cy - ny * half_height))
        .collect()
}

/// THE CALL UNDER TEST — the one decision `paint_primitives` makes for a `Primitive::Polygon`.
///
/// Substituting a convex-only body (`Shape::convex_polygon(points, FILL, Stroke::NONE)`, the
/// literal `app.rs` line this replaced) reproduces the defect these tests were written against:
/// `mountaincar: the painted fill disagrees with an even-odd fill at 2411 of 9481 probes`.
fn under_test(points: Vec<Pos2>) -> Shape {
    polygon::fill(points, FILL)
}

/// Tessellate one shape with epaint's real tessellator, feathering OFF so the emitted triangle list
/// is the geometric fill itself (feathering only adds a translucent 1px skirt around the same fan).
#[must_use]
fn tessellate(shape: Shape) -> Mesh {
    let options = TessellationOptions {
        feathering: false,
        ..Default::default()
    };
    let mut tess = Tessellator::new(1.0, options, [1, 1], Vec::new());
    let mut mesh = Mesh::default();
    tess.tessellate_shape(shape, &mut mesh);
    mesh
}

#[must_use]
fn cross(o: Pos2, a: Pos2, b: Pos2) -> f32 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

/// Inclusive point-in-triangle by consistent edge signs.
#[must_use]
fn in_triangle(p: Pos2, a: Pos2, b: Pos2, c: Pos2) -> bool {
    let (d1, d2, d3) = (cross(a, b, p), cross(b, c, p), cross(c, a, p));
    let neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(neg && pos)
}

/// Whether the tessellated fill actually paints `p`.
#[must_use]
fn mesh_covers(mesh: &Mesh, p: Pos2) -> bool {
    mesh.indices.as_chunks::<3>().0.iter().any(|t| {
        in_triangle(
            p,
            mesh.vertices[t[0] as usize].pos,
            mesh.vertices[t[1] as usize].pos,
            mesh.vertices[t[2] as usize].pos,
        )
    })
}

/// Independent ORACLE: even-odd (crossing-number) point-in-polygon — the rule the upstream contract
/// names, implemented here from the vertex ring alone so it shares no code with the fill.
#[expect(
    clippy::many_single_char_names,
    reason = "names follow the crossing-number point-in-polygon notation"
)]
#[must_use]
fn polygon_contains(points: &[Pos2], p: Pos2) -> bool {
    let mut inside = false;
    let n = points.len();
    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        if (a.y > p.y) != (b.y > p.y) {
            let t = (p.y - a.y) / (b.y - a.y);
            if p.x < a.x + t * (b.x - a.x) {
                inside = !inside;
            }
        }
    }
    inside
}

/// Distance from `p` to the polygon's boundary, so probes near an edge can be skipped: coverage
/// there is a legitimate rounding coin-flip and says nothing about the fill RULE.
#[expect(
    clippy::many_single_char_names,
    reason = "names follow the point-to-segment distance notation"
)]
#[must_use]
fn distance_to_boundary(points: &[Pos2], p: Pos2) -> f32 {
    let n = points.len();
    let mut best = f32::INFINITY;
    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        let ab = b - a;
        let len2 = ab.length_sq();
        let t = if len2 <= f32::EPSILON {
            0.0
        } else {
            (((p - a).dot(ab)) / len2).clamp(0.0, 1.0)
        };
        best = best.min((p - (a + t * ab)).length());
    }
    best
}

/// Pull the single `Polygon` out of a live scene, as `paint_primitives` receives it.
#[must_use]
fn scene_polygon(env: &str, obs: &[f32]) -> Vec<(f32, f32)> {
    let scene =
        envs::scene_from_obs(env, obs).unwrap_or_else(|| panic!("{env} must produce a scene"));
    scene
        .primitives
        .iter()
        .find_map(|p| match p {
            Primitive::Polygon { points, .. } => Some(points.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{env} must emit a Polygon primitive"))
}

/// One probe where the painted fill and the even-odd oracle disagree.
#[derive(Debug)]
#[expect(
    dead_code,
    reason = "the fields are read through `Debug` in the failure message"
)]
struct CoverageMismatch {
    point: Pos2,
    painted: bool,
    inside: bool,
}

/// Sweep a grid of probes and report every point where the painted fill and the even-odd oracle
/// disagree by more than a boundary tolerance. Returns `(mismatches, probes_considered)`.
#[must_use]
fn coverage_mismatches(points: &[Pos2], mesh: &Mesh) -> (Vec<CoverageMismatch>, usize) {
    let draw = draw_rect();
    let mut bad = Vec::new();
    let mut considered = 0usize;
    for iy in 0..80_u8 {
        for ix in 0..120_u8 {
            let p = Pos2::new(
                draw.min.x + (f32::from(ix) + 0.5) * draw.width() / 120.0,
                draw.min.y + (f32::from(iy) + 0.5) * draw.height() / 80.0,
            );
            // 2 px of slack: wider than any rounding the tessellator can introduce, far narrower
            // than the regions the fan rule gets wrong (tens of pixels).
            if distance_to_boundary(points, p) < 2.0 {
                continue;
            }
            considered += 1;
            let painted = mesh_covers(mesh, p);
            let truth = polygon_contains(points, p);
            if painted != truth {
                bad.push(CoverageMismatch {
                    point: p,
                    painted,
                    inside: truth,
                });
            }
        }
    }
    (bad, considered)
}

/// The headline defect, on REAL data: the MountainCar hill is a concave sine valley, and the fill
/// the UI paints for it must agree with an even-odd fill everywhere away from the boundary.
#[wasm_bindgen_test]
fn the_mountaincar_hill_fill_matches_an_even_odd_fill() {
    for env in ["mountaincar", "mountaincarcontinuous"] {
        let raw = scene_polygon(env, &[-0.5, 0.0]);
        let pts = map_points(&raw);
        let mesh = tessellate(under_test(pts.clone()));
        let (bad, considered) = coverage_mismatches(&pts, &mesh);
        assert!(
            considered > 1000,
            "{env}: the probe grid degenerated ({considered} probes)"
        );
        assert!(
            bad.is_empty(),
            "{env}: the painted fill disagrees with an even-odd fill at {} of {considered} probes \
             (first: {:?})",
            bad.len(),
            bad.first()
        );
    }
}

/// The same defect stated as one named point, so the failure message is readable: normalized
/// (-0.25, 0.0) is open SKY above the MountainCar valley floor (the hill surface there is at
/// y ≈ -0.6), and nothing may paint it.
#[wasm_bindgen_test]
fn the_mountaincar_fill_leaves_the_sky_above_the_valley_empty() {
    let raw = scene_polygon("mountaincar", &[-0.5, 0.0]);
    let pts = map_points(&raw);
    let sky = map_points(&[(-0.25, 0.0)])[0];
    assert!(
        !polygon_contains(&pts, sky),
        "fixture drift: (-0.25, 0.0) must be OUTSIDE the hill polygon"
    );
    let mesh = tessellate(under_test(pts));
    assert!(
        !mesh_covers(&mesh, sky),
        "the hill fill paints the sky above the valley at {sky:?}"
    );
}

/// The upstream concave fixture, reused verbatim: a U with a notch
/// (`gymnasium_tui`'s `scene_even_odd_fill_preserves_a_concave_notch`). The notch must stay empty
/// and both arms must be filled.
#[wasm_bindgen_test]
fn a_concave_notch_stays_empty_and_its_arms_stay_filled() {
    let raw = [
        (-0.9, -0.9),
        (0.9, -0.9),
        (0.9, 0.9),
        (0.35, 0.9),
        (0.35, -0.2),
        (-0.35, -0.2),
        (-0.35, 0.9),
        (-0.9, 0.9),
    ];
    let pts = map_points(&raw);
    let mesh = tessellate(under_test(pts.clone()));
    let (bad, considered) = coverage_mismatches(&pts, &mesh);
    assert!(considered > 1000, "the probe grid degenerated");
    assert!(
        bad.is_empty(),
        "the notch fixture is mis-filled at {} of {considered} probes (first: {:?})",
        bad.len(),
        bad.first()
    );

    let probe = |nx: f32, ny: f32| map_points(&[(nx, ny)])[0];
    let notch = probe(0.2, 0.3);
    assert!(!polygon_contains(&pts, notch), "fixture drift: notch");
    assert!(!mesh_covers(&mesh, notch), "the notch was filled in");
    for (nx, ny) in [(-0.6, 0.5), (0.6, 0.5), (0.0, -0.6)] {
        let p = probe(nx, ny);
        assert!(polygon_contains(&pts, p), "fixture drift: ({nx}, {ny})");
        assert!(mesh_covers(&mesh, p), "({nx}, {ny}) should be filled");
    }
}

/// The acceptance clause's second half — "no convex-polygon API is fed unchecked non-convex data".
/// A convex ring must still reach egui's convex fill (a filled `Shape::Path`), so the common case
/// keeps epaint's feathering; a concave one must NOT (it becomes a `Shape::Mesh`).
#[wasm_bindgen_test]
fn only_convex_rings_reach_egui_s_convex_fill() {
    let square = map_points(&[(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]);
    match under_test(square) {
        Shape::Path(path) => assert_eq!(path.fill, FILL, "a convex ring must still be filled"),
        other => panic!("a convex ring must keep egui's convex fill, got {other:?}"),
    }

    let hill = map_points(&scene_polygon("mountaincar", &[-0.5, 0.0]));
    assert!(
        matches!(under_test(hill), Shape::Mesh(_)),
        "the concave hill must be triangulated here, not handed to the convex fill"
    );

    // A star polygon turns the same way at every vertex yet winds twice — the case a naive
    // same-sign-turns convexity test would wrongly admit.
    let star = map_points(&[
        (0.0, 0.9),
        (-0.5, -0.7),
        (0.8, 0.3),
        (-0.8, 0.3),
        (0.5, -0.7),
    ]);
    assert!(
        !matches!(under_test(star), Shape::Path(ref p) if p.fill == FILL),
        "a self-intersecting star must never reach the convex fill"
    );
}

/// The acceptance clause's other admissible outcome. A bow-tie cannot be triangulated as a simple
/// polygon, so it must be REFUSED visibly — stroked, never filled — rather than mis-filled.
#[wasm_bindgen_test]
fn an_unfillable_ring_is_refused_visibly_instead_of_mis_filled() {
    let bowtie = map_points(&[(-0.8, -0.8), (0.8, 0.8), (0.8, -0.8), (-0.8, 0.8)]);
    match under_test(bowtie) {
        Shape::Path(path) => {
            assert_eq!(
                path.fill,
                Color32::TRANSPARENT,
                "an unfillable ring must not be filled at all"
            );
            assert!(
                path.stroke.width > 0.0,
                "the refusal must still be visible as an outline"
            );
        }
        other => panic!("expected a stroked, unfilled outline, got {other:?}"),
    }

    // Non-finite coordinates paint nothing rather than a garbage fan.
    assert!(
        matches!(
            under_test(vec![
                Pos2::new(f32::NAN, 0.0),
                Pos2::new(1.0, 0.0),
                Pos2::new(0.0, 1.0),
            ]),
            Shape::Noop
        ),
        "a polygon with non-finite coordinates must produce no shape"
    );
}

/// Sweep the whole scene-renderer surface, not just the two fixtures: every env `scene_from_obs`
/// serves, over observations spanning each one's range. No polygon any of them can emit may land in
/// the refusal branch, and every one that IS emitted must fill correctly.
#[wasm_bindgen_test]
fn every_polygon_the_scene_renderer_can_emit_fills_correctly() {
    let envs: [(&str, &[&[f32]]); 5] = [
        ("cartpole", &[&[0.0, 0.0, 0.0, 0.0], &[2.0, 1.0, 0.2, -1.0]]),
        ("acrobot", &[&[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
        ("pendulum", &[&[1.0, 0.0, 0.0], &[-1.0, 0.0, 8.0]]),
        (
            "mountaincar",
            &[&[-1.2, 0.0], &[-0.5, 0.0], &[0.0, 0.0], &[0.6, 0.07]],
        ),
        (
            "mountaincarcontinuous",
            &[&[-1.2, 0.0], &[-0.5, 0.0], &[0.45, 0.0], &[0.6, 0.07]],
        ),
    ];
    let mut polygons_seen = 0usize;
    for (env, observations) in envs {
        for obs in observations {
            let scene = envs::scene_from_obs(env, obs)
                .unwrap_or_else(|| panic!("{env} must produce a scene for {obs:?}"));
            for primitive in &scene.primitives {
                let Primitive::Polygon { points, .. } = primitive else {
                    continue;
                };
                polygons_seen += 1;
                let pts = map_points(points);
                let shape = under_test(pts.clone());
                assert!(
                    !matches!(shape, Shape::Path(ref p) if p.fill == Color32::TRANSPARENT),
                    "{env} {obs:?}: a shipped scene polygon was refused as unfillable"
                );
                let mesh = tessellate(shape);
                let (bad, considered) = coverage_mismatches(&pts, &mesh);
                assert!(
                    bad.is_empty(),
                    "{env} {obs:?}: mis-filled at {} of {considered} probes",
                    bad.len()
                );
            }
        }
    }
    assert!(
        polygons_seen >= 8,
        "the sweep stopped finding polygons ({polygons_seen}) — has the render data changed?"
    );
}
