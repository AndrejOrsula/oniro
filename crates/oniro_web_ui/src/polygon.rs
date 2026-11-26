//! Fill geometry for `gymnasium::Primitive::Polygon`.
//!
//! Polygon rings may be concave, while egui's convex fill cannot render them correctly. [`fill`]
//! keeps egui's fill for convex rings, ear-clips concave rings, and draws an outline when a ring
//! cannot be triangulated. Pass screen-space pixels because the collinearity epsilon is absolute.

use eframe::egui::epaint::Mesh;
use eframe::egui::{Color32, Pos2, Shape, Stroke};

/// Cross products at or below this magnitude count as collinear rather than as a turn. Scene
/// polygons arrive in pixels with edges tens of pixels long, so a genuine turn is many orders of
/// magnitude above this; it only absorbs float noise on exactly-collinear vertices.
const TURN_EPS: f32 = 1e-6;

/// Stroke width for the explicit-failure outline, matching the minimum width `paint_primitives`
/// gives a `Primitive::Line` so the wireframe is as visible as any other scene edge.
const UNFILLABLE_OUTLINE_WIDTH: f32 = 1.5;

/// Build the `Shape` that fills `points` with `color`, correctly for concave rings.
///
/// Non-finite coordinates paint nothing: `Shape::Noop` rather than a garbage fan. Every path below
/// this guard may therefore compare floats directly.
pub fn fill(points: Vec<Pos2>, color: Color32) -> Shape {
    if points.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
        return Shape::Noop;
    }
    if is_convex(&points) {
        // The ONLY call into egui's convex-only fill in this repository, and it is reached only
        // after the check above.
        return Shape::convex_polygon(points, color, Stroke::NONE);
    }
    match ear_clip(&points) {
        Some(triangles) => {
            let mut mesh = Mesh::default();
            for point in &points {
                mesh.colored_vertex(*point, color);
            }
            for [a, b, c] in triangles {
                mesh.add_triangle(a, b, c);
            }
            Shape::mesh(mesh)
        }
        None => Shape::closed_line(points, Stroke::new(UNFILLABLE_OUTLINE_WIDTH, color)),
    }
}

/// Signed twice-area of the ring; positive for a counter-clockwise ring in a y-up frame.
#[must_use]
fn signed_area2(points: &[Pos2]) -> f32 {
    let n = points.len();
    let mut acc = 0.0;
    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        acc += a.x * b.y - b.x * a.y;
    }
    acc
}

/// `> 0` when the path `a → b → c` turns left (counter-clockwise in a y-up frame). Also serves as
/// the half-plane test for the directed edge `a → b` against `c`, since the two differ only by a
/// zero term.
#[must_use]
fn turn(a: Pos2, b: Pos2, c: Pos2) -> f32 {
    (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
}

/// Inclusive point-in-triangle for a counter-clockwise triangle.
#[must_use]
fn in_triangle(p: Pos2, a: Pos2, b: Pos2, c: Pos2) -> bool {
    turn(a, b, p) >= 0.0 && turn(b, c, p) >= 0.0 && turn(c, a, p) >= 0.0
}

/// Count cyclic sign alternations in a sequence of edge-component signs, ignoring zeros.
#[must_use]
fn cyclic_sign_changes(signs: impl Iterator<Item = f32>) -> u32 {
    let (mut first, mut last, mut changes) = (0i8, 0i8, 0u32);
    for value in signs {
        let sign = if value > 0.0 {
            1i8
        } else if value < 0.0 {
            -1i8
        } else {
            continue;
        };
        if first == 0 {
            first = sign;
        } else if sign != last {
            changes += 1;
        }
        last = sign;
    }
    if first != 0 && last != first {
        changes += 1;
    }
    changes
}

/// Whether the ring bounds a convex region **traversed exactly once**.
///
/// Two conditions, both necessary. (1) every turn shares one sign (collinear vertices allowed);
/// (2) the edge-direction signs alternate at most twice in x and at most twice in y. Condition (1)
/// alone admits star polygons — a pentagram turns the same way at every vertex but winds twice, and
/// is emphatically not convex — so (2) bounds the traversal to a single revolution. This is the
/// classic O(n) convexity test (Graphics Gems IV, "Testing the Convexity of a Polygon").
#[must_use]
fn is_convex(points: &[Pos2]) -> bool {
    let n = points.len();
    if n < 4 {
        // A ring of 3 or fewer vertices cannot enclose a concavity.
        return true;
    }
    let mut sign = 0i8;
    for i in 0..n {
        let t = turn(points[i], points[(i + 1) % n], points[(i + 2) % n]);
        if t > TURN_EPS {
            if sign < 0 {
                return false;
            }
            sign = 1;
        } else if t < -TURN_EPS {
            if sign > 0 {
                return false;
            }
            sign = -1;
        }
    }
    let edge = |i: usize| {
        let a = points[i];
        let b = points[(i + 1) % n];
        (b.x - a.x, b.y - a.y)
    };
    cyclic_sign_changes((0..n).map(|i| edge(i).0)) <= 2
        && cyclic_sign_changes((0..n).map(|i| edge(i).1)) <= 2
}

/// Ear-clip a simple polygon into `n - 2` triangles, as indices into `points`.
///
/// Returns `None` when the ring is degenerate (zero enclosed area) or when a full pass over the
/// remaining ring finds no ear — which is what a self-intersecting ring looks like from inside the
/// algorithm. Callers must treat `None` as "cannot be filled", never as "fill it anyway".
///
/// **Failure modes, stated rather than assumed.** Ear clipping is defined for *simple* polygons —
/// one closed ring, no self-intersections, no holes. `Primitive::Polygon` carries exactly one ring,
/// so holes are not representable and are out of scope by construction. Self-intersection is
/// *detected* by the no-ear-found bail rather than *decided*: for some self-intersecting rings the
/// algorithm can still clip its way to the end and emit overlapping triangles, so `Some` is not a
/// proof of simplicity. That residual is bounded by the same contract the producer states — scene
/// polygons are simple rings — and the failure it could produce is the pre-existing one, not a new
/// one. Exactly-collinear vertices are never clipped as ears; they are removed as neighbours later
/// in the sweep, and a ring that is entirely collinear has zero area and is rejected up front.
/// Cost is O(n²) when ears are found promptly and O(n³) in the pathological case where every
/// candidate is rejected before each clip — for the 43-vertex MountainCar hill that ceiling is
/// ~80k float operations per polygon, and at most 64 lanes are ever drawn. Nothing is cached
/// between frames.
#[expect(
    clippy::many_single_char_names,
    reason = "names follow the ear-clipping notation: ring size n and m, triangle corners a, b, c"
)]
#[must_use]
fn ear_clip(points: &[Pos2]) -> Option<Vec<[u32; 3]>> {
    let n = points.len();
    if n < 3 || n > u32::MAX as usize {
        return None;
    }
    let area2 = signed_area2(points);
    if !area2.is_finite() || area2.abs() <= TURN_EPS {
        return None;
    }
    // Work counter-clockwise so "convex vertex" is simply "left turn".
    let ring_len = u32::try_from(n).ok()?;
    let mut ring: Vec<u32> = (0..ring_len).collect();
    if area2 < 0.0 {
        ring.reverse();
    }

    let mut triangles = Vec::with_capacity(n - 2);
    let mut cursor = 0usize;
    let mut misses = 0usize;
    while ring.len() > 3 {
        let m = ring.len();
        if is_ear(points, &ring, cursor) {
            let a = ring[(cursor + m - 1) % m];
            let b = ring[cursor];
            let c = ring[(cursor + 1) % m];
            triangles.push([a, b, c]);
            ring.remove(cursor);
            cursor %= ring.len();
            misses = 0;
        } else {
            cursor = (cursor + 1) % m;
            misses += 1;
            if misses > m {
                // A full pass with no ear: the ring is not a simple polygon.
                return None;
            }
        }
    }
    triangles.push([ring[0], ring[1], ring[2]]);
    Some(triangles)
}

/// Whether the ring vertex at `cursor` is an ear: a strictly convex corner whose triangle contains
/// no other *reflex* vertex of the remaining ring. Only reflex vertices can invalidate an ear, and
/// testing them inclusively (a vertex ON the triangle's boundary blocks the ear) keeps the sweep
/// conservative — it can refuse a valid ear, never accept an invalid one.
#[expect(
    clippy::many_single_char_names,
    reason = "names follow the ear-test notation: corner triangle a, b, c and candidate vertex p"
)]
#[must_use]
fn is_ear(points: &[Pos2], ring: &[u32], cursor: usize) -> bool {
    let m = ring.len();
    let prev = (cursor + m - 1) % m;
    let next = (cursor + 1) % m;
    let a = points[ring[prev] as usize];
    let b = points[ring[cursor] as usize];
    let c = points[ring[next] as usize];
    // Reflex or collinear corners are not ears. NaN cannot reach here: `fill` rejects non-finite
    // coordinates before any of this runs, so `<=` needs no NaN-ordering caveat.
    if turn(a, b, c) <= TURN_EPS {
        return false;
    }
    for j in 0..m {
        if j == cursor || j == prev || j == next {
            continue;
        }
        let p = points[ring[j] as usize];
        let jp = points[ring[(j + m - 1) % m] as usize];
        let jn = points[ring[(j + 1) % m] as usize];
        if turn(jp, p, jn) > TURN_EPS {
            // Convex vertex: cannot make the corner non-simple.
            continue;
        }
        if in_triangle(p, a, b, c) {
            return false;
        }
    }
    true
}
