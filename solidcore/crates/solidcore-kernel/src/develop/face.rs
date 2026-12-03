//! A face of the exact class developed: its loops' pcurves laid flat by its chart.
//!
//! Each pcurve is decided from its data: a straight parameter segment (a degree-1 B-spline with
//! two control points) maps to the chart's exact segment ([`Chart::segment`]), a line or a
//! circular arc; any other pcurve maps by the chart's exact curve map ([`Chart::curve2`]), exact
//! on a plane and a cylinder. Loops and edges keep their order.
//!
//! Upstream: none (not in SMLib).
//!
//! References: M. P. do Carmo, *Differential Geometry of Curves and Surfaces* (1976), §4-2
//! (isometries and developable surfaces).
//!
//! | Rust                 | Upstream |
//! |----------------------|----------|
//! | [`FlatEdge`]         | (none)   |
//! | [`FlatFace`]         | (none)   |
//! | [`develop_face`]     | (none)   |
//! | [`along`]            | (none)   |
//! | [`FlatEdge::moved`]  | (none)   |
//! | [`FlatEdge::mirrored`] | (none) |
//! | [`FlatFace::moved`]  | (none)   |
//! | [`FlatFace::mirrored`] | (none) |
//!
//! Deviations: no upstream counterpart. No recursion.

use crate::develop::chart::Chart;
use crate::develop::edge::FlatSpan;
use crate::develop::rigid::Rigid2;
use crate::develop::spiral;
use crate::develop::DevelopFailure;
use crate::eval::Curve2;
use crate::kernel::Kernel;
use crate::math::{det, Point2, Vec2};
use crate::nurbs::math::gamma;
use crate::prism::profile::Seg2;
use crate::{Result, SolidError};

const OP: &str = "develop::face";

/// A flat edge of the exact class: a line or a circular arc (`Seg2`), or a pcurve's image by a
/// linear chart (`Curve2` in the flat's (x, y)). Each exact kind carries the proved bound of its
/// two ends' rounding, `[start, end]`.
#[derive(Clone, Debug, PartialEq)]
pub enum FlatEdge {
    /// A line or an arc of the cone's exact class.
    Seg {
        /// The segment.
        seg: Seg2,
        /// The bound of each end's rounding, `[start, end]`.
        ends: [f64; 2],
    },
    /// The image of a pcurve by a linear chart.
    Curve {
        /// The image curve.
        curve: Curve2,
        /// The bound of each end's rounding, `[start, end]`.
        ends: [f64; 2],
    },
    /// Cubic Hermite spans of the certified class, each within its own `bound` of the developed
    /// edge; `bound` the largest.
    Spans {
        /// The spans in parameter order.
        spans: Vec<FlatSpan>,
        /// The largest span bound.
        bound: f64,
    },
}

/// A developed face: for each loop, its edges' images in order, in the chart's flat frame.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatFace {
    /// The loops, in the face's order.
    pub loops: Vec<Vec<FlatEdge>>,
}

/// The pcurve run with its loop: itself for a forward use; for a backward one its control points
/// reversed and its knots negated and reversed, the same curve bit for bit.
#[must_use]
pub fn along(c: &Curve2, forward: bool) -> Curve2 {
    if forward {
        return c.clone();
    }
    match c {
        Curve2::Spline { knots, points } => Curve2::Spline {
            knots: knots.iter().rev().map(|k| -k).collect(),
            points: points.iter().rev().copied().collect(),
        },
        Curve2::RationalSpline { knots, homogeneous } => Curve2::RationalSpline {
            knots: knots.iter().rev().map(|k| -k).collect(),
            homogeneous: homogeneous.iter().rev().copied().collect(),
        },
    }
}

/// The reflection `(x, y) -> (x, -y)` of a point.
fn flip(p: Point2) -> Point2 {
    Vec2::new(p.x, -p.y)
}

/// The reflection of a vector.
fn flip_vec(v: Vec2) -> Vec2 {
    Vec2::new(v.x, -v.y)
}

/// The rounding a point gains under a rigid motion: two products, a sum and the shift per coordinate.
fn grow(m: &Rigid2, p: Point2) -> f64 {
    let s = m.shift();
    gamma(4) * (p.x.abs() + p.y.abs() + s.x.abs() + s.y.abs())
}

impl FlatEdge {
    /// The two ends' images and their proved rounding bounds.
    ///
    /// # Errors
    ///
    /// `NoExactImage` for an edge the chart does not make a line, arc or spline of.
    pub fn ends(&self) -> Result<([Point2; 2], [f64; 2])> {
        let f = flat_ends(self)?;
        Ok(([f.start, f.end], [f.start_bound, f.end_bound]))
    }

    /// The largest proved rounding bound of the edge's ends, or its largest span bound.
    #[must_use]
    pub fn bound(&self) -> f64 {
        match self {
            FlatEdge::Seg { ends: [a, b], .. } | FlatEdge::Curve { ends: [a, b], .. } => {
                (*a).max(*b)
            }
            FlatEdge::Spans { bound, .. } => *bound,
        }
    }

    /// The edge carried by a rigid motion, its ends' bounds grown by the rounding the motion adds.
    #[must_use]
    pub fn moved(&self, m: &Rigid2) -> FlatEdge {
        let (a, b) = match self.ends() {
            Ok(([a, b], _)) => (a, b),
            Err(_) => (Vec2::ZERO, Vec2::ZERO),
        };
        match self {
            FlatEdge::Seg {
                seg,
                ends: [ea, eb],
            } => {
                let turn = match seg {
                    Seg2::Arc {
                        radius,
                        start,
                        sweep,
                        ..
                    } => *radius * gamma(2) * (start.abs() + sweep.abs() + m.angle().abs()),
                    _ => 0.0,
                };
                FlatEdge::Seg {
                    seg: m.seg(seg),
                    ends: [*ea + grow(m, a) + turn, *eb + grow(m, b) + turn],
                }
            }
            FlatEdge::Curve {
                curve,
                ends: [ea, eb],
            } => FlatEdge::Curve {
                curve: m.curve2(curve),
                ends: [*ea + grow(m, a), *eb + grow(m, b)],
            },
            FlatEdge::Spans { spans, .. } => {
                let spans: Vec<FlatSpan> = spans
                    .iter()
                    .map(|sp| {
                        let FlatSpan {
                            t,
                            p: [p0, p1],
                            d: [d0, d1],
                            bound,
                        } = *sp;
                        FlatSpan {
                            t,
                            p: [m.point(p0), m.point(p1)],
                            d: [m.vector(d0), m.vector(d1)],
                            bound: bound + grow(m, p0).max(grow(m, p1)),
                        }
                    })
                    .collect();
                let bound = spans.iter().map(|s| s.bound).fold(0.0, f64::max);
                FlatEdge::Spans { spans, bound }
            }
        }
    }

    /// The edge's image under the reflection `(x, y) -> (x, -y)`; its bounds and parameters kept.
    #[must_use]
    pub fn mirrored(&self) -> FlatEdge {
        match self {
            FlatEdge::Seg { seg, ends } => FlatEdge::Seg {
                seg: mirror_seg(seg),
                ends: *ends,
            },
            FlatEdge::Curve { curve, ends } => FlatEdge::Curve {
                curve: mirror_curve(curve),
                ends: *ends,
            },
            FlatEdge::Spans { spans, bound } => FlatEdge::Spans {
                spans: spans
                    .iter()
                    .map(|sp| {
                        let FlatSpan {
                            t,
                            p: [p0, p1],
                            d: [d0, d1],
                            bound,
                        } = *sp;
                        FlatSpan {
                            t,
                            p: [flip(p0), flip(p1)],
                            d: [flip_vec(d0), flip_vec(d1)],
                            bound,
                        }
                    })
                    .collect(),
                bound: *bound,
            },
        }
    }
}

/// A segment under the reflection `(x, y) -> (x, -y)`; an arc turns the other way.
fn mirror_seg(s: &Seg2) -> Seg2 {
    match s {
        Seg2::Line { a, b } => Seg2::Line {
            a: flip(*a),
            b: flip(*b),
        },
        Seg2::Arc {
            center,
            radius,
            start,
            sweep,
        } => Seg2::Arc {
            center: flip(*center),
            radius: *radius,
            start: -*start,
            sweep: -*sweep,
        },
        Seg2::Cubic { p0, p1, p2, p3 } => Seg2::Cubic {
            p0: flip(*p0),
            p1: flip(*p1),
            p2: flip(*p2),
            p3: flip(*p3),
        },
        Seg2::Conic { a, apex, b, w } => Seg2::Conic {
            a: flip(*a),
            apex: flip(*apex),
            b: flip(*b),
            w: *w,
        },
        Seg2::Bezier { n, p } => {
            let mut q = *p;
            for x in q.iter_mut().take(usize::from(*n) + 1) {
                *x = flip(*x);
            }
            Seg2::Bezier { n: *n, p: q }
        }
    }
}

/// A pcurve under the reflection `(u, v) -> (u, -v)`; the knots are kept.
fn mirror_curve(c: &Curve2) -> Curve2 {
    match c {
        Curve2::Spline { knots, points } => Curve2::Spline {
            knots: knots.clone(),
            points: points.iter().map(|&[x, y]| [x, -y]).collect(),
        },
        Curve2::RationalSpline { knots, homogeneous } => Curve2::RationalSpline {
            knots: knots.clone(),
            homogeneous: homogeneous
                .iter()
                .map(|&[h0, h1, h2]| [h0, -h1, h2])
                .collect(),
        },
    }
}

impl FlatFace {
    /// The face carried by a rigid motion, edge by edge; loops and their order kept.
    #[must_use]
    pub fn moved(&self, m: &Rigid2) -> FlatFace {
        FlatFace {
            loops: self
                .loops
                .iter()
                .map(|lp| lp.iter().map(|e| e.moved(m)).collect())
                .collect(),
        }
    }

    /// The face's image under the reflection `(x, y) -> (x, -y)`, edge by edge.
    #[must_use]
    pub fn mirrored(&self) -> FlatFace {
        FlatFace {
            loops: self
                .loops
                .iter()
                .map(|lp| lp.iter().map(FlatEdge::mirrored).collect())
                .collect(),
        }
    }

    /// The largest rounding bound over every edge; `0` for a face with no edge.
    #[must_use]
    pub fn bound(&self) -> f64 {
        self.loops
            .iter()
            .flatten()
            .map(FlatEdge::bound)
            .fold(0.0, f64::max)
    }
}

/// Every loop of a face developed by its chart. Each pcurve is an event of its data: a straight
/// parameter segment maps to the chart's segment; on a cone, any other pcurve develops as spans
/// of the certified class, within `target` (read only there); on a plane or a cylinder, any other
/// pcurve maps by the chart's curve map.
///
/// # Errors
///
/// `NoLoops` for a face with no loop, or a loop with no edge; the chart's refusal for an edge
/// it does not keep (the cone's apex and behind-apex refusals); the spans' refusals on a cone.
pub fn develop_face(
    k: &Kernel,
    chart: &Chart,
    loops: &[Vec<Curve2>],
    target: f64,
) -> Result<FlatFace> {
    if loops.is_empty() || loops.iter().any(Vec::is_empty) {
        return Err(SolidError::develop(OP, DevelopFailure::NoLoops));
    }
    let loops = loops
        .iter()
        .map(|lp| {
            lp.iter()
                .map(|c| flat_edge(k, chart, c, target))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    for (index, lp) in loops.iter().enumerate() {
        closed(index, lp)?;
    }
    Ok(FlatFace { loops })
}

/// The loop closes in the flat: each edge's end is the next edge's start (the loop's last edge to
/// its first), to within the two ends' proved bounds: each end's own rounding for a line, arc or
/// curve, and the spans' bounds for developed spans. The gap refuses it `LoopOpen`; the turn is not
/// measured here, so it is 0.
fn closed(index: usize, lp: &[FlatEdge]) -> Result<()> {
    let ends = lp.iter().map(flat_ends).collect::<Result<Vec<_>>>()?;
    for (edge, next) in ends.iter().zip(ends.iter().cycle().skip(1)) {
        let gap = (edge.end - next.start).length();
        if gap > edge.end_bound + next.start_bound {
            return Err(SolidError::develop(
                OP,
                DevelopFailure::LoopOpen {
                    index,
                    gap,
                    turn: 0.0,
                },
            ));
        }
    }
    Ok(())
}

/// The start and the end of a flat edge, each with the proved bound on its rounding. A flat edge
/// the chart does not make a line, arc or spline of is refused as no exact image.
struct FlatEnds {
    start: Point2,
    end: Point2,
    start_bound: f64,
    end_bound: f64,
}

fn flat_ends(e: &FlatEdge) -> Result<FlatEnds> {
    let no_image = || SolidError::develop(OP, DevelopFailure::NoExactImage);
    let exact = |(start, end): (Point2, Point2), [start_bound, end_bound]: [f64; 2]| FlatEnds {
        start,
        end,
        start_bound,
        end_bound,
    };
    Ok(match e {
        FlatEdge::Seg {
            seg: Seg2::Line { a, b },
            ends,
        } => exact((*a, *b), *ends),
        FlatEdge::Seg {
            seg:
                Seg2::Arc {
                    center,
                    radius,
                    start,
                    sweep,
                },
            ends,
        } => {
            let at = |t: f64| {
                let (s, c) = det::sin_cos(t);
                *center + Vec2::new(c, s) * *radius
            };
            exact((at(*start), at(*start + *sweep)), *ends)
        }
        FlatEdge::Seg { .. } => return Err(no_image()),
        FlatEdge::Curve {
            curve: Curve2::Spline { points, .. },
            ends,
        } => match (points.first(), points.last()) {
            (Some(&[x0, y0]), Some(&[x1, y1])) => {
                exact((Vec2::new(x0, y0), Vec2::new(x1, y1)), *ends)
            }
            _ => return Err(no_image()),
        },
        FlatEdge::Curve {
            curve: Curve2::RationalSpline { homogeneous, .. },
            ends,
        } => match (homogeneous.first(), homogeneous.last()) {
            (Some(&[x0, y0, w0]), Some(&[x1, y1, w1])) if w0 != 0.0 && w1 != 0.0 => exact(
                (Vec2::new(x0 / w0, y0 / w0), Vec2::new(x1 / w1, y1 / w1)),
                *ends,
            ),
            _ => return Err(no_image()),
        },
        FlatEdge::Spans { spans, bound } => match (spans.first(), spans.last()) {
            (Some(first), Some(last)) => {
                let [a, _] = first.p;
                let [_, b] = last.p;
                exact((a, b), [*bound, *bound])
            }
            _ => return Err(no_image()),
        },
    })
}

/// The flat image of one pcurve: a segment when it is straight and the chart keeps it exact,
/// else the curve's image: its curve map off a cone, its spans within `target` on one.
///
/// # Errors
///
/// The chart's refusal for a curve it does not keep (the cone's apex and behind-apex refusals);
/// the spans' refusals on a cone.
pub fn flat_edge(k: &Kernel, chart: &Chart, c: &Curve2, target: f64) -> Result<FlatEdge> {
    match (chart.cone(), straight(c)) {
        (None, Some([a, b])) => {
            let (seg, ends) = chart.segment(a, b)?;
            Ok(FlatEdge::Seg { seg, ends })
        }
        (None, None) => Ok(FlatEdge::Curve {
            curve: chart.curve2(c)?,
            ends: chart.curve_end_bounds(c)?,
        }),
        (Some(_), Some([a, b])) if a[0] == b[0] || a[1] == b[1] => {
            let (seg, ends) = chart.segment(a, b)?;
            Ok(FlatEdge::Seg { seg, ends })
        }
        (Some(_), _) => {
            let (spans, bound) = spiral::develop_cone_edge(k, chart, c, target)?;
            Ok(FlatEdge::Spans { spans, bound })
        }
    }
}

/// The two end points of a straight parameter segment, a degree-1 B-spline with two control
/// points (four knots); `None` for any other pcurve.
fn straight(c: &Curve2) -> Option<[[f64; 2]; 2]> {
    match c {
        Curve2::Spline { knots, points } if knots.len() == 4 => match points.as_slice() {
            [a, b] => Some([*a, *b]),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{Frame, Surface};
    use crate::math::{det, Vec2, HALF_PI};
    use crate::nurbs::math::gamma;
    use crate::prism::profile::Loop2;
    use std::f64::consts::PI;

    fn std_frame() -> Frame {
        Frame {
            origin: [0.0, 0.0, 0.0],
            x_axis: [1.0, 0.0, 0.0],
            y_axis: [0.0, 1.0, 0.0],
        }
    }

    fn cyl(radius: f64) -> Surface {
        Surface::Cylinder {
            frame: std_frame(),
            radius,
        }
    }

    fn cone(radius_at_origin: f64, half_angle: f64) -> Surface {
        Surface::Cone {
            frame: std_frame(),
            radius_at_origin,
            half_angle,
        }
    }

    fn seg(a: [f64; 2], b: [f64; 2]) -> Curve2 {
        Curve2::Spline {
            knots: vec![0.0, 0.0, 1.0, 1.0],
            points: vec![a, b],
        }
    }

    /// The four straight pcurves of the parameter rectangle, in order.
    fn rect(u0: f64, u1: f64, v0: f64, v1: f64) -> Vec<Curve2> {
        vec![
            seg([u0, v0], [u1, v0]),
            seg([u1, v0], [u1, v1]),
            seg([u1, v1], [u0, v1]),
            seg([u0, v1], [u0, v0]),
        ]
    }

    fn line_of(e: &FlatEdge) -> (Vec2, Vec2) {
        match e {
            FlatEdge::Seg {
                seg: Seg2::Line { a, b },
                ..
            } => (*a, *b),
            other => panic!("not a line: {other:?}"),
        }
    }

    fn segs_of(edges: &[FlatEdge]) -> Vec<Seg2> {
        edges
            .iter()
            .map(|e| match e {
                FlatEdge::Seg { seg, .. } => *seg,
                FlatEdge::Curve { .. } | FlatEdge::Spans { .. } => panic!("not a segment"),
            })
            .collect()
    }

    /// The start and the end of a flat segment.
    fn ends(s: &Seg2) -> (Vec2, Vec2) {
        match *s {
            Seg2::Line { a, b } => (a, b),
            Seg2::Arc {
                center,
                radius,
                start,
                sweep,
            } => {
                let (s0, c0) = det::sin_cos(start);
                let (s1, c1) = det::sin_cos(start + sweep);
                (
                    center + Vec2::new(c0, s0) * radius,
                    center + Vec2::new(c1, s1) * radius,
                )
            }
            ref other => panic!("not a line or an arc: {other:?}"),
        }
    }

    /// Each segment's end is the next one's start, within 1e-12 of their size.
    fn assert_closed(segs: &[Seg2]) {
        for (i, s) in segs.iter().enumerate() {
            let next = &segs[(i + 1) % segs.len()];
            let (_, end) = ends(s);
            let (start, _) = ends(next);
            let tol = 1e-12 * end.length().max(1.0);
            assert!(
                (end - start).length() <= tol,
                "segment {i} ends at {end:?}, next starts at {start:?}"
            );
        }
    }

    /// A face of a cylinder: its rectangle lies flat as the unrolled rectangle, with its four
    /// lines meeting end to end (the same doubles).
    #[test]
    fn a_cylinders_rectangle_lies_flat_as_its_unrolled_rectangle() {
        let chart = Chart::of(&cyl(10.0), 0.0).unwrap();
        let flat = develop_face(
            &Kernel::default(),
            &chart,
            &[rect(0.0, HALF_PI, 0.0, 5.0)],
            1e-6,
        )
        .unwrap();
        let [edges] = flat.loops.as_slice() else {
            panic!("not one loop");
        };
        assert_eq!(line_of(&edges[0]).0, Vec2::ZERO);
        for pair in edges.windows(2) {
            assert_eq!(line_of(&pair[0]).1, line_of(&pair[1]).0);
        }
        let area = Loop2 {
            segs: segs_of(edges),
        }
        .signed_area()
        .unwrap();
        let want = 5.0 * PI * 5.0;
        assert!((area.value - want).abs() <= area.bound + 1e-12 * want);

        let deep = Chart::of(&cyl(10.0), 1.0).unwrap();
        let flat = develop_face(
            &Kernel::default(),
            &deep,
            &[rect(0.0, HALF_PI, 0.0, 5.0)],
            1e-6,
        )
        .unwrap();
        let area = Loop2 {
            segs: segs_of(&flat.loops[0]),
        }
        .signed_area()
        .unwrap();
        let want = 11.0 / 2.0 * PI * 5.0;
        assert!((area.value - want).abs() <= area.bound + 1e-12 * want);
    }

    /// A cone's band lies flat as a sector of an annulus: its two parallels are arcs, its two
    /// rulings lines, and the loop is closed with the sector's signed area.
    #[test]
    fn a_cones_band_lies_flat_as_a_sector_of_an_annulus() {
        let chart = Chart::of(&cone(1.0, 0.4), 0.0).unwrap();
        let flat = develop_face(
            &Kernel::default(),
            &chart,
            &[rect(0.0, HALF_PI, 0.0, 2.0)],
            1e-6,
        )
        .unwrap();
        let segs = segs_of(&flat.loops[0]);
        let kinds: Vec<bool> = segs.iter().map(|s| matches!(s, Seg2::Arc { .. })).collect();
        assert_eq!(kinds, vec![true, false, true, false]);
        assert_closed(&segs);

        let sin = det::sin(0.4);
        let phi = HALF_PI * sin;
        let rho0 = 1.0 / sin;
        let rho1 = (1.0 + 2.0 * det::tan(0.4)) / sin;
        let want = phi / 2.0 * (rho1 * rho1 - rho0 * rho0);
        let area = Loop2 { segs }.signed_area().unwrap();
        assert!((area.value - want).abs() <= area.bound + 1e-12 * want);
    }

    /// A cone's band at parameters that are not dyadic closes in the flat: its arcs' rounded ends
    /// are within their proved bounds of the rulings' starts.
    #[test]
    fn a_cones_band_at_inexact_parameters_closes_in_the_flat() {
        let chart = Chart::of(&cone(1.0, 0.4), 0.0).unwrap();
        let flat = develop_face(
            &Kernel::default(),
            &chart,
            &[rect(0.1, 0.9, 0.2, 0.8)],
            1e-6,
        )
        .unwrap();
        assert_eq!(flat.loops.len(), 1);
    }

    /// A ruling to the apex ends at the flat's origin exactly, and a depth that puts the
    /// apex's far end behind the neutral surface's apex is refused.
    #[test]
    fn a_ruling_to_the_apex_ends_at_the_flat_origin() {
        let chart = Chart::of(&cone(0.0, 0.4), 0.0).unwrap();
        let flat = develop_face(
            &Kernel::default(),
            &chart,
            &[vec![
                seg([0.3, 2.0], [0.3, 0.0]),
                seg([0.3, 0.0], [0.3, 2.0]),
            ]],
            1e-6,
        )
        .unwrap();
        let (_, b) = line_of(&flat.loops[0][0]);
        assert_eq!(b, Vec2::ZERO);

        let past = Chart::of(&cone(0.0, 0.4), -0.1).unwrap();
        match develop_face(
            &Kernel::default(),
            &past,
            &[vec![seg([0.3, 2.0], [0.3, 0.0])]],
            1e-6,
        ) {
            Err(e) => assert!(matches!(
                e.develop_failure(),
                Some(DevelopFailure::PastApex { .. })
            )),
            Ok(_) => panic!("a point past the apex was laid flat"),
        }
    }

    /// A planar face's quadratic spline edge maps by its control points, and its straight
    /// edge stays a line.
    #[test]
    fn a_planes_spline_edge_maps_by_its_controls() {
        let plane = Surface::Plane {
            origin: [0.0, 0.0, 0.0],
            u_axis: [2.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        };
        let chart = Chart::of(&plane, 0.0).unwrap();
        let spline = Curve2::Spline {
            knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            points: vec![[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
        };
        let flat = develop_face(
            &Kernel::default(),
            &chart,
            &[vec![spline, seg([2.0, 0.0], [0.0, 0.0])]],
            1e-6,
        )
        .unwrap();
        let [e0, e1] = flat.loops[0].as_slice() else {
            panic!("not two edges");
        };
        match e0 {
            FlatEdge::Curve {
                curve: Curve2::Spline { points, .. },
                ..
            } => {
                assert_eq!(points, &vec![[0.0, 0.0], [2.0, 1.0], [4.0, 0.0]]);
            }
            other => panic!("not a polynomial curve: {other:?}"),
        }
        assert_eq!(line_of(e1), (Vec2::new(4.0, 0.0), Vec2::new(0.0, 0.0)));
    }

    /// A cone's face with a spiral edge lies flat: its parallel is an arc, its ruling a line, and
    /// the spiral's spans start and end at the line's end and the arc's start.
    #[test]
    fn a_cones_face_with_a_spiral_edge_lies_flat() {
        let k = Kernel::default();
        let chart = Chart::of(&cone(1.0, 0.4), 0.0).unwrap();
        let spiral = seg([1.0, 1.0], [0.0, 0.0]);
        let boundary = vec![
            seg([0.0, 0.0], [1.0, 0.0]),
            seg([1.0, 0.0], [1.0, 1.0]),
            spiral,
        ];
        let flat = develop_face(&k, &chart, &[boundary], 1e-6).unwrap();
        let [edges] = flat.loops.as_slice() else {
            panic!("not one loop");
        };
        let [arc, line, FlatEdge::Spans { spans, bound }] = edges.as_slice() else {
            panic!("not an arc, a line and spans: {edges:?}");
        };
        let FlatEdge::Seg {
            seg: arc_seg @ Seg2::Arc { .. },
            ..
        } = arc
        else {
            panic!("the parallel is not an arc: {arc:?}");
        };
        let (arc_start, _) = ends(arc_seg);
        let (_, line_end) = line_of(line);
        let first = spans.first().expect("a span");
        let last = spans.last().expect("a span");
        let slack = bound + gamma(64) * (1.0 + det::tan(0.4)) / det::sin(0.4);
        assert!((first.point(first.t[0]) - line_end).length() <= slack);
        assert!((last.point(last.t[1]) - arc_start).length() <= slack);
    }

    /// A face with no loop, and a loop with no edge, have no boundary to lay flat: both are refused.
    #[test]
    fn a_face_with_no_boundary_is_refused_no_loop() {
        let chart = Chart::of(&cyl(10.0), 0.0).unwrap();
        match develop_face(&Kernel::default(), &chart, &[], 1e-6) {
            Err(e) => assert_eq!(e.develop_failure(), Some(&DevelopFailure::NoLoops)),
            Ok(_) => panic!("a face with no loop was laid flat"),
        }
    }

    #[test]
    fn a_face_with_no_boundary_is_refused_empty_loop() {
        let chart = Chart::of(&cyl(10.0), 0.0).unwrap();
        match develop_face(
            &Kernel::default(),
            &chart,
            &[rect(0.0, HALF_PI, 0.0, 5.0), vec![]],
            1e-6,
        ) {
            Err(e) => assert_eq!(e.develop_failure(), Some(&DevelopFailure::NoLoops)),
            Ok(_) => panic!("a loop with no edge was laid flat"),
        }
    }

    /// The two circles of a cylinder's band, each one edge round the seam, are refused open.
    #[test]
    fn a_cylinders_band_round_its_seam_is_refused_open() {
        let chart = Chart::of(&cyl(10.0), 0.0).unwrap();
        let seam = vec![
            vec![seg([0.0, 0.0], [2.0 * PI, 0.0])],
            vec![seg([2.0 * PI, 5.0], [0.0, 5.0])],
        ];
        match develop_face(&Kernel::default(), &chart, &seam, 1e-6) {
            Err(e) => assert!(matches!(
                e.develop_failure(),
                Some(DevelopFailure::LoopOpen { index: 0, .. })
            )),
            Ok(_) => panic!("a band's loop round its seam was laid flat"),
        }
    }

    /// A backward use's pcurve runs the other way as the same curve: points reversed, knots negated.
    #[test]
    fn a_backward_use_runs_its_pcurve_the_other_way() {
        let c = Curve2::Spline {
            knots: vec![0.0, 0.0, 2.0, 2.0],
            points: vec![[1.0, 0.0], [1.0, 5.0]],
        };
        assert_eq!(along(&c, true), c);
        assert_eq!(
            along(&c, false),
            Curve2::Spline {
                knots: vec![-2.0, -2.0, -0.0, -0.0],
                points: vec![[1.0, 5.0], [1.0, 0.0]],
            }
        );
        let r = Curve2::RationalSpline {
            knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            homogeneous: vec![[1.0, 0.0, 1.0], [0.5, 0.5, 0.5], [0.0, 1.0, 1.0]],
        };
        assert_eq!(along(&along(&r, false), false), r);
    }

    /// A flat edge moved by a quarter turn and a shift ends where its ends move to, within its bounds.
    #[test]
    fn a_flat_edge_moves_with_its_ends() {
        use crate::develop::rigid::Rigid2;
        let m = Rigid2::turn(HALF_PI).then(&Rigid2::shifted(Vec2::new(10.0, 0.0)));
        let e = FlatEdge::Seg {
            seg: Seg2::Line {
                a: Vec2::new(0.0, 0.0),
                b: Vec2::new(4.0, 0.0),
            },
            ends: [0.0, 0.0],
        };
        let ([a, b], [ea, eb]) = e.moved(&m).ends().unwrap();
        assert!((a - Vec2::new(10.0, 0.0)).length() <= ea + 1e-15);
        assert!((b - Vec2::new(10.0, 4.0)).length() <= eb);
        assert!(eb > 0.0 && eb < 1e-13);
        let face = FlatFace {
            loops: vec![vec![e.clone()]],
        };
        assert_eq!(
            face.moved(&Rigid2::IDENTITY).loops[0][0].ends().unwrap().0,
            e.ends().unwrap().0
        );
        assert_eq!(face.bound(), 0.0);
    }

    /// Mirroring twice is the identity, and an arc mirrored turns the other way about its mirrored centre.
    #[test]
    fn a_flat_face_mirrored_twice_is_itself() {
        let arc = FlatEdge::Seg {
            seg: Seg2::Arc {
                center: Vec2::new(1.0, 2.0),
                radius: 3.0,
                start: 0.5,
                sweep: 1.0,
            },
            ends: [1e-15, 2e-15],
        };
        let line = FlatEdge::Seg {
            seg: Seg2::Line {
                a: Vec2::new(0.0, 1.0),
                b: Vec2::new(2.0, -1.0),
            },
            ends: [0.0, 0.0],
        };
        let face = FlatFace {
            loops: vec![vec![arc, line]],
        };
        let once = face.mirrored();
        assert_eq!(
            once.loops[0][0],
            FlatEdge::Seg {
                seg: Seg2::Arc {
                    center: Vec2::new(1.0, -2.0),
                    radius: 3.0,
                    start: -0.5,
                    sweep: -1.0,
                },
                ends: [1e-15, 2e-15],
            }
        );
        assert_eq!(once.mirrored(), face);
    }
}
