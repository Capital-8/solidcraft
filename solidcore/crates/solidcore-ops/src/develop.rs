//! Developable faces laid flat: a face's surface mapped onto the plane by a map that keeps lengths,
//! its loops' edges carried into the flat, and the typed refusal a development gives. The flat
//! region folds back onto the surface (a one-face sheet, and the sheets of several pieces sewn). The
//! plane or the cylinder tangent to a piece along a ruling is laid edge to edge with it.
//! The kernel computes every number ([`solidcore::develop`]); ops reads the record, converts it,
//! and calls the kernel. No type here names a use of the development.
//!
//! Upstream: none. SMLib has no development of a face.
//!
//! Deviations: no upstream counterpart. No call recurses.

use solidcore::develop::chart::Chart;
use solidcore::develop::face as kf;
use solidcore::develop::fold as kfold;
use solidcore::develop::rigid::Rigid2;
use solidcore::develop::tangent as ktan;
pub use solidcore::develop::tangent::AxisSide;
use solidcore::develop::DevelopFailure;
use solidcore::eval::form;
use solidcore::math::Vec2;
use solidcore_record::brep::{
    Brep, Curve2, Edge, EdgeUseRef, Face, Loop, OrientedEdge, OrientedFace, Region, Shell, Surface,
    Vertex, VERSION,
};
use solidcore_record::{Region2, Seg2};

use crate::label::edge_curve_interval;
use crate::pcurve::{self, EdgeUse};
use crate::session::{run, Answer};
use crate::stitch::Sewn;
use crate::{Body, Error, Result};

/// Why a development refuses: the kernel's reason, and the record face it read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DevelopRefusal {
    /// The record face, where a record call read one.
    pub face: Option<usize>,
    /// The kernel's reason.
    pub why: DevelopFailure,
}

impl std::fmt::Display for DevelopRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.face {
            Some(face) => write!(f, "face {face}: {}", self.why),
            None => write!(f, "{}", self.why),
        }
    }
}

/// A rigid motion of the flat: a turn about the origin, then a shift. It never reflects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement(Rigid2);

impl Placement {
    /// The motion that leaves the flat where it is.
    pub const IDENTITY: Placement = Placement(Rigid2::IDENTITY);

    /// A turn of `angle` radians about the origin.
    #[must_use]
    pub fn turn(angle: f64) -> Placement {
        Placement(Rigid2::turn(angle))
    }

    /// A shift by `by`.
    #[must_use]
    pub fn shifted(by: [f64; 2]) -> Placement {
        let [x, y] = by;
        Placement(Rigid2::shifted(Vec2::new(x, y)))
    }

    /// This motion, then `next`.
    #[must_use]
    pub fn then(&self, next: &Placement) -> Placement {
        Placement(self.0.then(&next.0))
    }

    /// The motion that undoes this one.
    #[must_use]
    pub fn inverse(&self) -> Placement {
        Placement(self.0.inverse())
    }

    /// The turn's angle in radians.
    #[must_use]
    pub fn angle(&self) -> f64 {
        self.0.angle()
    }

    /// The cosine of the turn.
    #[must_use]
    pub fn cos(&self) -> f64 {
        self.0.cos()
    }

    /// The sine of the turn.
    #[must_use]
    pub fn sin(&self) -> f64 {
        self.0.sin()
    }

    /// The shift, after the turn.
    #[must_use]
    pub fn shift(&self) -> [f64; 2] {
        let s = self.0.shift();
        [s.x, s.y]
    }

    /// The image of the flat point `p`.
    #[must_use]
    pub fn point(&self, p: [f64; 2]) -> [f64; 2] {
        let [x, y] = p;
        let q = self.0.point(Vec2::new(x, y));
        [q.x, q.y]
    }

    /// The kernel's motion this placement is.
    pub(crate) fn kernel(&self) -> &Rigid2 {
        &self.0
    }
}

/// A development: the surface, the depth along its natural normal at which it is laid flat (the
/// neutral surface), where its chart lies in the flat, and whether the flat is the chart's mirror image.
#[derive(Clone, Debug, PartialEq)]
pub struct Development {
    /// The surface laid flat.
    pub surface: Surface,
    /// The depth along the natural normal of the neutral surface.
    pub depth: f64,
    /// Where the chart lies in the flat.
    pub placement: Placement,
    /// Whether the flat is the chart's mirror image.
    pub mirrored: bool,
}

/// One span of a certified flat edge: the cubic over `t`, within `bound` of the developed edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlatSpan {
    /// The parameter range `[start, end]` of the span.
    pub t: [f64; 2],
    /// The span as a cubic Bézier in the flat.
    pub seg: Seg2,
    /// The largest distance of the span from the developed curve over `t`.
    pub bound: f64,
}

/// A developed edge: exact (a line or arc, or a pcurve's image by a linear chart, each end within its
/// `ends` bound of rounding), or certified spans each within its bound, `bound` the largest.
#[derive(Clone, Debug, PartialEq)]
pub enum FlatEdge {
    /// A line or an arc, exact to the bound of each end's rounding.
    Seg {
        /// The segment in the flat.
        seg: Seg2,
        /// The rounding bound of each end, `[start, end]`.
        ends: [f64; 2],
    },
    /// A pcurve's image by a linear chart, exact to the bound of each end's rounding.
    Curve {
        /// The image curve in the flat.
        curve: Curve2,
        /// The rounding bound of each end, `[start, end]`.
        ends: [f64; 2],
    },
    /// A certified edge as spans, each within its own bound.
    Spans {
        /// The spans in order along the edge.
        spans: Vec<FlatSpan>,
        /// The largest span bound.
        bound: f64,
    },
}

/// A face laid flat: its development, its loops' edges in the face's order and direction (seen from
/// the surface's natural normal: outer counter-clockwise), and the largest bound of any edge.
#[derive(Clone, Debug, PartialEq)]
pub struct Flat {
    /// The development the flat is of.
    pub development: Development,
    /// The loops' edges, in the face's order.
    pub loops: Vec<Vec<FlatEdge>>,
    /// The largest bound of any edge.
    pub bound: f64,
}

impl Answer for Flat {}

/// Tags a development refusal with the record face it read; any other error passes unchanged.
fn at_face(e: Error, face: usize) -> Error {
    match e {
        Error::Develop(r) => Error::Develop(DevelopRefusal {
            face: Some(face),
            ..r
        }),
        other => other,
    }
}

/// A kernel edge as a record edge of the flat.
fn flat_edge(e: &kf::FlatEdge) -> FlatEdge {
    match e {
        kf::FlatEdge::Seg { seg, ends } => FlatEdge::Seg {
            seg: solidcore_convert::record_seg2(seg),
            ends: *ends,
        },
        kf::FlatEdge::Curve { curve, ends } => FlatEdge::Curve {
            curve: solidcore_convert::record_curve2(curve.clone()),
            ends: *ends,
        },
        kf::FlatEdge::Spans { spans, bound } => FlatEdge::Spans {
            spans: spans
                .iter()
                .map(|s| FlatSpan {
                    t: s.t,
                    seg: solidcore_convert::record_seg2(&s.seg()),
                    bound: s.bound,
                })
                .collect(),
            bound: *bound,
        },
    }
}

/// A kernel's flat face as the record's flat, with its development.
pub(crate) fn flat(face: &kf::FlatFace, development: Development) -> Flat {
    Flat {
        development,
        loops: face
            .loops
            .iter()
            .map(|l| l.iter().map(flat_edge).collect())
            .collect(),
        bound: face.bound(),
    }
}

/// Face `face` of `record` laid flat at `depth` along the natural normal of its surface
/// (`∂S/∂u × ∂S/∂v` of [`Face::surface`](solidcore_record::brep::Face::surface)), in its chart's
/// own frame ([`Placement::IDENTITY`]); `target` bounds a certified edge.
///
/// # Errors
/// [`Error::Argument`] for a number not finite, a target not above 0 or an index past the record;
/// [`Error::Develop`] with the face for the kernel's refusal (`NotDevelopable` for a sphere or torus,
/// `NotExactClass` for a spline face, `NoExactImage` for an edge with no exact pcurve on the surface,
/// `LoopOpen` for a band round a cylinder or cone); [`Error::Record`] for a record the conversion
/// refuses; [`Error::Unsupported`] for a vertex loop.
pub fn flatten(record: &Brep, face: usize, depth: f64, target: f64) -> Result<Flat> {
    let made = flat_face(record, face, depth, target)?;
    let f = record.faces.get(face).ok_or(Error::Argument)?;
    Ok(flat(
        &made,
        Development {
            surface: f.surface.clone(),
            depth,
            placement: Placement::IDENTITY,
            mirrored: false,
        },
    ))
}

/// Face `face` of `record` developed at `depth` in its chart's frame.
fn flat_face(record: &Brep, face: usize, depth: f64, target: f64) -> Result<kf::FlatFace> {
    if !(depth.is_finite() && target.is_finite() && target > 0.0) {
        return Err(Error::Argument);
    }
    let f = record.faces.get(face).ok_or(Error::Argument)?;
    let surface =
        solidcore_convert::surface(&f.surface).map_err(|e| Error::Record(e.to_string()))?;
    run("develop::flatten", |_| {
        Chart::of(&surface, depth).map(|_| ())
    })
    .map_err(|e| at_face(e, face))?;

    let plane = matches!(
        f.surface,
        Surface::Plane { .. } | Surface::PlaneThrough { .. }
    );
    let mut uses = Vec::new();
    for l in &f.loops {
        let edges = match l {
            Loop::Edges { edges } => edges,
            Loop::Vertex { .. } => {
                return Err(Error::Unsupported("a vertex loop on a developed face"))
            }
        };
        let mut row = Vec::new();
        for u in edges {
            let e = record
                .edges
                .get(usize::try_from(u.edge).map_err(|_| Error::Argument)?)
                .ok_or(Error::Argument)?;
            let (curve, interval) = if plane {
                (e.parameters(), e.interval)
            } else {
                (
                    &e.curve,
                    edge_curve_interval(e)
                        .ok_or(Error::Unsupported("an edge's interval on its curve"))?,
                )
            };
            row.push(EdgeUse {
                edge: u.edge,
                curve,
                interval,
                forward: u.forward,
                tolerance: e.tolerance,
                given: None,
            });
        }
        uses.push(row);
    }

    let pcs =
        pcurve::pcurves_within(&f.surface, &uses, record.tolerance, None).map_err(|e| match e {
            pcurve::Error::Failed(_) => Error::Develop(DevelopRefusal {
                face: Some(face),
                why: DevelopFailure::NoExactImage,
            }),
            pcurve::Error::Invalid(w) | pcurve::Error::TooLarge(w) => Error::Record(w),
        })?;
    let loops: Vec<Vec<solidcore::eval::Curve2>> = pcs
        .iter()
        .zip(uses.iter())
        .map(|(row, uses)| {
            row.iter()
                .zip(uses.iter())
                .map(|(c, u)| kf::along(&solidcore_convert::curve2(c), u.forward))
                .collect()
        })
        .collect();

    run("develop::flatten", |k| {
        let chart = Chart::of(&surface, depth)?;
        Ok(Some(kf::develop_face(k, &chart, &loops, target)?))
    })
    .map_err(|e| at_face(e, face))?
    .ok_or(Error::Exception)
}

/// Whether the sheet uses `face` on its label's natural-normal side: the first shell entry naming
/// it, its `forward` against the form's turn.
fn side(record: &Brep, face: usize) -> Result<bool> {
    let forward = record
        .shells
        .iter()
        .find_map(|s| match s {
            Shell::Faces { faces, .. } => faces
                .iter()
                .find(|o| usize::try_from(o.face).is_ok_and(|f| f == face))
                .map(|o| o.forward),
            _ => None,
        })
        .ok_or(Error::Argument)?;
    let turns = record
        .faces
        .get(face)
        .and_then(crate::label::form_turns)
        .ok_or(Error::Unsupported(
            "a face whose form's turn is not certified",
        ))?;
    Ok(forward != turns)
}

/// `depth` on the natural-normal side, its negative on the other.
#[allow(
    clippy::float_arithmetic,
    reason = "a sign choice, no geometric quantity"
)]
fn signed(depth: f64, on: bool) -> f64 {
    if on {
        depth
    } else {
        -depth
    }
}

/// The slack `Rigid2::onto` allows: the sum of the four end bounds of the two images.
#[allow(
    clippy::float_arithmetic,
    reason = "adds proved rounding bounds the kernel returned"
)]
fn total(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] + a[1] + b[0] + b[1]
}

/// The faces `faces` of `record` laid flat in one plane: `faces[0]` in its chart's frame, every
/// other face against a placed face along an edge they share. `depth` is along the sheet side's
/// normal; a face the sheet uses against its label's normal is developed at `-depth`, mirrored. One
/// flat per entry, in order, its development carrying the face's own depth, placement and mirror.
///
/// # Errors
/// [`Error::Argument`] for no face, an index past the record or given twice, or numbers as
/// [`flatten`]; [`Error::Unsupported`] for a face no placed face shares an edge with, or one whose
/// form's turn is not certified; otherwise as [`flatten`], and [`Error::Develop`] where two images
/// of a shared edge differ.
pub fn flatten_faces(record: &Brep, faces: &[usize], depth: f64, target: f64) -> Result<Vec<Flat>> {
    if faces.is_empty() {
        return Err(Error::Argument);
    }
    for (i, f) in faces.iter().enumerate() {
        if faces.iter().take(i).any(|g| g == f) {
            return Err(Error::Argument);
        }
    }
    let mut sides = Vec::with_capacity(faces.len());
    let mut flats = Vec::with_capacity(faces.len());
    for &f in faces {
        let on = side(record, f)?;
        let made = flat_face(record, f, signed(depth, on), target)?;
        flats.push(if on { made } else { made.mirrored() });
        sides.push(on);
    }
    let mut placed: Vec<Option<Rigid2>> = vec![None; faces.len()];
    if let Some(first) = placed.first_mut() {
        *first = Some(Rigid2::IDENTITY);
    }
    let mut queue = std::collections::VecDeque::from([0usize]);
    while let Some(a) = queue.pop_front() {
        let face_a = *faces.get(a).ok_or(Error::Argument)?;
        let m_a = placed.get(a).copied().flatten().ok_or(Error::Exception)?;
        let flat_a = flats.get(a).ok_or(Error::Argument)?;
        let loops = &record.faces.get(face_a).ok_or(Error::Argument)?.loops;
        for (li, l) in loops.iter().enumerate() {
            let Loop::Edges { edges } = l else {
                return Err(Error::Unsupported("a vertex loop on a developed face"));
            };
            for (p, u) in edges.iter().enumerate() {
                let edge = record
                    .edges
                    .get(usize::try_from(u.edge).map_err(|_| Error::Argument)?)
                    .ok_or(Error::Argument)?;
                for r in &edge.uses {
                    let face_b = usize::try_from(r.face).map_err(|_| Error::Argument)?;
                    let Some(b) = faces.iter().position(|&g| g == face_b) else {
                        continue;
                    };
                    if face_b == face_a || placed.get(b).is_some_and(Option::is_some) {
                        continue;
                    }
                    let a_img = flat_a
                        .loops
                        .get(li)
                        .and_then(|row| row.get(p))
                        .ok_or(Error::Argument)?
                        .moved(&m_a);
                    let b_img = flats
                        .get(b)
                        .and_then(|f| f.loops.get(usize::try_from(r.r#loop).ok()?))
                        .and_then(|row| row.get(usize::try_from(r.position).ok()?))
                        .ok_or(Error::Argument)?;
                    let m_b = run("develop::flatten_faces", |_| {
                        let ([a0, a1], ea) = a_img.ends()?;
                        let ([b0, b1], eb) = b_img.ends()?;
                        let slack = total(ea, eb);
                        let opposite = sides.get(a) == sides.get(b);
                        let to = if opposite { [a1, a0] } else { [a0, a1] };
                        Ok(Some(Rigid2::onto([b0, b1], to, slack)?))
                    })
                    .map_err(|e| at_face(e, face_b))?
                    .ok_or(Error::Exception)?;
                    if let Some(slot) = placed.get_mut(b) {
                        *slot = Some(m_b);
                    }
                    queue.push_back(b);
                }
            }
        }
    }
    let mut out = Vec::with_capacity(faces.len());
    for (i, &f) in faces.iter().enumerate() {
        let m = placed.get(i).copied().flatten().ok_or(Error::Unsupported(
            "a face no placed face shares an edge with",
        ))?;
        let on = *sides.get(i).ok_or(Error::Argument)?;
        let made = flats.get(i).ok_or(Error::Argument)?.moved(&m);
        let record_face = record.faces.get(f).ok_or(Error::Argument)?;
        out.push(flat(
            &made,
            Development {
                surface: record_face.surface.clone(),
                depth: signed(depth, on),
                placement: Placement(m),
                mirrored: !on,
            },
        ));
    }
    Ok(out)
}

/// A flat line's two ends as the kernel's points, refused unless finite.
fn flat_line(line: [[f64; 2]; 2]) -> Result<[Vec2; 2]> {
    if !line.iter().flatten().all(|c| c.is_finite()) {
        return Err(Error::Argument);
    }
    Ok(line.map(|[x, y]| Vec2::new(x, y)))
}

/// A kernel surface laid in the flat as the record's development.
fn laid(l: ktan::Laid) -> Result<Development> {
    Ok(Development {
        surface: solidcore_convert::record_surface(l.surface).map_err(invalid)?,
        depth: l.depth,
        placement: Placement(l.placement),
        mirrored: l.mirrored,
    })
}

/// The plane tangent to `development`'s surface along the ruling the flat line `line` (its two
/// ends) folds to, laid edge to edge with it: the flat runs on across the line without a turn.
/// `slack` is the most `line[1]` may lie off the ruling through `line[0]` (0 for exact ends).
///
/// # Errors
/// [`Error::Argument`] for a number not finite or a slack below 0; [`Error::Develop`] with the
/// kernel's refusal (`NotRuling` for a line that is no ruling of a cylinder or a cone,
/// `EdgeNoLength` for a line of no length, `AtApex`, the chart's refusals); [`Error::Record`] for a
/// surface the conversion refuses.
pub fn tangent_plane(
    development: &Development,
    line: [[f64; 2]; 2],
    slack: f64,
) -> Result<Development> {
    let ends = flat_line(line)?;
    if !(slack.is_finite() && slack >= 0.0) {
        return Err(Error::Argument);
    }
    let made = chart_at(
        "develop::tangent_plane",
        &development.surface,
        development.depth,
        |_, chart| {
            ktan::tangent_plane(
                chart,
                development.placement.kernel(),
                development.mirrored,
                ends,
                slack,
            )
        },
    )?;
    laid(made)
}

/// The cylinder of `radius` touching `development`'s surface along the ruling the flat line `line`
/// folds to, its axis on `side` of the flat (`Plus` the side the sheet's positive depth runs to),
/// laid edge to edge with it. Its depth is the piece's neutral surface's along the cylinder's
/// outward normal, and it is mirrored where its axis lies on the `Plus` side. `slack` as
/// [`tangent_plane`].
///
/// # Errors
/// As [`tangent_plane`]; [`Error::Develop`] with `Radius` for a radius not above 0 and
/// `NeutralRadius` where the depth reaches the axis.
pub fn tangent_cylinder(
    development: &Development,
    line: [[f64; 2]; 2],
    slack: f64,
    radius: f64,
    side: AxisSide,
) -> Result<Development> {
    let ends = flat_line(line)?;
    if !(slack.is_finite() && slack >= 0.0 && radius.is_finite()) {
        return Err(Error::Argument);
    }
    let made = chart_at(
        "develop::tangent_cylinder",
        &development.surface,
        development.depth,
        |_, chart| {
            ktan::tangent_cylinder(
                chart,
                development.placement.kernel(),
                development.mirrored,
                ends,
                slack,
                radius,
                side,
            )
        },
    )?;
    laid(made)
}

/// Refuses a number not finite.
fn finite(xs: &[f64]) -> Result<()> {
    if xs.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::Argument)
    }
}

/// The chart of a record surface at `depth`, refused as the kernel refuses it.
fn chart_at<T>(
    op: &'static str,
    surface: &Surface,
    depth: f64,
    then: impl FnOnce(&solidcore::Kernel, &Chart) -> solidcore::Result<T>,
) -> Result<T> {
    if !depth.is_finite() {
        return Err(Error::Argument);
    }
    let s = solidcore_convert::surface(surface).map_err(invalid)?;
    run(op, |k| {
        let chart = Chart::of(&s, depth)?;
        Ok(Some(then(k, &chart)?))
    })?
    .ok_or(Error::Exception)
}

/// The flat point of `surface`'s parameters `uv`, laid at `depth` along its natural normal.
///
/// # Errors
/// [`Error::Argument`] for a number not finite; [`Error::Develop`] with the chart's refusal;
/// [`Error::Record`] for a surface the conversion refuses.
pub fn chart_point(surface: &Surface, depth: f64, uv: [f64; 2]) -> Result<[f64; 2]> {
    finite(&uv)?;
    chart_at("develop::chart_point", surface, depth, |_, c| {
        c.point(uv).map(Vec2::to_array)
    })
}

/// The parameters of the flat point `p` of `surface` laid at `depth`; on a cone the angle in the
/// turn nearest `near_u`.
///
/// # Errors
/// As [`chart_point`].
pub fn chart_param(surface: &Surface, depth: f64, p: [f64; 2], near_u: f64) -> Result<[f64; 2]> {
    finite(&[p[0], p[1], near_u])?;
    chart_at("develop::chart_param", surface, depth, |_, c| {
        c.param(Vec2::from_array(p), near_u)
    })
}

/// The chart's partial derivatives at `uv`, `[∂/∂u, ∂/∂v]`, of `surface` laid at `depth`.
///
/// # Errors
/// As [`chart_point`].
pub fn chart_jacobian(surface: &Surface, depth: f64, uv: [f64; 2]) -> Result<[[f64; 2]; 2]> {
    finite(&uv)?;
    chart_at("develop::chart_jacobian", surface, depth, |_, c| {
        c.jacobian(uv)
            .map(|[du, dv]| [du.to_array(), dv.to_array()])
    })
}

/// Each curve of `surface`'s parameters laid flat at `depth`, in order: a line or arc where the
/// chart keeps it, a curve's exact image on a plane or a cylinder, spans within `target` on a cone.
/// The curves need not meet end to end.
///
/// # Errors
/// [`Error::Argument`] for a depth or target not finite or a target not above 0; [`Error::Develop`]
/// with the kernel's refusal; [`Error::Record`] for a surface the conversion refuses.
pub fn flatten_curves(
    surface: &Surface,
    depth: f64,
    curves: &[Curve2],
    target: f64,
) -> Result<Vec<FlatEdge>> {
    if !(target.is_finite() && target > 0.0) {
        return Err(Error::Argument);
    }
    let cs: Vec<solidcore::eval::Curve2> = curves.iter().map(solidcore_convert::curve2).collect();
    let made = chart_at("develop::flatten_curves", surface, depth, |k, c| {
        cs.iter()
            .map(|curve| kf::flat_edge(k, c, curve, target))
            .collect::<solidcore::Result<Vec<_>>>()
    })?;
    Ok(made.iter().map(flat_edge).collect())
}

/// Refuses a mirrored development: its flat is the chart's mirror image, which no fold takes.
fn unmirrored(development: &Development) -> Result<()> {
    if development.mirrored {
        return Err(Error::Unsupported("folding a mirrored development"));
    }
    Ok(())
}

/// The kernel surface of a development's record surface.
fn chart_of(development: &Development) -> Result<solidcore::eval::Surface> {
    solidcore_convert::surface(&development.surface).map_err(invalid)
}

/// A record conversion's refusal as the record error it is.
fn invalid(e: impl std::fmt::Display) -> Error {
    Error::Record(e.to_string())
}

/// The record index of a loop or a position.
fn index(i: usize) -> Result<u32> {
    u32::try_from(i).map_err(|_| Error::Exception)
}

/// The trim of a use until its pcurve is fitted on the folded face.
fn placeholder() -> Curve2 {
    Curve2::Spline {
        knots: vec![0.0, 0.0, 1.0, 1.0],
        points: vec![[0.0, 0.0], [1.0, 1.0]],
    }
}

/// The point of space a flat point `p` folds to, `at` along the surface's natural normal from it.
///
/// # Errors
/// [`Error::Argument`] unless `p` and `at` are finite; [`Error::Unsupported`] for a mirrored
/// development; [`Error::Develop`] with the kernel's refusal.
pub fn fold_point(development: &Development, p: [f64; 2], at: f64) -> Result<[f64; 3]> {
    let [x, y] = p;
    if !(x.is_finite() && y.is_finite() && at.is_finite()) {
        return Err(Error::Argument);
    }
    unmirrored(development)?;
    let surface = chart_of(development)?;
    run("develop::fold_point", |_| {
        let chart = Chart::of(&surface, development.depth)?;
        let q = kfold::fold_point(&chart, development.placement.kernel(), Vec2::new(x, y), at)?;
        Ok(Some([q.x, q.y, q.z]))
    })?
    .ok_or(Error::Exception)
}

/// The flat `region` (in the flat frame: outer loop counter-clockwise, holes clockwise) as a one-face
/// sheet on the development's surface, `at` along its natural normal from it. `tolerance` is the
/// sheet's record tolerance: an edge is a line or a circle only where the fold is proved within half of it.
///
/// # Errors
/// [`Error::Argument`] unless `at` is finite, `tolerance` finite and above 0, and the outer loop
/// is not empty; [`Error::Unsupported`] for a mirrored development; [`Error::Develop`] with the
/// face of the kernel's refusal; [`Error::Record`] for a record the conversion or the trims refuse.
pub fn fold(development: &Development, region: &Region2, at: f64, tolerance: f64) -> Result<Body> {
    if !(at.is_finite() && tolerance.is_finite() && tolerance > 0.0) || region.outer.segs.is_empty()
    {
        return Err(Error::Argument);
    }
    unmirrored(development)?;
    let surface = chart_of(development)?;
    let placement = &development.placement;
    match &development.surface {
        Surface::Plane { .. } | Surface::PlaneThrough { .. } => {
            let frame = run("develop::fold", |_| {
                let chart = Chart::of(&surface, development.depth)?;
                Ok(Some(kfold::flat_frame(&chart, placement.kernel(), at)?))
            })?
            .ok_or(Error::Exception)?;
            let plane = solidcore_convert::record_plane(&frame);
            let mut curves = Vec::new();
            for l in region.loops() {
                for seg in &l.segs {
                    curves
                        .push(crate::sweep::Curve::from_seg2(seg, &plane).ok_or(Error::Argument)?);
                }
            }
            crate::sweep::planar_faces(&curves)
        }
        _ => {
            let loops: Vec<Vec<solidcore::prism::profile::Seg2>> = region
                .loops()
                .map(|l| l.segs.iter().map(solidcore_convert::seg2).collect())
                .collect();
            let folded = run("develop::fold", |_| {
                let chart = Chart::of(&surface, development.depth)?;
                Ok(Some(kfold::fold_face(
                    &chart,
                    placement.kernel(),
                    &loops,
                    at,
                    tolerance,
                )?))
            })?
            .ok_or(Error::Exception)?;
            let rec = sheet_record(folded, tolerance)?;
            Body::from_record(&rec, false).map(|(body, _)| body)
        }
    }
}

/// The record of a folded face: one face of one shell, its edges and their uses, its NURBS forms,
/// and its trims fitted over its domain.
fn sheet_record(folded: kfold::FoldedFace, tolerance: f64) -> Result<Brep> {
    let vertices = folded
        .vertices
        .iter()
        .map(|&point| Vertex { point, tolerance })
        .collect();
    let forwards: Vec<bool> = folded.edges.iter().map(|e| e.forward).collect();
    let mut edges: Vec<Edge> = Vec::new();
    for e in folded.edges {
        edges.push(Edge {
            curve: solidcore_convert::record_curve(e.curve).map_err(invalid)?,
            nurbs: None,
            interval: e.interval,
            vertices: e.vertices,
            tolerance,
            uses: Vec::new(),
        });
    }
    let mut face_loops = Vec::new();
    for (li, lp) in folded.loops.iter().enumerate() {
        let mut oes = Vec::new();
        for (p, &edge) in lp.iter().enumerate() {
            let i = usize::try_from(edge).map_err(|_| Error::Exception)?;
            let forward = *forwards.get(i).ok_or(Error::Exception)?;
            let at = EdgeUseRef {
                face: 0,
                r#loop: index(li)?,
                position: index(p)?,
                upper: !forward,
            };
            edges.get_mut(i).ok_or(Error::Exception)?.uses.push(at);
            oes.push(OrientedEdge {
                edge,
                forward,
                pcurve: placeholder(),
            });
        }
        face_loops.push(Loop::Edges { edges: oes });
    }
    let mut face = Face {
        surface: solidcore_convert::record_surface(folded.surface).map_err(invalid)?,
        nurbs: None,
        domain: folded.domain,
        loops: face_loops,
    };

    let ks = solidcore_convert::surface(&face.surface).map_err(invalid)?;
    let frames: Vec<solidcore::eval::Frame> = form::frame_of(&ks).into_iter().collect();
    let (n, d) = form::surface(&ks, face.domain)
        .ok_or(Error::Unsupported("no NURBS form over the folded face"))?;
    face.nurbs = Some(solidcore_convert::record_surface(n).map_err(invalid)?);
    face.domain = d;
    for e in &mut edges {
        let curve = solidcore_convert::curve(&e.curve).map_err(invalid)?;
        if let Some((label, _, Some((n, iv)))) = form::edge(&curve, e.interval, &frames, tolerance)
        {
            e.curve = solidcore_convert::record_curve(label).map_err(invalid)?;
            e.nurbs = Some(solidcore_convert::record_curve(n).map_err(invalid)?);
            e.interval = iv;
        }
    }

    let mut uses: Vec<Vec<EdgeUse<'_>>> = Vec::new();
    for l in &face.loops {
        let mut row = Vec::new();
        if let Loop::Edges { edges: oes } = l {
            for u in oes {
                let e = edges
                    .get(usize::try_from(u.edge).map_err(|_| Error::Exception)?)
                    .ok_or(Error::Exception)?;
                row.push(EdgeUse {
                    edge: u.edge,
                    curve: e.parameters(),
                    interval: e.interval,
                    forward: u.forward,
                    tolerance: e.tolerance,
                    given: None,
                });
            }
        }
        uses.push(row);
    }
    let fitted = pcurve::pcurves_within(face.parameters(), &uses, tolerance, Some(face.domain))
        .map_err(invalid)?;
    for (l, row) in face.loops.iter_mut().zip(fitted) {
        if let Loop::Edges { edges: oes } = l {
            for (u, pc) in oes.iter_mut().zip(row) {
                u.pcurve = pc;
            }
        }
    }

    Ok(Brep {
        version: VERSION,
        tolerance,
        regions: vec![Region {
            shells: vec![0],
            void: false,
        }],
        shells: vec![Shell::Faces {
            faces: vec![OrientedFace {
                face: 0,
                forward: true,
            }],
            wires: vec![],
        }],
        faces: vec![face],
        edges,
        vertices,
    })
}

/// The pieces, each folded (`fold`), sewn into one sheet at `tolerance`. A piece's refusal names
/// the piece: its [`DevelopRefusal::face`] is the piece's index here.
///
/// # Errors
/// [`Error::Argument`] for no piece; otherwise as [`fold`] for a piece (its index named), and the
/// sewing's refusal ([`crate::stitch::sew`]).
pub fn fold_sew(pieces: &[(Development, Region2)], at: f64, tolerance: f64) -> Result<Sewn> {
    if pieces.is_empty() {
        return Err(Error::Argument);
    }
    let bodies = pieces
        .iter()
        .enumerate()
        .map(|(i, (development, region))| {
            fold(development, region, at, tolerance).map_err(|e| at_face(e, i))
        })
        .collect::<Result<Vec<Body>>>()?;
    let refs: Vec<&Body> = bodies.iter().collect();
    crate::stitch::sew(&refs, tolerance)
}
