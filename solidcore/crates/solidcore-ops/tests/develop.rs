//! `solidcore_ops::develop`: faces laid flat, against closed forms.
#![allow(
    missing_docs,
    clippy::disallowed_methods, // closed-form oracles, not ops geometry
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::f64::consts::PI;

use solidcore::develop::DevelopFailure;
use solidcore_ops::develop::{chart_jacobian, chart_param, chart_point, flatten_curves};
use solidcore_ops::develop::{flatten, flatten_faces, DevelopRefusal, Flat, FlatEdge, Placement};
use solidcore_ops::develop::{fold, fold_point, fold_sew, Development};
use solidcore_ops::develop::{tangent_cylinder, tangent_plane, AxisSide};
use solidcore_ops::label::form_turns;
use solidcore_ops::prism::region_area;
use solidcore_ops::CheckLevel;
use solidcore_ops::{make_box, make_cylinder, make_sphere, Error};
use solidcore_record::brep::{Brep, Frame, Shell, Surface};
use solidcore_record::Seg2;
use solidcore_record::{Loop2, Region2, Vec2};

fn record(b: &solidcore_ops::Body) -> Brep {
    b.to_record().unwrap().0
}

fn face_where(r: &Brep, pred: impl Fn(&Surface) -> bool) -> usize {
    r.faces.iter().position(|f| pred(&f.surface)).unwrap()
}

/// The signed area of a flat's first loop of lines and arcs, and its proved bound.
fn area(flat: &Flat) -> (f64, f64) {
    let segs = flat.loops[0]
        .iter()
        .map(|e| match e {
            FlatEdge::Seg { seg, .. } => *seg,
            other => panic!("not a line or an arc: {other:?}"),
        })
        .collect();
    let a = region_area(&Region2 {
        outer: Loop2 { segs },
        holes: vec![],
    })
    .unwrap();
    (a.value, a.bound)
}

/// A cylinder's wall laid flat at a depth is the rectangle of its neutral circumference by its height.
#[test]
fn a_cylinder_wall_lies_flat_at_its_neutral_radius() {
    let r = record(&make_cylinder([0.0, 0.0, 0.0], 10.0, 20.0).unwrap());
    let face = face_where(&r, |s| matches!(s, Surface::Cylinder { .. }));
    for (depth, radius) in [(0.0, 10.0), (0.5, 10.5), (-2.0, 8.0)] {
        let flat = flatten(&r, face, depth, 1e-6).unwrap();
        assert_eq!(flat.loops.len(), 1);
        assert_eq!(flat.loops[0].len(), 4);
        let want = 2.0 * PI * radius * 20.0;
        let (got, bound) = area(&flat);
        assert!(
            (got - want).abs() <= bound + 1e-12 * want,
            "depth {depth}: {got} vs {want}"
        );
        assert!(flat.bound <= 1e-12, "{}", flat.bound);
        assert_eq!(flat.development.depth, depth);
        assert_eq!(flat.development.placement, Placement::IDENTITY);
        assert!(!flat.development.mirrored);
    }
}

/// A box's face lies flat as itself, whatever the depth: a plane's chart does not depend on it.
#[test]
fn a_plane_face_lies_flat_as_itself() {
    let r = record(&make_box([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]).unwrap());
    for depth in [0.0, 3.0] {
        let (got, bound) = area(&flatten(&r, 0, depth, 1e-6).unwrap());
        assert!((got - 800.0).abs() <= bound + 1e-12 * 800.0, "{got}");
    }
}

/// A sphere's face is refused with its Gaussian curvature 1 / R², naming the face; bad numbers are arguments.
#[test]
fn a_sphere_is_refused_with_its_curvature_and_its_face() {
    let r = record(&make_sphere([0.0, 0.0, 0.0], 5.0).unwrap());
    let face = face_where(&r, |s| matches!(s, Surface::Sphere { .. }));
    assert_eq!(
        flatten(&r, face, 0.0, 1e-6).unwrap_err(),
        Error::Develop(DevelopRefusal {
            face: Some(face),
            why: DevelopFailure::NotDevelopable { curvature: 0.04 }
        })
    );
    assert_eq!(flatten(&r, 99, 0.0, 1e-6).unwrap_err(), Error::Argument);
    assert_eq!(
        flatten(&r, face, f64::NAN, 1e-6).unwrap_err(),
        Error::Argument
    );
    assert_eq!(flatten(&r, face, 0.0, 0.0).unwrap_err(), Error::Argument);
}

/// A cylinder's neutral radius not above 0 is refused as the kernel states it.
#[test]
fn a_depth_past_the_axis_is_refused() {
    let r = record(&make_cylinder([0.0, 0.0, 0.0], 10.0, 20.0).unwrap());
    let face = face_where(&r, |s| matches!(s, Surface::Cylinder { .. }));
    assert_eq!(
        flatten(&r, face, -10.0, 1e-6).unwrap_err(),
        Error::Develop(DevelopRefusal {
            face: Some(face),
            why: DevelopFailure::NeutralRadius { radius: 0.0 }
        })
    );
}

const W: f64 = 5.5 * std::f64::consts::FRAC_PI_2; // the bend's neutral arc: (R + depth) θ

fn rect(x0: f64, x1: f64) -> Region2 {
    Region2 {
        outer: Loop2::polygon(&[
            Vec2::new(x0, 0.0),
            Vec2::new(x1, 0.0),
            Vec2::new(x1, 20.0),
            Vec2::new(x0, 20.0),
        ]),
        holes: vec![],
    }
}

/// A strip 20 wide: a plane 30 long (z = 0), a quarter bend of radius 5 about the line through
/// (0, *, 5), a plane 20 long (x = 5); laid flat along x at the neutral depth 0.5.
/// The bend is S(u, v) = (5 sin u, 20 - v, 5 - 5 cos u); every natural normal is on one side.
fn strip() -> Vec<(Development, Region2)> {
    let piece = |surface, x0: f64| Development {
        surface,
        depth: 0.5,
        placement: Placement::shifted([x0, 0.0]),
        mirrored: false,
    };
    vec![
        (
            piece(
                Surface::Plane {
                    origin: [-30.0, 20.0, 0.0],
                    u_axis: [1.0, 0.0, 0.0],
                    v_axis: [0.0, -1.0, 0.0],
                },
                0.0,
            ),
            rect(0.0, 30.0),
        ),
        (
            piece(
                Surface::Cylinder {
                    frame: Frame {
                        origin: [0.0, 20.0, 5.0],
                        x_axis: [0.0, 0.0, -1.0],
                        y_axis: [1.0, 0.0, 0.0],
                    },
                    radius: 5.0,
                },
                30.0,
            ),
            rect(30.0, 30.0 + W),
        ),
        (
            piece(
                Surface::Plane {
                    origin: [5.0, 20.0, 5.0],
                    u_axis: [0.0, 0.0, 1.0],
                    v_axis: [0.0, -1.0, 0.0],
                },
                30.0 + W,
            ),
            rect(30.0 + W, 50.0 + W),
        ),
    ]
}

fn near(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-12)
}

/// Flat points fold to the closed forms of the plane and the cylinder, on the surface and a depth off it.
#[test]
fn flat_points_fold_onto_their_surfaces() {
    let s = strip();
    assert!(near(
        fold_point(&s[0].0, [0.0, 0.0], 0.0).unwrap(),
        [-30.0, 20.0, 0.0]
    ));
    assert!(near(
        fold_point(&s[1].0, [30.0, 0.0], 0.0).unwrap(),
        [0.0, 20.0, 0.0]
    ));
    assert!(near(
        fold_point(&s[1].0, [30.0 + W, 20.0], 0.0).unwrap(),
        [5.0, 0.0, 5.0]
    ));
    assert!(near(
        fold_point(&s[1].0, [30.0, 0.0], 1.0).unwrap(),
        [0.0, 20.0, -1.0]
    ));
    assert!(near(
        fold_point(&s[2].0, [50.0 + W, 0.0], 0.0).unwrap(),
        [5.0, 20.0, 25.0]
    ));
    assert_eq!(
        fold_point(&s[1].0, [f64::NAN, 0.0], 0.0).unwrap_err(),
        Error::Argument
    );
}

/// Each piece folds to a one-face sheet of four edges, and the bend laid flat again is its neutral rectangle.
#[test]
fn a_flat_rectangle_folds_to_a_face_and_flattens_back() {
    for (dev, region) in strip() {
        let body = fold(&dev, &region, 0.0, 1e-6).unwrap();
        assert_eq!(body.counts().unwrap(), [1, 4, 4]);
        assert!(body.check(CheckLevel::All).unwrap().is_valid());
    }
    let s = strip();
    let (dev, region) = &s[1];
    let r = record(&fold(dev, region, 0.0, 1e-6).unwrap());
    assert!(matches!(r.faces[0].surface, Surface::Cylinder { radius, .. } if radius == 5.0));
    let (got, bound) = area(&flatten(&r, 0, 0.5, 1e-6).unwrap());
    let want = W * 20.0;
    assert!(
        (got.abs() - want).abs() <= bound + 1e-9 * want,
        "{got} vs {want}"
    );
    let deep = record(&fold(dev, region, 1.0, 1e-6).unwrap());
    assert!(matches!(deep.faces[0].surface, Surface::Cylinder { radius, .. } if radius == 6.0));
}

/// The strip's three faces sew into one sheet: 12 edges less the 2 shared, 8 vertices, 8 open edges; on the surface and a depth off it.
#[test]
fn folded_faces_sew_into_one_sheet() {
    for at in [0.0, 1.0] {
        let sewn = fold_sew(&strip(), at, 1e-6).unwrap();
        assert!(!sewn.closed);
        assert_eq!(sewn.body.counts().unwrap(), [3, 10, 8], "at {at}");
        assert_eq!(sewn.open_edges.len(), 8);
        assert!(sewn.body.check(CheckLevel::All).unwrap().is_valid());
    }
    assert_eq!(fold_sew(&[], 0.0, 1e-6).unwrap_err(), Error::Argument);
}

/// A slanted line across the bend folds to a helix: refused as the certified fold's, naming the piece.
#[test]
fn a_slanted_edge_across_a_cylinder_is_refused() {
    let mut s = strip();
    s[1].1 = Region2 {
        outer: Loop2::polygon(&[
            Vec2::new(30.0, 0.0),
            Vec2::new(30.0 + W, 0.0),
            Vec2::new(30.0, 20.0),
        ]),
        holes: vec![],
    };
    assert_eq!(
        fold_sew(&s, 0.0, 1e-6).unwrap_err(),
        Error::Develop(DevelopRefusal {
            face: Some(1),
            why: DevelopFailure::NoExactImage
        })
    );
    let mut mirrored = strip().remove(1);
    mirrored.0.mirrored = true;
    assert!(matches!(
        fold(&mirrored.0, &mirrored.1, 0.0, 1e-6),
        Err(Error::Unsupported(_))
    ));
}

/// The sewn strip unfolds to one rectangle: 20 wide, its length the two planes and the bend's arc at
/// the depth on the sheet's side; the faces neither overlap nor part.
#[test]
fn a_sewn_strip_unfolds_to_one_rectangle() {
    let r = record(&fold_sew(&strip(), 0.0, 1e-6).unwrap().body);
    let bend = face_where(&r, |s| matches!(s, Surface::Cylinder { .. }));
    let forward = r
        .shells
        .iter()
        .find_map(|s| match s {
            Shell::Faces { faces, .. } => faces
                .iter()
                .find(|f| f.face as usize == bend)
                .map(|f| f.forward),
            _ => None,
        })
        .unwrap();
    let outward = forward != form_turns(&r.faces[bend]).unwrap();
    let rho = if outward { 5.5 } else { 4.5 };
    let length = 50.0 + rho * std::f64::consts::FRAC_PI_2;
    let flats = flatten_faces(&r, &[0, 1, 2], 0.5, 1e-6).unwrap();
    assert_eq!(flats.len(), 3);
    let total: f64 = flats.iter().map(|f| area(f).0.abs()).sum();
    assert!(
        (total - 20.0 * length).abs() <= 1e-9 * 20.0 * length,
        "{total} vs {}",
        20.0 * length
    );
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for e in flats.iter().flat_map(|f| f.loops.iter().flatten()) {
        let FlatEdge::Seg {
            seg: Seg2::Line { a, b },
            ..
        } = e
        else {
            panic!("not a line: {e:?}")
        };
        for p in [a, b] {
            lo = [lo[0].min(p.x), lo[1].min(p.y)];
            hi = [hi[0].max(p.x), hi[1].max(p.y)];
        }
    }
    let mut size = [hi[0] - lo[0], hi[1] - lo[1]];
    size.sort_by(f64::total_cmp);
    assert!(
        (size[0] - 20.0).abs() <= 1e-9 && (size[1] - length).abs() <= 1e-9,
        "{size:?}"
    );
    assert_eq!(
        flatten_faces(&r, &[], 0.5, 1e-6).unwrap_err(),
        Error::Argument
    );
    assert_eq!(
        flatten_faces(&r, &[0, 0], 0.5, 1e-6).unwrap_err(),
        Error::Argument
    );
}

fn floor() -> Development {
    Development {
        surface: Surface::Plane {
            origin: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        },
        depth: 0.5,
        placement: Placement::IDENTITY,
        mirrored: false,
    }
}

fn near3(a: [f64; 3], b: [f64; 3]) {
    assert!(
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-12),
        "{a:?} != {b:?}"
    );
}

/// A plate, a quarter bend of radius 2 below it along x = 1, and the flange tangent at the bend's
/// end, each laid edge to edge: the neutral surface (depth 0.5) rolls round the axis (1, y, -2) and
/// runs straight down from (3.5, y, -2).
#[test]
fn a_bend_and_its_flange_lie_edge_to_edge() {
    let plate = floor();
    let bend =
        tangent_cylinder(&plate, [[1.0, 0.0], [1.0, 2.0]], 0.0, 2.0, AxisSide::Minus).unwrap();
    assert!(!bend.mirrored);
    assert_eq!(bend.depth, 0.5);
    assert!(matches!(bend.surface, Surface::Cylinder { radius, .. } if radius == 2.0));
    let w = 1.0 + 2.5 * PI / 2.0;
    near3(fold_point(&bend, [1.0, 3.0], 0.5).unwrap(), [1.0, 3.0, 0.5]);
    near3(fold_point(&bend, [w, 3.0], 0.5).unwrap(), [3.5, 3.0, -2.0]);
    let flange = tangent_plane(&bend, [[w, 0.0], [w, 2.0]], 0.0).unwrap();
    near3(
        fold_point(&flange, [w, 1.0], 0.5).unwrap(),
        [3.5, 1.0, -2.0],
    );
    near3(
        fold_point(&flange, [w + 4.0, 1.0], 0.5).unwrap(),
        [3.5, 1.0, -6.0],
    );
}

/// A bend whose axis lies on the sheet's positive side is the cylinder's mirror image, its depth
/// along its outward normal -0.5.
#[test]
fn a_bend_up_is_mirrored() {
    let bend =
        tangent_cylinder(&floor(), [[1.0, 0.0], [1.0, 2.0]], 0.0, 2.0, AxisSide::Plus).unwrap();
    assert!(bend.mirrored);
    assert_eq!(bend.depth, -0.5);
}

/// A line across a cylinder's rulings is refused as no ruling; numbers not finite are arguments.
#[test]
fn a_tangent_off_a_ruling_is_refused() {
    let r = record(&make_cylinder([0.0, 0.0, 0.0], 10.0, 20.0).unwrap());
    let face = face_where(&r, |s| matches!(s, Surface::Cylinder { .. }));
    let dev = flatten(&r, face, 0.0, 1e-6).unwrap().development;
    let got = tangent_plane(&dev, [[0.0, 0.0], [1.0, 5.0]], 0.0);
    assert!(
        matches!(
            got,
            Err(Error::Develop(DevelopRefusal {
                face: None,
                why: DevelopFailure::NotRuling { .. }
            }))
        ),
        "{got:?}"
    );
    assert!(matches!(
        tangent_plane(&dev, [[f64::NAN, 0.0], [0.0, 5.0]], 0.0),
        Err(Error::Argument)
    ));
    assert!(matches!(
        tangent_cylinder(&dev, [[0.0, 0.0], [0.0, 5.0]], -1.0, 2.0, AxisSide::Minus),
        Err(Error::Argument)
    ));
}

fn cylinder10() -> Surface {
    Surface::Cylinder {
        frame: Frame {
            origin: [0.0, 0.0, 0.0],
            x_axis: [1.0, 0.0, 0.0],
            y_axis: [0.0, 1.0, 0.0],
        },
        radius: 10.0,
    }
}

fn line2(a: [f64; 2], b: [f64; 2]) -> solidcore_record::brep::Curve2 {
    solidcore_record::brep::Curve2::Spline {
        knots: vec![0.0, 0.0, 1.0, 1.0],
        points: vec![a, b],
    }
}

/// A cylinder of radius 10 laid at depth 0.5 maps (u, v) to (10.5 u, v) and back, exact at
/// u = 1/4; its Jacobian is diag(10.5, 1).
#[test]
fn a_cylinder_chart_is_its_neutral_unrolling() {
    let s = cylinder10();
    assert_eq!(chart_point(&s, 0.5, [0.25, 4.0]).unwrap(), [2.625, 4.0]);
    assert_eq!(
        chart_param(&s, 0.5, [2.625, 4.0], 0.0).unwrap(),
        [0.25, 4.0]
    );
    assert_eq!(
        chart_jacobian(&s, 0.5, [0.25, 4.0]).unwrap(),
        [[10.5, 0.0], [0.0, 1.0]]
    );
    assert!(matches!(
        chart_point(&s, f64::NAN, [0.0, 0.0]),
        Err(Error::Argument)
    ));
    assert!(matches!(
        chart_param(&s, 0.5, [0.0, 0.0], f64::INFINITY),
        Err(Error::Argument)
    ));
}

/// Curves laid flat one by one need not meet: a cylinder line is a line, a cone ruling a line, a
/// cone line across both parameters spans within the target; a sphere is refused.
#[test]
fn curves_lie_flat_each_as_its_class_gives() {
    let got = flatten_curves(
        &cylinder10(),
        0.5,
        &[line2([0.0, 0.0], [0.5, 3.0]), line2([1.0, 9.0], [1.0, 7.0])],
        1e-6,
    )
    .unwrap();
    assert_eq!(got.len(), 2);
    match &got[0] {
        FlatEdge::Seg {
            seg: Seg2::Line { a, b },
            ..
        } => {
            assert_eq!((a.x, a.y, b.x, b.y), (0.0, 0.0, 5.25, 3.0));
        }
        e => panic!("{e:?}"),
    }
    let cone = Surface::Cone {
        frame: Frame {
            origin: [0.0, 0.0, 0.0],
            x_axis: [1.0, 0.0, 0.0],
            y_axis: [0.0, 1.0, 0.0],
        },
        radius_at_origin: 5.0,
        half_angle: 0.3,
    };
    let got = flatten_curves(
        &cone,
        0.0,
        &[line2([0.4, 0.0], [0.4, 3.0]), line2([0.0, 0.0], [1.0, 3.0])],
        1e-6,
    )
    .unwrap();
    assert!(matches!(
        got[0],
        FlatEdge::Seg {
            seg: Seg2::Line { .. },
            ..
        }
    ));
    match &got[1] {
        FlatEdge::Spans { spans, bound } => {
            assert!(!spans.is_empty() && *bound <= 1e-6, "{bound}");
        }
        e => panic!("{e:?}"),
    }
    let sphere = Surface::Sphere {
        frame: Frame {
            origin: [0.0, 0.0, 0.0],
            x_axis: [1.0, 0.0, 0.0],
            y_axis: [0.0, 1.0, 0.0],
        },
        radius: 5.0,
    };
    assert!(matches!(
        flatten_curves(&sphere, 0.0, &[line2([0.0, 0.0], [1.0, 1.0])], 1e-6),
        Err(Error::Develop(DevelopRefusal {
            face: None,
            why: DevelopFailure::NotDevelopable { .. }
        }))
    ));
    assert!(matches!(
        flatten_curves(&cone, 0.0, &[], 0.0),
        Err(Error::Argument)
    ));
}
