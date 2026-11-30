//! Lazy keying held to the fill at the raster ([`OwnFill`]).
//!
//! A stroke of a path with no plane of its own carries its own share of its key at each pixel
//! ([`super::Fragment::own`]). The raster leaves its layer's share there, and the pass makes the
//! pixel's where it is read: before both resolves order a pixel holding two such strokes on no
//! one plane, and before the report visitor hands a pixel on. Each fixture is drawn with the
//! code's fill and with the fill at the raster, the reference: the frames, the traced resolve, the
//! contributor report and [`Stream::own_shares`] are equal. Two tests a missed fill fails: a lone
//! line whose share at a pixel differs from its layer's, read through `own_shares`; a near-tie of
//! two lines whose winner turns on that difference, through the ordinary and the traced resolve.
//! A third misses the fill at each boundary in turn and shows what those two read change; a fourth
//! that a share is made the pixel's only where it is read.
//!
//! Unit tests of the core (`composite.rs` includes them): the reference is a test build's alone.
//! Every draw is on one thread, the calling one, which [`OWN_FILL`] is set on.

use super::{Boundary, OWN_FILL, OWN_FILLS, OwnFill, Rendered};
use crate::contributors::PixelContributors;
use crate::depth::Planarity;
use crate::diagnostics::Pixel;
use crate::probes::{first_delta, mesh_record, sheet, view};
use crate::stream::Stream;
use crate::xf::{
    Affine, Body, Camera, FEATURE_MEMBERS, Instances, Paint, PaintBlock, Part, Record, RecordKind,
    Shape, ShapeData, Space, Stops, View,
};
use std::collections::BTreeMap;
use std::fmt::Debug;

const W: u32 = 854;
const H: u32 = 480;

/// The input grid: 2^-14, the writer's grid for a 14.2-unit frame 854 pixels wide.
const GRID: f64 = 1.0 / 16384.0;

const RED: [f64; 4] = [0.9, 0.2, 0.15, 1.0];
const BLUE: [f64; 4] = [0.15, 0.35, 0.95, 1.0];
const GREEN: [f64; 4] = [0.2, 0.8, 0.3, 0.6];
const YELLOW: [f64; 4] = [0.9, 0.8, 0.2, 0.4];

/// Each stroke's own share at each pixel: [`Stream::own_shares`].
type Shares = BTreeMap<(u32, u32), Vec<((u32, u32), f64)>>;

/// A fixture: what it draws under a view, its first slot given.
type Fixture = fn(&View, u32) -> Scene;

/// What a fixture draws: its records in order, and what an `instances` record among them names
/// beyond its own shape: its paint tables and its parts' prototypes.
#[derive(Default)]
struct Scene {
    items: Vec<(Shape, Record)>,
    paints: Vec<Stops>,
    parts: Vec<Shape>,
}

impl From<Vec<(Shape, Record)>> for Scene {
    fn from(items: Vec<(Shape, Record)>) -> Scene {
        Scene {
            items,
            ..Scene::default()
        }
    }
}

/// A view from `phi` and `theta` (degrees) on geometry snapped to [`GRID`].
fn snapped_view(phi: f64, theta: f64) -> View {
    let mut v = view(W, H, phi.to_radians(), theta.to_radians());
    v.input_grid = GRID;
    v
}

/// The camera's axes in the world: the screen's x and y, and the sight axis, toward the eye.
fn axes(view: &View) -> [[f64; 3]; 3] {
    let Camera::ThreeD(c) = &view.camera else {
        unreachable!("a 3D view")
    };
    crate::project::Projection::new(c, view.frame_center).rotation()
}

/// `p` snapped to [`GRID`], as the writer snaps positions.
fn snapped(p: [f64; 3]) -> [f64; 3] {
    p.map(|v| (v / GRID).round() * GRID + 0.0)
}

/// The straight path from `a` to `b` in CE's cubic layout, snapped.
fn segment(a: [f64; 3], b: [f64; 3]) -> Vec<[f64; 3]> {
    [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
        .map(|t| snapped(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)))
        .to_vec()
}

/// The path through `points`, one straight cubic a step, snapped.
fn through(points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    points
        .windows(2)
        .flat_map(|w| segment(w[0], w[1]))
        .collect()
}

/// A path record of object `100 + slot` in world space through `points`, coded as lying as
/// `planes`, painting nothing yet.
fn path(slot: u32, points: Vec<[f64; 3]>, planes: Planarity) -> (Shape, Record) {
    let shape = Shape::new(ShapeData::Path { points });
    let mut r = Record::new(RecordKind::Path, slot, 100 + slot);
    r.geometry.shape_a = Some(shape.key());
    r.depth.space = Space::World;
    r.planes = Some(vec![planes.code()]);
    (shape, r)
}

/// A stroke of `rgba`, `width` wide, along `points`, on no plane of its own.
fn line(slot: u32, points: Vec<[f64; 3]>, rgba: [f64; 4], width: f64) -> (Shape, Record) {
    let (shape, mut r) = path(slot, points, Planarity::Curve);
    r.paint.stroke = Paint::One(rgba);
    r.paint.stroke_width = width;
    (shape, r)
}

/// A stream of `items`, drawn in their order.
fn stream(view: &View, items: &[(Shape, Record)]) -> Stream {
    stream_of(view, &Scene::from(items.to_vec()))
}

/// A stream of what `scene` draws.
fn stream_of(view: &View, scene: &Scene) -> Stream {
    let order: Vec<u32> = scene.items.iter().map(|(_, r)| r.slot).collect();
    let mut d = first_delta(view.clone(), &scene.items, &order);
    for shape in &scene.parts {
        if !d.upload.iter().any(|s| s.key() == shape.key()) {
            d.upload.push(shape.clone());
        }
    }
    d.upload_paints = scene.paints.clone();
    let mut s = Stream::new();
    s.apply(&d).expect("the delta applies");
    s
}

/// `draw`'s result, drawn under `fill`.
fn under<T>(fill: OwnFill, draw: impl FnOnce() -> T) -> T {
    let before = OWN_FILL.replace(fill);
    let out = draw();
    OWN_FILL.set(before);
    out
}

/// The frame `s` draws under `fill`.
fn frame(s: &Stream, fill: OwnFill) -> Rendered {
    under(fill, || s.render(W, H, 1).expect("the stream draws"))
}

/// The traced resolve of `s` under `fill`, with each pixel's pairwise orders and reads.
fn traced(s: &Stream, fill: OwnFill) -> BTreeMap<(u32, u32), Pixel> {
    under(fill, || {
        s.resolve_trace(0, 0, W, H, true)
            .expect("the stream traces")
    })
}

/// The own shares `s` reports under `fill`.
fn shares(s: &Stream, fill: OwnFill) -> Shares {
    under(fill, || {
        s.own_shares(0, 0, W, H).expect("the stream reports")
    })
}

/// What a draw gives wherever a stroke's own share is read.
struct Drawn {
    frame: Rendered,
    traced: BTreeMap<(u32, u32), Pixel>,
    contributors: BTreeMap<(u32, u32), PixelContributors>,
    shares: Shares,
}

fn drawn(s: &Stream, fill: OwnFill) -> Drawn {
    Drawn {
        frame: frame(s, fill),
        traced: traced(s, fill),
        contributors: under(fill, || {
            s.contributors(0, 0, W, H).expect("the stream reports")
        }),
        shares: shares(s, fill),
    }
}

/// How many pixels two frames' bytes differ at.
fn frame_differences(a: &Rendered, b: &Rendered) -> usize {
    a.rgba
        .chunks(4)
        .zip(b.rgba.chunks(4))
        .filter(|(p, q)| p != q)
        .count()
}

/// The first key two maps differ at, with both values there; `None` where they are equal.
fn first_difference<K: Ord + Copy + Debug, V: PartialEq + Debug>(
    a: &BTreeMap<K, V>,
    b: &BTreeMap<K, V>,
) -> Option<String> {
    a.keys()
        .chain(b.keys())
        .copied()
        .find(|k| a.get(k) != b.get(k))
        .map(|k| format!("at {k:?}: {:?} against {:?}", a.get(&k), b.get(&k)))
}

/// That `got` is `want` in every part.
fn assert_same(case: &str, got: &Drawn, want: &Drawn) {
    assert!(
        got.frame == want.frame,
        "{case}: the frames differ at {} pixels",
        frame_differences(&got.frame, &want.frame)
    );
    for (part, difference) in [
        (
            "traced resolve",
            first_difference(&got.traced, &want.traced),
        ),
        (
            "contributor report",
            first_difference(&got.contributors, &want.contributors),
        ),
        ("own shares", first_difference(&got.shares, &want.shares)),
    ] {
        assert!(
            difference.is_none(),
            "{case}: the {part} differs {}",
            difference.unwrap_or_default()
        );
    }
}

/// Lines crossing in the world and on screen, each rising toward the eye or away from it at its
/// own rate, some translucent; a curve across them; and pairs a few grid steps apart along the
/// sight axis, as near a tie as the snap leaves them.
fn crossing_lines(view: &View, first: u32) -> Vec<(Shape, Record)> {
    let [_, _, sight] = axes(view);
    let colours = [RED, BLUE, GREEN, YELLOW];
    let mut items = Vec::new();
    for i in 0..8u32 {
        let turn = f64::from(i) * std::f64::consts::PI / 8.0;
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        let rise = 0.3 * (f64::from(i) - 3.5);
        let (a, b) = ([-2.0 * c, -2.0 * s, -rise], [2.0 * c, 2.0 * s, rise]);
        items.push(line(first + i, segment(a, b), colours[i as usize % 4], 4.0));
    }
    let curve = through(&[
        [-2.5, -1.5, 0.5],
        [-1.0, 1.5, -0.5],
        [0.5, -1.5, 0.8],
        [2.0, 1.5, -0.8],
    ]);
    items.push(line(first + 8, curve, [0.7, 0.3, 0.9, 0.8], 5.0));
    for (j, steps) in [1u32, 3, 9].into_iter().enumerate() {
        let j = j as u32;
        let y = 1.0 + 0.6 * f64::from(j);
        let (a, b) = ([-1.5, y, -0.8], [1.5, y + 0.2, 0.9]);
        let away = |p: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|k| p[k] - f64::from(steps) * GRID * sight[k])
        };
        let slot = first + 9 + 2 * j;
        items.push(line(slot, segment(a, b), RED, 6.0));
        items.push(line(slot + 1, segment(away(a), away(b)), BLUE, 6.0));
    }
    items
}

/// Two translucent sheets crossing, and [`crossing_lines`] through and over them.
fn lines_over_translucent_sheets(view: &View, first: u32) -> Vec<(Shape, Record)> {
    let floor = sheet(
        [
            [-3.0, -2.0, -0.3],
            [3.0, -2.0, -0.3],
            [3.0, 2.0, 0.4],
            [-3.0, 2.0, 0.4],
        ],
        6,
        4,
    );
    let wall = sheet(
        [
            [-1.0, -2.0, -1.5],
            [1.0, -2.0, 1.5],
            [1.0, 2.0, 1.5],
            [-1.0, 2.0, -1.5],
        ],
        4,
        4,
    );
    let mut items = vec![
        (
            floor.clone(),
            mesh_record(first, &floor, [0.3, 0.5, 0.9, 0.5], false),
        ),
        (
            wall.clone(),
            mesh_record(first + 1, &wall, [0.9, 0.5, 0.3, 0.4], false),
        ),
    ];
    items.extend(crossing_lines(view, first + 2));
    items
}

/// Curves on no plane of their own, each stroked over a wider background stroke, crossing one
/// another; one stroke translucent.
fn strokes_with_background_strokes(_: &View, first: u32) -> Vec<(Shape, Record)> {
    let curves = [
        through(&[
            [-2.5, -1.0, -0.6],
            [-0.5, 1.2, 0.4],
            [1.0, -0.8, -0.2],
            [2.5, 1.0, 0.9],
        ]),
        through(&[[-2.0, 1.5, 0.8], [0.0, -1.5, -0.7], [2.0, 1.2, 0.3]]),
        segment([-2.5, 0.2, 1.0], [2.5, -0.2, -1.0]),
    ];
    let strokes = [[0.95, 0.95, 0.9, 1.0], [0.95, 0.6, 0.1, 0.7], BLUE];
    curves
        .into_iter()
        .zip(strokes)
        .zip(first..)
        .map(|((points, rgba), slot)| {
            let (shape, mut r) = line(slot, points, rgba, 4.0);
            r.paint.background_stroke = Paint::One([0.1, 0.1, 0.15, 1.0]);
            r.paint.background_stroke_width = 10.0;
            (shape, r)
        })
        .collect()
}

/// A flat translucent square on z = 0 (its record the first), lines along x and y on it crossing
/// one another there (each on no plane of its own, lying on the square's identity), and a line
/// rising through it.
fn lines_on_identities(_: &View, first: u32) -> Vec<(Shape, Record)> {
    let ring = [
        [-2.0, -2.0, 0.0],
        [2.0, -2.0, 0.0],
        [2.0, 2.0, 0.0],
        [-2.0, 2.0, 0.0],
        [-2.0, -2.0, 0.0],
    ];
    let (square, mut r) = path(first, through(&ring), Planarity::Newell);
    r.paint.fill = Paint::One([0.3, 0.6, 0.4, 0.6]);
    let mut items = vec![(square, r)];
    let mut slot = first + 1;
    for k in -2..=2 {
        let v = 0.7 * f64::from(k);
        items.push(line(slot, segment([v, -1.8, 0.0], [v, 1.8, 0.0]), RED, 3.0));
        items.push(line(
            slot + 1,
            segment([-1.8, v, 0.0], [1.8, v, 0.0]),
            BLUE,
            3.0,
        ));
        slot += 2;
    }
    items.push(line(
        slot,
        segment([-1.5, -1.5, -1.0], [1.5, 1.5, 1.0]),
        YELLOW,
        5.0,
    ));
    items
}

/// The members' objects of [`arrow_batch`]: member `i` is object `ARROW_OBJECTS + i`.
const ARROW_OBJECTS: u32 = 1000;

/// `v` snapped to the writer's grid for a placement's linear part, 2^-24.
fn ratio_snapped(v: f64) -> f64 {
    let step = 1.0 / 16_777_216.0;
    (v / step).round() * step + 0.0
}

/// The placement taking the unit arrow (along x from the origin, its tip in the plane z = 0) to
/// one `length` long along the unit direction `along`, its tip in the plane `along` and the unit
/// `side` span, from `from`: snapped as the writer snaps it.
fn arrow_placement(along: [f64; 3], side: [f64; 3], length: f64, from: [f64; 3]) -> Affine {
    let normal = [
        along[1] * side[2] - along[2] * side[1],
        along[2] * side[0] - along[0] * side[2],
        along[0] * side[1] - along[1] * side[0],
    ];
    std::array::from_fn(|r| {
        [
            ratio_snapped(length * along[r]),
            ratio_snapped(length * side[r]),
            ratio_snapped(length * normal[r]),
            snapped(from)[r],
        ]
    })
}

/// A batch of arrows as one `instances` record, the run of groups of a shaft and a tip that
/// production's arrows are drawn as: member `2g` arrow `g`'s shaft (the prototype, a unit line
/// stroked, on no plane of its own once placed), member `2g + 1` its tip (a part, a flat triangle
/// filled and stroked). Arrows 0 and 1 lie on parallel lines 20 degrees off the sight axis of
/// `view`, 3 long, overlapping on screen, 1 `apart` behind 0 along that axis and drawn after it (a
/// near-tie, as [`parallel_pair`]); the other 16 point every way about the origin, their shafts
/// crossing those two and each other.
fn arrow_batch(view: &View, first: u32, apart: f64) -> Scene {
    let [across, down, sight] = axes(view);
    let shaft = Shape::new(ShapeData::Path {
        points: segment([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
    });
    let tip = Shape::new(ShapeData::Path {
        points: through(&[
            [1.0, -0.06, 0.0],
            [1.15, 0.0, 0.0],
            [1.0, 0.06, 0.0],
            [1.0, -0.06, 0.0],
        ]),
    });
    let shaft_paint = PaintBlock {
        stroke: Paint::One([1.0; 4]),
        stroke_width: 6.0,
        ..PaintBlock::default()
    };
    let tip_paint = PaintBlock {
        fill: Paint::One([1.0; 4]),
        stroke: Paint::One([1.0; 4]),
        stroke_width: 2.0,
        ..PaintBlock::default()
    };
    let angle = 20f64.to_radians();
    let (c, s) = (libm::cos(angle), libm::sin(angle));
    let along: [f64; 3] = std::array::from_fn(|k| c * sight[k] + s * across[k]);
    let start =
        |behind: f64| -> [f64; 3] { std::array::from_fn(|k| -1.5 * along[k] - behind * sight[k]) };
    let mut placements = vec![
        arrow_placement(along, down, 3.0, start(0.0)),
        arrow_placement(along, down, 3.0, start(apart)),
    ];
    for g in 0..16u32 {
        // Directions spread over the sphere (a golden-angle spiral).
        let (turn, z) = (
            f64::from(g) * 2.399_963,
            2.0 * (f64::from(g) + 0.5) / 16.0 - 1.0,
        );
        let ring = (1.0 - z * z).sqrt();
        let dir = [ring * libm::cos(turn), ring * libm::sin(turn), z];
        // Across the shaft: its direction crossed with z, or with x where it nearly runs along z.
        let other = if z.abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let cross = [
            dir[1] * other[2] - dir[2] * other[1],
            dir[2] * other[0] - dir[0] * other[2],
            dir[0] * other[1] - dir[1] * other[0],
        ];
        let norm = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let side = cross.map(|v| v / norm);
        let from = [0.1 * dir[1], -0.1 * dir[0], 0.05 * f64::from(g % 5)];
        let length = 1.5 + 0.5 * f64::from(g % 3);
        let place = arrow_placement(dir, side, length, from);
        // The shaft and the tip of one arrow share its placement.
        placements.extend([place, place]);
    }
    let colours = [RED, BLUE, GREEN, YELLOW];
    let rows = Stops::new(
        (0..placements.len())
            .map(|i| colours[(i / 2) % 4])
            .collect(),
    );
    let mut r = Record::new(RecordKind::Instances, first, 100 + first);
    r.geometry.shape_a = Some(shaft.key());
    r.paint = shaft_paint;
    r.depth.space = Space::World;
    r.features |= FEATURE_MEMBERS;
    r.planes = Some(
        (0..placements.len())
            .map(|i| {
                if i % 2 == 0 {
                    Planarity::Curve.code()
                } else {
                    Planarity::Newell.code()
                }
            })
            .collect(),
    );
    r.body = Body::Instances(Instances {
        objects: (0..placements.len() as u32)
            .map(|i| ARROW_OBJECTS + i)
            .collect(),
        placements,
        fill: rows.key(),
        stroke: rows.key(),
        parts: vec![Part {
            shape: tip.key(),
            paint: tip_paint,
        }],
        widths: Vec::new(),
    });
    Scene {
        items: vec![(shaft, r)],
        paints: vec![rows],
        parts: vec![tip],
    }
}

/// A batch of arrows ([`arrow_batch`]) whose two parallel arrows are a grid step apart.
fn arrows(view: &View, first: u32) -> Scene {
    arrow_batch(view, first, GRID)
}

/// Whether, in a traced frame, two lines other than `object`'s are read against each other on a
/// plane both lie on: lines on one identity.
fn lines_on_one_identity(traced: &BTreeMap<(u32, u32), Pixel>, object: u32) -> bool {
    traced.values().any(|p| {
        p.reads.as_ref().is_some_and(|reads| {
            reads
                .against
                .iter()
                .any(|a| p.entries[a.entry].leaf.0 != object && p.entries[a.other].leaf.0 != object)
        })
    })
}

/// A stroke 6 wide and 3 long at 20 degrees from the sight axis of `view` (turned toward the
/// screen's x), through the point `behind` the origin along that axis.
fn line_off_sight(view: &View, slot: u32, behind: f64, rgba: [f64; 4]) -> (Shape, Record) {
    let [across, _, sight] = axes(view);
    let angle = 20f64.to_radians();
    let (c, s) = (libm::cos(angle), libm::sin(angle));
    let at = |t: f64| -> [f64; 3] {
        std::array::from_fn(|k| (t * c - behind) * sight[k] + t * s * across[k])
    };
    line(slot, segment(at(-1.5), at(1.5)), rgba, 6.0)
}

/// Two parallel lines of [`line_off_sight`], overlapping on screen: A red, through the origin, drawn
/// first; B blue, `apart` behind it, drawn after. Where they tie, paint order puts B above; where
/// depth orders them, A.
fn parallel_pair(view: &View, apart: f64) -> Stream {
    stream(
        view,
        &[
            line_off_sight(view, 1, 0.0, RED),
            line_off_sight(view, 2, apart, BLUE),
        ],
    )
}

/// The stream `apart` makes the fewest grid steps apart (to 64) whose frame with its layers'
/// shares, the fill missed before the resolve, differs from its frame with its pixels': a near-tie
/// whose winner turns on the difference. With its steps apart.
fn first_tie(apart: impl Fn(f64) -> Stream) -> (u32, Stream) {
    (1..=64u32)
        .find_map(|steps| {
            let s = apart(f64::from(steps) * GRID);
            let missed = frame(&s, OwnFill::Missed(Boundary::Resolve));
            (missed != frame(&s, OwnFill::Raster)).then_some((steps, s))
        })
        .expect("a stream up to 64 grid steps apart whose winner turns on the pixels' shares")
}

/// The pair of [`parallel_pair`] whose winner turns on the pixels' shares ([`first_tie`]).
fn near_tie(view: &View) -> (u32, Stream) {
    first_tie(|apart| parallel_pair(view, apart))
}

/// On every fixture, under two cameras, the code's fill gives every reader of a stroke's share
/// what the fill at the raster gave it: the frame, the traced resolve, the contributor report and
/// the own shares.
#[test]
fn every_reader_of_a_stroke_s_share_reads_what_the_fill_at_the_raster_gave() {
    let fixtures: [(&str, Fixture); 5] = [
        ("crossing lines", |v: &View, f: u32| -> Scene {
            crossing_lines(v, f).into()
        }),
        (
            "lines over translucent sheets",
            |v: &View, f: u32| -> Scene { lines_over_translucent_sheets(v, f).into() },
        ),
        (
            "strokes over their background strokes",
            |v: &View, f: u32| -> Scene { strokes_with_background_strokes(v, f).into() },
        ),
        ("lines on identities", |v: &View, f: u32| -> Scene {
            lines_on_identities(v, f).into()
        }),
        ("a batch of arrows", arrows),
    ];
    for (phi, theta) in [(70.0, -110.0), (35.0, 20.0)] {
        let view = snapped_view(phi, theta);
        for (name, fixture) in fixtures {
            let case = format!("{name}, phi {phi} theta {theta}");
            let s = stream_of(&view, &fixture(&view, 1));
            let want = drawn(&s, OwnFill::Raster);
            assert!(!want.shares.is_empty(), "{case}: no stroke carries a share");
            if name == "lines on identities" {
                assert!(
                    lines_on_one_identity(&want.traced, 101),
                    "{case}: no two lines read on one identity"
                );
            }
            assert_same(&case, &drawn(&s, OwnFill::Lazy), &want);
        }
    }
}

/// A lone line rising steeply from the eye: its share at a pixel, which the order never reads
/// (no second line meets it), differs from its layer's at some pixel, and `own_shares` reports the
/// pixel's, as the fill at the raster made it.
#[test]
fn a_lone_line_reports_its_share_at_each_pixel_not_its_layer_s() {
    let view = snapped_view(70.0, -110.0);
    let s = stream(&view, &[line_off_sight(&view, 1, 0.0, RED)]);
    let want = shares(&s, OwnFill::Raster);
    let layer_s = shares(&s, OwnFill::Missed(Boundary::Visit));
    let apart = want
        .iter()
        .filter(|&(at, v)| layer_s.get(at) != Some(v))
        .count();
    assert!(
        apart > 0,
        "the line's share is its layer's at every one of its {} pixels",
        want.len()
    );
    if let Some(d) = first_difference(&shares(&s, OwnFill::Lazy), &want) {
        panic!("the own shares differ from the fill at the raster's {d}");
    }
}

/// Two parallel lines overlapping on screen, a few grid steps apart along the sight axis, where
/// their pixels' shares tie them and their layers' do not: both resolves give the winner the
/// pixels' shares give, as the fill at the raster did.
#[test]
fn a_near_tie_of_two_lines_is_won_as_their_pixels_shares_decide_in_both_resolves() {
    let view = snapped_view(70.0, -110.0);
    let (steps, s) = near_tie(&view);
    let (got, want) = (frame(&s, OwnFill::Lazy), frame(&s, OwnFill::Raster));
    assert!(
        got == want,
        "{steps} grid steps apart: the frames differ at {} pixels",
        frame_differences(&got, &want)
    );
    let want = traced(&s, OwnFill::Raster);
    if let Some(d) = first_difference(&traced(&s, OwnFill::Lazy), &want) {
        panic!("{steps} grid steps apart: the traced resolve differs {d}");
    }
}

/// A fill missed at a boundary changes what the two tests above read there: the lone line's own
/// shares (before the report visitor's callback), the near-tie's frame (before the resolve) and
/// its trace (before the traced resolve). So each fails on a missed fill.
#[test]
fn a_fill_missed_at_a_boundary_changes_what_the_lone_line_and_the_near_tie_read() {
    let view = snapped_view(70.0, -110.0);
    let lone = stream(&view, &[line_off_sight(&view, 1, 0.0, RED)]);
    assert!(
        shares(&lone, OwnFill::Missed(Boundary::Visit)) != shares(&lone, OwnFill::Raster),
        "a fill missed before the report visitor's callback leaves the lone line's shares"
    );
    let (steps, pair) = near_tie(&view);
    assert!(
        frame(&pair, OwnFill::Missed(Boundary::Resolve)) != frame(&pair, OwnFill::Raster),
        "{steps} grid steps apart: a fill missed before the resolve leaves the frame"
    );
    assert!(
        traced(&pair, OwnFill::Missed(Boundary::Trace)) != traced(&pair, OwnFill::Raster),
        "{steps} grid steps apart: a fill missed before the traced resolve leaves its trace"
    );
}

/// A batch of arrows as one `instances` record, its two parallel arrows a near-tie whose winner
/// turns on the pixels' shares ([`first_tie`]): every reader reads what the fill at the raster
/// gave it, the own shares reported by member; and a fill missed at each boundary changes what
/// that boundary's reader reads, the frame, the trace and the members' shares.
#[test]
fn a_batch_of_arrows_reads_its_members_shares_as_the_fill_at_the_raster_gave() {
    let view = snapped_view(70.0, -110.0);
    let (steps, s) = first_tie(|apart| stream_of(&view, &arrow_batch(&view, 1, apart)));
    let case = format!("a batch of arrows, its two parallel {steps} grid steps apart");
    let want = drawn(&s, OwnFill::Raster);
    let members: std::collections::BTreeSet<u32> = want
        .shares
        .values()
        .flatten()
        .map(|((object, _), _)| *object)
        .collect();
    assert!(
        members.len() > 2 && members.iter().all(|o| *o >= ARROW_OBJECTS),
        "{case}: shares reported for {members:?}"
    );
    assert_same(&case, &drawn(&s, OwnFill::Lazy), &want);
    assert!(
        frame(&s, OwnFill::Missed(Boundary::Resolve)) != want.frame,
        "{case}: a fill missed before the resolve leaves the frame"
    );
    assert!(
        traced(&s, OwnFill::Missed(Boundary::Trace)) != want.traced,
        "{case}: a fill missed before the traced resolve leaves its trace"
    );
    assert!(
        shares(&s, OwnFill::Missed(Boundary::Visit)) != want.shares,
        "{case}: a fill missed before the report visitor's callback leaves the members' shares"
    );
}

/// What `draw` gives, and the shares the passes on this thread made the pixel's while it ran.
fn fills_in<T>(draw: impl FnOnce() -> T) -> (T, usize) {
    let before = OWN_FILLS.get();
    let out = draw();
    (out, OWN_FILLS.get() - before)
}

/// A share is made the pixel's only where it is read: a lone line's in neither resolve, and once
/// for each of its fragments the report hands on; of two lines crossing on no plane in common, in
/// the resolve only where both are on a pixel. The reference makes none.
#[test]
fn a_share_is_made_the_pixel_s_only_where_it_is_read() {
    let view = snapped_view(70.0, -110.0);
    let lone = stream(&view, &[line_off_sight(&view, 1, 0.0, RED)]);
    let (_, in_resolve) = fills_in(|| frame(&lone, OwnFill::Lazy));
    let (_, in_trace) = fills_in(|| traced(&lone, OwnFill::Lazy));
    assert_eq!(
        (in_resolve, in_trace),
        (0, 0),
        "a lone line's shares made in the resolve and the traced resolve"
    );
    let (report, in_report) = fills_in(|| shares(&lone, OwnFill::Lazy));
    let entries: usize = report.values().map(Vec::len).sum();
    assert!(
        entries > 0 && in_report == entries,
        "{in_report} shares made for a report of {entries}"
    );
    let [_, down, _] = axes(&view);
    let end = |t: f64| -> [f64; 3] { std::array::from_fn(|k| t * down[k]) };
    let pair = stream(
        &view,
        &[
            line_off_sight(&view, 1, 0.0, RED),
            line(2, segment(end(-0.8), end(0.8)), BLUE, 6.0),
        ],
    );
    let (_, in_resolve) = fills_in(|| frame(&pair, OwnFill::Lazy));
    let (_, in_report) = fills_in(|| shares(&pair, OwnFill::Lazy));
    assert!(
        in_resolve > 0 && in_resolve < in_report,
        "the resolve made {in_resolve} shares of two lines crossing, the report {in_report}"
    );
    let (_, in_reference) = fills_in(|| drawn(&pair, OwnFill::Raster));
    assert_eq!(in_reference, 0, "the reference made shares in the passes");
}
