//! The core's prepared frame: what drawing has made of a frame when it is about to rasterize it,
//! handed out read-only ([`Stream::prepared`]), so that another rasterizer draws the frame the core
//! draws from the same geometry and the same order's inputs.
//!
//! [`Stream::render_under_overlay`] is `prepared(width, height)?.rasterize(threads)`: the core
//! draws through the value it hands out. A [`Prepared`] owns what the lowering built (the meshes'
//! screen triangles, the paths' coverage layers, the point blocks, the settled plane registry, the
//! labels' plan, the background) and borrows nothing from the stream; it is a snapshot of one
//! stream state at one size and is never patched. Nothing is kept between calls: no memo, no
//! process cache.
//!
//! [`Prepared::export`] gives it as plain arrays ([`PreparedData`]), with no pointer into the core:
//! every index in it is into one of its own tables, and every 64-bit float is exported as it is.
//! What a rasterizer must honour per item beyond this layout is named in [`Prepared::needs`]; a
//! reader that does not know a name refuses the frame ([`Prepared::refuse_unknown`]).
//!
//! The preparation's clock ([`Prepared::preparation`]) is the wall time from the call to the
//! finished [`Prepared`], broken down by stage in [`Prepared::stages`]; rasterization is timed
//! apart, around [`Prepared::rasterize`].

use crate::composite::{Frame, Producer, Rendered};
use crate::depth::Registry;
use crate::label_plan::LabelPlan;
use crate::mesh::Meshes;
use crate::path::Paths;
use crate::points::Blocks;
use crate::project::FrameMap;
use crate::stream::{DrawError, Lowered, Stream, Unsupported};
use crate::xf::{Camera, RecordKind, View};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The prepared frame's layout and meaning: any change of either raises it.
pub const PREPARED_VERSION: u32 = 2;

/// A frame prepared and not rasterized ([`Stream::prepared`]).
pub struct Prepared {
    width: u32,
    height: u32,
    frame: Frame,
    meshes: Meshes,
    paths: Paths,
    blocks: Blocks,
    registry: Arc<Registry>,
    plan: Option<LabelPlan>,
    entries: Vec<EntryRow>,
    members: Vec<u32>,
    view: ViewRow,
    needs: Vec<&'static str>,
    stages: Vec<(&'static str, Duration)>,
    preparation: Duration,
}

impl Stream {
    /// The frame `render_under_overlay(width, height, _)` draws, prepared and not rasterized.
    /// Refused as drawing refuses.
    pub fn prepared(&self, width: u32, height: u32) -> Result<Prepared, DrawError> {
        let start = Instant::now();
        let Lowered {
            frame,
            meshes,
            paths,
            blocks,
            registry,
            mut stages,
        } = self.lowered(width, height, true)?;
        let at = Instant::now();
        let plan = {
            let producers: [&dyn Producer; 3] = [&meshes, &paths, &blocks];
            self.plan_of(width, height, true, &paths, &producers)
        };
        let planned = Instant::now();
        stages.push(("labels", planned - at));
        let (entries, members) = self.entry_rows(plan.as_ref());
        let view = ViewRow::of(
            self.view().expect("the lowering checked the view"),
            width,
            height,
        );
        stages.push(("entries", planned.elapsed()));
        let mut prepared = Prepared {
            width,
            height,
            frame,
            meshes,
            paths,
            blocks,
            registry,
            plan,
            entries,
            members,
            view,
            needs: Vec::new(),
            stages,
            preparation: Duration::ZERO,
        };
        prepared.preparation = start.elapsed();
        Ok(prepared)
    }
}

impl Prepared {
    /// [`PREPARED_VERSION`]: any change of the layout or its meaning raises it.
    pub fn version(&self) -> u32 {
        PREPARED_VERSION
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// What a rasterizer must honour per item beyond this layout (a clip, once one is drawn),
    /// by name. A reader that does not know a name must refuse the frame.
    pub fn needs(&self) -> &[&'static str] {
        &self.needs
    }

    /// Refuses the frame, with `render.unsupported` naming it, where it needs what `known` does
    /// not name: what a reader of this layout does before it draws anything.
    pub fn refuse_unknown(&self, known: &[&str]) -> Result<(), DrawError> {
        match self.needs.iter().find(|n| !known.contains(n)) {
            None => Ok(()),
            Some(need) => Err(DrawError::Unsupported(Unsupported {
                kind: "prepared".into(),
                slot: None,
                object: None,
                reason: format!(
                    "the prepared frame needs `{need}`, which this reader does not draw"
                ),
            })),
        }
    }

    /// The frame stating one more need: for the tests of readers, which must refuse a need they
    /// do not know. Not a supported interface.
    #[doc(hidden)]
    pub fn stating(mut self, need: &'static str) -> Prepared {
        self.needs.push(need);
        self
    }

    /// The core's own draw of it, its tiles spread over `threads` threads: the bytes
    /// [`Stream::render_under_overlay`] returns.
    pub fn rasterize(&self, threads: usize) -> Result<Rendered, DrawError> {
        if threads == 0 {
            return Err(DrawError::Invalid(
                "drawing needs at least one thread".into(),
            ));
        }
        let producers: [&dyn Producer; 3] = [&self.meshes, &self.paths, &self.blocks];
        crate::tiles::render_placed_over(&self.frame, &producers, self.plan.as_ref(), threads)
            .map_err(|e| DrawError::Threads(e.to_string()))
    }

    /// A breakdown of [`Prepared::preparation`]: how long each stage took, in order: `check` (the
    /// refusals and the background), `records` (the records the order draws, gathered), `meshes`
    /// (lowered to screen triangles, each offered to the registry), `registry` (the paths offered
    /// and the registry settled), `paths` (the triangles' identities and the paths lowered to
    /// coverage layers), `points` (the point blocks), `labels` (the labels' plan), `entries` (the
    /// order's table). Their sum leaves out the work between stages, so it is at most the
    /// preparation's time.
    pub fn stages(&self) -> &[(&'static str, Duration)] {
        &self.stages
    }

    /// The preparation's wall time, from the call to [`Stream::prepared`] to the finished frame.
    pub fn preparation(&self) -> Duration {
        self.preparation
    }

    /// The frame as plain arrays ([`PreparedData`]).
    pub fn export(&self) -> PreparedData {
        let mut data = PreparedData {
            version: PREPARED_VERSION,
            size: [self.width, self.height],
            needs: self.needs.iter().map(|n| n.to_string()).collect(),
            background: self.frame.rgba().to_vec(),
            entries: self.entries.clone(),
            entry_objects: self.members.clone(),
            view: self.view,
            ..PreparedData::default()
        };
        self.meshes.export_into(&mut data);
        self.paths.export_into(&mut data);
        self.blocks.export_into(&mut data);
        self.registry.export_into(&mut data);
        data.labels = self.plan.as_ref().map(LabelPlan::export);
        data
    }
}

/// The prepared frame as plain arrays, in the order things are drawn ([`Prepared::export`]).
/// Every index is into one of its own tables; a range `[a, b]` is the rows `a..b` of the table it
/// names. Positions are in device pixels (pixel `(x, y)` spans `[x, x + 1)` by `[y, y + 1)`) unless
/// a field says otherwise; a plane is `[a, b, c, err]`, the value `a + b x + c y` on the pixel
/// plane and its error bound ([`crate::composite::Plane`]).
///
/// **Order.** `triangles`, `layers` and `blocks` are in the order the core's producers hold them,
/// and each tile's bin lists its rows by ascending index, the order the rasterizer visits them.
/// A row's index is its identity: `(order, sub)` is neither a unique key nor a total order (a
/// triangle clipped to the guard band is fanned into several consecutive rows that share it).
/// What a drawer must reproduce is the core's input sequence at each pixel, which this order
/// gives: the opaque pass, then the transparent pass (`tiles::passes_placed`); within each, the
/// meshes, then the paths, then the blocks; within each producer, ascending row. The core runs
/// that sequence through its passes (`composite::OpaquePass::add`, `TransparentPass::add`,
/// `TransparentPass::resolve` and `resolve_pixel_traced`) and its rank (`order::rank`,
/// `order::rank_sample`); a drawer runs the same on the same sequence, with no rule of its own
/// for fragments of equal `(order, sub)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreparedData {
    pub version: u32,
    pub size: [u32; 2],
    pub needs: Vec<String>,
    /// The frame before any fragment, `height * width * 4` bytes in the frame's layout.
    pub background: Vec<u8>,
    /// Per order index.
    pub entries: Vec<EntryRow>,
    /// The member objects of `instances` records ([`EntryRow::members`]).
    pub entry_objects: Vec<u32>,
    /// Mesh triangles, in the order the rasterizer holds them, and per 64-pixel tile the ones it
    /// visits there, ascending (see **Order**).
    pub triangles: Vec<TriangleRow>,
    pub triangle_bins: Bins,
    /// Path layers, and per tile the ones the rasterizer visits there, ascending.
    pub layers: Vec<LayerRow>,
    pub layer_bins: Bins,
    /// The layers' outlines: their edges, but for their horizontal segments ([`EdgeRow`]); their
    /// horizontal segments as `[y, x0, x1]`, least x first.
    pub edges: Vec<EdgeRow>,
    pub flats: Vec<[f64; 3]>,
    /// Per layer and tile row from its first ([`LayerRow::band0`]), a range of `band_edges`: the
    /// edges overlapping that row, as indices into `edges`, as the rasterizer reads them.
    pub bands: Vec<[u32; 2]>,
    pub band_edges: Vec<u32>,
    /// A linear gradient's layer: per row of its box from its top, a range of `runs`, Cairo's
    /// composite runs `[x0, x1]` on that row: a pixel's colour is fetched from its run's start.
    pub run_rows: Vec<[u32; 2]>,
    pub runs: Vec<[u32; 2]>,
    /// Linear gradients as pixman evaluates them, and their stops.
    pub gradients: Vec<GradientRow>,
    pub gradient_stops: Vec<StopRow>,
    /// Colours lit by the soft light across a face ([`LitRow`]).
    pub lit: Vec<LitRow>,
    /// The curves strokes are keyed along, and their tables.
    pub centrelines: Vec<CurveRow>,
    pub curve_segments: Vec<SegmentRow>,
    pub curve_joints: Vec<JointRow>,
    pub curve_splits: Vec<[f64; 2]>,
    pub curve_cubics: Vec<CubicRow>,
    /// Per curve, `across * down + 1` starts into `curve_tiled` (absolute): the segments whose
    /// widened bounds meet tile `t` are `curve_tiled[starts[t]..starts[t + 1]]`.
    pub curve_tile_starts: Vec<u32>,
    pub curve_tiled: Vec<u32>,
    /// The segments whose bounds meet no tile of the frame.
    pub curve_beyond: Vec<u32>,
    /// Per curve, `cols * rows + 1` starts into `curve_fine_filed` (absolute): the fine grid's
    /// cells ([`CurveRow::fine_origin`]).
    pub curve_fine_starts: Vec<u32>,
    pub curve_fine_filed: Vec<u32>,
    /// Point blocks, and per tile the ones the rasterizer visits there, ascending.
    pub blocks: Vec<BlockRow>,
    pub block_bins: Bins,
    /// The settled plane registry: per record offered (by handle), and per identity (identity `i`
    /// at row `i - 1`); `registry_points` holds each record's points, placed in the world.
    pub registry: Vec<OfferRow>,
    pub registry_points: Vec<[f64; 3]>,
    pub identities: Vec<WorldPlaneRow>,
    /// The labels' plan; `None` where the frame draws no label.
    pub labels: Option<LabelsData>,
    pub view: ViewRow,
}

/// Per 64-pixel tile (row-major, `ceil(width / 64)` across), the items visited there:
/// `items[starts[t]..starts[t + 1]]`, in the order the rasterizer visits them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bins {
    pub starts: Vec<u32>,
    pub items: Vec<u32>,
}

impl Bins {
    pub(crate) fn of(bins: &[Vec<u32>]) -> Bins {
        let mut out = Bins {
            starts: Vec::with_capacity(bins.len() + 1),
            items: Vec::new(),
        };
        out.starts.push(0);
        for bin in bins {
            out.items.extend_from_slice(bin);
            out.starts.push(out.items.len() as u32);
        }
        out
    }
}

/// One order entry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EntryRow {
    pub slot: u32,
    /// Its record's object, and the entry's part (a face of a face group, else 0).
    pub object: u32,
    pub part: u32,
    /// Its record's kind ([`RecordKind::code`]).
    pub kind: u8,
    /// Whether the prepared frame draws it (not the overlay's), and whether it is the overlay's.
    pub drawn: bool,
    pub overlay: bool,
    /// The label it is a record of, as its index in [`LabelsData::groups`] plus one; 0 for none.
    pub label: u32,
    /// An `instances` record's member objects, a range of `entry_objects`, and how many
    /// sub-orders each member draws (0 for any other record): a fragment of sub-order `s` is a
    /// leaf of member `s / per_member`, part 0. Any other fragment's leaf is `(object, part)`.
    pub members: [u32; 2],
    pub per_member: u32,
}

/// One mesh triangle on the pixel plane ([`crate::mesh`]): one piece of a mesh's triangle, which
/// the guard band may cut into several consecutive rows of one `(order, sub)`; told apart by its
/// row index ([`PreparedData`], **Order**).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TriangleRow {
    /// Its corners in 1/256 pixel, as the rasterizer snaps them, wound so that its edges' functions
    /// are positive inside.
    pub corners: [[i64; 2]; 3],
    /// Per edge `k` (from corner `k` to corner `k + 1`), `[a, b, c, bias]`: sub-sample point `p` (in
    /// 1/256 pixel) is inside the edge when `a p.y + b p.x + c + bias >= 0`, the bias giving a point
    /// on an edge shared by two triangles to exactly one of them.
    pub edges: [[i64; 4]; 3],
    /// Pixels `x0..x1` by `y0..y1`, inside the frame.
    pub bbox: [u32; 4],
    /// Its depth plane.
    pub depth: [f64; 4],
    /// Its colour ([`crate::shade::TriangleColour`]): 0 one premultiplied colour (`flat`); 1 three
    /// planes of encoded straight colour and an alpha; 2 three planes of linear colour and an
    /// alpha. A plane's channel is read at the centroid of the sub-samples the fragment covers,
    /// clamped to `0..=1`, encoded when linear, and premultiplied with the alpha.
    pub colour: u8,
    pub flat: [u8; 4],
    pub channels: [[f64; 4]; 3],
    pub alpha: f64,
    /// Every pixel of its colour is opaque (the opaque pass draws it).
    pub opaque: bool,
    pub order: u32,
    pub sub: u32,
    /// The mesh drawn it belongs to, from 1: one surface's triangles tile a pixel exactly.
    pub surface: u32,
    /// The identities of the registered planes it lies on, ascending, zero-padded.
    pub identities: [u32; 4],
    /// Its record's handle in the registry plus one; 0 for a triangle not offered.
    pub handle: u32,
    /// The flat record its fragments carry ([`crate::composite::Fragment::record`]), as its
    /// handle plus one; 0 for none.
    pub record: u32,
    /// Its fragments' `snap` and `wide` shares ([`crate::composite::Fragment`]).
    pub snap: f64,
    pub wide: f64,
}

/// One edge of a layer's outline, oriented downward (`y0 < y1`), `dir` the winding it adds
/// ([`crate::scanline::Edge`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeRow {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub dir: i32,
}

/// One coverage layer of a path: a fill or a stroke's outline ([`crate::path`]), identified by
/// its row index ([`PreparedData`], **Order**).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LayerRow {
    pub order: u32,
    /// `3 i + k` for its record's `i`th path and layer `k` (0 its background stroke, 1 its fill, 2
    /// its stroke).
    pub sub: u32,
    /// Pixels `x0..x1` by `y0..y1`, inside the frame.
    pub bbox: [u32; 4],
    /// Its paint: 0 one premultiplied colour (`solid`); 1 a linear gradient (`gradients[paint_index]`,
    /// its composite runs `run_rows`); 2 a colour lit across a face (`lit[paint_index]`).
    pub paint: u8,
    pub solid: [u8; 4],
    pub paint_index: u32,
    pub run_rows: [u32; 2],
    /// Every pixel of its paint is opaque (the opaque pass draws it).
    pub opaque: bool,
    /// Its depth: 0 a plane (`plane`); 1 along a curve (`centrelines[curve]`), its body reaching
    /// `body` pixels from it (half its stroke's width; 0 for a fill).
    pub depth: u8,
    pub plane: [f64; 4],
    pub curve: u32,
    pub body: f64,
    /// The identities of the registered planes it lies on, ascending, zero-padded.
    pub identities: [u32; 4],
    /// Its fragments' `snap`, `wide` and `own` shares ([`crate::composite::Fragment`]; `own` before
    /// a curve's per-pixel slide is added), and how far on screen the snap may move its curve's
    /// points.
    pub snap: f64,
    pub wide: f64,
    pub own: f64,
    pub shift: f64,
    /// A stroke keyed on the curve its own fill is read on.
    pub on_fill: bool,
    /// Its key on each identity's plane, in the order of `identities`, where it has one
    /// (`on_plane_set`).
    pub on_plane: [[f64; 4]; 4],
    pub on_plane_set: [bool; 4],
    /// The flat record its fragments carry, as its handle plus one; 0 for none.
    pub record: u32,
    /// Its outline: ranges of `edges` and `flats`; its first tile row and its rows' range of
    /// `bands`.
    pub edges: [u32; 2],
    pub flats: [u32; 2],
    pub band0: u32,
    pub bands: [u32; 2],
}

/// A linear gradient as pixman evaluates it ([`crate::gradient`]), in 16.16 fixed point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GradientRow {
    pub transform: [[i64; 3]; 3],
    pub offset: [i64; 2],
    pub p1: [i64; 2],
    pub p2: [i64; 2],
    /// A range of `gradient_stops`.
    pub stops: [u32; 2],
    pub opaque: bool,
}

impl GradientRow {
    /// The parameter at pixel `(x, y)` (16.16, truncated) and its step per pixel along a row, as
    /// the core paints it ([`crate::gradient::parameter`]); a run's pixel `i` from its start is at
    /// [`crate::gradient::position`].
    pub fn parameter(&self, x: i64, y: i64) -> (i64, f64) {
        crate::gradient::parameter(&self.transform, self.offset, self.p1, self.p2, x, y)
    }
}

/// A gradient's stop: its position in 16.16 and its straight colour as 16-bit shorts, RGBA.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StopRow {
    pub position: i64,
    pub colour: [u16; 4],
}

/// A colour in linear light and its alpha, lit at each pixel's centre by a face's share of light
/// there ([`crate::shade::FaceShares`]): two triangles of the face, and its diagonal.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LitRow {
    pub linear: [f64; 3],
    pub alpha: f64,
    /// Per triangle: its first corner, its edges from it, the inverse of their cross product (0
    /// for none) and its corners' shares.
    pub corner: [[f64; 2]; 2],
    pub e1: [[f64; 2]; 2],
    pub e2: [[f64; 2]; 2],
    pub inverse: [f64; 2],
    pub shares: [[f64; 3]; 2],
    /// The diagonal's origin and direction, and which side of it the first triangle lies on.
    pub origin: [f64; 2],
    pub along: [f64; 2],
    pub side: f64,
}

/// A curve a layer's depth runs along ([`crate::depth::Centreline`]), with the reach of its
/// pixels and its indices over the frame's tiles and over a fine grid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CurveRow {
    /// A range of `curve_segments`.
    pub segments: [u32; 2],
    /// How far its segments' bounds are widened.
    pub margin: f64,
    /// The frame's tiles across and down, and this curve's range of `curve_tile_starts`.
    pub across: u32,
    pub down: u32,
    pub tile_starts: [u32; 2],
    /// A range of `curve_beyond`.
    pub beyond: [u32; 2],
    /// The fine grid of 8-pixel cells over the segments' own bounds: its origin, cells across and
    /// down (none where no segment meets the frame), and its range of `curve_fine_starts`.
    pub fine_origin: [f64; 2],
    pub fine_cols: i64,
    pub fine_rows: i64,
    pub fine_starts: [u32; 2],
    /// Ranges of `curve_joints`, `curve_splits` and `curve_cubics`.
    pub joints: [u32; 2],
    pub splits: [u32; 2],
    pub cubics: [u32; 2],
    /// The most a joined joint may move its segment's start past the shift, and the largest
    /// magnitude of a coordinate of a segment's end.
    pub joined_most: f64,
    pub scale: f64,
}

/// One segment of a curve's screen polyline: its ends and their depth keys.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SegmentRow {
    pub p0: [f64; 2],
    pub k0: f64,
    pub p1: [f64; 2],
    pub k1: f64,
    /// Its ends' keys' greater error.
    pub error: f64,
    /// How far its two ends may move apart on screen, as a share of how far the curve's points
    /// may move.
    pub turn: f64,
    /// The segments sharing its start and its end as one point of content (`curve_segments`,
    /// absolute), -1 for none.
    pub partners: [i64; 2],
    /// The cubic it is a piece of (`curve_cubics`, absolute), -1 for none.
    pub cubic: i64,
    /// Its bounds widened by the curve's margin, `[x0, y0, x1, y1]`.
    pub bounds: [f64; 4],
}

/// A segment that begins a cubic where the content may start it elsewhere than the drawn frame
/// does ([`crate::depth::Boundary`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointRow {
    /// The segment (`curve_segments`, absolute).
    pub segment: u32,
    /// The point of the curve's own list the segment ends at.
    pub end: u64,
    pub gap: f64,
    pub tol: f64,
    pub key: f64,
    pub split: bool,
}

/// A cubic's cut into pieces ([`crate::depth::Flat`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CubicRow {
    pub length: f64,
    pub step: f64,
    pub chord: f64,
    pub far: f64,
    pub lateral: f64,
    pub along: [f64; 2],
    pub low: f64,
    pub high: f64,
    pub kmax: f64,
    pub kends: f64,
    pub span: f64,
    pub adjacent: f64,
    pub slope: f64,
}

/// One point's block of whole pixels ([`crate::points`]), identified by its row index
/// ([`PreparedData`], **Order**).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlockRow {
    /// Pixels `x0..x1` by `y0..y1`, inside the frame.
    pub bbox: [u32; 4],
    /// The pixel of offset (0, 0) and the low offset, its side, and the point's index among its
    /// record's `points`: its write at pixel `(x, y)` has sub-order `((x - at.x - lo) side + (y -
    /// at.y - lo)) points + point`.
    pub at: [i64; 2],
    pub lo: i64,
    pub side: i64,
    pub point: u32,
    pub points: u32,
    pub colour: [u8; 4],
    pub depth: [f64; 4],
    pub order: u32,
}

/// A plane in world space, canonical, and the plane it was rounded from
/// ([`crate::depth::WorldPlane`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldPlaneRow {
    pub normal: [f64; 3],
    pub offset: f64,
    pub unrounded_normal: [f64; 3],
    pub unrounded_offset: f64,
    pub unrounded_offset_err: f64,
}

/// One record offered to the frame's registry, by handle ([`crate::depth::Offer`]): what the
/// near-parallel test of two flat records reads (`depth::near_parallel`: their own planes'
/// unrounded normals, their tolerances, their points).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OfferRow {
    /// Its own plane, where it has one (`own_set`).
    pub own: WorldPlaneRow,
    pub own_set: bool,
    /// Whether it takes part in the partition: a flat record.
    pub flat: bool,
    /// For a record with no plane of its own on an axis plane, the axis; -1 for none.
    pub axis: i32,
    /// For a path with no plane of its own, the axes its points hold exactly, a bit per axis.
    pub exact: u8,
    /// A range of `registry_points`.
    pub points: [u32; 2],
    pub dep: f64,
    pub widest: f64,
    pub spread: f64,
    pub own_tolerance: f64,
    /// Its identities, ascending, zero-padded; whether a record with no plane of its own attached.
    pub identities: [u32; 4],
    pub attached: bool,
}

/// The labels' plan ([`crate::label_plan::LabelPlan`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LabelsData {
    /// The labels, by facing group, in the order their first records are drawn.
    pub groups: Vec<u32>,
    /// Per order index, its label as an index into `groups` plus one (0 for none), and whether it
    /// is the overlay's.
    pub label_of: Vec<u32>,
    pub overlay: Vec<bool>,
    /// `[order, sub, sheet]`: the sheet each fill of a qualifying sheet belongs to, ascending.
    pub sheet_of: Vec<[u32; 3]>,
    /// Per label, a range of `behind_sheets`: the sheets it goes behind, ascending.
    pub behind: Vec<[u32; 2]>,
    pub behind_sheets: Vec<u32>,
    /// Every label against every sheet it overlaps.
    pub pairs: Vec<PairRow>,
}

/// One label against one sheet ([`crate::label_plan::Pair`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairRow {
    pub group: u32,
    pub surface: u32,
    pub sheet: u32,
    pub centre: bool,
    /// 0 qualifies, 1 not nearer, 2 open; why open: 0 none, then interval, folded, disconnected,
    /// mesh, label.
    pub outcome: u8,
    pub open: u8,
}

/// The view's numbers a per-pixel read may use.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewRow {
    /// 0 a flat camera, 1 a moving one, 2 a 3D one.
    pub camera: u8,
    /// Whether the 3D camera shades.
    pub shading: bool,
    /// The 3D camera's rotation, focal distance, zoom and projection (exponential or not); zero for
    /// another camera.
    pub rotation: [[f64; 3]; 3],
    pub focal_distance: f64,
    pub zoom: f64,
    pub exponential: bool,
    pub frame_center: [f64; 3],
    pub frame_size: [f64; 2],
    /// The frame-to-pixel mapping of paths and meshes, and of points, `[xx, yy, x0, y0]`
    /// ([`FrameMap`]), at the size the frame is drawn at ([`PreparedData::size`]), as the lowering
    /// maps them: not at the view's own pixel size, which no per-pixel read uses.
    pub map_paths: [f64; 4],
    pub map_points: [f64; 4],
    /// The grid the geometry was snapped to, in scene units (0 for none).
    pub input_grid: f64,
}

impl ViewRow {
    /// The view's row for a frame drawn at `width x height`.
    fn of(view: &View, width: u32, height: u32) -> ViewRow {
        let map = |kind| {
            let m = FrameMap::of_kind(view, kind, width, height);
            [m.xx, m.yy, m.x0, m.y0]
        };
        let mut row = ViewRow {
            camera: match view.camera {
                Camera::Flat => 0,
                Camera::Moving => 1,
                Camera::ThreeD(_) => 2,
            },
            frame_center: view.frame_center,
            frame_size: [view.frame_width, view.frame_height],
            map_paths: map(RecordKind::Path),
            map_points: map(RecordKind::Points),
            input_grid: view.input_grid,
            ..ViewRow::default()
        };
        if let Camera::ThreeD(c) = &view.camera {
            row.shading = c.should_apply_shading;
            row.rotation = crate::project::Projection::new(c, view.frame_center).rotation();
            row.focal_distance = c.focal_distance;
            row.zoom = c.zoom;
            row.exponential = c.exponential_projection;
        }
        row
    }
}

/// A plane on the pixel plane as a row: `[a, b, c, err]`.
pub(crate) fn plane_row(p: crate::composite::Plane) -> [f64; 4] {
    [p.a, p.b, p.c, p.err]
}

/// A world plane as a row.
pub(crate) fn world_plane_row(p: &crate::depth::WorldPlane) -> WorldPlaneRow {
    WorldPlaneRow {
        normal: p.normal,
        offset: p.offset,
        unrounded_normal: p.unrounded.normal,
        unrounded_offset: p.unrounded.offset,
        unrounded_offset_err: p.unrounded.offset_err,
    }
}
