//! XF, the Frame IR: a versioned, typed description of frames.
//!
//! A [`crate::stream::Stream`] holds what a drawer keeps across frames (shapes, paints, objects,
//! records, the view, the draw order); each drawn frame is a [`Delta`] against it. A record
//! describes one drawn object; a shape is geometry uploaded once under its content key. The binary
//! form, used for fixtures, is in [`wire`] and described in `core/XF.md`.

pub mod key;
pub mod wire;

pub use key::Key;

/// The XF version this build reads, writes and draws: (major, minor).
///
/// From XF 1 the layout is append-only: a new field or kind bumps the minor, and nothing removes
/// or retypes a field.
pub const XF_VERSION: (u16, u16) = (1, 7);

/// CE's background-image fill: paint the path into a separate array and multiply by an image.
/// Carried by XF, drawn by Cairo only in this build.
pub const FEATURE_BACKGROUND_IMAGE: u64 = 1;

/// A scene camera's pre-display geometry and paints, carried without projecting or shading again.
/// Carried by XF 1.1, drawn by Cairo only in this build.
pub const FEATURE_PRE_PROJECTED: u64 = 2;

/// An `instances` record whose members carry styles of their own (XF 1.7): they cycle through
/// several prototypes ([`Instances::parts`]: a run of leaves repeating a group of them, as an
/// arrow's shaft and tip), or stroke at widths of their own ([`Instances::widths`]: CE thins a
/// short arrow's stroke by its length). Set exactly when the record carries either, so a drawer
/// that does not know them refuses the record rather than drawing every member as its first
/// prototype.
pub const FEATURE_MEMBERS: u64 = 4;

/// Feature bits this build understands. A drawer can still refuse a known feature it cannot draw.
pub const KNOWN_FEATURES: u64 = FEATURE_BACKGROUND_IMAGE | FEATURE_PRE_PROJECTED | FEATURE_MEMBERS;

/// An exact time: numerator over a positive denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Time {
    pub num: i64,
    pub den: i64,
}

/// A 3x4 affine placement, row-major: `p' = M[:, :3] p + M[:, 3]`.
pub type Affine = [[f64; 4]; 3];

/// The identity placement.
pub const IDENTITY: Affine = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// A point through a placement.
pub fn place(m: &Affine, p: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3])
}

/// The placement `outer` applied after `inner`.
pub fn compose(outer: &Affine, inner: &Affine) -> Affine {
    std::array::from_fn(|i| {
        let mut row = [0.0; 4];
        for (j, v) in row.iter_mut().enumerate() {
            *v = outer[i][0] * inner[0][j] + outer[i][1] * inner[1][j] + outer[i][2] * inner[2][j];
        }
        row[3] += outer[i][3];
        row
    })
}

/// The kind codes of shapes and paint tables. They lead the canonical bytes a key hashes, so a
/// shape and a paint table never share a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShapeKind {
    Path = 1,
    Mesh = 2,
    Image = 3,
    /// Reserved: typed and versioned, refused by this drawer.
    Volume = 4,
    /// Reserved: typed and versioned, refused by this drawer.
    Field = 5,
}

/// The kind code of a paint table in canonical bytes.
pub const PAINT_TABLE_KIND: u8 = 0x10;

/// Geometry uploaded once and found by its content key.
#[derive(Clone, Debug, PartialEq)]
pub enum ShapeData {
    /// Points in CE's cubic layout (anchor, handle, handle, anchor per curve); subpaths are split
    /// by CE's rule when drawn, never stored. A `points` record's positions use this kind too.
    Path { points: Vec<[f64; 3]> },
    /// A triangle mesh, with optional per-vertex normals.
    Mesh {
        positions: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
        normals: Option<Vec<[f64; 3]>>,
    },
    /// Straight (not premultiplied) RGBA pixels, row-major, `height * width * 4` bytes.
    Image {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    },
    /// A reserved kind (volume, field) or a kind code this build does not know, carried as opaque
    /// bytes and never drawn.
    Reserved { code: u8, payload: Vec<u8> },
}

/// A shape and its key, which cannot part once made: the key is computed from the contents when
/// the shape is made ([`Shape::new`]) or checked against them when it is read ([`wire`]), and
/// neither changes afterwards, so a stream never holds one content under another's key.
///
/// ```
/// use arachne_core::xf::{Shape, ShapeData};
/// let shape = Shape::new(ShapeData::Path { points: vec![[0.0; 3]; 4] });
/// assert!(matches!(shape.data(), ShapeData::Path { points } if points.len() == 4));
/// assert_eq!(shape.key(), Shape::new(shape.data().clone()).key());
/// ```
///
/// ```compile_fail
/// use arachne_core::xf::{Shape, ShapeData};
/// let mut shape = Shape::new(ShapeData::Path { points: vec![[0.0; 3]; 4] });
/// shape.data = ShapeData::Path { points: Vec::new() };
/// ```
///
/// ```compile_fail
/// use arachne_core::xf::{Shape, ShapeData};
/// let mut shape = Shape::new(ShapeData::Path { points: vec![[0.0; 3]; 4] });
/// shape.key.0[0] ^= 1;
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    key: Key,
    data: ShapeData,
}

impl Shape {
    /// A shape keyed by its canonical bytes.
    pub fn new(data: ShapeData) -> Shape {
        Shape {
            key: key::shape_key(&data),
            data,
        }
    }

    /// A shape under the key it was read with: contents [`wire`] checked against the key, or a
    /// kind this build does not know, whose canonical bytes it cannot compute.
    pub(crate) fn read(key: Key, data: ShapeData) -> Shape {
        Shape { key, data }
    }

    pub fn key(&self) -> Key {
        self.key
    }

    pub fn data(&self) -> &ShapeData {
        &self.data
    }
}

/// A table of RGBA rows: the stops of a paint of 3+ stops, or a per-face or per-point colour table.
/// Colours are CE's floats (straight alpha, sRGB-encoded channels in 0..1). Like a [`Shape`]'s,
/// its rows cannot change once keyed.
///
/// ```
/// use arachne_core::xf::Stops;
/// let stops = Stops::new(vec![[1.0, 0.0, 0.0, 1.0]]);
/// assert_eq!(stops.rows().len(), 1);
/// assert_eq!(stops.key(), Stops::new(stops.rows().to_vec()).key());
/// ```
///
/// ```compile_fail
/// use arachne_core::xf::Stops;
/// let mut stops = Stops::new(vec![[1.0, 0.0, 0.0, 1.0]]);
/// stops.rows.push([0.0, 0.0, 1.0, 1.0]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Stops {
    key: Key,
    rows: Vec<[f64; 4]>,
}

impl Stops {
    /// A table keyed by its canonical bytes.
    pub fn new(rows: Vec<[f64; 4]>) -> Stops {
        Stops {
            key: key::paint_key(&rows),
            rows,
        }
    }

    /// A table under the key [`wire`] checked its rows against.
    pub(crate) fn read(key: Key, rows: Vec<[f64; 4]>) -> Stops {
        Stops { key, rows }
    }

    pub fn key(&self) -> Key {
        self.key
    }

    pub fn rows(&self) -> &[[f64; 4]] {
        &self.rows
    }
}

/// What a findings report says about a drawn object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectInfo {
    pub object: u32,
    pub stable_id: String,
    /// Where the object was made, as `file:line`.
    pub source: String,
}

/// The record kinds. The reserved ones are typed and versioned, and refused by this build's
/// drawer; a code this build does not know is kept as `Unknown` and refused the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordKind {
    Path,
    FaceGroup,
    Points,
    Image,
    Instances,
    Mesh,
    Volume,
    Field,
    Emission,
    Unknown(u8),
}

impl RecordKind {
    pub fn code(self) -> u8 {
        match self {
            RecordKind::Path => 1,
            RecordKind::FaceGroup => 2,
            RecordKind::Points => 3,
            RecordKind::Image => 4,
            RecordKind::Instances => 5,
            RecordKind::Mesh => 6,
            RecordKind::Volume => 64,
            RecordKind::Field => 65,
            RecordKind::Emission => 66,
            RecordKind::Unknown(code) => code,
        }
    }

    pub fn from_code(code: u8) -> RecordKind {
        match code {
            1 => RecordKind::Path,
            2 => RecordKind::FaceGroup,
            3 => RecordKind::Points,
            4 => RecordKind::Image,
            5 => RecordKind::Instances,
            6 => RecordKind::Mesh,
            64 => RecordKind::Volume,
            65 => RecordKind::Field,
            66 => RecordKind::Emission,
            other => RecordKind::Unknown(other),
        }
    }

    /// The kind's name as XF writes it (`kind<code>` for a code this build does not know).
    pub fn name(self) -> String {
        match self {
            RecordKind::Path => "path".into(),
            RecordKind::FaceGroup => "face_group".into(),
            RecordKind::Points => "points".into(),
            RecordKind::Image => "image".into(),
            RecordKind::Instances => "instances".into(),
            RecordKind::Mesh => "mesh".into(),
            RecordKind::Volume => "volume".into(),
            RecordKind::Field => "field".into(),
            RecordKind::Emission => "emission".into(),
            RecordKind::Unknown(code) => format!("kind{code}"),
        }
    }

    pub fn from_name(name: &str) -> Option<RecordKind> {
        Some(match name {
            "path" => RecordKind::Path,
            "face_group" => RecordKind::FaceGroup,
            "points" => RecordKind::Points,
            "image" => RecordKind::Image,
            "instances" => RecordKind::Instances,
            "mesh" => RecordKind::Mesh,
            "volume" => RecordKind::Volume,
            "field" => RecordKind::Field,
            "emission" => RecordKind::Emission,
            _ => return None,
        })
    }

    /// Whether XF reserves this kind for later drawers.
    pub fn is_reserved(self) -> bool {
        matches!(
            self,
            RecordKind::Volume | RecordKind::Field | RecordKind::Emission
        )
    }
}

/// A straight-path blend of two placed shapes, by CE's `interpolate`.
#[derive(Clone, Debug, PartialEq)]
pub struct Blend {
    pub shape_b: Key,
    pub place_b: Affine,
    pub t: f64,
}

/// Where a record's geometry comes from.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    /// Absent only for an image record whose picture is a sub-frame, and for reserved kinds.
    pub shape_a: Option<Key>,
    pub place_a: Affine,
    pub blend: Option<Blend>,
    /// A window with `pointwise_become_partial`'s meaning.
    pub reveal: Option<(f64, f64)>,
}

impl Default for Geometry {
    fn default() -> Geometry {
        Geometry {
            shape_a: None,
            place_a: IDENTITY,
            blend: None,
            reveal: None,
        }
    }
}

/// One paint: nothing, one or two inline stops, or a table of 3+ stops.
#[derive(Clone, Debug, PartialEq)]
pub enum Paint {
    None,
    One([f64; 4]),
    Two([[f64; 4]; 2]),
    Table(Key),
}

/// CE's joint types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Joint {
    Auto = 0,
    Round = 1,
    Bevel = 2,
    Miter = 3,
}

/// CE's cap styles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cap {
    Auto = 0,
    Round = 1,
    Butt = 2,
    Square = 3,
}

/// The second paint of a paint blend: what CE's style interpolation moves.
#[derive(Clone, Debug, PartialEq)]
pub struct PaintB {
    pub fill: Paint,
    pub stroke: Paint,
    pub background_stroke: Paint,
    pub stroke_width: f64,
    pub background_stroke_width: f64,
}

/// A record's paint block.
#[derive(Clone, Debug, PartialEq)]
pub struct PaintBlock {
    pub fill: Paint,
    pub stroke: Paint,
    pub background_stroke: Paint,
    /// Widths in CE's units.
    pub stroke_width: f64,
    pub background_stroke_width: f64,
    /// Gradient endpoints, as `get_gradient_start_and_end_points` gives them.
    pub gradient: Option<[[f64; 3]; 2]>,
    pub joint: Joint,
    pub cap: Cap,
    /// A paint blend: this block mixed toward `paint_b` by `mix`.
    pub paint_b: Option<PaintB>,
    pub mix: f64,
}

impl Default for PaintBlock {
    fn default() -> PaintBlock {
        PaintBlock {
            fill: Paint::None,
            stroke: Paint::None,
            background_stroke: Paint::None,
            stroke_width: 0.0,
            background_stroke_width: 0.0,
            gradient: None,
            joint: Joint::Auto,
            cap: Cap::Auto,
            paint_b: None,
            mix: 0.0,
        }
    }
}

/// A dash pattern (never set from CE, whose dashes are submobjects).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dash {
    pub period: f64,
    pub duty: f64,
    pub phase: f64,
}

/// The space a record is drawn in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Space {
    Screen = 0,
    World = 1,
    Overlay = 2,
}

/// How a record takes part in depth.
#[derive(Clone, Debug, PartialEq)]
pub struct Depth {
    pub space: Space,
    pub z_index: f64,
    pub sort_point: [f64; 3],
    pub shade_in_3d: bool,
    pub fixed_orientation_centre: Option<[f64; 3]>,
}

impl Default for Depth {
    fn default() -> Depth {
        Depth {
            space: Space::Screen,
            z_index: 0.0,
            sort_point: [0.0; 3],
            shade_in_3d: false,
            fixed_orientation_centre: None,
        }
    }
}

/// A Surface's uv faces as one record: the faces' stacked points are the record's path shape.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceGroup {
    /// Per face, its (u, v) indices.
    pub uv: Vec<[u32; 2]>,
    /// The grid's size (u count, v count).
    pub grid: [u32; 2],
    /// Per-face fill colours (one row per face).
    pub fill: Key,
    /// Per-face stroke colours (one row per face), when the faces are stroked.
    pub stroke: Option<Key>,
    /// XF 1.3: per face, the end of its run of the points (one past its last point), rising, the
    /// last the points' count: a surface partly drawn holds faces of different lengths. Empty:
    /// the points cut into one equal run per face, as before XF 1.3.
    pub face_ends: Vec<u32>,
    /// XF 1.3: per face, its stroke width: each face of a surface written stroked at its own
    /// phase's width. Empty: every face at the record's stroke width.
    pub face_widths: Vec<f64>,
}

impl FaceGroup {
    /// Face `i`'s run of the record's `len` points: from the face end before it to its own, or
    /// with no face ends one of equal runs. The stream checks a record's face ends, or that its
    /// points divide into its faces, before reading them.
    pub fn run(&self, len: usize, i: usize) -> std::ops::Range<usize> {
        if self.face_ends.is_empty() {
            let size = len / self.uv.len();
            i * size..(i + 1) * size
        } else {
            let start = i.checked_sub(1).map_or(0, |j| self.face_ends[j] as usize);
            start..self.face_ends[i] as usize
        }
    }

    /// Face `i`'s stroke width: its own, or `width`, the record's, where the faces state none.
    pub fn width(&self, width: f64, i: usize) -> f64 {
        self.face_widths.get(i).copied().unwrap_or(width)
    }

    /// Whether it carries an XF 1.3 list.
    pub fn carries_face_lists(&self) -> bool {
        !self.face_ends.is_empty() || !self.face_widths.is_empty()
    }
}

/// A point cloud: positions are the record's path-kind shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Points {
    /// Per-point colours (one row per point).
    pub colors: Key,
    /// CE's stroke width.
    pub radius: f64,
}

/// What an image record shows.
#[derive(Clone, Debug, PartialEq)]
pub enum ImageSource {
    /// The record's image shape, at CE's four corners: upper left, upper right, lower left, lower right.
    Picture {
        corners: [[f64; 3]; 4],
        /// PIL's `Image.Resampling` value.
        resampling: u8,
        opacity: f64,
    },
    /// A MultiCamera display: another view over the same slots.
    SubFrame {
        /// Its place in the camera's capture sequence, starting at zero.
        rank: u32,
        /// Placement of the captured picture, in the same order as `Picture`'s corners.
        corners: [[f64; 3]; 4],
        resampling: u8,
        opacity: f64,
        view: Box<View>,
        order: Vec<OrderEntry>,
    },
}

/// One run of batched leaves sharing a prototype shape and paint block, or, with parts, a run
/// of groups of leaves each sharing one per place in the group.
#[derive(Clone, Debug, PartialEq)]
pub struct Instances {
    pub placements: Vec<Affine>,
    /// Per-instance fill and stroke colours (one row per instance).
    pub fill: Key,
    pub stroke: Key,
    /// Per-instance object refs.
    pub objects: Vec<u32>,
    /// XF 1.7: the prototypes after the record's own, for a run whose leaves repeat a group of
    /// `parts.len() + 1`: instance `i` draws prototype `i % (parts.len() + 1)`, 0 the record's
    /// shape and paint block, `j > 0` part `j - 1`'s. Empty: every instance the record's own.
    /// Path prototypes only.
    pub parts: Vec<Part>,
    /// XF 1.7: per instance, its stroke width in CE's units, finite and at least 0. Empty: each
    /// at its prototype's.
    pub widths: Vec<f64>,
}

impl Instances {
    /// How many prototypes the instances cycle through: the record's own and its parts.
    pub fn period(&self) -> usize {
        self.parts.len() + 1
    }

    /// Whether it carries XF 1.7's member styles ([`FEATURE_MEMBERS`]).
    pub fn carries_member_styles(&self) -> bool {
        !self.parts.is_empty() || !self.widths.is_empty()
    }
}

/// One prototype of an `instances` record beyond its own (XF 1.7): a path shape and the paint
/// block its instances share, with the record's own block's meaning.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub shape: Key,
    pub paint: PaintBlock,
}

/// The kind-specific part of a record.
#[derive(Clone, Debug, PartialEq)]
pub enum Body {
    /// `path` and `mesh` records carry nothing beyond the fixed fields.
    None,
    FaceGroup(FaceGroup),
    Points(Points),
    Image(ImageSource),
    Instances(Instances),
    /// A reserved kind's body, or the whole remainder of a kind this build does not know.
    Opaque(Vec<u8>),
}

/// A scene camera's pre-display output, carried in a record's XF 1.1 tail.
#[derive(Clone, Debug, PartialEq)]
pub struct PreProjected {
    pub points: Key,
    pub gradient: Option<[[f64; 3]; 2]>,
    pub fill: Paint,
    pub stroke: Paint,
    pub background_stroke: Paint,
}

/// One object of a record's source (XF 1.5), in mobject containment: never an address or a name
/// of the scene's own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceNode {
    /// The object, by a token the writer keeps for it across the stream.
    pub token: u32,
    /// Its nearest library class, fully qualified: a scene's subclass is named by its base.
    pub class: String,
}

/// A held record's new source and facing group (XF 1.5), its drawing unchanged: a row for a slot
/// the delta neither sets nor removes, so the record is not set again and what an older minor
/// carries does not move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRow {
    pub slot: u32,
    pub facing_group: u32,
    pub source: Vec<Vec<SourceNode>>,
}

/// One drawn object.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub kind: RecordKind,
    pub features: u64,
    pub slot: u32,
    pub object: u32,
    pub geometry: Geometry,
    pub paint: PaintBlock,
    pub dash: Option<Dash>,
    pub depth: Depth,
    /// Reserved: a clip shape and its placement (never set from CE).
    pub clip: Option<(Key, Affine)>,
    /// Group opacity (1 from CE).
    pub opacity: f64,
    pub layer: u16,
    /// The image multiplied into the record's paint; present exactly when bit 0 is set.
    pub fill_image: Option<Key>,
    pub body: Body,
    /// Present exactly when bit 1 is set; follows the body on the wire.
    pub pre_projected: Option<PreProjected>,
    /// How each path the record draws lies, decided before its geometry was snapped
    /// ([`crate::depth::Planarity`] codes, XF 1.2): one per path, in the order the record draws
    /// them (a face group's faces, an instances record's members, else one). `None` when the
    /// writer did not decide: the drawer decides from the points it is handed.
    pub planes: Option<Vec<u8>>,
    /// The normals CE's lighting lights each path the record draws by, at its two lit corners,
    /// decided before its geometry was snapped ([`crate::shade::decided_normals`], XF 1.2): two
    /// per path, in the order of `planes`; the zero vector at a degenerate corner, lit by the
    /// face's own normal. Carried for records the camera shades. `None` when the writer did not
    /// decide: the drawer finds them from the points it is handed.
    pub normals: Option<Vec<[f64; 3]>>,
    /// A path record's miter joins as Cairo decides them on the points as made (XF 1.4): one byte
    /// per cubic of its points, bit 0 set where Cairo joins into the cubic and bit 1 where it
    /// mitres there; for the first cubic of a closed subpath, its closing join. `None` when the
    /// writer did not decide: the drawer decides from the points it is handed
    /// ([`crate::join_mask`]).
    pub joins: Option<Vec<u8>>,
    /// The objects the record was drawn from (XF 1.5): one path per way it is contained, each the
    /// record's owner first, then its containment ancestors. Empty: not carried. Read only to
    /// place camera-facing labels ([`crate::label_plan`]).
    pub source: Vec<Vec<SourceNode>>,
    /// The camera-facing label the record belongs to, by a token its glyphs share (XF 1.5); `0`
    /// for none. Read only to place camera-facing labels ([`crate::label_plan`]).
    pub facing_group: u32,
    /// The normals the soft light lights a face group's faces by at their corners, decided before
    /// its geometry was snapped ([`crate::normals::corner_normals`], XF 1.6): four per face, in
    /// face order, corner `k` at the face's point `4k`; smooth across the surface's grid. Carried
    /// for face groups the camera shades under the soft light only. `None` when the writer did not
    /// decide: the drawer finds them from the points it is handed.
    pub corner_normals: Option<Vec<[f64; 3]>>,
}

impl Record {
    /// A record of `kind` with every fixed field at its default.
    pub fn new(kind: RecordKind, slot: u32, object: u32) -> Record {
        Record {
            kind,
            features: 0,
            slot,
            object,
            geometry: Geometry::default(),
            paint: PaintBlock::default(),
            dash: None,
            depth: Depth::default(),
            clip: None,
            opacity: 1.0,
            layer: 0,
            fill_image: None,
            body: Body::None,
            pre_projected: None,
            planes: None,
            normals: None,
            joins: None,
            source: Vec::new(),
            facing_group: 0,
            corner_normals: None,
        }
    }

    /// Whether it carries an XF 1.5 field: a source or a facing group.
    pub fn carries_source(&self) -> bool {
        !self.source.is_empty() || self.facing_group != 0
    }

    /// Every shape key the record references.
    pub fn shape_keys(&self) -> Vec<Key> {
        let mut keys = Vec::new();
        keys.extend(self.geometry.shape_a);
        keys.extend(self.fill_image);
        if let Some(p) = &self.pre_projected {
            keys.push(p.points);
        }
        if let Some(blend) = &self.geometry.blend {
            keys.push(blend.shape_b);
        }
        if let Some((clip, _)) = &self.clip {
            keys.push(*clip);
        }
        if let Body::Image(ImageSource::SubFrame { view, .. }) = &self.body
            && let Background::Image(key) = &view.background
        {
            keys.push(*key);
        }
        if let Body::Instances(i) = &self.body {
            keys.extend(i.parts.iter().map(|p| p.shape));
        }
        keys
    }

    /// Every paint table key the record references.
    pub fn paint_keys(&self) -> Vec<Key> {
        let mut keys = Vec::new();
        let mut paint = |p: &Paint| {
            if let Paint::Table(k) = p {
                keys.push(*k);
            }
        };
        let blocks = std::iter::once(&self.paint).chain(match &self.body {
            Body::Instances(i) => i.parts.iter().map(|p| &p.paint).collect::<Vec<_>>(),
            _ => Vec::new(),
        });
        for block in blocks {
            paint(&block.fill);
            paint(&block.stroke);
            paint(&block.background_stroke);
            if let Some(b) = &block.paint_b {
                paint(&b.fill);
                paint(&b.stroke);
                paint(&b.background_stroke);
            }
        }
        if let Some(p) = &self.pre_projected {
            paint(&p.fill);
            paint(&p.stroke);
            paint(&p.background_stroke);
        }
        match &self.body {
            Body::FaceGroup(f) => {
                keys.push(f.fill);
                keys.extend(f.stroke);
            }
            Body::Points(p) => keys.push(p.colors),
            Body::Instances(i) => {
                keys.push(i.fill);
                keys.push(i.stroke);
            }
            Body::None | Body::Image(_) | Body::Opaque(_) => {}
        }
        keys
    }
}

/// A view's background.
#[derive(Clone, Debug, PartialEq)]
pub enum Background {
    /// CE's background colour with its opacity as alpha.
    Color([f64; 4]),
    /// An image shape, cropped to the frame as CE crops it.
    Image(Key),
}

/// The 3D camera's values.
#[derive(Clone, Debug, PartialEq)]
pub struct ThreeDCamera {
    pub phi: f64,
    pub theta: f64,
    pub gamma: f64,
    pub focal_distance: f64,
    pub zoom: f64,
    pub exponential_projection: bool,
    pub light_source: [f64; 3],
    pub shading_factor: f64,
    pub should_apply_shading: bool,
}

/// Which camera drew the view.
#[derive(Clone, Debug, PartialEq)]
pub enum Camera {
    Flat,
    Moving,
    ThreeD(ThreeDCamera),
}

/// How 3D records are lit.
#[derive(Clone, Debug, PartialEq)]
pub enum LightModel {
    /// CE's per-face shading (code 0, no parameters).
    Ce,
    /// Soft diffuse light in linear light (code 1, parameters `[ambient, wrap]`): the share of
    /// light a surface facing away from the light keeps, and how far the light wraps past the
    /// terminator. A placeholder whose parameters, and possibly their list, are settled with the
    /// 3D look.
    SoftDiffuse { ambient: f64, wrap: f64 },
    /// A model this build does not know: its code and parameters, refused when drawn.
    Other { code: u8, params: Vec<f64> },
}

impl LightModel {
    /// The model a code and its parameters name, as XF writes it.
    pub fn from_code(code: u8, params: Vec<f64>) -> LightModel {
        match (code, params.as_slice()) {
            (0, []) => LightModel::Ce,
            (1, [ambient, wrap]) => LightModel::SoftDiffuse {
                ambient: *ambient,
                wrap: *wrap,
            },
            _ => LightModel::Other { code, params },
        }
    }

    /// The model's code and parameters, as XF writes them.
    pub fn code_and_params(&self) -> (u8, Vec<f64>) {
        match self {
            LightModel::Ce => (0, Vec::new()),
            LightModel::SoftDiffuse { ambient, wrap } => (1, vec![*ambient, *wrap]),
            LightModel::Other { code, params } => (*code, params.clone()),
        }
    }
}

/// The view a frame is drawn from.
#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub frame_width: f64,
    pub frame_height: f64,
    pub frame_center: [f64; 3],
    /// Centre frozen into CE's cached Cairo frame-to-pixel matrix for this view's pixel array.
    /// Paths (and faces, meshes and path instances) map to pixels around it; point clouds and
    /// images around `frame_center` (`project::FrameMap::of_kind`).
    pub mapping_centre: [f64; 3],
    pub background: Background,
    pub camera: Camera,
    pub cairo_line_width_multiple: f64,
    pub use_z_index: bool,
    pub light: LightModel,
    /// The grid the delta's geometry was snapped to, in scene units (XF 1.2); `0.0` when it was
    /// not (absent on the wire).
    pub input_grid: f64,
}

/// The layer an order entry draws in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Layer {
    Static = 0,
    Moving = 1,
    Overlay = 2,
}

/// One place in CE's draw order: a slot and the part of it drawn there (a face of a face group,
/// else 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderEntry {
    pub layer: Layer,
    pub slot: u32,
    pub part: u32,
}

/// One drawn frame, against the stream. Empty for a held frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Delta {
    pub version: (u16, u16),
    pub t: Time,
    pub seq: u64,
    pub view: Option<View>,
    pub objects: Vec<ObjectInfo>,
    pub upload: Vec<Shape>,
    pub upload_paints: Vec<Stops>,
    pub release: Vec<Key>,
    pub set: Vec<Record>,
    pub remove: Vec<u32>,
    pub order: Option<Vec<OrderEntry>>,
    /// Held records' new sources (XF 1.5).
    pub source: Vec<SourceRow>,
}

impl Delta {
    /// An empty delta at time `t`, sequence number `seq`.
    pub fn new(t: Time, seq: u64) -> Delta {
        Delta {
            version: (1, 0),
            t,
            seq,
            view: None,
            objects: Vec::new(),
            upload: Vec::new(),
            upload_paints: Vec::new(),
            release: Vec::new(),
            set: Vec::new(),
            remove: Vec::new(),
            order: None,
            source: Vec::new(),
        }
    }

    /// Whether the delta changes nothing (a held frame).
    pub fn is_empty(&self) -> bool {
        self.view.is_none()
            && self.objects.is_empty()
            && self.upload.is_empty()
            && self.upload_paints.is_empty()
            && self.release.is_empty()
            && self.set.is_empty()
            && self.remove.is_empty()
            && self.order.is_none()
            && self.source.is_empty()
    }
}
