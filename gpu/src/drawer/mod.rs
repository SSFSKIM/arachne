//! The drawer: a frame the core has prepared ([`Prepared`], [`PreparedData`]) drawn on a GPU as
//! the core draws it, on the drawer's measurement branch; a prototype, never the product.
//!
//! **What it draws.** Every item of the prepared frame as a box of whole pixels: a mesh triangle
//! with its exact integer mask at the 16 order points (`mesh.wgsl`), one quad per tile row of a
//! path layer's box with the core's coverage of the pixel and of each of its 16 cells, replayed as
//! the core computes them in soft binary64 (`cells.wgsl`; where no edge can reach into the pixel,
//! `coverage.wgsl`; [`Arm::Approximate`] keeps only the mask), a point's block. Each fragment is
//! published into its pixel's list (`lists.wgsl`), and a full-frame pass resolves each pixel's
//! list as the core's `resolve_pixel_traced` does, compositing with Cairo's 8-bit "over"
//! (`resolve.wgsl`). The resolve's **ordering step** (each fragment's depth at the order points,
//! which pairs tie, the pairwise orders, the ranks) is a port of the core's (`order.rs`,
//! `composite::Depths`, a curve's and a fringe's reads, the near-parallel test) on the prepared
//! frame's own numbers, every 64-bit float operation the core's in soft binary64 (`f64.wgsl`),
//! after a 32-bit first try whose own error bound decides only what it can. Asked for
//! ([`Drawer::draw_reported`]), the same draw also reports each pixel's leaves as the core's
//! contributor report finds them.
//!
//! **Tiles and batches.** The fragments are first counted per 64-pixel tile by the very pipeline
//! that lists them. Tiles are packed in order into batches whose lists fit the fragment pool (one
//! storage binding); a tile past the pool alone is counted again per pixel and cut into quarters
//! down to one pixel. A pixel past the pool, or past [`LOOP_BOUND`] fragments, is refused
//! (`render.unsupported`, naming the pixel and its count). Nothing is published past the pool: a
//! batch whose lists met it is thrown away whole and drawn again split.
//!
//! **What it refuses.** A prepared frame of another layout version, one stating a need, one with
//! a labels table; a resolve table past its [`TABLE_CHUNKS`] storage bindings; a device below
//! WebGPU's default limits or without stores from the fragment stage and storage reads in the
//! vertex stage ([`OpenError::Incapable`]).

#[cfg(feature = "bench")]
pub mod diag;
mod tiles;
mod upload;

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use arachne_core::prepared::{PREPARED_VERSION, Prepared, PreparedData};
use wgpu::util::DeviceExt;

use crate::compositor::{DrawError, OpenError};
use crate::device::{self, AdapterSummary, Door, Opened};
use tiles::{Grid, Membership, Region};
use upload::{Chunk, Kind, Tables};

const LISTS: &str = concat!(
    include_str!("f64.wgsl"),
    include_str!("wide.wgsl"),
    include_str!("paint.wgsl"),
    include_str!("mesh.wgsl"),
    include_str!("coverage.wgsl"),
    include_str!("cells.wgsl"),
    include_str!("byte.wgsl"),
    include_str!("lists.wgsl"),
);
/// The resolve's source, but for its bound (`N`), which [`resolve_source`] sets.
const RESOLVE: &str = concat!(
    include_str!("f64.wgsl"),
    include_str!("table.wgsl"),
    include_str!("curve.wgsl"),
    include_str!("outline.wgsl"),
    include_str!("byte.wgsl"),
    include_str!("resolve.wgsl"),
);

/// The resolve's source at the bound `n`: `N` set at the top of the module.
fn resolve_source(n: u32) -> String {
    format!("const N: u32 = {n}u;\n{RESOLVE}")
}

/// The most fragments one pixel's resolve holds (`resolve.wgsl`'s `N`, which the drawer sets
/// from this constant when it builds the resolve). A shader's running time must be bounded, so a
/// pixel holding more is refused by name, with its count. The bound is a ruled budget, not a
/// device limit and not a scene's number, set by a nominal proxy of pair work: `N^2 <= TILE^2 *
/// ORDINARY_DEPTH^2`, that is `N = TILE * ORDINARY_DEPTH`, which sets one pixel's ordered pairs
/// near a whole tile's at the ordinary depth (130,816 unordered pairs at 512 against 114,688 for
/// 64 x 64 pixels of 8). It does not bound the resolve's whole work by a square: the rank
/// (`order::ranked`, where the pixel's orders are no one order) rescans what is left at each pick,
/// and the reported draw's placement of leaves rescans the unplaced at each placement, so both are
/// cubic at worst, as the core's are. The measurement's deep cases reach different paths
/// (`drawer_measure --bound-cost`; the colour's ranks counted from a trace of the deep pixel, the
/// leaves' crossing from the reported draw): the weak one runs the colour's pick loop to its end,
/// a free pick each time (no cycle), so the leaves' rank, which differs only where none is free,
/// takes the same picks, and the leaves' placement runs; the fan stops the colour's rank at its
/// first strong cycle, breaks cycles only in the leaves' rank, and skips their placement (a
/// crossing); the deep pixel of one order takes neither pick loop and runs the leaves' placement.
/// Nothing the resolve keeps per fragment is in its private or function memory (it is all in
/// storage, per pool record), so the bound sizes no invocation's memory; it sizes the pool
/// record's scratch ([`SCRATCH_WORDS`]), which a larger bound makes fewer.
pub const LOOP_BOUND: u32 = tiles::TILE * ORDINARY_DEPTH;
/// The depth of a pixel of an ordinary frame that [`LOOP_BOUND`] is measured against: 8 covers
/// the deep tail of ordinary scenes, where 4 is only the average the batches are sized by.
pub const ORDINARY_DEPTH: u32 = 8;
// A lane of the resolve holds a fragment's index or a count in 16 bits, 0xffff standing for none,
// and a trace word holds two ranks.
const _: () = assert!(LOOP_BOUND < 0xffff && LOOP_BOUND % 2 == 0);
/// WGSL's guaranteed private memory, which the resolve's and the list pass's private and function
/// memory stay within.
pub const PRIVATE_BUDGET: u32 = 8192;
/// A row of bits over the fragments of the bound.
const ROW_WORDS: u32 = LOOP_BOUND.div_ceil(32);
/// The resolve's scratch per pool record (storage, not private): its fragment's two rows of the
/// pixel's pairwise orders, a leaf's row of the contributor report's `before`, a word per
/// fragment of the bound holding what the order read against it at each order point, and its 16
/// depths (64-bit), read once. It grows with the bound: `3 * ceil(N / 32) + N + 32` words.
const SCRATCH_WORDS: u32 = 3 * ROW_WORDS + LOOP_BOUND + 32;
/// Per pool record (storage): at each order point, the curve or outline segment its fragment's
/// depth is read at.
const ROWS_WORDS: u32 = 16;
/// Per pool record (storage): one fragment slot of the resolve, which keeps there what it reads of
/// each fragment of its pixel (the record's place, order, flags, coverage, colour, depths' bound
/// and own share: 12 words) and the fragment's place in each of its seven index lanes and its
/// shown bit (16 bits each: 4 words). A pixel takes as many consecutive slots as it holds
/// fragments, so a batch takes at most one a record.
const FRAG_WORDS: u32 = 16;
/// The storage bindings the resolve's table is split across (`table.wgsl`'s `TABLE_CHUNKS`): one
/// logical array of words cut at fixed offsets into chunks of one binding each, read through one
/// accessor (`tw`). The resolve's fragment stage binds WebGPU's default eight storage buffers: the
/// list heads (with the round's membership), the control words, the work buffer (the pool, its
/// scratch and its rows), the leaves or traces, and these. At the default 128 MiB binding the table
/// holds 512 MiB.
pub const TABLE_CHUNKS: u32 = 4;
/// One reported leaf's words, and one traced pixel's (`resolve.wgsl`'s `TRACE_WORDS`).
const LEAF_WORDS: u32 = 4;
const RANK_WORDS: u32 = 8;
const TRACE_WORDS: u32 =
    4 + 38 * LOOP_BOUND + 8 * LOOP_BOUND + 2 * ROW_WORDS * LOOP_BOUND + RANK_WORDS;
/// The most pixels one [`Drawer::draw_resolve_traced`] window holds.
pub const MOST_TRACED: u32 = 64;
/// The most edges of one path layer spanning one interval of a row of the core's cover that the
/// exact arm's replay sorts (`cells.wgsl`'s `SPAN_MOST`, derived there alike): what the list
/// pass's memory leaves within WGSL's guaranteed 8,192 bytes past [`LISTS_FIXED_BYTES`] and
/// [`LISTS_RESERVE`], at [`SPAN_BYTES`] an edge. A pixel needing more is refused by name, with the
/// count.
pub const SPAN_MOST: u32 = (PRIVATE_BUDGET - LISTS_FIXED_BYTES - LISTS_RESERVE) / SPAN_BYTES;
/// The list pass's memory that does not grow with [`SPAN_MOST`]: the edges, crossings and entries
/// the replay keeps, its cells, the classifier's ranges, the order points' tables, its private
/// scalars and the deepest chain of calls' own variables.
pub const LISTS_FIXED_BYTES: u32 = 3328;
/// What a later addition to the list pass's fixed memory spends before [`SPAN_MOST`] moves: a
/// sixteenth of the budget.
pub const LISTS_RESERVE: u32 = 512;
/// One spanning edge's share of the list pass's private memory: its coordinates (32), winding
/// (4), x at three heights (24) and places in two orders (8).
pub const SPAN_BYTES: u32 = 68;
/// A pixel whose order the resolve could not decide as the core's would. The ordering step
/// evaluates every decision in the core's own arithmetic, so no pixel carries it; it is kept apart
/// from [`COVERAGE`] for the counts that read both ([`DrawStats::undecided`]).
pub const UNDECIDED: u8 = 1;
/// A pixel holding a fragment whose coverage the exact arm could not decide as the core's. The
/// exact arm replays the core's own sums for a path layer's area and cells (`scanline::cover` over
/// the tile's row, `scanline::cell_areas`, in soft binary64) and decides on them as the core does,
/// so no pixel carries it; it is kept for the counts that read it ([`DrawStats::coverage`]).
pub const COVERAGE: u8 = 2;

const PARAM_BYTES: u64 = 64;
const MODE_COUNT_TILES: u32 = 0;
const MODE_COUNT_PIXELS: u32 = 1;
const MODE_LIST: u32 = 2;
const ERROR_BOUND: u32 = 1;
const ERROR_EDGES: u32 = 2;
const ERROR_LEAVES: u32 = 4;
const ERROR_SLOTS: u32 = 8;
const MODE_FRAME: u32 = 0;
const MODE_LEAVES: u32 = 1;
const MODE_TRACE: u32 = 2;
const CONTROL_WORDS: usize = 16;
const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Uint;

/// How a path layer's fragment is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// The exact area in the pixel and in each of its 16 cells, and the mask (48 bytes).
    Exact,
    /// The mask at the 16 order points alone (28 bytes): an approximation, priced apart.
    Approximate,
}

impl Arm {
    fn index(self) -> usize {
        match self {
            Arm::Exact => 0,
            Arm::Approximate => 1,
        }
    }

    /// One fragment record's bytes.
    pub fn record_bytes(self) -> u32 {
        self.record_words() * 4
    }

    fn record_words(self) -> u32 {
        match self {
            Arm::Exact => 12,
            Arm::Approximate => 7,
        }
    }
}

/// What the device a drawer runs on is: its adapter and driver, and what the adapter offers.
#[derive(Clone, Debug)]
pub struct DeviceReport {
    pub adapter: AdapterSummary,
    pub features: wgpu::Features,
    pub limits: wgpu::Limits,
    pub downlevel: wgpu::DownlevelCapabilities,
    /// The limits the device was opened with.
    pub requested: wgpu::Limits,
}

impl fmt::Display for DeviceReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "adapter: {}", self.adapter)?;
        writeln!(f, "features: {:?}", self.features)?;
        writeln!(
            f,
            "downlevel: flags {:?}; shader model {:?}; WebGPU compliant {}",
            self.downlevel.flags,
            self.downlevel.shader_model,
            self.downlevel.is_webgpu_compliant()
        )?;
        writeln!(f, "adapter limits: {:?}", self.limits)?;
        write!(f, "requested limits: {:?}", self.requested)
    }
}

/// What the adapter named `name` lacks of what a drawer needs: the stores its fragment stage
/// makes, the storage its vertex stage reads, and WebGPU's default limits, each named; `None`
/// where it lacks nothing.
pub(crate) fn lacking(
    name: &str,
    flags: wgpu::DownlevelFlags,
    limits: &wgpu::Limits,
) -> Option<String> {
    let mut missing = Vec::new();
    for (flag, label) in [
        (
            wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
            "FRAGMENT_WRITABLE_STORAGE (stores from the fragment stage)",
        ),
        (
            wgpu::DownlevelFlags::VERTEX_STORAGE,
            "VERTEX_STORAGE (storage buffers read in the vertex stage)",
        ),
    ] {
        if !flags.contains(flag) {
            missing.push(label.to_string());
        }
    }
    wgpu::Limits::defaults().check_limits_with_fail_fn(limits, false, |limit, want, have| {
        missing.push(format!(
            "{limit} of WebGPU's defaults ({want}; it allows {have})"
        ));
    });
    (!missing.is_empty()).then(|| {
        format!(
            "the adapter \"{name}\" cannot run the drawer: it lacks {}",
            missing.join(", ")
        )
    })
}

/// The drawer's pipelines on one device: per arm the three producers' list pipelines and the
/// resolve's; and, built the first time a trace is drawn, the resolve's that counts its ranks
/// (`RANK_STEP`), which only a trace draws with.
pub(crate) struct Pipelines {
    lists_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    lists: [[wgpu::RenderPipeline; 3]; 2],
    resolve: [wgpu::RenderPipeline; 2],
    resolve_pipeline_layout: wgpu::PipelineLayout,
    resolve_module: wgpu::ShaderModule,
    counting: [OnceLock<wgpu::RenderPipeline>; 2],
}

fn layout_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    let dynamic = ty == wgpu::BufferBindingType::Uniform;
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: dynamic,
            min_binding_size: if dynamic {
                NonZeroU64::new(PARAM_BYTES)
            } else {
                None
            },
        },
        count: None,
    }
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Pipelines {
        use wgpu::BufferBindingType::{Storage, Uniform};
        use wgpu::ShaderStages as S;
        let ro = Storage { read_only: true };
        let rw = Storage { read_only: false };
        let lists_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("drawer lists"),
            entries: &[
                layout_entry(0, S::VERTEX | S::FRAGMENT, Uniform),
                layout_entry(1, S::VERTEX | S::FRAGMENT, ro),
                layout_entry(2, S::VERTEX, ro),
                layout_entry(3, S::FRAGMENT, ro),
                layout_entry(4, S::FRAGMENT, rw),
                layout_entry(5, S::FRAGMENT, rw),
                layout_entry(6, S::FRAGMENT, rw),
                layout_entry(7, S::FRAGMENT, rw),
            ],
        });
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("drawer resolve"),
            // Params; the list heads, the control words, the work buffer, the leaves or traces;
            // the table's TABLE_CHUNKS chunks.
            entries: &[
                layout_entry(0, S::FRAGMENT, Uniform),
                layout_entry(1, S::FRAGMENT, rw),
                layout_entry(2, S::FRAGMENT, rw),
                layout_entry(3, S::FRAGMENT, rw),
                layout_entry(4, S::FRAGMENT, rw),
                layout_entry(5, S::FRAGMENT, ro),
                layout_entry(6, S::FRAGMENT, ro),
                layout_entry(7, S::FRAGMENT, ro),
                layout_entry(8, S::FRAGMENT, ro),
            ],
        });
        let layout_of = |group: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(group)],
                immediate_size: 0,
            })
        };
        let (lists_pipeline_layout, resolve_pipeline_layout) =
            (layout_of(&lists_layout), layout_of(&resolve_layout));
        let module = |label: &str, source: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let lists_module = module("drawer lists", LISTS);
        let resolve_module = module("drawer resolve", &resolve_source(LOOP_BOUND));
        let lists_of = |exact: f64| {
            let constants = [("EXACT", exact)];
            [
                ("vs_tri", "fs_tri"),
                ("vs_layer", "fs_layer"),
                ("vs_block", "fs_block"),
            ]
            .map(|(vs, fs)| {
                pipeline(
                    device,
                    &lists_pipeline_layout,
                    &lists_module,
                    vs,
                    fs,
                    &constants,
                    wgpu::ColorWrites::empty(),
                )
            })
        };
        let resolve = [Arm::Exact, Arm::Approximate].map(|arm| {
            resolve_pipeline(
                device,
                &resolve_pipeline_layout,
                &resolve_module,
                arm,
                false,
            )
        });
        Pipelines {
            lists: [lists_of(1.0), lists_of(0.0)],
            resolve,
            lists_layout,
            resolve_layout,
            resolve_pipeline_layout,
            resolve_module,
            counting: [OnceLock::new(), OnceLock::new()],
        }
    }

    /// The resolve's pipeline for `arm`: the one that counts its ranks for a trace, built the first
    /// time a trace of that arm is drawn, else the drawer's own.
    fn resolve_for(&self, device: &wgpu::Device, arm: Arm, trace: bool) -> &wgpu::RenderPipeline {
        if !trace {
            return &self.resolve[arm.index()];
        }
        self.counting[arm.index()].get_or_init(|| {
            resolve_pipeline(
                device,
                &self.resolve_pipeline_layout,
                &self.resolve_module,
                arm,
                true,
            )
        })
    }
}

/// The resolve's pipeline for `arm`, counting its ranks (`RANK_STEP` 1) or not (0).
fn resolve_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    arm: Arm,
    count_ranks: bool,
) -> wgpu::RenderPipeline {
    pipeline(
        device,
        layout,
        module,
        "vs_full",
        "fs_resolve",
        &[
            ("STRIDE", f64::from(arm.record_words())),
            ("RANK_STEP", if count_ranks { 1.0 } else { 0.0 }),
        ],
        wgpu::ColorWrites::ALL,
    )
}

/// One render pipeline of the drawer: `vs` and `fs` of `module`, with `constants` set.
fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs: &str,
    fs: &str,
    constants: &[(&str, f64)],
    write_mask: wgpu::ColorWrites,
) -> wgpu::RenderPipeline {
    let options = || wgpu::PipelineCompilationOptions {
        constants,
        zero_initialize_workgroup_memory: true,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs),
            compilation_options: options(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs),
            compilation_options: options(),
            targets: &[Some(wgpu::ColorTargetState {
                format: TARGET,
                blend: None,
                write_mask,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// The drawer's measurement hooks, for its tests and its measurements: not a supported
/// interface.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Tuning {
    /// The fragment pool's records, below what one storage binding holds.
    pub pool_records: Option<u64>,
    /// Each producer's chunk, in bytes, below one storage binding.
    pub chunk_bytes: Option<u64>,
    /// Each of the resolve table's [`TABLE_CHUNKS`] chunks, in bytes, below one storage binding.
    pub table_chunk_bytes: Option<u64>,
    /// Batches packed from the counts divided by this (a test's under-counting build): their
    /// lists then meet the pool, are thrown away and drawn again. 0 or 1: as counted.
    pub undercount: u64,
    /// Each draw's instances and the chunks issued in reverse: the lists arrive in another order.
    pub reverse: bool,
    /// The per-tile count's pass submitted and waited for alone, its read-back then submitted
    /// and waited for apart ([`DrawStats::count_pass`], [`DrawStats::count_readback`]).
    pub split_count: bool,
    /// Storage bindings (bytes; 0 none) at which the frame's batches are packed again from its
    /// counts, as the drawer packs them, without drawing ([`DrawStats::binding_batches`]).
    pub probe_bindings: [u64; 8],
    /// Every pass submitted and waited for alone, and each step of the draw timed apart
    /// ([`DrawStats::passes`]): the work buffer's zeroing (otherwise wgpu's, inside the first pass
    /// that binds it), the count's pass and its read-back, the CPU's packing, each batch's list
    /// pass and resolve, each read-back. Each pass also carries its GPU time where the device
    /// writes timestamps (a bench device's, [`Drawer::open_timed`]).
    pub split_passes: bool,
    /// Under [`Tuning::split_passes`] on a device that writes timestamps, each count and list
    /// pass's draws (one per producer's chunk) in render passes of their own, each between
    /// timestamps of its own (`Drawer::take_draw_times`, bench only): which chunk holds a pass's
    /// time. [`Tuning::chunk_bytes`] cuts a producer into more of them.
    pub split_draws: bool,
}

/// The most draws one pass times apart under [`Tuning::split_draws`] (a timestamp pair each);
/// a pass with more is timed whole.
const MOST_DRAW_STAMPS: u32 = 1024;

/// One step of a draw under [`Tuning::split_passes`]: its wall time (a pass's from its
/// submission to its completion), and its time between the GPU's timestamps at its pass's start
/// and end, where the device writes them.
#[derive(Clone, Debug, PartialEq)]
pub struct PassTime {
    pub name: String,
    pub wall: Duration,
    pub gpu: Option<Duration>,
}

/// What one draw took.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DrawStats {
    /// Fragments listed, in batches kept.
    pub fragments: u64,
    /// Batches kept, and batches thrown away for meeting the pool.
    pub batches: u32,
    pub discarded_batches: u32,
    /// Rounds of batches drawn (one, unless a batch was thrown away).
    pub rounds: u32,
    /// Tiles counted again per pixel, past the pool alone.
    pub split_tiles: u32,
    /// The most fragments one pixel held.
    pub deepest: u32,
    /// Pixels flagged [`UNDECIDED`], and [`COVERAGE`].
    pub undecided: u64,
    pub coverage: u64,
    /// Relations of a pair at an order point the resolve decided in 64 bits, where the 32-bit
    /// tier left them open.
    pub exact_relations: u64,
    pub pool_records: u64,
    pub record_bytes: u32,
    /// Storage buffers the producers' rows took.
    pub chunks: u32,
    /// The resolve's table, in bytes, and the bytes of each of its chunks.
    pub table_bytes: u64,
    pub table_chunk_bytes: u64,
    /// Packing and uploading the tables, and drawing them (counting, listing, resolving, reading
    /// back).
    pub upload: Duration,
    pub draw: Duration,
    /// The per-tile count's pass and its read-back, within `draw`.
    pub counting: Duration,
    /// Under [`Tuning::split_count`], `counting` in three: from its start to the pass's
    /// submission (buffers and bind groups), the pass (submission to completion), and the
    /// read-back of the counts alone (the copy's submission to the mapped words).
    pub count_setup: Option<Duration>,
    pub count_pass: Option<Duration>,
    pub count_readback: Option<Duration>,
    /// Under [`Tuning::probe_bindings`]: per binding, its pool's records and the batches the
    /// frame's counts pack into (whole tiles, a tile past that pool split per pixel); `None`
    /// where the counts this draw read cannot say (a tile past that pool not counted per pixel,
    /// or a pixel past it).
    pub binding_batches: Vec<(u64, u64, Option<u32>)>,
    /// Under [`Tuning::split_passes`], each step in order.
    pub passes: Vec<PassTime>,
    /// A diagnosis's colours, a word a pixel, where its resolve writes them to storage
    /// (`diag::WORKGROUP`, bench only).
    pub diag_out: Option<Vec<u32>>,
}

/// A drawn frame: CE's pixel bytes (premultiplied RGBA, rows top first), each pixel's resolve as
/// the core codes it (`composite::Resolve`), each pixel's flags ([`UNDECIDED`], [`COVERAGE`]).
#[derive(Clone, Debug)]
pub struct Drawn {
    pub rgba: Vec<u8>,
    pub resolves: Vec<u8>,
    pub flags: Vec<u8>,
    pub stats: DrawStats,
}

/// One leaf of a pixel, from the draw that made the pixel ([`Drawer::draw_reported`]): what the
/// core's contributor report (`Stream::contributors`) holds of it that the object map reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReportedLeaf {
    pub x: u32,
    pub y: u32,
    /// The leaf, `(object, part)`: its record's object and its entry's part, an `instances`
    /// record's member reporting its own object.
    pub object: u32,
    pub part: u32,
    /// At one order point at least it covers, no fragment of another leaf in front of it there is
    /// opaque and covers that point whole (`Leaf::shown`).
    pub shown: bool,
    /// A leaf of another object lies above it: later in the pixel's leaves, bottom first.
    pub above: bool,
    /// The pixel is a crossing (`PixelContributors::crossing`): its order points order two of its
    /// leaves both ways, or no one order of its leaves keeps every point's.
    pub crossing: bool,
}

/// A drawn frame and its leaves ([`Drawer::draw_reported`]).
#[derive(Clone, Debug)]
pub struct Reported {
    pub drawn: Drawn,
    /// Every leaf covering an order point of each pixel, pixels in row order, each pixel's
    /// leaves bottom first, as the core lists them.
    pub leaves: Vec<ReportedLeaf>,
}

/// What one pixel's resolve read, for the tests that compare it with the core's
/// `Stream::resolve_trace` ([`Drawer::draw_resolve_traced`]): fragments in the core's input
/// sequence, as its entries are.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct TracedPixel {
    /// The resolve, as [`Drawn::resolves`] codes it, and its flags.
    pub resolve: u8,
    pub flags: u8,
    /// One depth row for every fragment (the core's `Reads::flat`).
    pub flat: bool,
    /// Each fragment's order, sub, colour (premultiplied, the frame's byte order) and the order
    /// points it covers (the core's `Entry`).
    pub entries: Vec<(u32, u32, [u8; 4], u16)>,
    /// Each fragment's depth at each order point and their bound, as the order reads them against
    /// a fragment it shares no plane with (`Reads::depths`, `Reads::err`).
    pub depths: Vec<[f64; 16]>,
    pub err: Vec<f64>,
    /// Each order point's rank of every fragment covering it, front first (`Reads::samples_all`).
    pub samples: Vec<Vec<usize>>,
    /// Each pair `a < b`: the one in front at the pixel (`None`: neither), and whether depth
    /// decided it (`Pixel::pairs`).
    pub pairs: Vec<(usize, usize, Option<usize>, bool)>,
    /// What the pixel's own resolve did in its ranks (`order::ranked`'s port), counted: the
    /// calls; those that found one order; the picks of the pick loop, one a removal; the pairs
    /// its candidates' scans of what was left looked at; the picks through a strong cycle; the
    /// calls that stopped at a strong cycle. The trace's own ranks are not counted. Only a trace
    /// draws with the resolve that counts (`RANK_STEP`): no other draw counts.
    pub rank: RankCounts,
}

/// [`TracedPixel::rank`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankCounts {
    pub calls: u32,
    pub one_order: u32,
    pub picks: u32,
    pub scans: u32,
    pub fallbacks: u32,
    pub cycle_exits: u32,
}

/// One fragment as a pixel's list holds it: for the tests that compare lists with the core's.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct Listed {
    /// 0 a mesh triangle, 1 a path layer, 2 a point's block; its row in the producer's table.
    pub kind: u8,
    pub row: u32,
    pub order: u32,
    pub sub: u32,
    pub colour: [u8; 4],
    pub mask: u16,
    /// A path layer's area and its cells' 8-bit areas, in order-point order (the exact arm).
    pub area: Option<f32>,
    pub cells: Option<[u8; 16]>,
}

/// Whether a batch's attempts on the pool's 32-bit allocation counter stay below 2^32 under the
/// under-counting hook's divisor: at most twice the pool times the divisor, each product checked.
fn attempts_fit(pool_records: u64, undercount: u64) -> bool {
    undercount
        .checked_mul(2)
        .and_then(|u| pool_records.checked_mul(u))
        .is_some_and(|attempts| attempts < 1 << 32)
}

/// What a draw is asked for beside its frame: nothing, every pixel's leaves, or what the resolve
/// read at a window's pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ask {
    Frame,
    Leaves,
    Trace([u32; 4]),
}

/// What [`Drawer::draw_inner`] gives back for each [`Ask`].
struct Out {
    drawn: Drawn,
    lists: Option<BTreeMap<(u32, u32), Vec<Listed>>>,
    leaves: Vec<ReportedLeaf>,
    traced: BTreeMap<(u32, u32), TracedPixel>,
}

/// The traced window's pixels from the resolve's words (`resolve.wgsl`'s `trace`), each pixel
/// [`TRACE_WORDS`]: its count, resolve, flat; per fragment its entry, bound and depths; each
/// order point's rank, 16 bits a fragment; each fragment's rows of the pairwise orders.
fn traced_pixels(words: &[u32], win: [u32; 4]) -> BTreeMap<(u32, u32), TracedPixel> {
    let most = LOOP_BOUND as usize;
    let row = ROW_WORDS as usize;
    let d = |lo: u32, hi: u32| f64::from_bits(u64::from(lo) | u64::from(hi) << 32);
    let mut out = BTreeMap::new();
    for y in win[1]..win[3] {
        for x in win[0]..win[2] {
            let base = (((y - win[1]) * (win[2] - win[0]) + (x - win[0])) * TRACE_WORDS) as usize;
            let t = &words[base..base + TRACE_WORDS as usize];
            let n = t[0] as usize;
            if n == 0 {
                continue;
            }
            let mut entries = Vec::with_capacity(n);
            let mut depths = Vec::with_capacity(n);
            let mut err = Vec::with_capacity(n);
            for i in 0..n {
                let w = 4 + 38 * i;
                entries.push((t[w], t[w + 1], t[w + 2].to_le_bytes(), t[w + 3] as u16));
                err.push(d(t[w + 4], t[w + 5]));
                depths.push(std::array::from_fn(|k| d(t[w + 6 + 2 * k], t[w + 7 + 2 * k])));
            }
            let samples = (0..16)
                .map(|k| {
                    let w = 4 + 38 * most + k * (most / 2);
                    (0..most)
                        .map(|q| (t[w + q / 2] >> (16 * (q % 2))) & 0xffff)
                        .take_while(|&v| v != 0xffff)
                        .map(|v| v as usize)
                        .collect()
                })
                .collect();
            let bit = |table: usize, a: usize, b: usize| {
                let w = 4 + 46 * most + a * 2 * row + table * row + b / 32;
                (t[w] >> (b % 32)) & 1 != 0
            };
            let mut pairs = Vec::new();
            for a in 0..n {
                for b in a + 1..n {
                    let front = if bit(0, a, b) {
                        Some(a)
                    } else if bit(0, b, a) {
                        Some(b)
                    } else {
                        None
                    };
                    pairs.push((a, b, front, bit(1, a, b)));
                }
            }
            out.insert(
                (x, y),
                TracedPixel {
                    resolve: (t[1] & 0xff) as u8,
                    flags: (t[1] >> 8) as u8,
                    flat: t[2] != 0,
                    entries,
                    depths,
                    err,
                    samples,
                    pairs,
                    rank: {
                        let r = &t[t.len() - RANK_WORDS as usize..];
                        RankCounts {
                            calls: r[0],
                            one_order: r[1],
                            picks: r[2],
                            scans: r[3],
                            fallbacks: r[4],
                            cycle_exits: r[5],
                        }
                    },
                },
            );
        }
    }
    out
}

/// A drawer of one frame size on one device.
pub struct Drawer {
    opened: Opened,
    pipes: Arc<Pipelines>,
    grid: Grid,
    arm: Arm,
    tuning: Tuning,
    target: wgpu::Texture,
    view: wgpu::TextureView,
    /// Per pixel its list's head and count, then per pixel its resolve and flags.
    pix: wgpu::Buffer,
    control: wgpu::Buffer,
    empty: wgpu::Buffer,
    /// The resolve replaced for a measurement (`diag`, bench only): its code and argument.
    #[cfg(feature = "bench")]
    diag: Option<(u32, u32)>,
    /// The list passes drawn with a probe's pipelines (`diag::Probe`, bench only), and inside a
    /// scissor rectangle.
    #[cfg(feature = "bench")]
    probe: Option<diag::ProbeState>,
    #[cfg(feature = "bench")]
    scissor: Option<[u32; 4]>,
    /// Each split pass's draws' GPU times under [`Tuning::split_draws`] (bench only).
    #[cfg(feature = "bench")]
    draw_times: std::sync::Mutex<Vec<(String, Vec<(String, Duration)>)>>,
}

/// What a measurement's hook changes in one draw (`diag`, bench only); nothing otherwise.
#[derive(Default)]
struct BenchDraw {
    /// The resolve's pipeline drawn instead of the drawer's own, and the four words it reads in
    /// a frame draw's window.
    resolve: Option<wgpu::RenderPipeline>,
    window: [u32; 4],
    /// A compute resolve dispatched instead, a workgroup a pixel, with its layout; its colours
    /// go to `out`, a word a pixel.
    compute: Option<(wgpu::ComputePipeline, wgpu::BindGroupLayout)>,
}

/// The timestamps one pass writes at its start and end, resolved and read back; under
/// [`Tuning::split_draws`], room for a pair per draw, `used` of them written, each draw's label.
struct Stamps {
    set: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    read: wgpu::Buffer,
    pairs: u32,
    used: std::cell::Cell<u32>,
    labels: std::cell::RefCell<Vec<String>>,
}

/// Little-endian words of `bytes` (a mapped range's copy, of no alignment of its own).
fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The list heads' words for a frame of `width` by `height`: per pixel its list's head and count,
/// then per pixel its resolve and flags, then room for a round's membership as the resolve reads
/// it (`tiles::membership`): a word a tile and, for each tile split to pixels, a word a pixel of
/// it, so room for every tile split.
fn pix_words(width: u32, height: u32) -> u64 {
    let count = Grid::new(width, height).tiles() as u64;
    3 * u64::from(width) * u64::from(height) + count * (1 + u64::from(tiles::TILE * tiles::TILE))
}

fn unsupported(what: impl Into<String>) -> DrawError {
    DrawError::Unsupported(what.into())
}

fn device_error(e: impl fmt::Display) -> DrawError {
    DrawError::Device(e.to_string())
}

impl Drawer {
    /// A drawer of `width` by `height` on a GPU (the ordinary door): fails as a compositor fails
    /// to open, and with [`OpenError::Incapable`] on a device it cannot run on.
    pub fn open(width: u32, height: u32) -> Result<Drawer, OpenError> {
        Drawer::open_on(Door::Ordinary, width, height)
    }

    pub(crate) fn open_on(door: Door, width: u32, height: u32) -> Result<Drawer, OpenError> {
        Drawer::with_device(device::open(door)?, width, height)
    }

    fn with_device(opened: Opened, width: u32, height: u32) -> Result<Drawer, OpenError> {
        if let Some(reason) = lacking(&opened.info.name, opened.downlevel.flags, &opened.limits) {
            return Err(OpenError::Incapable(reason));
        }
        let side = wgpu::Limits::defaults().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > side || height > side {
            return Err(OpenError::InvalidSize(format!(
                "a frame of {width} x {height} does not fit the drawer (1 to {side} a side)"
            )));
        }
        let pix_bytes = pix_words(width, height) * 4;
        if pix_bytes > opened.limits.max_storage_buffer_binding_size {
            return Err(OpenError::InvalidSize(format!(
                "a frame of {width} x {height} needs {pix_bytes} bytes of list heads, resolves and \
                 membership, past one storage binding"
            )));
        }
        let pipes = opened
            .drawer
            .get_or_init(|| Arc::new(Pipelines::new(&opened.device)))
            .clone();
        let device = &opened.device;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("drawer target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let buffer = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(Drawer {
            pix: buffer("drawer heads", pix_bytes),
            control: buffer("drawer control", CONTROL_WORDS as u64 * 4),
            empty: buffer("drawer empty", 16),
            #[cfg(feature = "bench")]
            diag: None,
            #[cfg(feature = "bench")]
            probe: None,
            #[cfg(feature = "bench")]
            scissor: None,
            #[cfg(feature = "bench")]
            draw_times: std::sync::Mutex::new(Vec::new()),
            grid: Grid::new(width, height),
            arm: Arm::Exact,
            tuning: Tuning::default(),
            pipes,
            target,
            view,
            opened,
        })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.grid.width, self.grid.height)
    }

    /// Whether it runs on a software adapter (the testing door's).
    pub fn software(&self) -> bool {
        self.opened.info.device_type == wgpu::DeviceType::Cpu
    }

    /// The device it draws on, as every GPU result records it ([`crate::Pin`]).
    pub fn pin(&self) -> crate::Pin {
        crate::Pin {
            adapter: self.opened.info.name.clone(),
            backend: format!("{:?}", self.opened.info.backend),
            driver: self.opened.info.driver_info.clone(),
            wgpu: crate::WGPU_VERSION.to_string(),
        }
    }

    pub fn report(&self) -> DeviceReport {
        DeviceReport {
            adapter: AdapterSummary::of(&self.opened.info),
            features: self.opened.adapter_features,
            limits: self.opened.adapter_limits.clone(),
            downlevel: self.opened.downlevel.clone(),
            requested: self.opened.limits.clone(),
        }
    }

    pub fn arm(&self) -> Arm {
        self.arm
    }

    pub fn set_arm(&mut self, arm: Arm) {
        self.arm = arm;
    }

    #[doc(hidden)]
    pub fn tune(&mut self, tuning: Tuning) {
        self.tuning = tuning;
    }

    /// The fragment pool's records: what one storage binding holds, or less under [`Tuning`]. The
    /// pool shares its binding (the work buffer) with the resolve's scratch ([`SCRATCH_WORDS`] per
    /// record), its rows ([`ROWS_WORDS`]) and its fragment slots ([`FRAG_WORDS`]), so a record
    /// takes its own bytes and theirs: at the bound of 512 and WebGPU's default binding,
    /// 48 + 2,368 + 64 + 64 = 2,544 bytes a record of the exact arm bound the pool at 52,758
    /// records (2,524 bytes, 53,176, the approximate arm's).
    pub fn pool_records(&self) -> u64 {
        let binding = self.opened.limits.max_storage_buffer_binding_size;
        let most = binding / u64::from(self.work_record_bytes());
        self.tuning.pool_records.map_or(most, |p| p.clamp(1, most))
    }

    /// One pool record's bytes in the work buffer: its own, its scratch's, its rows' and its
    /// fragment slot's.
    fn work_record_bytes(&self) -> u32 {
        self.arm.record_bytes() + (SCRATCH_WORDS + ROWS_WORDS + FRAG_WORDS) * 4
    }

    /// `prepared` drawn: refused as [`Drawer::draw_data`] refuses.
    pub fn draw(&mut self, prepared: &Prepared) -> Result<Drawn, DrawError> {
        self.draw_data(&prepared.export())
    }

    /// `data` drawn. Refused (`render.unsupported`) for a layout version other than the one it
    /// reads, a need it does not know, labels placed, a producer's row past a storage binding, a
    /// resolve table past its [`TABLE_CHUNKS`] storage bindings, a pixel past
    /// the pool or past [`LOOP_BOUND`] fragments, a pixel whose path layer has more than
    /// [`SPAN_MOST`] edges spanning one interval of a row of its cover; [`DrawError::SizeMismatch`]
    /// for a frame of another size.
    pub fn draw_data(&mut self, data: &PreparedData) -> Result<Drawn, DrawError> {
        Ok(self.draw_inner(data, None, Ask::Frame)?.drawn)
    }

    /// `data` drawn as [`Drawer::draw_data`] draws it, and from the same draw every pixel's leaves
    /// as the core's contributor report (`Stream::contributors`) finds them: each resolve lists
    /// them once it has made its pixel's colour, before its batch's fragments are thrown away.
    /// Refused as [`Drawer::draw_data`] refuses, and, by name, where a round's leaves pass the room
    /// read back for them.
    pub fn draw_reported(&mut self, data: &PreparedData) -> Result<Reported, DrawError> {
        let out = self.draw_inner(data, None, Ask::Leaves)?;
        Ok(Reported {
            drawn: out.drawn,
            leaves: out.leaves,
        })
    }

    /// [`Drawer::draw_data`], and what the resolve read at each pixel of `window` (`[x0, y0, x1,
    /// y1]`, at most [`MOST_TRACED`] pixels) that holds a fragment.
    #[doc(hidden)]
    pub fn draw_resolve_traced(
        &mut self,
        data: &PreparedData,
        window: [u32; 4],
    ) -> Result<(Drawn, BTreeMap<(u32, u32), TracedPixel>), DrawError> {
        let (w, h) = self.size();
        let window = [window[0].min(w), window[1].min(h), window[2].min(w), window[3].min(h)];
        let pixels = window[2].saturating_sub(window[0]) * window[3].saturating_sub(window[1]);
        if pixels == 0 || pixels > MOST_TRACED {
            return Err(DrawError::Invalid(format!(
                "a traced window of {pixels} pixels (1 to {MOST_TRACED})"
            )));
        }
        let out = self.draw_inner(data, None, Ask::Trace(window))?;
        Ok((out.drawn, out.traced))
    }

    /// [`Drawer::draw_data`], and the lists of the pixels of `window` (`[x0, y0, x1, y1]`) as the
    /// resolve read them.
    #[doc(hidden)]
    pub fn draw_traced(
        &mut self,
        data: &PreparedData,
        window: [u32; 4],
    ) -> Result<(Drawn, BTreeMap<(u32, u32), Vec<Listed>>), DrawError> {
        let out = self.draw_inner(data, Some(window), Ask::Frame)?;
        Ok((out.drawn, out.lists.unwrap_or_default()))
    }

    fn check(&self, data: &PreparedData) -> Result<(), DrawError> {
        if data.version != PREPARED_VERSION {
            return Err(unsupported(format!(
                "a prepared frame of layout version {}; this drawer reads version {PREPARED_VERSION}",
                data.version
            )));
        }
        if let Some(need) = data.needs.first() {
            return Err(unsupported(format!(
                "the prepared frame needs `{need}`, which this drawer does not draw"
            )));
        }
        let (w, h) = self.size();
        if data.size != [w, h] {
            return Err(DrawError::SizeMismatch(format!(
                "a prepared frame of {} x {} given to a drawer of {w} x {h}",
                data.size[0], data.size[1]
            )));
        }
        if data.background.len() != (w * h * 4) as usize {
            return Err(DrawError::Invalid(format!(
                "a background of {} bytes for a frame of {w} x {h}",
                data.background.len()
            )));
        }
        if data.labels.is_some() {
            return Err(unsupported(
                "the frame has a labels table, which this drawer does not draw yet",
            ));
        }
        Ok(())
    }

    /// A storage buffer of `bytes` for `what`: refused by name past one storage binding.
    fn fits_binding(&self, what: &str, bytes: u64) -> Result<(), DrawError> {
        let binding = self.opened.limits.max_storage_buffer_binding_size;
        if bytes > binding {
            return Err(unsupported(format!(
                "{what} takes {bytes} bytes, past one storage binding's {binding}"
            )));
        }
        Ok(())
    }

    /// A storage buffer of `bytes`, cleared on the device before use.
    fn scratch_buffer(
        &self,
        label: &str,
        what: &str,
        bytes: u64,
    ) -> Result<wgpu::Buffer, DrawError> {
        self.fits_binding(what, bytes)?;
        Ok(self.opened.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    fn storage(&self, label: &str, words: &[u32]) -> Result<wgpu::Buffer, DrawError> {
        self.fits_binding(label, words.len() as u64 * 4)?;
        let mut padded;
        let words = if words.len() < 4 {
            padded = words.to_vec();
            padded.resize(4, 0);
            &padded[..]
        } else {
            words
        };
        Ok(self
            .opened
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            }))
    }

    /// The bytes between params slots: the device's uniform offset alignment.
    fn slot_stride(&self) -> u64 {
        u64::from(self.opened.limits.min_uniform_buffer_offset_alignment).max(PARAM_BYTES)
    }

    /// The most params slots one uniform buffer holds: within the device's largest buffer, each
    /// slot's offset a 32-bit dynamic offset.
    fn most_slots(&self) -> u64 {
        self.opened.limits.max_buffer_size.min(u64::from(u32::MAX)) / self.slot_stride()
    }

    /// Params in slots of the uniform offset alignment, one uniform buffer: refused by name past
    /// [`Drawer::most_slots`].
    fn params(&self, slots: &[[u32; 16]]) -> Result<wgpu::Buffer, DrawError> {
        if slots.len() as u64 > self.most_slots() {
            return Err(unsupported(format!(
                "{} parameter slots, past the {} one uniform buffer holds",
                slots.len(),
                self.most_slots()
            )));
        }
        let stride = self.slot_stride() as usize;
        let mut bytes = vec![0u8; stride * slots.len().max(1)];
        for (k, s) in slots.iter().enumerate() {
            bytes[k * stride..k * stride + 64].copy_from_slice(bytemuck::cast_slice(s));
        }
        Ok(self
            .opened
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("drawer params"),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            }))
    }

    fn slot(&self, k: usize) -> u32 {
        (k as u64 * self.slot_stride()) as u32
    }

    fn lists_group(
        &self,
        params: &wgpu::Buffer,
        chunk: &wgpu::Buffer,
        inst: &wgpu::Buffer,
        member: &wgpu::Buffer,
        counters: &wgpu::Buffer,
        pool: (&wgpu::Buffer, u64),
    ) -> wgpu::BindGroup {
        let uniform = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: params,
            offset: 0,
            size: NonZeroU64::new(PARAM_BYTES),
        });
        let entries = [
            uniform,
            chunk.as_entire_binding(),
            inst.as_entire_binding(),
            member.as_entire_binding(),
            counters.as_entire_binding(),
            self.pix.as_entire_binding(),
            // The pool: the work buffer's first region.
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: pool.0,
                offset: 0,
                size: NonZeroU64::new(pool.1.max(16)),
            }),
            self.control.as_entire_binding(),
        ];
        let mut entries: Vec<wgpu::BindGroupEntry> = entries
            .into_iter()
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource,
            })
            .collect();
        let (layout, counters) = self.lists_binding();
        if let Some(buffer) = counters {
            entries.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: buffer.as_entire_binding(),
            });
        }
        self.opened
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("drawer lists"),
                layout,
                entries: &entries,
            })
    }

    fn pass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        stamps: Option<&Stamps>,
    ) -> wgpu::RenderPass<'e> {
        self.pass_at(encoder, stamps, 0)
    }

    /// A pass writing `stamps`' pair `pair` at its start and end.
    fn pass_at<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        stamps: Option<&Stamps>,
        pair: u32,
    ) -> wgpu::RenderPass<'e> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: stamps.map(|s| wgpu::RenderPassTimestampWrites {
                query_set: &s.set,
                beginning_of_pass_write_index: Some(2 * pair),
                end_of_pass_write_index: Some(2 * pair + 1),
            }),
            multiview_mask: None,
        })
    }

    /// The timestamps a pass of a split draw writes, where the device writes them.
    fn stamps(&self) -> Option<Stamps> {
        let device = &self.opened.device;
        if !(self.tuning.split_passes && device.features().contains(wgpu::Features::TIMESTAMP_QUERY)) {
            return None;
        }
        let pairs = if self.tuning.split_draws {
            MOST_DRAW_STAMPS
        } else {
            1
        };
        let buffer = |label: &str, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16 * u64::from(pairs),
                usage,
                mapped_at_creation: false,
            })
        };
        Some(Stamps {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("drawer pass stamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * pairs,
            }),
            resolved: buffer(
                "drawer pass stamps resolved",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            read: buffer(
                "drawer pass stamps read",
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            pairs,
            used: std::cell::Cell::new(0),
            labels: std::cell::RefCell::new(Vec::new()),
        })
    }

    /// `encoder` submitted and waited for alone, as step `name`: its wall time from submission to
    /// completion, and with `stamps` (written by its pass) the time between them.
    fn timed(
        &self,
        name: String,
        mut encoder: wgpu::CommandEncoder,
        stamps: Option<&Stamps>,
    ) -> Result<PassTime, DrawError> {
        // Each draw's pair where its pass's draws were stamped apart, else the pass's one.
        let pairs = stamps.map_or(1, |s| s.used.get().max(1));
        if let Some(s) = stamps {
            encoder.resolve_query_set(&s.set, 0..2 * pairs, &s.resolved, 0);
            encoder.copy_buffer_to_buffer(&s.resolved, 0, &s.read, 0, 16 * u64::from(pairs));
        }
        let t = Instant::now();
        let index = self.opened.queue.submit(Some(encoder.finish()));
        self.opened
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index.clone()),
                timeout: None,
            })
            .map_err(device_error)?;
        let wall = t.elapsed();
        let mut draws = Vec::new();
        let gpu = match stamps {
            Some(s) => {
                let bytes = self.map(&s.read, index)?;
                let at = |k: usize| {
                    u64::from_le_bytes(bytes[8 * k..8 * k + 8].try_into().expect("8 bytes"))
                };
                let period = f64::from(self.opened.queue.get_timestamp_period());
                let span = |a: usize, b: usize| {
                    Duration::from_secs_f64(at(b).saturating_sub(at(a)) as f64 * period * 1e-9)
                };
                if s.used.get() > 0 {
                    for (j, label) in s.labels.borrow().iter().enumerate() {
                        draws.push((label.clone(), span(2 * j, 2 * j + 1)));
                    }
                }
                Some(span(0, 2 * pairs as usize - 1))
            }
            None => None,
        };
        self.after_pass(&name, draws)?;
        Ok(PassTime { name, wall, gpu })
    }

    /// One pass drawing each chunk's instances `(kind, group, slot, count)`.
    fn lists_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        draws: &[(Kind, &wgpu::BindGroup, usize, u32)],
        stamps: Option<&Stamps>,
    ) {
        let order: Vec<usize> = if self.tuning.reverse {
            (0..draws.len()).rev().collect()
        } else {
            (0..draws.len()).collect()
        };
        let issued: Vec<usize> = order.into_iter().filter(|&i| draws[i].3 > 0).collect();
        if let Some(s) = stamps
            && self.tuning.split_draws
            && !issued.is_empty()
            && issued.len() <= s.pairs as usize
        {
            // Each draw in a pass of its own, between its own pair of timestamps.
            let mut labels = Vec::new();
            for (j, &i) in issued.iter().enumerate() {
                let (kind, group, slot, count) = draws[i];
                let mut pass = self.pass_at(encoder, stamps, j as u32);
                self.scissor_pass(&mut pass);
                pass.set_pipeline(self.lists_pipeline(kind as usize));
                pass.set_bind_group(0, group, &[self.slot(slot)]);
                pass.draw(0..6, 0..count);
                labels.push(format!("chunk {i} ({kind:?}): {count} instances"));
            }
            s.used.set(issued.len() as u32);
            *s.labels.borrow_mut() = labels;
            return;
        }
        let mut pass = self.pass(encoder, stamps);
        self.scissor_pass(&mut pass);
        for i in issued {
            let (kind, group, slot, count) = draws[i];
            pass.set_pipeline(self.lists_pipeline(kind as usize));
            pass.set_bind_group(0, group, &[self.slot(slot)]);
            pass.draw(0..6, 0..count);
        }
    }

    /// The list passes' layout and pipelines, as drawn without a measurement (`diag` draws
    /// counted ones under the bench feature).
    #[cfg(not(feature = "bench"))]
    fn lists_binding(&self) -> (&wgpu::BindGroupLayout, Option<&wgpu::Buffer>) {
        (&self.pipes.lists_layout, None)
    }

    #[cfg(not(feature = "bench"))]
    fn lists_pipeline(&self, kind: usize) -> &wgpu::RenderPipeline {
        &self.pipes.lists[self.arm.index()][kind]
    }

    #[cfg(not(feature = "bench"))]
    fn scissor_pass(&self, _pass: &mut wgpu::RenderPass<'_>) {}

    #[cfg(not(feature = "bench"))]
    fn after_pass(&self, _name: &str, _draws: Vec<(String, Duration)>) -> Result<(), DrawError> {
        Ok(())
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.opened
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
    }

    /// Submits `encoder` with copies of `(buffer, offset, bytes)` appended, waits, and returns
    /// their words.
    fn read(
        &self,
        mut encoder: wgpu::CommandEncoder,
        sources: &[(&wgpu::Buffer, u64, u64)],
    ) -> Result<Vec<Vec<u32>>, DrawError> {
        let total: u64 = sources.iter().map(|s| s.2).sum();
        let staging = self.opened.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("drawer read-back"),
            size: total.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut at = 0;
        for &(buffer, offset, bytes) in sources {
            if bytes > 0 {
                encoder.copy_buffer_to_buffer(buffer, offset, &staging, at, bytes);
            }
            at += bytes;
        }
        let submission = self.opened.queue.submit(Some(encoder.finish()));
        let words = words_of(&self.map(&staging, submission)?);
        let mut out = Vec::new();
        let mut at = 0;
        for s in sources {
            let n = (s.2 / 4) as usize;
            out.push(words[at..at + n].to_vec());
            at += n;
        }
        Ok(out)
    }

    fn map(
        &self,
        buffer: &wgpu::Buffer,
        submission: wgpu::SubmissionIndex,
    ) -> Result<Vec<u8>, DrawError> {
        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.opened
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(device_error)?;
        receiver
            .recv()
            .map_err(device_error)?
            .map_err(device_error)?;
        let bytes = slice.get_mapped_range().map_err(device_error)?.to_vec();
        buffer.unmap();
        Ok(bytes)
    }

    /// The frame's error, if a pass reported one: a refusal naming the pixel and its count.
    fn refusal(&self, control: &[u32], data: &PreparedData) -> Result<(), DrawError> {
        let w = self.grid.width;
        let (x, y) = (control[3] % w, control[3] / w);
        match control[2] {
            0 => Ok(()),
            ERROR_BOUND => Err(unsupported(format!(
                "pixel ({x}, {y}) holds {} fragments, past the {LOOP_BOUND} one pixel's resolve holds \
                 ({} pixels of its round past it; the deepest holds {})",
                control[4], control[12], control[8]
            ))),
            ERROR_EDGES => {
                let layer = control[5] as usize;
                let order = data.layers.get(layer).map_or(0, |l| l.order);
                Err(unsupported(format!(
                    "pixel ({x}, {y}): {} edges of path layer {layer} (order {order}) span one interval \
                     of a row its coverage is summed over, past the {SPAN_MOST} the exact coverage sorts",
                    control[4]
                )))
            }
            ERROR_LEAVES => Err(unsupported(format!(
                "pixel ({x}, {y}): its {} leaves pass the room read back for its round's leaves",
                control[4]
            ))),
            ERROR_SLOTS => Err(DrawError::Device(format!(
                "pixel ({x}, {y}): its {} fragments pass the resolve's slots left in its batch, \
                 which hold one a pool record",
                control[4]
            ))),
            code => Err(DrawError::Device(format!("a pass reported error {code}"))),
        }
    }

    fn draw_inner(
        &mut self,
        data: &PreparedData,
        window: Option<[u32; 4]>,
        ask: Ask,
    ) -> Result<Out, DrawError> {
        // A trace draws with the resolve that counts its ranks, built here the first time, before
        // the draw's own clock starts.
        let pipes = Arc::clone(&self.pipes);
        let resolve_pipeline =
            pipes.resolve_for(&self.opened.device, self.arm, matches!(ask, Ask::Trace(_)));
        // A measurement's resolve (bench only), built here the first time, before the clock.
        #[cfg(feature = "bench")]
        let bench = self.bench_draw(ask)?;
        #[cfg(not(feature = "bench"))]
        let bench = BenchDraw::default();
        let resolve_pipeline = bench.resolve.as_ref().unwrap_or(resolve_pipeline);
        let split = self.tuning.split_passes;
        let mut passes: Vec<PassTime> = Vec::new();
        let start = Instant::now();
        self.check(data)?;
        let device = &self.opened.device;
        let grid = self.grid;
        let (w, h) = self.size();
        let binding = self.opened.limits.max_storage_buffer_binding_size;
        let chunk_bytes = self.tuning.chunk_bytes.unwrap_or(binding).min(binding);
        // The resolve's table in TABLE_CHUNKS chunks of `table_chunk` words, its words indexed by
        // 32 bits.
        let table_chunk = (self.tuning.table_chunk_bytes.unwrap_or(binding).min(binding) / 4)
            .clamp(1, u64::from(u32::MAX) / u64::from(TABLE_CHUNKS));
        let tables: Tables = upload::pack(
            data,
            (chunk_bytes / 4) as usize,
            (table_chunk * u64::from(TABLE_CHUNKS)) as usize,
        )
        .map_err(unsupported)?;
        let chunks: Vec<wgpu::Buffer> = tables
            .chunks
            .iter()
            .map(|c| self.storage("drawer chunk", &c.words))
            .collect::<Result<_, _>>()?;
        let table_parts: Vec<wgpu::Buffer> = tables
            .resolve
            .chunks(table_chunk as usize)
            .map(|part| self.storage("drawer resolve table", part))
            .collect::<Result<_, _>>()?;
        // A chunk past the table's end is bound to a buffer of its own: `self.empty` may be bound
        // writable beside it.
        let spare = self.storage("drawer resolve table spare", &[])?;
        let table: Vec<&wgpu::Buffer> = (0..TABLE_CHUNKS as usize)
            .map(|k| table_parts.get(k).unwrap_or(&spare))
            .collect();
        self.opened.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data.background,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let pool_records = self.pool_records();
        let stride = self.arm.record_words();
        // The work buffer: the pool (bound alone to the list pass), then the resolve's scratch,
        // its rows and its fragment slots, each a region of `pool_records` records.
        let pool_bytes = pool_records * u64::from(stride) * 4;
        let scratch_at = pool_records * u64::from(stride);
        let rows_at = scratch_at + pool_records * u64::from(SCRATCH_WORDS);
        let frag_at = rows_at + pool_records * u64::from(ROWS_WORDS);
        let work = self.scratch_buffer(
            "drawer work",
            "the pool with the resolve's scratch, rows and fragment slots",
            pool_records * u64::from(self.work_record_bytes()),
        )?;
        let pool = (&work, pool_bytes);
        let pixels = u64::from(w) * u64::from(h);
        // A traced window's pixels, written once by the batch that holds each, read at the end.
        let trace_out = match ask {
            Ask::Trace(win) => {
                let n = u64::from((win[2] - win[0]) * (win[3] - win[1]));
                Some(self.scratch_buffer(
                    "drawer resolve trace",
                    "the traced window",
                    n * u64::from(TRACE_WORDS) * 4,
                )?)
            }
            _ => None,
        };
        let (mode, win) = match ask {
            Ask::Frame => (MODE_FRAME, [0; 4]),
            Ask::Leaves => (MODE_LEAVES, [0; 4]),
            Ask::Trace(win) => (MODE_TRACE, win),
        };
        let mut reported = Vec::new();
        let uploaded = start.elapsed();
        if split {
            passes.push(PassTime {
                name: "upload (CPU: the tables packed, buffers made and written)".into(),
                wall: uploaded,
                gpu: None,
            });
            let mut encoder = self.encoder();
            encoder.clear_buffer(&work, 0, None);
            passes.push(self.timed("work buffer zeroed".into(), encoder, None)?);
        }
        let tiles = grid.tiles();
        let undercount = self.tuning.undercount.max(1);
        // A batch's attempts on the pool's allocation counter (one 32-bit word) are at most its
        // regions' counts, which the batches keep within the pool, below 2^32; under the
        // under-counting hook, at most twice the pool times the divisor (each count rounds down to
        // at least one).
        if !attempts_fit(pool_records, undercount) {
            return Err(unsupported(format!(
                "an under-count of {undercount} over a pool of {pool_records} records could pass \
                 the allocation counter's 32 bits"
            )));
        }
        let counted = |n: u64| -> u64 { if n == 0 { 0 } else { (n / undercount).max(1) } };
        let base = |mode: u32,
                    batch: u32,
                    inst_base: u32,
                    chunk: &Chunk,
                    recount_tiles: u32|
         -> [u32; 16] {
            let mut p = [0u32; 16];
            p[..10].copy_from_slice(&[
                w,
                h,
                grid.tiles_x,
                mode,
                batch,
                pool_records as u32,
                inst_base,
                chunk.first,
                0,
                recount_tiles,
            ]);
            p
        };
        // Every instance of each chunk, for the counting passes.
        let every: Vec<Vec<u32>> = tables
            .chunks
            .iter()
            .map(|c| tiles::instances(&grid, c, None, 1, self.tuning.reverse).remove(0))
            .collect();
        let every_buffers: Vec<wgpu::Buffer> = every
            .iter()
            .map(|i| self.storage("drawer instances", i))
            .collect::<Result<_, _>>()?;
        let instances_of = |c: &Chunk, list: &[u32]| -> u32 {
            (list.len() / if c.kind == Kind::Layers { 2 } else { 1 }) as u32
        };
        // A counter is 64 bits in two words, low first (`lists.wgsl`'s `count`): no number of
        // fragments wraps to an empty tile or pixel.
        let count64 = |words: &[u32]| -> Vec<u64> {
            words
                .chunks_exact(2)
                .map(|p| u64::from(p[0]) | u64::from(p[1]) << 32)
                .collect()
        };

        // Counted per tile.
        let counting = Instant::now();
        let counters =
            self.scratch_buffer("drawer counters", "the per-tile counts", tiles as u64 * 8)?;
        let mut encoder = self.encoder();
        encoder.clear_buffer(&self.control, 0, None);
        encoder.clear_buffer(&self.pix, pixels * 8, Some(pixels * 4));
        encoder.clear_buffer(&counters, 0, None);
        if let Some(t) = &trace_out {
            encoder.clear_buffer(t, 0, None);
        }
        let params = self.params(
            &tables
                .chunks
                .iter()
                .map(|c| base(MODE_COUNT_TILES, 0, 0, c, tiles as u32))
                .collect::<Vec<_>>(),
        )?;
        let groups: Vec<wgpu::BindGroup> = tables
            .chunks
            .iter()
            .enumerate()
            .map(|(k, _)| {
                self.lists_group(
                    &params,
                    &chunks[k],
                    &every_buffers[k],
                    &self.empty,
                    &counters,
                    pool,
                )
            })
            .collect();
        let draws: Vec<(Kind, &wgpu::BindGroup, usize, u32)> = tables
            .chunks
            .iter()
            .enumerate()
            .map(|(k, c)| (c.kind, &groups[k], k, instances_of(c, &every[k][..])))
            .collect();
        let count_stamps = self.stamps();
        self.lists_pass(&mut encoder, &draws, count_stamps.as_ref());
        let sources = [
            (&counters, 0, tiles as u64 * 8),
            (&self.control, 0, CONTROL_WORDS as u64 * 4),
        ];
        let (read, count_setup, count_pass, count_readback) = if split {
            let setup = counting.elapsed();
            passes.push(PassTime {
                name: "count set-up (CPU: buffers, params, bind groups)".into(),
                wall: setup,
                gpu: None,
            });
            let pass = self.timed("count pass".into(), encoder, count_stamps.as_ref())?;
            let pass_wall = pass.wall;
            passes.push(pass);
            let t = Instant::now();
            let read = self.read(self.encoder(), &sources)?;
            let readback = t.elapsed();
            passes.push(PassTime {
                name: "count read-back (copy, map, the CPU's wait)".into(),
                wall: readback,
                gpu: None,
            });
            (read, Some(setup), Some(pass_wall), Some(readback))
        } else if self.tuning.split_count {
            let setup = counting.elapsed();
            let submitted = Instant::now();
            let index = self.opened.queue.submit(Some(encoder.finish()));
            self.opened
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: None,
                })
                .map_err(device_error)?;
            let pass = submitted.elapsed();
            let t = Instant::now();
            let read = self.read(self.encoder(), &sources)?;
            (read, Some(setup), Some(pass), Some(t.elapsed()))
        } else {
            (self.read(encoder, &sources)?, None, None, None)
        };
        self.refusal(&read[1], data)?;
        let tile_counts: Vec<u64> = count64(&read[0]).into_iter().map(counted).collect();
        let counted_in = counting.elapsed();
        let packing = Instant::now();

        // Tiles past the pool alone, counted again per pixel and cut.
        let over: Vec<usize> = (0..tiles)
            .filter(|&t| tile_counts[t] > pool_records)
            .collect();
        let mut cut: BTreeMap<usize, Vec<(Region, u64)>> = BTreeMap::new();
        let probing = self.tuning.probe_bindings.iter().any(|&b| b > 0);
        let mut per_pixel: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
        if !over.is_empty() {
            let mut recount = vec![0u32; tiles];
            for (k, &t) in over.iter().enumerate() {
                recount[t] = k as u32 + 1;
            }
            let member = self.storage("drawer recount", &recount)?;
            let words = tiles as u64 + over.len() as u64 * 4096;
            let counters = self.scratch_buffer(
                "drawer pixel counters",
                &format!("the per-pixel counts of {} tiles past the pool", over.len()),
                words * 8,
            )?;
            let mut encoder = self.encoder();
            encoder.clear_buffer(&counters, 0, None);
            let params = self.params(
                &tables
                    .chunks
                    .iter()
                    .map(|c| base(MODE_COUNT_PIXELS, 0, 0, c, tiles as u32))
                    .collect::<Vec<_>>(),
            )?;
            let groups: Vec<wgpu::BindGroup> = (0..tables.chunks.len())
                .map(|k| {
                    self.lists_group(
                        &params,
                        &chunks[k],
                        &every_buffers[k],
                        &member,
                        &counters,
                        pool,
                    )
                })
                .collect();
            let draws: Vec<(Kind, &wgpu::BindGroup, usize, u32)> = tables
                .chunks
                .iter()
                .enumerate()
                .map(|(k, c)| (c.kind, &groups[k], k, instances_of(c, &every[k][..])))
                .collect();
            self.lists_pass(&mut encoder, &draws, None);
            let read = self.read(
                encoder,
                &[(&counters, tiles as u64 * 8, over.len() as u64 * 4096 * 8)],
            )?;
            let pixel_counts = count64(&read[0]);
            for (k, &t) in over.iter().enumerate() {
                let counts: Vec<u64> = pixel_counts[k * 4096..(k + 1) * 4096]
                    .iter()
                    .map(|&n| counted(n))
                    .collect();
                if probing {
                    per_pixel.insert(t, counts.clone());
                }
                let parts = tiles::split(&grid, grid.tile(t), &counts, pool_records).map_err(|(x, y, n)| {
                    unsupported(format!(
                        "pixel ({x}, {y}) holds {n} fragments, past the {pool_records} the fragment pool holds"
                    ))
                })?;
                cut.insert(t, parts);
            }
        }
        let mut regions = Vec::new();
        for t in 0..tiles {
            match cut.remove(&t) {
                Some(parts) => regions.extend(parts),
                None if tile_counts[t] > 0 => regions.push((grid.tile(t), tile_counts[t])),
                None => {}
            }
        }

        // The batches other bindings would give, packed from the same counts.
        let mut binding_batches = Vec::new();
        for binding in self.tuning.probe_bindings.into_iter().filter(|&b| b > 0) {
            let pool_b = binding / u64::from(self.work_record_bytes());
            let mut regions_b = Vec::new();
            let mut known = pool_b > 0;
            for (t, &n) in tile_counts.iter().enumerate() {
                if !known {
                    break;
                }
                if n == 0 {
                    continue;
                }
                if n <= pool_b {
                    regions_b.push((grid.tile(t), n));
                } else if let Some(Ok(parts)) =
                    per_pixel.get(&t).map(|c| tiles::split(&grid, grid.tile(t), c, pool_b))
                {
                    regions_b.extend(parts);
                } else {
                    known = false;
                }
            }
            binding_batches.push((
                binding,
                pool_b,
                known.then(|| tiles::batches(&regions_b, pool_b).len() as u32),
            ));
        }

        // Rounds of batches: as many of the batches left as one round's buffers fit
        // ([`Drawer::round`]), the batches a round throws away drawn again in a later one.
        let mut stats = DrawStats {
            split_tiles: over.len() as u32,
            counting: counted_in,
            count_setup,
            count_pass,
            count_readback,
            binding_batches,
            pool_records,
            diag_out: None,
            record_bytes: self.arm.record_bytes(),
            chunks: tables.chunks.len() as u32,
            table_bytes: tables.resolve.len() as u64 * 4,
            table_chunk_bytes: table_chunk * 4,
            ..DrawStats::default()
        };
        let mut lists = window.map(|_| BTreeMap::new());
        let resolve_slot = |b: u32| -> [u32; 16] {
            [
                w,
                h,
                grid.tiles_x,
                b,
                mode,
                0,
                win[0],
                win[1],
                win[2],
                win[3],
                table_chunk as u32,
                scratch_at as u32,
                rows_at as u32,
                (3 * pixels) as u32,
                frag_at as u32,
                pool_records as u32,
            ]
        };
        let mut left = std::collections::VecDeque::from(tiles::batches(&regions, pool_records));
        if split {
            passes.push(PassTime {
                name: "tiles and batches packed (CPU: the counts read, regions, batches)".into(),
                wall: packing.elapsed(),
                gpu: None,
            });
        }
        // A compute resolve's colours (bench only), a word a pixel.
        let diag_out = match &bench.compute {
            Some(_) => Some(self.scratch_buffer(
                "drawer diag colours",
                "a diagnosis's colours",
                pixels * 4,
            )?),
            None => None,
        };
        while !left.is_empty() {
            stats.rounds += 1;
            let round_started = Instant::now();
            let (take, m, per_chunk) =
                self.round(&tables, left.make_contiguous(), ask == Ask::Leaves)?;
            let pending: Vec<Vec<Region>> = left.drain(..take).collect();
            let member = self.storage("drawer member", &m.words)?;
            // The resolve reads the membership from the list heads' room for it (`pix_words`).
            self.opened
                .queue
                .write_buffer(&self.pix, 3 * pixels * 4, bytemuck::cast_slice(&m.words));
            let n = tables.chunks.len();
            let mut slots = Vec::with_capacity(pending.len() * (n + 1));
            let mut inst_buffers = Vec::with_capacity(n);
            let mut counts = vec![vec![0u32; n]; pending.len()];
            for (k, c) in tables.chunks.iter().enumerate() {
                let mut words = Vec::new();
                for (b, list) in per_chunk[k].iter().enumerate() {
                    counts[b][k] = instances_of(c, &list[..]);
                    words.extend_from_slice(list);
                }
                inst_buffers.push(self.storage("drawer instances", &words)?);
            }
            for b in 0..pending.len() {
                for (k, c) in tables.chunks.iter().enumerate() {
                    let inst_base: usize = per_chunk[k][..b].iter().map(Vec::len).sum();
                    slots.push(base(MODE_LIST, b as u32, inst_base as u32, c, tiles as u32));
                }
                slots.push(resolve_slot(b as u32));
            }
            // The leaves this round's batches may list: at most one a fragment, its batches'
            // fragments at most the pool each.
            let leaves_out = (ask == Ask::Leaves)
                .then(|| {
                    self.scratch_buffer(
                        "drawer leaves",
                        "a round's leaves",
                        pending.len() as u64 * pool_records * u64::from(LEAF_WORDS) * 4,
                    )
                })
                .transpose()?;
            let out_buffer = leaves_out
                .as_ref()
                .or(trace_out.as_ref())
                .or(diag_out.as_ref())
                .unwrap_or(&self.empty);
            let out_words = (out_buffer.size() / 4) as u32;
            for slot in slots.iter_mut().skip(n).step_by(n + 1) {
                slot[5] = out_words;
                if ask == Ask::Frame && (bench.resolve.is_some() || bench.compute.is_some()) {
                    slot[6..10].copy_from_slice(&bench.window);
                }
            }
            let params = self.params(&slots)?;
            let groups: Vec<wgpu::BindGroup> = (0..n)
                .map(|k| {
                    self.lists_group(
                        &params,
                        &chunks[k],
                        &inst_buffers[k],
                        &member,
                        &self.empty,
                        pool,
                    )
                })
                .collect();
            let resolve_group = self.resolve_group(&params, &work, &table, out_buffer);
            let compute_group = bench.compute.as_ref().map(|(_, layout)| {
                self.group_on(layout, &params, &work, &table, out_buffer)
            });
            let batch_stats = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("drawer batch stats"),
                size: pending.len() as u64 * 8,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if split {
                passes.push(PassTime {
                    name: format!(
                        "round {} set-up (CPU: membership, instances, params, bind groups)",
                        stats.rounds
                    ),
                    wall: round_started.elapsed(),
                    gpu: None,
                });
            }
            let mut encoder = self.encoder();
            encoder.clear_buffer(&self.pix, 0, Some(pixels * 8));
            encoder.clear_buffer(&self.control, 36, Some(4));
            for b in 0..pending.len() {
                encoder.clear_buffer(&self.control, 0, Some(8));
                // The resolve's slots are counted out afresh for each batch (`control[13]`).
                encoder.clear_buffer(&self.control, 52, Some(4));
                let draws: Vec<(Kind, &wgpu::BindGroup, usize, u32)> = tables
                    .chunks
                    .iter()
                    .enumerate()
                    .map(|(k, c)| (c.kind, &groups[k], b * (n + 1) + k, counts[b][k]))
                    .collect();
                let list_stamps = self.stamps();
                self.lists_pass(&mut encoder, &draws, list_stamps.as_ref());
                encoder.copy_buffer_to_buffer(
                    &self.control,
                    0,
                    &batch_stats,
                    b as u64 * 8,
                    Some(8),
                );
                if split {
                    let done = std::mem::replace(&mut encoder, self.encoder());
                    passes.push(self.timed(
                        format!("round {} batch {b}: list pass", stats.rounds),
                        done,
                        list_stamps.as_ref(),
                    )?);
                }
                if let (Some(window), Some(lists)) = (window, lists.as_mut()) {
                    let done = std::mem::replace(&mut encoder, self.encoder());
                    self.trace(done, data, &m, b as u32, &work, window, lists)?;
                }
                let resolve_stamps = self.stamps();
                let slot = self.slot(b * (n + 1) + n);
                if let (Some((compute, _)), Some(group)) = (&bench.compute, &compute_group) {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("drawer diag resolve"),
                        timestamp_writes: resolve_stamps.as_ref().map(|s| {
                            wgpu::ComputePassTimestampWrites {
                                query_set: &s.set,
                                beginning_of_pass_write_index: Some(0),
                                end_of_pass_write_index: Some(1),
                            }
                        }),
                    });
                    pass.set_pipeline(compute);
                    pass.set_bind_group(0, group, &[slot]);
                    pass.dispatch_workgroups(w, h, 1);
                } else {
                    let mut pass = self.pass(&mut encoder, resolve_stamps.as_ref());
                    pass.set_pipeline(resolve_pipeline);
                    pass.set_bind_group(0, &resolve_group, &[slot]);
                    pass.draw(0..3, 0..1);
                }
                if split {
                    let done = std::mem::replace(&mut encoder, self.encoder());
                    passes.push(self.timed(
                        format!("round {} batch {b}: resolve", stats.rounds),
                        done,
                        resolve_stamps.as_ref(),
                    )?);
                }
            }
            let t = Instant::now();
            let read = self.read(
                encoder,
                &[
                    (&batch_stats, 0, pending.len() as u64 * 8),
                    (&self.control, 0, CONTROL_WORDS as u64 * 4),
                ],
            )?;
            if split {
                passes.push(PassTime {
                    name: format!("round {}: batch counts read back", stats.rounds),
                    wall: t.elapsed(),
                    gpu: None,
                });
            }
            self.refusal(&read[1], data)?;
            stats.deepest = stats.deepest.max(read[1][8]);
            stats.undecided = u64::from(read[1][6]);
            stats.coverage = u64::from(read[1][7]);
            stats.exact_relations = u64::from(read[1][10]) | u64::from(read[1][11]) << 32;
            if let Some(out) = &leaves_out {
                let count = u64::from(read[1][9]);
                let t = Instant::now();
                let words = &self.read(self.encoder(), &[(out, 0, count * u64::from(LEAF_WORDS) * 4)])?[0];
                if split {
                    passes.push(PassTime {
                        name: format!("round {}: leaves read back", stats.rounds),
                        wall: t.elapsed(),
                        gpu: None,
                    });
                }
                for leaf in words.chunks_exact(LEAF_WORDS as usize) {
                    let flags = leaf[3];
                    reported.push((
                        leaf[0],
                        flags >> 8,
                        ReportedLeaf {
                            x: leaf[0] % w,
                            y: leaf[0] / w,
                            object: leaf[1],
                            part: leaf[2],
                            shown: flags & 1 != 0,
                            above: flags & 2 != 0,
                            crossing: flags & 4 != 0,
                        },
                    ));
                }
            }
            for (b, batch) in pending.iter().enumerate() {
                let (allocated, overflow) = (read[0][2 * b], read[0][2 * b + 1]);
                if overflow == 0 {
                    stats.batches += 1;
                    stats.fragments += u64::from(allocated);
                    continue;
                }
                stats.discarded_batches += 1;
                if let [r] = batch[..]
                    && r.size == 1
                {
                    return Err(unsupported(format!(
                        "pixel ({}, {}) holds {allocated} fragments, past the {pool_records} the fragment pool holds",
                        r.x, r.y
                    )));
                }
                left.extend(tiles::redo(&grid, batch));
            }
        }
        let t = Instant::now();
        let (rgba, classes) = self.read_frame()?;
        if split {
            passes.push(PassTime {
                name: "frame read back (copy, map, the CPU's wait)".into(),
                wall: t.elapsed(),
                gpu: None,
            });
        }
        stats.upload = uploaded;
        stats.draw = start.elapsed() - uploaded;
        if let Some(out) = &diag_out {
            stats.diag_out = Some(self.read(self.encoder(), &[(out, 0, pixels * 4)])?.remove(0));
        }
        stats.passes = passes;
        reported.sort_by_key(|&(p, place, _)| (p, place));
        let traced = match (ask, &trace_out) {
            (Ask::Trace(win), Some(t)) => {
                let words = &self.read(self.encoder(), &[(t, 0, t.size())])?[0];
                traced_pixels(words, win)
            }
            _ => BTreeMap::new(),
        };
        Ok(Out {
            drawn: Drawn {
                rgba,
                resolves: classes.iter().map(|c| (c & 0xff) as u8).collect(),
                flags: classes.iter().map(|c| (c >> 8) as u8).collect(),
                stats,
            },
            lists,
            leaves: reported.into_iter().map(|(_, _, l)| l).collect(),
            traced,
        })
    }

    /// How many of the batches `left` one round draws, with their membership and each chunk's
    /// instances: all of them, halved until the round's params fit one uniform buffer, its
    /// membership and each chunk's instances one storage binding, and with `leaves` the room for
    /// their leaves (one a fragment, a pool of fragments a batch) one storage binding. Refused by name where one batch
    /// alone does not fit.
    #[allow(clippy::type_complexity)]
    fn round(
        &self,
        tables: &Tables,
        left: &[Vec<Region>],
        leaves: bool,
    ) -> Result<(usize, Membership, Vec<Vec<Vec<u32>>>), DrawError> {
        let binding = self.opened.limits.max_storage_buffer_binding_size;
        let n = tables.chunks.len() as u64;
        let mut take = left.len();
        let leaf_room = self.pool_records() * u64::from(LEAF_WORDS) * 4;
        loop {
            let reason = if leaves && take as u64 * leaf_room > binding {
                format!(
                    "its leaves' room of {} bytes, past one storage binding's {binding}",
                    take as u64 * leaf_room
                )
            } else if take as u64 * (n + 1) > self.most_slots() {
                format!(
                    "{} parameter slots, past the {} one uniform buffer holds",
                    take as u64 * (n + 1),
                    self.most_slots()
                )
            } else {
                let m = tiles::membership(&self.grid, &left[..take]);
                let per_chunk: Vec<Vec<Vec<u32>>> = tables
                    .chunks
                    .iter()
                    .map(|c| tiles::instances(&self.grid, c, Some(&m), take, self.tuning.reverse))
                    .collect();
                let most = per_chunk
                    .iter()
                    .map(|lists| lists.iter().map(Vec::len).sum::<usize>() as u64 * 4)
                    .max()
                    .unwrap_or(0);
                let member = m.words.len() as u64 * 4;
                if member > binding {
                    format!("its membership's {member} bytes, past one storage binding's {binding}")
                } else if most > binding {
                    format!(
                        "one chunk's instances' {most} bytes, past one storage binding's {binding}"
                    )
                } else {
                    return Ok((take, m, per_chunk));
                }
            };
            if take == 1 {
                return Err(unsupported(format!(
                    "one batch of the frame takes {reason}"
                )));
            }
            take /= 2;
        }
    }

    fn resolve_group(
        &self,
        params: &wgpu::Buffer,
        work: &wgpu::Buffer,
        table: &[&wgpu::Buffer],
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.group_on(&self.pipes.resolve_layout, params, work, table, out)
    }

    /// The resolve's bindings on `layout` (the drawer's own, or a measurement's).
    fn group_on(
        &self,
        layout: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        work: &wgpu::Buffer,
        table: &[&wgpu::Buffer],
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let uniform = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: params,
            offset: 0,
            size: NonZeroU64::new(PARAM_BYTES),
        });
        let entries = [
            uniform,
            self.pix.as_entire_binding(),
            self.control.as_entire_binding(),
            work.as_entire_binding(),
            out.as_entire_binding(),
            table[0].as_entire_binding(),
            table[1].as_entire_binding(),
            table[2].as_entire_binding(),
            table[3].as_entire_binding(),
        ];
        let entries: Vec<wgpu::BindGroupEntry> = entries
            .into_iter()
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource,
            })
            .collect();
        self.opened
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("drawer resolve"),
                layout,
                entries: &entries,
            })
    }

    /// Batch `batch`'s lists, read back after its list pass, for the pixels of `window` it holds
    /// (`pool` the work buffer, the pool its first region).
    #[allow(clippy::too_many_arguments)]
    fn trace(
        &self,
        encoder: wgpu::CommandEncoder,
        data: &PreparedData,
        m: &Membership,
        batch: u32,
        pool: &wgpu::Buffer,
        window: [u32; 4],
        lists: &mut BTreeMap<(u32, u32), Vec<Listed>>,
    ) -> Result<(), DrawError> {
        let control = self.read(encoder, &[(&self.control, 0, 8)])?;
        if control[0][1] != 0 {
            return Ok(());
        }
        let stride = self.arm.record_words();
        let records = u64::from(control[0][0]);
        let read = self.read(
            self.encoder(),
            &[
                (&self.pix, 0, self.pix.size()),
                (pool, 0, records * u64::from(stride) * 4),
            ],
        )?;
        let (heads, pool) = (&read[0], &read[1]);
        let (w, h) = self.size();
        for y in window[1]..window[3].min(h) {
            for x in window[0]..window[2].min(w) {
                let t = ((y / 64) * self.grid.tiles_x + x / 64) as usize;
                let word = m.words[t];
                let of = if word & tiles::SPLIT == 0 {
                    word
                } else {
                    m.words[(word & !tiles::SPLIT) as usize + ((y % 64) * 64 + x % 64) as usize]
                };
                if of != batch {
                    continue;
                }
                let p = (y * w + x) as usize;
                let mut next = heads[2 * p];
                let mut list = Vec::new();
                while next != 0 {
                    let at = ((next - 1) * stride) as usize;
                    let r = &pool[at..at + stride as usize];
                    let (kind, row) = ((r[1] >> 30) as u8, r[1] & 0x3fff_ffff);
                    let (order, sub) = match kind {
                        0 => (
                            data.triangles[row as usize].order,
                            data.triangles[row as usize].sub,
                        ),
                        1 => (
                            data.layers[row as usize].order,
                            data.layers[row as usize].sub,
                        ),
                        _ => (data.blocks[row as usize].order, r[2]),
                    };
                    let area = r[4] & 0x10000 != 0;
                    list.push(Listed {
                        kind,
                        row,
                        order,
                        sub,
                        colour: r[3].to_le_bytes(),
                        mask: (r[4] & 0xffff) as u16,
                        area: (area && stride == 12).then(|| f32::from_bits(r[7])),
                        cells: (area && stride == 12).then(|| {
                            let mut c = [0u8; 16];
                            for k in 0..4 {
                                c[4 * k..4 * k + 4].copy_from_slice(&r[8 + k].to_le_bytes());
                            }
                            c
                        }),
                    });
                    next = r[0];
                }
                if !list.is_empty() {
                    lists.insert((x, y), list);
                }
            }
        }
        Ok(())
    }

    /// The target's bytes and each pixel's resolve and flags.
    fn read_frame(&self) -> Result<(Vec<u8>, Vec<u32>), DrawError> {
        let (w, h) = self.size();
        let align = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let padded = (u64::from(w) * 4).div_ceil(align) * align;
        let staging = self.opened.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("drawer frame read-back"),
            size: padded * u64::from(h) + u64::from(w) * u64::from(h) * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.encoder();
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded as u32),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let pixels = u64::from(w) * u64::from(h);
        encoder.copy_buffer_to_buffer(
            &self.pix,
            pixels * 8,
            &staging,
            padded * u64::from(h),
            pixels * 4,
        );
        let submission = self.opened.queue.submit(Some(encoder.finish()));
        let bytes = self.map(&staging, submission)?;
        let row = (w * 4) as usize;
        let mut rgba = Vec::with_capacity(row * h as usize);
        for y in 0..h as usize {
            let at = y * padded as usize;
            rgba.extend_from_slice(&bytes[at..at + row]);
        }
        let classes = words_of(&bytes[(padded * u64::from(h)) as usize..]);
        Ok((rgba, classes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module's `u32` constant `name`, as naga evaluated it.
    fn constant(module: &naga::Module, name: &str) -> u32 {
        let (_, c) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no constant {name}"));
        match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::U32(v)) => v,
            ref other => panic!("{name} is not evaluated to a u32: {other:?}"),
        }
    }

    #[test]
    fn the_bounds_named_here_are_the_shaders_own() {
        let resolve = naga::front::wgsl::parse_str(&resolve_source(LOOP_BOUND))
            .expect("the resolve parses");
        assert_eq!(constant(&resolve, "N"), LOOP_BOUND);
        assert_eq!(constant(&resolve, "ROW_WORDS"), ROW_WORDS);
        assert_eq!(constant(&resolve, "SCRATCH_WORDS"), SCRATCH_WORDS);
        assert_eq!(constant(&resolve, "ROWS_WORDS"), ROWS_WORDS);
        assert_eq!(constant(&resolve, "FRAG_WORDS"), FRAG_WORDS);
        assert_eq!(constant(&resolve, "ERROR_SLOTS"), ERROR_SLOTS);
        assert_eq!(constant(&resolve, "TABLE_CHUNKS"), TABLE_CHUNKS);
        assert_eq!(constant(&resolve, "LEAF_WORDS"), LEAF_WORDS);
        assert_eq!(constant(&resolve, "TRACE_WORDS"), TRACE_WORDS);
        assert_eq!(constant(&resolve, "RANK_WORDS"), RANK_WORDS);
        assert_eq!(constant(&resolve, "MODE_LEAVES"), MODE_LEAVES);
        assert_eq!(constant(&resolve, "MODE_TRACE"), MODE_TRACE);
        assert_eq!(constant(&resolve, "ERROR_LEAVES"), ERROR_LEAVES);
        assert_eq!(constant(&resolve, "RES_WORDS") as usize, upload::RES_WORDS);
        assert_eq!(constant(&resolve, "LX_WORDS") as usize, upload::LX_WORDS);
        assert_eq!(constant(&resolve, "EDGE64_WORDS") as usize, upload::EDGE64_WORDS);
        assert_eq!(constant(&resolve, "CURVE_WORDS") as usize, upload::CURVE_WORDS);
        assert_eq!(constant(&resolve, "SEG_WORDS") as usize, upload::SEG_WORDS);
        assert_eq!(constant(&resolve, "JOINT_WORDS") as usize, upload::JOINT_WORDS);
        assert_eq!(constant(&resolve, "CUBIC_WORDS") as usize, upload::CUBIC_WORDS);
        assert_eq!(constant(&resolve, "REG_WORDS") as usize, upload::REG_WORDS);
        assert_eq!(constant(&resolve, "H_END") as usize + 1, upload::HEAD_WORDS);
        let lists = naga::front::wgsl::parse_str(LISTS).expect("the lists parse");
        assert_eq!(constant(&lists, "SPAN_MOST"), SPAN_MOST);
        assert_eq!(constant(&lists, "LISTS_BUDGET"), PRIVATE_BUDGET);
        assert_eq!(constant(&lists, "LISTS_FIXED_BYTES"), LISTS_FIXED_BYTES);
        assert_eq!(constant(&lists, "LISTS_RESERVE"), LISTS_RESERVE);
        assert_eq!(constant(&lists, "SPAN_BYTES"), SPAN_BYTES);
        assert_eq!(constant(&lists, "EDGE_WORDS") as usize, upload::EDGE_WORDS);
        assert_eq!(constant(&lists, "ERROR_EDGES"), ERROR_EDGES);
        assert_eq!(constant(&resolve, "ERROR_BOUND"), ERROR_BOUND);
    }

    /// The functions `block` calls, nested blocks included.
    fn calls(block: &naga::Block, out: &mut Vec<naga::Handle<naga::Function>>) {
        for statement in block.iter() {
            match statement {
                naga::Statement::Call { function, .. } => out.push(*function),
                naga::Statement::Block(b) => calls(b, out),
                naga::Statement::If { accept, reject, .. } => {
                    calls(accept, out);
                    calls(reject, out);
                }
                naga::Statement::Switch { cases, .. } => {
                    for c in cases {
                        calls(&c.body, out);
                    }
                }
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    calls(body, out);
                    calls(continuing, out);
                }
                _ => {}
            }
        }
    }

    /// The bytes a module keeps in the private address space, and the most its functions' own
    /// variables hold at once along any chain of calls from an entry point (WGSL has no
    /// recursion: a function's own and the deepest of its callees'), as naga lays them out.
    fn memory(module: &naga::Module) -> (u32, u32) {
        let mut layouter = naga::proc::Layouter::default();
        layouter
            .update(module.to_ctx())
            .expect("the module lays out");
        let private = module
            .global_variables
            .iter()
            .filter(|(_, g)| g.space == naga::AddressSpace::Private)
            .map(|(_, g)| layouter[g.ty].size)
            .sum();
        let own = |f: &naga::Function| -> u32 {
            f.local_variables
                .iter()
                .map(|(_, l)| layouter[l.ty].size)
                .sum()
        };
        // Each function's deepest chain, callees first (naga orders a callee before its callers).
        let mut deepest: std::collections::HashMap<naga::Handle<naga::Function>, u32> =
            std::collections::HashMap::new();
        let chain = |f: &naga::Function,
                     deepest: &std::collections::HashMap<naga::Handle<naga::Function>, u32>| {
            let mut called = Vec::new();
            calls(&f.body, &mut called);
            own(f) + called.iter().map(|h| deepest[h]).max().unwrap_or(0)
        };
        for (h, f) in module.functions.iter() {
            let d = chain(f, &deepest);
            deepest.insert(h, d);
        }
        let function = module
            .entry_points
            .iter()
            .map(|e| chain(&e.function, &deepest))
            .max()
            .unwrap_or(0);
        (private, function)
    }

    #[test]
    fn the_resolve_s_private_and_function_memory_keep_within_wgsl_s_8192_bytes_at_any_bound() {
        let at = |n: u32| {
            let resolve = naga::front::wgsl::parse_str(&resolve_source(n))
                .unwrap_or_else(|e| panic!("the resolve at N = {n} parses: {e}"));
            memory(&resolve)
        };
        let (private, function) = at(LOOP_BOUND);
        println!(
            "RESOLVE MEMORY at N = {LOOP_BOUND}: private {private} bytes, deepest chain of calls' \
             own {function} bytes; {} bytes left of {PRIVATE_BUDGET}",
            PRIVATE_BUDGET - private - function
        );
        assert!(private + function <= PRIVATE_BUDGET);
        // Nothing the resolve keeps grows with its bound: the same bytes at a quarter and at four
        // times the drawer's.
        for n in [LOOP_BOUND / 4, LOOP_BOUND * 4] {
            assert_eq!(at(n), (private, function), "the resolve's memory at N = {n}");
        }
    }

    #[test]
    fn the_list_pass_s_memory_keeps_within_wgsl_s_8192_bytes_at_the_span_bound() {
        let lists = naga::front::wgsl::parse_str(LISTS).expect("the lists parse");
        let (private, function) = memory(&lists);
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(lists.to_ctx()).expect("the lists lay out");
        // The spanning edges' arrays (`cells.wgsl`'s `sp_*`), each of SPAN_MOST elements.
        let span: u32 = lists
            .global_variables
            .iter()
            .filter(|(_, g)| g.space == naga::AddressSpace::Private)
            .filter(|(_, g)| g.name.as_deref().is_some_and(|n| n.starts_with("sp_")))
            .filter_map(|(_, g)| match &lists.types[g.ty].inner {
                naga::TypeInner::Array { size, .. } => {
                    assert!(
                        matches!(size, naga::ArraySize::Constant(n) if n.get() == SPAN_MOST),
                        "{:?}: {size:?}",
                        g.name
                    );
                    Some(layouter[g.ty].size)
                }
                _ => None,
            })
            .sum();
        let fixed = private + function - span;
        println!(
            "LISTS MEMORY at SPAN_MOST = {SPAN_MOST}: private {private} bytes, deepest chain of \
             calls' own {function} bytes; spanning edges {span} bytes, fixed {fixed} bytes \
             (budgeted {LISTS_FIXED_BYTES}), reserve {LISTS_RESERVE}; {} bytes left of \
             {PRIVATE_BUDGET}",
            PRIVATE_BUDGET - private - function
        );
        assert_eq!(span, SPAN_BYTES * SPAN_MOST, "the spanning edges' arrays");
        assert!(
            fixed <= LISTS_FIXED_BYTES,
            "fixed {fixed} past the budgeted {LISTS_FIXED_BYTES}"
        );
        assert!(private + function + LISTS_RESERVE <= PRIVATE_BUDGET);
    }

    #[test]
    fn the_under_count_guard_checks_every_product_at_its_boundary() {
        assert!(attempts_fit(1, 1));
        assert!(attempts_fit((1 << 31) - 1, 1));
        assert!(!attempts_fit(1 << 31, 1));
        assert!(attempts_fit(1, (1 << 31) - 1));
        assert!(!attempts_fit(1, 1 << 31));
        assert!(!attempts_fit(1, u64::MAX / 2 + 1));
        assert!(!attempts_fit(1, u64::MAX));
        assert!(!attempts_fit(u64::MAX, 1));
        assert!(!attempts_fit(1 << 40, 1 << 40));
    }

    #[test]
    fn an_adapter_without_fragment_stores_or_vertex_storage_is_refused_by_name() {
        let limits = wgpu::Limits::defaults();
        let all = wgpu::DownlevelFlags::all();
        assert_eq!(lacking("any", all, &limits), None);
        let refused = lacking(
            "old",
            all - wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
            &limits,
        )
        .unwrap();
        assert!(
            refused.contains("\"old\"") && refused.contains("FRAGMENT_WRITABLE_STORAGE"),
            "{refused}"
        );
        assert!(!refused.contains("VERTEX_STORAGE"), "{refused}");
        let refused = lacking("old", all - wgpu::DownlevelFlags::VERTEX_STORAGE, &limits).unwrap();
        assert!(refused.contains("VERTEX_STORAGE"), "{refused}");
        let refused = lacking("small", all, &wgpu::Limits::downlevel_defaults()).unwrap();
        assert!(
            refused.contains("max_storage_buffers_per_shader_stage"),
            "{refused}"
        );
    }
}
