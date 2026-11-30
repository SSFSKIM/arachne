//! The drawer: a frame the core has prepared ([`Prepared`], [`PreparedData`]) drawn on a GPU as
//! the core draws it, on the drawer's measurement branch; a prototype, never the product.
//!
//! **What it draws.** Every item of the prepared frame as a box of whole pixels: a mesh triangle
//! with its exact integer mask at the 16 order points (`mesh.wgsl`), one quad per tile row of a
//! path layer's box with its exact coverage of each pixel and of each of the pixel's 16 cells
//! (`coverage.wgsl`; [`Arm::Approximate`] keeps only the mask), a point's block. Each fragment is
//! published into its pixel's list (`lists.wgsl`), and a full-frame pass resolves each pixel's
//! list as the core's `resolve_pixel_traced` does, compositing with Cairo's 8-bit "over"
//! (`resolve.wgsl`). The resolve's **ordering step** (each fragment's depth at the order points,
//! which pairs tie, the pairwise orders, the ranks) is the plane read in 32 bits; the core's own
//! (depths along curves and fringes, keys on shared identities' planes, the pair rules, the exact
//! second evaluation) replaces that step and nothing else. A pixel whose order the 32-bit reading
//! could not decide is flagged [`UNDECIDED`]; a pixel of several fragments one of which takes its
//! depth along a curve is flagged [`UNPORTED`].
//!
//! **Tiles and batches.** The fragments are first counted per 64-pixel tile by the very pipeline
//! that lists them. Tiles are packed in order into batches whose lists fit the fragment pool (one
//! storage binding); a tile past the pool alone is counted again per pixel and cut into quarters
//! down to one pixel. A pixel past the pool, or past [`LOOP_BOUND`] fragments, is refused
//! (`render.unsupported`, naming the pixel and its count). Nothing is published past the pool: a
//! batch whose lists met it is thrown away whole and drawn again split.
//!
//! **What it refuses.** A prepared frame of another layout version, one stating a need, one
//! placing labels; a table past one storage binding; a device below WebGPU's default limits or
//! without stores from the fragment stage and storage reads in the vertex stage
//! ([`OpenError::Incapable`]).

mod tiles;
mod upload;

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arachne_core::prepared::{PREPARED_VERSION, Prepared, PreparedData};
use wgpu::util::DeviceExt;

use crate::compositor::{DrawError, OpenError};
use crate::device::{self, AdapterSummary, Door, Opened};
use tiles::{Grid, Membership, Region};
use upload::{Chunk, Kind, Tables};

const LISTS: &str = concat!(
    include_str!("wide.wgsl"),
    include_str!("paint.wgsl"),
    include_str!("mesh.wgsl"),
    include_str!("coverage.wgsl"),
    include_str!("lists.wgsl"),
);
const RESOLVE: &str = include_str!("resolve.wgsl");

/// The most fragments one pixel's resolve holds (`resolve.wgsl`'s `N`): a shader's loops must be
/// bounded, and the resolve keeps each fragment and every pair's order in its own memory.
pub const LOOP_BOUND: u32 = 128;
/// The most edges of one path layer reaching into one pixel that the exact arm sorts
/// (`coverage.wgsl`'s `MOST_EDGES`).
pub const MOST_EDGES: u32 = 128;
/// A pixel the resolve's 32-bit depth reading could not decide as the core's would.
pub const UNDECIDED: u8 = 1;
/// A pixel of several fragments, one with its depth along a curve, which this resolve does not
/// port.
pub const UNPORTED: u8 = 2;

const PARAM_BYTES: u64 = 64;
const MODE_COUNT_TILES: u32 = 0;
const MODE_COUNT_PIXELS: u32 = 1;
const MODE_LIST: u32 = 2;
const ERROR_BOUND: u32 = 1;
const ERROR_EDGES: u32 = 2;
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
/// resolve's.
pub(crate) struct Pipelines {
    lists_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    lists: [[wgpu::RenderPipeline; 3]; 2],
    resolve: [wgpu::RenderPipeline; 2],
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
            entries: &[
                layout_entry(0, S::FRAGMENT, Uniform),
                layout_entry(1, S::FRAGMENT, ro),
                layout_entry(2, S::FRAGMENT, ro),
                layout_entry(3, S::FRAGMENT, ro),
                layout_entry(4, S::FRAGMENT, ro),
                layout_entry(5, S::FRAGMENT, ro),
                layout_entry(6, S::FRAGMENT, rw),
                layout_entry(7, S::FRAGMENT, rw),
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
        let resolve_module = module("drawer resolve", RESOLVE);
        let pipeline = |layout: &wgpu::PipelineLayout,
                        module: &wgpu::ShaderModule,
                        vs: &str,
                        fs: &str,
                        constants: &[(&str, f64)],
                        write_mask: wgpu::ColorWrites| {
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
        };
        let lists_of = |exact: f64| {
            let constants = [("EXACT", exact)];
            [
                ("vs_tri", "fs_tri"),
                ("vs_layer", "fs_layer"),
                ("vs_block", "fs_block"),
            ]
            .map(|(vs, fs)| {
                pipeline(
                    &lists_pipeline_layout,
                    &lists_module,
                    vs,
                    fs,
                    &constants,
                    wgpu::ColorWrites::empty(),
                )
            })
        };
        let resolve_of = |arm: Arm| {
            pipeline(
                &resolve_pipeline_layout,
                &resolve_module,
                "vs_full",
                "fs_resolve",
                &[("STRIDE", f64::from(arm.record_words()))],
                wgpu::ColorWrites::ALL,
            )
        };
        Pipelines {
            lists: [lists_of(1.0), lists_of(0.0)],
            resolve: [resolve_of(Arm::Exact), resolve_of(Arm::Approximate)],
            lists_layout,
            resolve_layout,
        }
    }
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
    /// Batches packed from the counts divided by this (a test's under-counting build): their
    /// lists then meet the pool, are thrown away and drawn again. 0 or 1: as counted.
    pub undercount: u64,
    /// Each draw's instances and the chunks issued in reverse: the lists arrive in another order.
    pub reverse: bool,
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
    /// Pixels flagged [`UNDECIDED`] and [`UNPORTED`].
    pub undecided: u64,
    pub unported: u64,
    pub pool_records: u64,
    pub record_bytes: u32,
    /// Storage buffers the producers' rows took.
    pub chunks: u32,
    /// Packing and uploading the tables, and drawing them (counting, listing, resolving, reading
    /// back).
    pub upload: Duration,
    pub draw: Duration,
    /// The per-tile count's pass and its read-back, within `draw`.
    pub counting: Duration,
}

/// A drawn frame: CE's pixel bytes (premultiplied RGBA, rows top first), each pixel's resolve as
/// the core codes it (`composite::Resolve`), each pixel's flags ([`UNDECIDED`], [`UNPORTED`]).
#[derive(Clone, Debug)]
pub struct Drawn {
    pub rgba: Vec<u8>,
    pub resolves: Vec<u8>,
    pub flags: Vec<u8>,
    pub stats: DrawStats,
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
    /// A path layer's exact area and its cells' 8-bit areas, in order-point order (the exact arm).
    pub area: Option<f32>,
    pub cells: Option<[u8; 16]>,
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
    pix: wgpu::Buffer,
    classes: wgpu::Buffer,
    control: wgpu::Buffer,
    empty: wgpu::Buffer,
}

/// Little-endian words of `bytes` (a mapped range's copy, of no alignment of its own).
fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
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
        let opened = device::open(door)?;
        if let Some(reason) = lacking(&opened.info.name, opened.downlevel.flags, &opened.limits) {
            return Err(OpenError::Incapable(reason));
        }
        let side = wgpu::Limits::defaults().max_texture_dimension_2d;
        let pixels = u64::from(width) * u64::from(height);
        if width == 0 || height == 0 || width > side || height > side {
            return Err(OpenError::InvalidSize(format!(
                "a frame of {width} x {height} does not fit the drawer (1 to {side} a side)"
            )));
        }
        if pixels * 8 > opened.limits.max_storage_buffer_binding_size {
            return Err(OpenError::InvalidSize(format!(
                "a frame of {width} x {height} needs {} bytes of list heads, past one storage binding",
                pixels * 8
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
            pix: buffer("drawer heads", pixels * 8),
            classes: buffer("drawer classes", pixels * 4),
            control: buffer("drawer control", CONTROL_WORDS as u64 * 4),
            empty: buffer("drawer empty", 16),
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

    /// The fragment pool's records: what one storage binding holds, or less under [`Tuning`].
    pub fn pool_records(&self) -> u64 {
        let most =
            self.opened.limits.max_storage_buffer_binding_size / u64::from(self.arm.record_bytes());
        self.tuning.pool_records.map_or(most, |p| p.clamp(1, most))
    }

    /// `prepared` drawn: refused as [`Drawer::draw_data`] refuses.
    pub fn draw(&self, prepared: &Prepared) -> Result<Drawn, DrawError> {
        self.draw_data(&prepared.export())
    }

    /// `data` drawn. Refused (`render.unsupported`) for a layout version other than the one it
    /// reads, a need it does not know, labels placed, a table past a storage binding, a pixel past
    /// the pool or past [`LOOP_BOUND`] fragments, a path layer with more than [`MOST_EDGES`] edges
    /// reaching into one pixel; [`DrawError::SizeMismatch`] for a frame of another size.
    pub fn draw_data(&self, data: &PreparedData) -> Result<Drawn, DrawError> {
        Ok(self.draw_inner(data, None)?.0)
    }

    /// [`Drawer::draw_data`], and the lists of the pixels of `window` (`[x0, y0, x1, y1]`) as the
    /// resolve read them.
    #[doc(hidden)]
    pub fn draw_traced(
        &self,
        data: &PreparedData,
        window: [u32; 4],
    ) -> Result<(Drawn, BTreeMap<(u32, u32), Vec<Listed>>), DrawError> {
        let (drawn, lists) = self.draw_inner(data, Some(window))?;
        Ok((drawn, lists.unwrap_or_default()))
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
        if data.labels.as_ref().is_some_and(|l| !l.groups.is_empty()) {
            return Err(unsupported(
                "the frame places labels, which this drawer does not draw yet",
            ));
        }
        Ok(())
    }

    fn storage(&self, label: &str, words: &[u32]) -> wgpu::Buffer {
        let mut padded;
        let words = if words.len() < 4 {
            padded = words.to_vec();
            padded.resize(4, 0);
            &padded[..]
        } else {
            words
        };
        self.opened
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Params in 256-byte slots, one uniform buffer.
    fn params(&self, slots: &[[u32; 16]]) -> wgpu::Buffer {
        let stride = u64::from(self.opened.limits.min_uniform_buffer_offset_alignment)
            .max(PARAM_BYTES) as usize;
        let mut bytes = vec![0u8; stride * slots.len().max(1)];
        for (k, s) in slots.iter().enumerate() {
            bytes[k * stride..k * stride + 64].copy_from_slice(bytemuck::cast_slice(s));
        }
        self.opened
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("drawer params"),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    fn slot(&self, k: usize) -> u32 {
        let stride =
            u64::from(self.opened.limits.min_uniform_buffer_offset_alignment).max(PARAM_BYTES);
        (k as u64 * stride) as u32
    }

    fn lists_group(
        &self,
        params: &wgpu::Buffer,
        chunk: &wgpu::Buffer,
        inst: &wgpu::Buffer,
        member: &wgpu::Buffer,
        counters: &wgpu::Buffer,
        pool: &wgpu::Buffer,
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
            pool.as_entire_binding(),
            self.control.as_entire_binding(),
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
                label: Some("drawer lists"),
                layout: &self.pipes.lists_layout,
                entries: &entries,
            })
    }

    fn pass<'e>(&self, encoder: &'e mut wgpu::CommandEncoder) -> wgpu::RenderPass<'e> {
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
            timestamp_writes: None,
            multiview_mask: None,
        })
    }

    /// One pass drawing each chunk's instances `(kind, group, slot, count)`.
    fn lists_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        draws: &[(Kind, &wgpu::BindGroup, usize, u32)],
    ) {
        let mut pass = self.pass(encoder);
        let order: Vec<usize> = if self.tuning.reverse {
            (0..draws.len()).rev().collect()
        } else {
            (0..draws.len()).collect()
        };
        for i in order {
            let (kind, group, slot, count) = draws[i];
            if count == 0 {
                continue;
            }
            pass.set_pipeline(&self.pipes.lists[self.arm.index()][kind as usize]);
            pass.set_bind_group(0, group, &[self.slot(slot)]);
            pass.draw(0..6, 0..count);
        }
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
                "pixel ({x}, {y}) holds {} fragments, past the {LOOP_BOUND} one pixel's resolve holds",
                control[4]
            ))),
            ERROR_EDGES => {
                let layer = control[5] as usize;
                let order = data.layers.get(layer).map_or(0, |l| l.order);
                Err(unsupported(format!(
                    "pixel ({x}, {y}): {} edges of path layer {layer} (order {order}) reach into it, past \
                     the {MOST_EDGES} the exact coverage sorts",
                    control[4]
                )))
            }
            code => Err(DrawError::Device(format!("a pass reported error {code}"))),
        }
    }

    fn draw_inner(
        &self,
        data: &PreparedData,
        window: Option<[u32; 4]>,
    ) -> Result<(Drawn, Option<BTreeMap<(u32, u32), Vec<Listed>>>), DrawError> {
        let start = Instant::now();
        self.check(data)?;
        let device = &self.opened.device;
        let grid = self.grid;
        let (w, h) = self.size();
        let binding = self.opened.limits.max_storage_buffer_binding_size;
        let chunk_bytes = self.tuning.chunk_bytes.unwrap_or(binding).min(binding);
        let tables: Tables = upload::pack(data, (chunk_bytes / 4) as usize, (binding / 4) as usize)
            .map_err(unsupported)?;
        let chunks: Vec<wgpu::Buffer> = tables
            .chunks
            .iter()
            .map(|c| self.storage("drawer chunk", &c.words))
            .collect();
        let table = self.storage("drawer resolve table", &tables.resolve);
        let background = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("drawer background"),
            contents: &data.background,
            usage: wgpu::BufferUsages::STORAGE,
        });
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
        let pool = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("drawer pool"),
            size: (pool_records * u64::from(stride) * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let uploaded = start.elapsed();
        let tiles = grid.tiles();
        let undercount = self.tuning.undercount.max(1);
        let counted = |n: u32| -> u64 {
            let n = u64::from(n);
            if n == 0 { 0 } else { (n / undercount).max(1) }
        };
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
                pool_records.min(u64::from(u32::MAX)) as u32,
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
            .collect();
        let instances_of = |c: &Chunk, list: &[u32]| -> u32 {
            (list.len() / if c.kind == Kind::Layers { 2 } else { 1 }) as u32
        };

        // Counted per tile.
        let counting = Instant::now();
        let counters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("drawer counters"),
            size: (tiles as u64 * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.encoder();
        encoder.clear_buffer(&self.control, 0, None);
        encoder.clear_buffer(&self.classes, 0, None);
        encoder.clear_buffer(&counters, 0, None);
        let params = self.params(
            &tables
                .chunks
                .iter()
                .map(|c| base(MODE_COUNT_TILES, 0, 0, c, tiles as u32))
                .collect::<Vec<_>>(),
        );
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
                    &pool,
                )
            })
            .collect();
        let draws: Vec<(Kind, &wgpu::BindGroup, usize, u32)> = tables
            .chunks
            .iter()
            .enumerate()
            .map(|(k, c)| (c.kind, &groups[k], k, instances_of(c, &every[k][..])))
            .collect();
        self.lists_pass(&mut encoder, &draws);
        let read = self.read(
            encoder,
            &[
                (&counters, 0, tiles as u64 * 4),
                (&self.control, 0, CONTROL_WORDS as u64 * 4),
            ],
        )?;
        self.refusal(&read[1], data)?;
        let tile_counts: Vec<u64> = read[0].iter().map(|&n| counted(n)).collect();
        let counted_in = counting.elapsed();

        // Tiles past the pool alone, counted again per pixel and cut.
        let over: Vec<usize> = (0..tiles)
            .filter(|&t| tile_counts[t] > pool_records)
            .collect();
        let mut cut: BTreeMap<usize, Vec<(Region, u64)>> = BTreeMap::new();
        if !over.is_empty() {
            let mut recount = vec![0u32; tiles];
            for (k, &t) in over.iter().enumerate() {
                recount[t] = k as u32 + 1;
            }
            let member = self.storage("drawer recount", &recount);
            let words = tiles as u64 + over.len() as u64 * 4096;
            let counters = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("drawer pixel counters"),
                size: words * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self.encoder();
            encoder.clear_buffer(&counters, 0, None);
            let params = self.params(
                &tables
                    .chunks
                    .iter()
                    .map(|c| base(MODE_COUNT_PIXELS, 0, 0, c, tiles as u32))
                    .collect::<Vec<_>>(),
            );
            let groups: Vec<wgpu::BindGroup> = (0..tables.chunks.len())
                .map(|k| {
                    self.lists_group(
                        &params,
                        &chunks[k],
                        &every_buffers[k],
                        &member,
                        &counters,
                        &pool,
                    )
                })
                .collect();
            let draws: Vec<(Kind, &wgpu::BindGroup, usize, u32)> = tables
                .chunks
                .iter()
                .enumerate()
                .map(|(k, c)| (c.kind, &groups[k], k, instances_of(c, &every[k][..])))
                .collect();
            self.lists_pass(&mut encoder, &draws);
            let read = self.read(
                encoder,
                &[(&counters, tiles as u64 * 4, over.len() as u64 * 4096 * 4)],
            )?;
            for (k, &t) in over.iter().enumerate() {
                let counts: Vec<u32> = read[0][k * 4096..(k + 1) * 4096]
                    .iter()
                    .map(|&n| counted(n) as u32)
                    .collect();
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

        // Rounds of batches.
        let mut stats = DrawStats {
            split_tiles: over.len() as u32,
            counting: counted_in,
            pool_records,
            record_bytes: self.arm.record_bytes(),
            chunks: tables.chunks.len() as u32,
            ..DrawStats::default()
        };
        let mut lists = window.map(|_| BTreeMap::new());
        let mut pending = tiles::batches(&regions, pool_records);
        while !pending.is_empty() {
            stats.rounds += 1;
            let m = tiles::membership(&grid, &pending);
            let member = self.storage("drawer member", &m.words);
            let per_chunk: Vec<Vec<Vec<u32>>> = tables
                .chunks
                .iter()
                .map(|c| tiles::instances(&grid, c, Some(&m), pending.len(), self.tuning.reverse))
                .collect();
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
                inst_buffers.push(self.storage("drawer instances", &words));
            }
            for b in 0..pending.len() {
                for (k, c) in tables.chunks.iter().enumerate() {
                    let inst_base: usize = per_chunk[k][..b].iter().map(Vec::len).sum();
                    slots.push(base(MODE_LIST, b as u32, inst_base as u32, c, tiles as u32));
                }
                let mut p = [0u32; 16];
                p[..7].copy_from_slice(&[
                    w,
                    h,
                    grid.tiles_x,
                    b as u32,
                    tables.bases[0],
                    tables.bases[1],
                    tables.bases[2],
                ]);
                slots.push(p);
            }
            let params = self.params(&slots);
            let groups: Vec<wgpu::BindGroup> = (0..n)
                .map(|k| {
                    self.lists_group(
                        &params,
                        &chunks[k],
                        &inst_buffers[k],
                        &member,
                        &self.empty,
                        &pool,
                    )
                })
                .collect();
            let resolve_group = self.resolve_group(&params, &member, &pool, &table, &background);
            let batch_stats = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("drawer batch stats"),
                size: pending.len() as u64 * 8,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self.encoder();
            encoder.clear_buffer(&self.pix, 0, None);
            for b in 0..pending.len() {
                encoder.clear_buffer(&self.control, 0, Some(8));
                let draws: Vec<(Kind, &wgpu::BindGroup, usize, u32)> = tables
                    .chunks
                    .iter()
                    .enumerate()
                    .map(|(k, c)| (c.kind, &groups[k], b * (n + 1) + k, counts[b][k]))
                    .collect();
                self.lists_pass(&mut encoder, &draws);
                encoder.copy_buffer_to_buffer(
                    &self.control,
                    0,
                    &batch_stats,
                    b as u64 * 8,
                    Some(8),
                );
                if let (Some(window), Some(lists)) = (window, lists.as_mut()) {
                    let done = std::mem::replace(&mut encoder, self.encoder());
                    self.trace(done, data, &m, b as u32, &pool, window, lists)?;
                }
                let mut pass = self.pass(&mut encoder);
                pass.set_pipeline(&self.pipes.resolve[self.arm.index()]);
                pass.set_bind_group(0, &resolve_group, &[self.slot(b * (n + 1) + n)]);
                pass.draw(0..3, 0..1);
            }
            let read = self.read(
                encoder,
                &[
                    (&batch_stats, 0, pending.len() as u64 * 8),
                    (&self.control, 0, CONTROL_WORDS as u64 * 4),
                ],
            )?;
            self.refusal(&read[1], data)?;
            stats.deepest = stats.deepest.max(read[1][8]);
            stats.undecided = u64::from(read[1][6]);
            stats.unported = u64::from(read[1][7]);
            let mut next = Vec::new();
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
                next.extend(tiles::redo(&grid, batch));
            }
            pending = next;
        }
        let (rgba, classes) = self.read_frame()?;
        stats.upload = uploaded;
        stats.draw = start.elapsed() - uploaded;
        Ok((
            Drawn {
                rgba,
                resolves: classes.iter().map(|c| (c & 0xff) as u8).collect(),
                flags: classes.iter().map(|c| (c >> 8) as u8).collect(),
                stats,
            },
            lists,
        ))
    }

    fn resolve_group(
        &self,
        params: &wgpu::Buffer,
        member: &wgpu::Buffer,
        pool: &wgpu::Buffer,
        table: &wgpu::Buffer,
        background: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let uniform = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: params,
            offset: 0,
            size: NonZeroU64::new(PARAM_BYTES),
        });
        let entries = [
            uniform,
            member.as_entire_binding(),
            self.pix.as_entire_binding(),
            pool.as_entire_binding(),
            table.as_entire_binding(),
            background.as_entire_binding(),
            self.classes.as_entire_binding(),
            self.control.as_entire_binding(),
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
                layout: &self.pipes.resolve_layout,
                entries: &entries,
            })
    }

    /// Batch `batch`'s lists, read back after its list pass, for the pixels of `window` it holds.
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
            size: padded * u64::from(h) + self.classes.size(),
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
        encoder.copy_buffer_to_buffer(
            &self.classes,
            0,
            &staging,
            padded * u64::from(h),
            self.classes.size(),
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

    #[test]
    fn the_bounds_named_here_are_the_shaders_own() {
        assert!(RESOLVE.contains(&format!("const N: u32 = {LOOP_BOUND}u;")));
        assert!(LISTS.contains(&format!("const MOST_EDGES: u32 = {MOST_EDGES}u;")));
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
