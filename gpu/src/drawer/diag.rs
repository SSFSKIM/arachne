//! The drawer's diagnosis (bench only, on the measurement branch): what its cost is made of.
//!
//! - **Its compiles.** [`variants`] names each pipeline the drawer makes and each controlled
//!   variant of them (the loop bound at 116; the resolve's per-fragment state in private memory,
//!   as it was before it moved to storage; the soft binary64 tier taken out), with its source,
//!   its entry points and its pipeline constants; [`compile`] makes one of them on a device of its
//!   own and times its module, its pipeline and, asked, its first draw (where a software adapter
//!   compiles a fragment stage).
//! - **Its passes.** [`Drawer::open_timed`] opens a drawer on a device that also writes
//!   timestamps where the adapter offers them, for [`super::Tuning::split_passes`].
//! - **Its resolve's steps.** [`Drawer::set_diag`] draws with `diag/diag.wgsl`'s resolve instead
//!   of the drawer's own: cut after one of its steps, a step replaced, a peel, or a pixel a
//!   workgroup ([`WORKGROUP`]). None of these is a drawer: each is a measurement.
//! - **Its lists' depths.** [`Drawer::pixel_counts`]: every pixel's fragments, as the drawer's
//!   count pass counts them.
//!
//! Nothing here changes what a drawer draws when no diagnosis is set.

use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use arachne_core::prepared::PreparedData;

use super::upload::Kind;
use super::{
    Ask, BenchDraw, CONTROL_WORDS, DrawError, Drawer, LISTS, LOOP_BOUND, MODE_COUNT_PIXELS,
    OpenError, TABLE_CHUNKS, TARGET, layout_entry, pipeline, resolve_source, tiles, unsupported,
    upload,
};
use crate::device::{self, Door};

/// `fs_diag`'s codes (`diag/diag.wgsl`): the resolve cut after its first steps, its list, its
/// `setup`, its `orders` but their last step, `pair_orders`; the whole resolve; the 64-bit tier
/// replaced by 32 bits; no pair decided by depth; a peel of the nearest K at each order point
/// (by the planes in 32 bits, or with [`OWN`] by the core's own 64-bit depths); the pairs' bare
/// enumeration.
pub const PROLOGUE: u32 = 1;
pub const LIST: u32 = 2;
pub const SETUP: u32 = 3;
pub const ORDERS: u32 = 4;
pub const PAIRS: u32 = 5;
pub const FULL: u32 = 6;
pub const F32: u32 = 7;
pub const FLAT: u32 = 8;
pub const PEEL: u32 = 9;
pub const ENUM: u32 = 10;
/// With [`PEEL`]'s argument: order by the core's own 64-bit depths, not the planes in 32 bits
/// (`fs_peel64`, a pipeline of its own).
pub const OWN: u32 = 0x10000;
/// `cs_diag_wg`: the resolve as a compute pass, a workgroup a pixel, its pairs a row a lane.
pub const WORKGROUP: u32 = 100;

pub const DIAG: &str = include_str!("diag/diag.wgsl");
/// `f64.wgsl` with every function a cheap expression of its arguments (for timing a compile).
pub const F64_STUB: &str = include_str!("diag/f64_stub.wgsl");
/// `resolve.wgsl` before its per-fragment state moved to storage (its bound 116, its state in
/// private memory), at the commit before that move.
pub const PRIVATE_RESOLVE: &str = include_str!("diag/private_resolve.wgsl");
const PRIVATE_N: &str =
    "const N: u32 = ((PRIVATE_BUDGET - FIXED_BYTES) / FRAGMENT_BYTES) / 4u * 4u;";

/// The list module's files, in the order the drawer concatenates them.
pub const LIST_FILES: [(&str, &str); 8] = [
    ("f64.wgsl", include_str!("f64.wgsl")),
    ("wide.wgsl", include_str!("wide.wgsl")),
    ("paint.wgsl", include_str!("paint.wgsl")),
    ("mesh.wgsl", include_str!("mesh.wgsl")),
    ("coverage.wgsl", include_str!("coverage.wgsl")),
    ("cells.wgsl", include_str!("cells.wgsl")),
    ("byte.wgsl", include_str!("byte.wgsl")),
    ("lists.wgsl", include_str!("lists.wgsl")),
];
/// The resolve module's files, in order, after its bound's line.
pub const RESOLVE_FILES: [(&str, &str); 6] = [
    ("f64.wgsl", include_str!("f64.wgsl")),
    ("table.wgsl", include_str!("table.wgsl")),
    ("curve.wgsl", include_str!("curve.wgsl")),
    ("outline.wgsl", include_str!("outline.wgsl")),
    ("byte.wgsl", include_str!("byte.wgsl")),
    ("resolve.wgsl", include_str!("resolve.wgsl")),
];

/// Whether the files above are the drawer's own modules, as it concatenates them.
pub fn files_are_the_drawers() -> bool {
    concat(&LIST_FILES) == LISTS
        && format!("const N: u32 = {LOOP_BOUND}u;\n{}", concat(&RESOLVE_FILES))
            == resolve_source(LOOP_BOUND)
}

fn concat(files: &[(&'static str, &'static str)]) -> String {
    files.iter().map(|(_, text)| *text).collect()
}

/// `files` with the one named `name` replaced by `text`.
fn swapped(
    files: &[(&'static str, &'static str)],
    name: &str,
    with: (&'static str, &'static str),
) -> Vec<(&'static str, &'static str)> {
    files
        .iter()
        .map(|&f| if f.0 == name { with } else { f })
        .collect()
}

/// The bind group layout a pipeline is made against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Lists,
    Resolve,
    Compute,
}

/// One pipeline: the drawer's own (`default`) or a controlled variant of one.
#[derive(Clone, Debug)]
pub struct Variant {
    pub name: &'static str,
    pub what: &'static str,
    pub default: bool,
    /// Its module's text before its files (a resolve's bound), its files, and the whole source.
    pub prefix: String,
    pub files: Vec<(&'static str, &'static str)>,
    pub source: String,
    pub vertex: Option<&'static str>,
    pub entry: &'static str,
    pub constants: Vec<(&'static str, f64)>,
    pub layout: Layout,
}

/// Every pipeline the drawer makes, and the variants the compile's hypotheses are tested by.
pub fn variants() -> Vec<Variant> {
    let mut out = Vec::new();
    let bound = |n: u32| format!("const N: u32 = {n}u;\n");
    let resolve = RESOLVE_FILES.to_vec();
    let stubbed = swapped(&RESOLVE_FILES, "f64.wgsl", ("f64_stub.wgsl", F64_STUB));
    let private = swapped(&RESOLVE_FILES, "resolve.wgsl", ("private_resolve.wgsl", PRIVATE_RESOLVE));
    let with_diag = {
        let mut f = RESOLVE_FILES.to_vec();
        f.push(("diag.wgsl", DIAG));
        f
    };
    for (arm, exact) in [("exact", 1.0), ("approximate", 0.0)] {
        for (producer, vs, fs) in [
            ("tri", "vs_tri", "fs_tri"),
            ("layer", "vs_layer", "fs_layer"),
            ("block", "vs_block", "fs_block"),
        ] {
            out.push(Variant {
                name: leak(format!("lists-{producer}-{arm}")),
                what: "the drawer's list pipeline (its count pass and its list passes)",
                default: true,
                prefix: String::new(),
                files: LIST_FILES.to_vec(),
                source: LISTS.to_string(),
                vertex: Some(vs),
                entry: fs,
                constants: vec![("EXACT", exact)],
                layout: Layout::Lists,
            });
        }
    }
    let resolve_variant = |name: &'static str,
                           what: &'static str,
                           default: bool,
                           prefix: String,
                           files: Vec<(&'static str, &'static str)>,
                           entry: &'static str,
                           constants: Vec<(&'static str, f64)>,
                           layout: Layout| Variant {
        name,
        what,
        default,
        source: format!("{prefix}{}", concat(&files)),
        prefix,
        files,
        vertex: (layout != Layout::Compute).then_some("vs_full"),
        entry,
        constants,
        layout,
    };
    out.push(resolve_variant(
        "resolve-exact",
        "the drawer's resolve, exact arm (N 512, the state in storage)",
        true,
        bound(LOOP_BOUND),
        resolve.clone(),
        "fs_resolve",
        vec![("STRIDE", 12.0), ("RANK_STEP", 0.0)],
        Layout::Resolve,
    ));
    out.push(resolve_variant(
        "resolve-approximate",
        "the drawer's resolve, approximate arm",
        true,
        bound(LOOP_BOUND),
        resolve.clone(),
        "fs_resolve",
        vec![("STRIDE", 7.0), ("RANK_STEP", 0.0)],
        Layout::Resolve,
    ));
    out.push(resolve_variant(
        "resolve-counting",
        "the drawer's resolve that counts its ranks, made when a trace is first drawn",
        true,
        bound(LOOP_BOUND),
        resolve.clone(),
        "fs_resolve",
        vec![("STRIDE", 12.0), ("RANK_STEP", 1.0)],
        Layout::Resolve,
    ));
    out.push(resolve_variant(
        "resolve-116",
        "the resolve at the loop bound of 116, its state in storage (only N differs)",
        false,
        bound(116),
        resolve.clone(),
        "fs_resolve",
        vec![("STRIDE", 12.0), ("RANK_STEP", 0.0)],
        Layout::Resolve,
    ));
    out.push(resolve_variant(
        "private-116",
        "the resolve before its state moved to storage: N 116, its state in private memory",
        false,
        String::new(),
        private.clone(),
        "fs_resolve",
        vec![("STRIDE", 12.0)],
        Layout::Resolve,
    ));
    let mut private_512 = resolve_variant(
        "private-512",
        "the resolve before its state moved to storage, at N 512: its state in private memory",
        false,
        String::new(),
        private,
        "fs_resolve",
        vec![("STRIDE", 12.0)],
        Layout::Resolve,
    );
    assert_eq!(private_512.source.matches(PRIVATE_N).count(), 1);
    private_512.source = private_512.source.replace(PRIVATE_N, "const N: u32 = 512u;");
    out.push(private_512);
    out.push(resolve_variant(
        "resolve-nof64",
        "the resolve with the soft binary64 tier taken out (timing a compile only)",
        false,
        bound(LOOP_BOUND),
        stubbed,
        "fs_resolve",
        vec![("STRIDE", 12.0), ("RANK_STEP", 0.0)],
        Layout::Resolve,
    ));
    out.push(Variant {
        name: "lists-layer-exact-nof64",
        what: "the exact arm's path layer list pipeline with the soft binary64 tier taken out",
        default: false,
        prefix: String::new(),
        files: swapped(&LIST_FILES, "f64.wgsl", ("f64_stub.wgsl", F64_STUB)),
        source: concat(&swapped(&LIST_FILES, "f64.wgsl", ("f64_stub.wgsl", F64_STUB))),
        vertex: Some("vs_layer"),
        entry: "fs_layer",
        constants: vec![("EXACT", 1.0)],
        layout: Layout::Lists,
    });
    out.push(resolve_variant(
        "diag",
        "the diagnosis's fragment resolve (fs_diag), exact arm: every cut in one pipeline",
        false,
        bound(LOOP_BOUND),
        with_diag.clone(),
        "fs_diag",
        vec![("STRIDE", 12.0), ("RANK_STEP", 0.0)],
        Layout::Resolve,
    ));
    out.push(resolve_variant(
        "diag-peel64",
        "the diagnosis's peel by the core's own depths (fs_peel64), exact arm",
        false,
        bound(LOOP_BOUND),
        with_diag.clone(),
        "fs_peel64",
        vec![("STRIDE", 12.0), ("RANK_STEP", 0.0)],
        Layout::Resolve,
    ));
    out.push(resolve_variant(
        "diag-wg",
        "the diagnosis's compute resolve (cs_diag_wg), exact arm: a pixel a workgroup",
        false,
        bound(LOOP_BOUND),
        with_diag,
        "cs_diag_wg",
        vec![("STRIDE", 12.0), ("RANK_STEP", 0.0)],
        Layout::Compute,
    ));
    out
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn layout_of(device: &wgpu::Device, layout: Layout) -> wgpu::BindGroupLayout {
    use wgpu::BufferBindingType::{Storage, Uniform};
    use wgpu::ShaderStages as S;
    let ro = Storage { read_only: true };
    let rw = Storage { read_only: false };
    let entries: Vec<wgpu::BindGroupLayoutEntry> = match layout {
        Layout::Lists => vec![
            layout_entry(0, S::VERTEX | S::FRAGMENT, Uniform),
            layout_entry(1, S::VERTEX | S::FRAGMENT, ro),
            layout_entry(2, S::VERTEX, ro),
            layout_entry(3, S::FRAGMENT, ro),
            layout_entry(4, S::FRAGMENT, rw),
            layout_entry(5, S::FRAGMENT, rw),
            layout_entry(6, S::FRAGMENT, rw),
            layout_entry(7, S::FRAGMENT, rw),
        ],
        Layout::Resolve | Layout::Compute => {
            let stage = if layout == Layout::Resolve {
                S::FRAGMENT
            } else {
                S::COMPUTE
            };
            vec![
                layout_entry(0, stage, Uniform),
                layout_entry(1, stage, rw),
                layout_entry(2, stage, rw),
                layout_entry(3, stage, rw),
                layout_entry(4, stage, rw),
                layout_entry(5, stage, ro),
                layout_entry(6, stage, ro),
                layout_entry(7, stage, ro),
                layout_entry(8, stage, ro),
            ]
        }
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("drawer diag"),
        entries: &entries,
    })
}

fn pipeline_layout(device: &wgpu::Device, group: &wgpu::BindGroupLayout) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(group)],
        immediate_size: 0,
    })
}

fn compute_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            zero_initialize_workgroup_memory: true,
        },
        cache: None,
    })
}

/// What one pipeline's making took.
#[derive(Clone, Debug)]
pub struct CompileReading {
    pub adapter: String,
    pub driver: String,
    pub software: bool,
    pub timestamps: bool,
    /// `create_shader_module` (wgpu's own parse and validation).
    pub module: Duration,
    /// `create_render_pipeline` or `create_compute_pipeline` (the driver's compile, where it
    /// compiles at creation).
    pub pipeline: Duration,
    /// Its first draw or dispatch, of one pixel or workgroup with every binding zero (where a
    /// software adapter compiles a fragment stage), submission to completion.
    pub first_draw: Option<Duration>,
}

/// Variant `name` made on the device a timed drawer opens ([`device::open_timed`]: the drawer's
/// limits, and its timestamps where offered), alone in this process; with `draw`, drawn once.
pub fn compile(name: &str, software: bool, draw: bool) -> Result<CompileReading, String> {
    let v = variants()
        .into_iter()
        .find(|v| v.name == name)
        .ok_or_else(|| format!("no pipeline named {name}"))?;
    let door = if software {
        Door::Software
    } else {
        Door::Ordinary
    };
    let opened = device::open_timed(door).map_err(|e| e.to_string())?;
    let device = &opened.device;
    let group_layout = layout_of(device, v.layout);
    let layout = pipeline_layout(device, &group_layout);
    let t = Instant::now();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(v.name),
        source: wgpu::ShaderSource::Wgsl(v.source.as_str().into()),
    });
    let module_time = t.elapsed();
    enum Made {
        Render(wgpu::RenderPipeline),
        Compute(wgpu::ComputePipeline),
    }
    let t = Instant::now();
    let made = match v.layout {
        Layout::Compute => Made::Compute(compute_pipeline(
            device,
            &layout,
            &module,
            v.entry,
            &v.constants,
        )),
        Layout::Lists | Layout::Resolve => Made::Render(pipeline(
            device,
            &layout,
            &module,
            v.vertex.expect("a render pipeline's vertex stage"),
            v.entry,
            &v.constants,
            if v.layout == Layout::Lists {
                wgpu::ColorWrites::empty()
            } else {
                wgpu::ColorWrites::ALL
            },
        )),
    };
    let pipeline_time = t.elapsed();
    let first_draw = if draw {
        let zeros = |usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("drawer diag zeros"),
                size: 256,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniform = zeros(wgpu::BufferUsages::UNIFORM);
        let count = if v.layout == Layout::Lists { 8 } else { 9 };
        let storage: Vec<wgpu::Buffer> = (1..count)
            .map(|_| zeros(wgpu::BufferUsages::STORAGE))
            .collect();
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &uniform,
                offset: 0,
                size: std::num::NonZeroU64::new(super::PARAM_BYTES),
            }),
        }];
        for (k, b) in storage.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: k as u32 + 1,
                resource: b.as_entire_binding(),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("drawer diag zeros"),
            layout: &group_layout,
            entries: &entries,
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("drawer diag target"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        match &made {
            Made::Compute(p) => {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(p);
                pass.set_bind_group(0, &group, &[0]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            Made::Render(p) => {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(p);
                pass.set_bind_group(0, &group, &[0]);
                if v.layout == Layout::Lists {
                    pass.draw(0..6, 0..1);
                } else {
                    pass.draw(0..3, 0..1);
                }
            }
        }
        let t = Instant::now();
        let index = opened.queue.submit(Some(encoder.finish()));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .map_err(|e| e.to_string())?;
        Some(t.elapsed())
    } else {
        None
    };
    Ok(CompileReading {
        adapter: opened.info.name.clone(),
        driver: opened.info.driver_info.clone(),
        software: opened.info.device_type == wgpu::DeviceType::Cpu,
        timestamps: device.features().contains(wgpu::Features::TIMESTAMP_QUERY),
        module: module_time,
        pipeline: pipeline_time,
        first_draw,
    })
}

/// The diagnosis's pipelines on one device, made the first time a drawer there asks.
struct Pipes {
    module: wgpu::ShaderModule,
    render: [OnceLock<wgpu::RenderPipeline>; 2],
    peel64: [OnceLock<wgpu::RenderPipeline>; 2],
    compute_layout: wgpu::BindGroupLayout,
    compute_pipeline_layout: wgpu::PipelineLayout,
    compute: [OnceLock<wgpu::ComputePipeline>; 2],
}

fn constants(arm: super::Arm) -> [(&'static str, f64); 2] {
    [
        ("STRIDE", f64::from(arm.record_words())),
        ("RANK_STEP", 0.0),
    ]
}

impl Drawer {
    /// A drawer as [`Drawer::open`] opens one (`software`: on the testing door's adapter), on a
    /// device of its own that also writes timestamps where the adapter offers them
    /// ([`super::Tuning::split_passes`] then reads each pass's GPU time).
    pub fn open_timed(software: bool, width: u32, height: u32) -> Result<Drawer, OpenError> {
        let door = if software {
            Door::Software
        } else {
            Door::Ordinary
        };
        Drawer::with_device(device::open_timed(door)?, width, height)
    }

    /// Whether its device writes timestamps.
    pub fn timestamps(&self) -> bool {
        self.opened
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
    }

    /// Frame draws resolved by `diag/diag.wgsl` (`(code, argument)`: [`FULL`] and the rest, or
    /// [`WORKGROUP`]) instead of the drawer's own resolve; `None`, the drawer's own. A reported
    /// or traced draw is refused while one is set.
    pub fn set_diag(&mut self, diag: Option<(u32, u32)>) {
        self.diag = diag;
    }

    fn diag_pipes(&self) -> Arc<Pipes> {
        static ALL: Mutex<Vec<(usize, Arc<Pipes>)>> = Mutex::new(Vec::new());
        let key = Arc::as_ptr(&self.opened.drawer) as usize;
        let mut all = ALL.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, p)) = all.iter().find(|(k, _)| *k == key) {
            return Arc::clone(p);
        }
        let device = &self.opened.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("drawer diag"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}{DIAG}", resolve_source(LOOP_BOUND)).into(),
            ),
        });
        let compute_layout = layout_of(device, Layout::Compute);
        let compute_pipeline_layout = pipeline_layout(device, &compute_layout);
        let p = Arc::new(Pipes {
            module,
            render: [OnceLock::new(), OnceLock::new()],
            peel64: [OnceLock::new(), OnceLock::new()],
            compute_layout,
            compute_pipeline_layout,
            compute: [OnceLock::new(), OnceLock::new()],
        });
        all.push((key, Arc::clone(&p)));
        p
    }

    /// What this draw's diagnosis changes ([`super::BenchDraw`]).
    pub(super) fn bench_draw(&self, ask: Ask) -> Result<BenchDraw, DrawError> {
        let Some((code, arg)) = self.diag else {
            return Ok(BenchDraw::default());
        };
        if ask != Ask::Frame {
            return Err(DrawError::Invalid(
                "a diagnosis's resolve draws frames only (no leaves, no trace)".into(),
            ));
        }
        let pipes = self.diag_pipes();
        let device = &self.opened.device;
        let constants = constants(self.arm);
        let window = [code, arg, 0, 0];
        if code == WORKGROUP {
            let p = pipes.compute[self.arm.index()].get_or_init(|| {
                compute_pipeline(
                    device,
                    &pipes.compute_pipeline_layout,
                    &pipes.module,
                    "cs_diag_wg",
                    &constants,
                )
            });
            return Ok(BenchDraw {
                resolve: None,
                window,
                compute: Some((p.clone(), pipes.compute_layout.clone())),
            });
        }
        let own = code == PEEL && arg & OWN != 0;
        let (slot, entry) = if own {
            (&pipes.peel64[self.arm.index()], "fs_peel64")
        } else {
            (&pipes.render[self.arm.index()], "fs_diag")
        };
        let p = slot.get_or_init(|| {
            pipeline(
                device,
                &self.pipes.resolve_pipeline_layout,
                &pipes.module,
                "vs_full",
                entry,
                &constants,
                wgpu::ColorWrites::ALL,
            )
        });
        Ok(BenchDraw {
            resolve: Some(p.clone()),
            window: [code, arg & !OWN, 0, 0],
            compute: None,
        })
    }

    /// Every pixel's fragments as the drawer's count pass counts them (this drawer's arm), rows
    /// top first: one counting pass of every tile per pixel, nothing listed or resolved.
    pub fn pixel_counts(&mut self, data: &PreparedData) -> Result<Vec<u64>, DrawError> {
        self.check(data)?;
        let binding = self.opened.limits.max_storage_buffer_binding_size;
        let table_chunk = (binding / 4).clamp(1, u64::from(u32::MAX) / u64::from(TABLE_CHUNKS));
        let tables = upload::pack(
            data,
            (binding / 4) as usize,
            (table_chunk * u64::from(TABLE_CHUNKS)) as usize,
        )
        .map_err(unsupported)?;
        let chunks: Vec<wgpu::Buffer> = tables
            .chunks
            .iter()
            .map(|c| self.storage("drawer chunk", &c.words))
            .collect::<Result<_, _>>()?;
        let grid = self.grid;
        let (w, h) = self.size();
        let count = grid.tiles();
        let every: Vec<Vec<u32>> = tables
            .chunks
            .iter()
            .map(|c| tiles::instances(&grid, c, None, 1, false).remove(0))
            .collect();
        let every_buffers: Vec<wgpu::Buffer> = every
            .iter()
            .map(|i| self.storage("drawer instances", i))
            .collect::<Result<_, _>>()?;
        let recount: Vec<u32> = (1..=count as u32).collect();
        let member = self.storage("drawer recount", &recount)?;
        let words = count as u64 * (1 + 4096);
        let counters = self.scratch_buffer(
            "drawer pixel counters",
            "every tile's per-pixel counts",
            words * 8,
        )?;
        let pool = self.scratch_buffer("drawer diag pool", "a counting pass's pool", 16)?;
        let pool_records = self.pool_records() as u32;
        let params = self.params(
            &tables
                .chunks
                .iter()
                .map(|c| {
                    let mut p = [0u32; 16];
                    p[..10].copy_from_slice(&[
                        w,
                        h,
                        grid.tiles_x,
                        MODE_COUNT_PIXELS,
                        0,
                        pool_records,
                        0,
                        c.first,
                        0,
                        count as u32,
                    ]);
                    p
                })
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
                    (&pool, 16),
                )
            })
            .collect();
        let draws: Vec<(Kind, &wgpu::BindGroup, usize, u32)> = tables
            .chunks
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let per = if c.kind == Kind::Layers { 2 } else { 1 };
                (c.kind, &groups[k], k, (every[k].len() / per) as u32)
            })
            .collect();
        let mut encoder = self.encoder();
        encoder.clear_buffer(&counters, 0, None);
        encoder.clear_buffer(&self.control, 0, None);
        self.lists_pass(&mut encoder, &draws, None);
        let read = self.read(
            encoder,
            &[
                (&counters, count as u64 * 8, count as u64 * 4096 * 8),
                (&self.control, 0, CONTROL_WORDS as u64 * 4),
            ],
        )?;
        self.refusal(&read[1], data)?;
        let mut out = vec![0u64; (w * h) as usize];
        for t in 0..count {
            let r = grid.tile(t);
            for ly in 0..64u32 {
                for lx in 0..64u32 {
                    let (x, y) = (r.x + lx, r.y + ly);
                    if x < w && y < h {
                        let i = (t * 4096 + (ly * 64 + lx) as usize) * 2;
                        out[(y * w + x) as usize] =
                            u64::from(read[0][i]) | u64::from(read[0][i + 1]) << 32;
                    }
                }
            }
        }
        Ok(out)
    }
}
