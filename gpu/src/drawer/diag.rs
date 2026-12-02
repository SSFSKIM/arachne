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
    /// The list passes' with the counted probe's buffer at binding 8, written by its vertex and
    /// fragment stages (the vertex stage's writes outside WebGPU's core: bench only), or by its
    /// fragment stage alone.
    Counted,
    CountedFragment,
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
    for (name, what, layout, vertex) in [
        (
            "lists-layer-counted-exact",
            "the path layer list pipeline with every loop, bound and quad counted (exact arm)",
            Layout::Counted,
            true,
        ),
        (
            "lists-layer-counted-approximate",
            "the path layer list pipeline with every loop, bound and quad counted (approximate)",
            Layout::Counted,
            true,
        ),
        (
            "lists-layer-counted-fragment",
            "the counted path layer list pipeline without its vertex counts (exact arm)",
            Layout::CountedFragment,
            false,
        ),
    ] {
        out.push(Variant {
            name,
            what,
            default: false,
            prefix: String::new(),
            files: LIST_FILES.to_vec(),
            source: counted_lists(vertex).source,
            vertex: Some("vs_layer"),
            entry: "fs_layer",
            constants: vec![("EXACT", if name.ends_with("approximate") { 0.0 } else { 1.0 })],
            layout,
        });
    }
    for (producer, vs, fs) in [
        ("tri", "vs_tri", "fs_tri"),
        ("layer", "vs_layer", "fs_layer"),
        ("block", "vs_block", "fs_block"),
    ] {
        out.push(Variant {
            name: leak(format!("lists-{producer}-discard-first")),
            what: "the list pipeline with its fragment entry leaving on its first line",
            default: false,
            prefix: String::new(),
            files: LIST_FILES.to_vec(),
            source: discard_first_lists(),
            vertex: Some(vs),
            entry: fs,
            constants: vec![("EXACT", 1.0)],
            layout: Layout::Lists,
        });
        out.push(Variant {
            name: leak(format!("lists-{producer}-empty-fragment")),
            what: "the drawer's vertex entry with an empty fragment entry (every fragment discarded)",
            default: false,
            prefix: String::new(),
            files: LIST_FILES.to_vec(),
            source: empty_fragment_lists(),
            vertex: Some(vs),
            entry: leak(format!("{fs}_empty")),
            constants: vec![("EXACT", 1.0)],
            layout: Layout::Lists,
        });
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
        Layout::Lists | Layout::Counted | Layout::CountedFragment => {
            let mut e = vec![
                layout_entry(0, S::VERTEX | S::FRAGMENT, Uniform),
                layout_entry(1, S::VERTEX | S::FRAGMENT, ro),
                layout_entry(2, S::VERTEX, ro),
                layout_entry(3, S::FRAGMENT, ro),
                layout_entry(4, S::FRAGMENT, rw),
                layout_entry(5, S::FRAGMENT, rw),
                layout_entry(6, S::FRAGMENT, rw),
                layout_entry(7, S::FRAGMENT, rw),
            ];
            if layout == Layout::Counted {
                e.push(layout_entry(8, S::VERTEX | S::FRAGMENT, rw));
            } else if layout == Layout::CountedFragment {
                e.push(layout_entry(8, S::FRAGMENT, rw));
            }
            e
        }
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
        Layout::Lists | Layout::Resolve | Layout::Counted | Layout::CountedFragment => {
            Made::Render(pipeline(
            device,
            &layout,
            &module,
            v.vertex.expect("a render pipeline's vertex stage"),
            v.entry,
            &v.constants,
            if v.layout != Layout::Resolve {
                wgpu::ColorWrites::empty()
            } else {
                wgpu::ColorWrites::ALL
            },
        ))
        }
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
        // The counted probe's buffer: room for its sites and producers, none for layers.
        let words = counted_lists(v.layout == Layout::Counted).layers_at() as u64;
        let storage: Vec<wgpu::Buffer> = (1..count)
            .map(|k| {
                if k == 8 && matches!(v.layout, Layout::Counted | Layout::CountedFragment) {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("drawer diag counters"),
                        size: words * 4,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    })
                } else {
                    zeros(wgpu::BufferUsages::STORAGE)
                }
            })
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
                if v.layout != Layout::Resolve {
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

/// The words each site keeps in the counters' buffer ([`counted_lists`]): its most counted in
/// one invocation (a loop's iterations, a bound's value); that invocation's pixel x, y and item
/// (its row in the producer's table: a path layer's index); the counts summed, low word then
/// high; the invocations that reached it with a count.
pub const SITE_WORDS: usize = 7;

/// The bounds a counted draw reads at each path layer's fragment in scope, kept as sites after
/// the loops: the edges its band lists (what `classify`, `layer_mask` and the exact cover loop
/// over), its gradient row's runs (`gradient_colour`'s loop), its gradient's stops (`walker`'s),
/// and its paint's kind plus one (0 one colour, 1 linear gradient, 2 lit).
pub const BOUND_SITES: [&str; 4] = [
    "bound: band edges (coverage.wgsl band_of)",
    "bound: gradient runs in the row (paint.wgsl gradient_colour)",
    "bound: gradient stops (paint.wgsl walker)",
    "bound: paint kind + 1 (lists.wgsl layer_colour)",
];

/// The producers, in the order of their words below.
pub const PRODUCERS: [&str; 3] = ["triangles", "layers", "blocks"];

/// Per producer, the fragments a counted draw emitted (counted or listed) and those of them not
/// whole (`FULL` unset).
pub const KIND_WORDS: [&str; 2] = ["emitted", "partial"];

/// Per producer, what its vertex stage made (where the device lets a vertex stage write
/// storage): its vertices; those whose position is not finite or lies past 4 in either
/// coordinate (two viewports' widths beyond the frame's edge); its widest quad, in pixels, and
/// that quad's item; the most of each side its quads were built from (a triangle's or a block's
/// box, a layer's box clipped to the instance's tile row: `x0`, `x1` the box's left and right,
/// `y0`, `y1` the row's top and bottom before the bottom is raised to the top); its quads built
/// inverted (a right side left of the left, a bottom above the top: an empty row); the most tile
/// row plus one (layers; 0 elsewhere); its quads.
pub const VERTEX_WORDS: [&str; 11] = [
    "vertices",
    "bad_vertices",
    "extent_max",
    "extent_item",
    "x0_max",
    "x1_max",
    "y0_max",
    "y1_max",
    "inverted_quads",
    "row_max",
    "quads",
];

/// Per path layer, its vertex stage's words as [`VERTEX_WORDS`] (without the widest quad's
/// item), then its fragments in scope, the most band edges, gradient runs and stops they read,
/// the paint kinds they saw (bit `1 << kind`), and its fragments emitted and not whole.
pub const LAYER_PROBE: [&str; 17] = [
    "vertices",
    "bad_vertices",
    "extent_max",
    "x0_max",
    "x1_max",
    "y0_max",
    "y1_max",
    "inverted_quads",
    "row_max",
    "quads",
    "in_scope",
    "band_edges_max",
    "runs_max",
    "stops_max",
    "paint_kinds",
    "emitted",
    "partial",
];

/// The counted list module ([`counted_lists`]) and where its words lie in the counters' buffer:
/// [`SITE_WORDS`] per site, [`KIND_WORDS`] then [`VERTEX_WORDS`] per producer, then
/// [`LAYER_PROBE`] per path layer.
#[derive(Clone, Debug)]
pub struct Counted {
    pub source: String,
    /// `file:line` of each loop's header, in the module's order, then [`BOUND_SITES`].
    pub sites: Vec<String>,
    /// Whether its vertex stages write their quads' words.
    pub vertex: bool,
}

impl Counted {
    pub fn kinds_at(&self) -> usize {
        self.sites.len() * SITE_WORDS
    }

    pub fn vertex_at(&self) -> usize {
        self.kinds_at() + PRODUCERS.len() * KIND_WORDS.len()
    }

    pub fn layers_at(&self) -> usize {
        self.vertex_at() + PRODUCERS.len() * VERTEX_WORDS.len()
    }
}

const COUNTED_POSTLUDE: &str = r#"
// The counted draw's own (bench only): `drawer/diag.rs`'s `counted_lists`.
const CTR_SITES: u32 = @SITES@u;
const CTR_BAND: u32 = @BAND@u;
const CTR_RUNS: u32 = @BAND@u + 1u;
const CTR_STOPS: u32 = @BAND@u + 2u;
const CTR_PAINT: u32 = @BAND@u + 3u;
const CTR_KINDS: u32 = @KINDS@u;
const CTR_VERTEX: u32 = @VERTEX@u;
const CTR_LAYERS: u32 = @LAYERS@u;
const CTR_NONE: u32 = 0xffffffffu;
var<private> ctr_n: array<u32, @SITES@>;
var<private> ctr_at: vec3<u32>;
@group(0) @binding(8) var<storage, read_write> ctr: array<atomic<u32>>;

fn ctr_flush() {
    for (var k = 0u; k < CTR_SITES; k++) {
        let v = ctr_n[k];
        if (v == 0u) {
            continue;
        }
        let b = k * @SITE_WORDS@u;
        if (v > atomicMax(&ctr[b], v)) {
            atomicStore(&ctr[b + 1u], ctr_at.x);
            atomicStore(&ctr[b + 2u], ctr_at.y);
            atomicStore(&ctr[b + 3u], ctr_at.z);
        }
        if (atomicAdd(&ctr[b + 4u], v) > 0xffffffffu - v) {
            atomicAdd(&ctr[b + 5u], 1u);
        }
        atomicAdd(&ctr[b + 6u], 1u);
    }
}

// Path layer `item`'s words, or CTR_NONE past the room made for them.
fn ctr_layer(item: u32) -> u32 {
    let n = arrayLength(&ctr);
    if (n < CTR_LAYERS || item >= (n - CTR_LAYERS) / @LAYER_WORDS@u) {
        return CTR_NONE;
    }
    return CTR_LAYERS + item * @LAYER_WORDS@u;
}

fn ctr_emit(kind: u32, row: u32, flags: u32) {
    let k = CTR_KINDS + @KIND_WORDS@u * min(kind, 2u);
    let partial = select(1u, 0u, (flags & FULL) != 0u);
    atomicAdd(&ctr[k], 1u);
    atomicAdd(&ctr[k + 1u], partial);
    if (kind == KIND_LAYER) {
        let r = ctr_layer(row);
        if (r != CTR_NONE) {
            atomicAdd(&ctr[r + 15u], 1u);
            atomicAdd(&ctr[r + 16u], partial);
        }
    }
}

fn ctr_layer_fragment(h: u32, at: vec2<u32>, item: u32) {
    let band = band_of(h, at.y).y;
    let kind = chunk[h + 2u] & 255u;
    var runs = 0u;
    var stops = 0u;
    if (kind == 1u) {
        let b = box_of(h);
        runs = chunk[chunk[h + 5u] + 2u * (at.y - b.y) + 1u];
        stops = chunk[chunk[h + 4u]];
    }
    ctr_n[CTR_BAND] = max(ctr_n[CTR_BAND], band);
    ctr_n[CTR_RUNS] = max(ctr_n[CTR_RUNS], runs);
    ctr_n[CTR_STOPS] = max(ctr_n[CTR_STOPS], stops);
    ctr_n[CTR_PAINT] = kind + 1u;
    let r = ctr_layer(item);
    if (r != CTR_NONE) {
        atomicAdd(&ctr[r + 10u], 1u);
        atomicMax(&ctr[r + 11u], band);
        atomicMax(&ctr[r + 12u], runs);
        atomicMax(&ctr[r + 13u], stops);
        atomicOr(&ctr[r + 14u], 1u << min(kind, 31u));
    }
}

// Whether a vertex's position is not finite, or past 4 in either coordinate.
fn ctr_bad(p: vec4<f32>) -> bool {
    let n = p.xy / p.w;
    let e = bitcast<vec2<u32>>(n) & vec2<u32>(0x7f800000u);
    return any(e == vec2<u32>(0x7f800000u)) || any(abs(n) > vec2<f32>(4.0));
}

fn ctr_vertex(kind: u32, item: u32, v: u32, x0: u32, y0: u32, x1: u32, y1: u32, row: u32, p: vec4<f32>) {
    let bad = select(0u, 1u, ctr_bad(p));
    let extent = max(select(0u, x1 - x0, x1 >= x0), select(0u, y1 - y0, y1 >= y0));
    let first = select(0u, 1u, v == 0u);
    let inverted = select(0u, first, x1 < x0 || y1 < y0);
    let g = CTR_VERTEX + @VERTEX_WORDS@u * min(kind, 2u);
    atomicAdd(&ctr[g], 1u);
    atomicAdd(&ctr[g + 1u], bad);
    if (extent > atomicMax(&ctr[g + 2u], extent)) {
        atomicStore(&ctr[g + 3u], item);
    }
    atomicMax(&ctr[g + 4u], x0);
    atomicMax(&ctr[g + 5u], x1);
    atomicMax(&ctr[g + 6u], y0);
    atomicMax(&ctr[g + 7u], y1);
    atomicAdd(&ctr[g + 8u], inverted);
    atomicMax(&ctr[g + 9u], row);
    atomicAdd(&ctr[g + 10u], first);
    if (kind == KIND_LAYER) {
        let r = ctr_layer(item);
        if (r != CTR_NONE) {
            atomicAdd(&ctr[r], 1u);
            atomicAdd(&ctr[r + 1u], bad);
            atomicMax(&ctr[r + 2u], extent);
            atomicMax(&ctr[r + 3u], x0);
            atomicMax(&ctr[r + 4u], x1);
            atomicMax(&ctr[r + 5u], y0);
            atomicMax(&ctr[r + 6u], y1);
            atomicAdd(&ctr[r + 7u], inverted);
            atomicMax(&ctr[r + 8u], row);
            atomicAdd(&ctr[r + 9u], first);
        }
    }
}
"#;

/// `lists.wgsl`'s lines a counted module hooks, each with what it becomes, and how many times
/// each is met: a fragment entry's pixel kept for its counts, its exits flushing them, a path
/// layer's bounds read where its header is, each fragment emitted counted.
pub const COUNTED_HOOKS: [(&str, &str, usize); 5] = [
    (
        "let at = pixel_of(in.pos);",
        "let at = pixel_of(in.pos); ctr_at = vec3<u32>(at.x, at.y, P.chunk_base + in.local);",
        3,
    ),
    ("discard;", "{ ctr_flush(); discard; }", 8),
    (
        "return vec4<u32>(0u);",
        "{ ctr_flush(); return vec4<u32>(0u); }",
        3,
    ),
    (
        "let h = in.local * LAYER_WORDS;",
        "let h = in.local * LAYER_WORDS; ctr_layer_fragment(h, at, P.chunk_base + in.local);",
        1,
    ),
    (
        "covered: Covered) {",
        "covered: Covered) { ctr_emit(kind, row, flags);",
        1,
    ),
];

/// Each vertex entry's return, and what a counted module with vertex counts makes of it.
pub const VERTEX_HOOKS: [(&str, &str, &str); 3] = [
    (
        "fn vs_tri(",
        "return VOut(quad(v, b.x, b.y, b.z, b.w), local);",
        "let ctr_p = quad(v, b.x, b.y, b.z, b.w); \
         ctr_vertex(KIND_TRI, P.chunk_base + local, v, b.x, b.y, b.z, b.w, 0u, ctr_p); \
         return VOut(ctr_p, local);",
    ),
    (
        "fn vs_block(",
        "return VOut(quad(v, b.x, b.y, b.z, b.w), local);",
        "let ctr_p = quad(v, b.x, b.y, b.z, b.w); \
         ctr_vertex(KIND_BLOCK, P.chunk_base + local, v, b.x, b.y, b.z, b.w, 0u, ctr_p); \
         return VOut(ctr_p, local);",
    ),
    (
        "fn vs_layer(",
        "return LayerOut(quad(v, b.x, y0, b.z, max(y0, y1)), local);",
        "let ctr_p = quad(v, b.x, y0, b.z, max(y0, y1)); \
         ctr_vertex(KIND_LAYER, P.chunk_base + local, v, b.x, y0, b.z, y1, row + 1u, ctr_p); \
         return LayerOut(ctr_p, local);",
    ),
];

/// The list module with a counter at the top of every loop's body (each `for`, `while` and
/// `loop` of [`LIST_FILES`], named by file and line), the bounds a path layer's loops read
/// ([`BOUND_SITES`]) at each of its fragments in scope, each invocation's counts flushed into
/// binding 8 at its exits (every `discard` and its entry's return); each fragment emitted
/// counted by producer and by layer; with `vertex`, each vertex entry's quad counted
/// ([`VERTEX_WORDS`], [`LAYER_PROBE`]). Its lines are the drawer's own, in place, its hooks
/// appended to them ([`COUNTED_HOOKS`], [`VERTEX_HOOKS`]), its declarations after them. Drawn
/// only while [`Drawer::set_probe`] sets [`Probe::Counted`]; the drawer's own pipelines are made
/// from [`LISTS`] as ever.
pub fn counted_lists(vertex: bool) -> Counted {
    let mut out = String::new();
    let mut sites = Vec::new();
    let mut entry = "";
    for (name, text) in LIST_FILES {
        for (i, line) in text.split_inclusive('\n').enumerate() {
            let body = line.trim_end_matches(['\n', '\r']);
            let ending = &line[body.len()..];
            let head = body.trim_start();
            let starts = ["for (", "for(", "loop {", "loop{", "while (", "while("]
                .iter()
                .any(|s| head.starts_with(*s));
            if starts && body.trim_end().ends_with('{') {
                let k = sites.len();
                sites.push(format!("{name}:{}", i + 1));
                out.push_str(body);
                out.push_str(&format!(
                    " ctr_n[{k}u] = ctr_n[{k}u] + select(1u, 0u, ctr_n[{k}u] == 0xffffffffu);"
                ));
                out.push_str(ending);
                continue;
            }
            if name != "lists.wgsl" {
                out.push_str(line);
                continue;
            }
            let mut hooked = body.to_string();
            for (from, to, _) in COUNTED_HOOKS {
                hooked = hooked.replace(from, to);
            }
            if let Some(&(start, _, _)) = VERTEX_HOOKS.iter().find(|h| head.starts_with(h.0)) {
                entry = start;
            }
            if vertex && let Some(&(_, from, to)) = VERTEX_HOOKS.iter().find(|h| h.0 == entry) {
                hooked = hooked.replace(from, to);
            }
            out.push_str(&hooked);
            out.push_str(ending);
        }
    }
    sites.extend(BOUND_SITES.iter().map(|s| s.to_string()));
    let mut counted = Counted {
        source: String::new(),
        sites,
        vertex,
    };
    let postlude = COUNTED_POSTLUDE
        .replace("@SITES@", &counted.sites.len().to_string())
        .replace("@BAND@", &(counted.sites.len() - BOUND_SITES.len()).to_string())
        .replace("@KINDS@", &counted.kinds_at().to_string())
        .replace("@VERTEX@", &counted.vertex_at().to_string())
        .replace("@LAYERS@", &counted.layers_at().to_string())
        .replace("@SITE_WORDS@", &SITE_WORDS.to_string())
        .replace("@KIND_WORDS@", &KIND_WORDS.len().to_string())
        .replace("@VERTEX_WORDS@", &VERTEX_WORDS.len().to_string())
        .replace("@LAYER_WORDS@", &LAYER_PROBE.len().to_string());
    out.push_str(&postlude);
    counted.source = out;
    counted
}

/// What a discard-first module makes of each fragment entry's first line ([`discard_first_lists`]).
pub const DISCARD_FIRST: &str =
    " if (P.mode != 0xffffffffu) { if (P.mode != 0xfffffffeu) { discard; } return vec4<u32>(0u); }";

/// The list module with every fragment entry (`fs_tri`, `fs_layer`, `fs_block`) leaving on its
/// first line, discarded, before it reads anything ([`DISCARD_FIRST`]: no mode is ever either
/// value, so a compiler cannot drop what follows): a pass drawn with it costs its vertex stage,
/// its rasterizer and its driver, and its fragments' launch alone. Drawn only while
/// [`Drawer::set_probe`] sets [`Probe::DiscardFirst`].
pub fn discard_first_lists() -> String {
    let mut out = String::new();
    for line in LISTS.split_inclusive('\n') {
        let body = line.trim_end_matches(['\n', '\r']);
        out.push_str(body);
        if body.starts_with("fn fs_") && body.ends_with('{') {
            out.push_str(DISCARD_FIRST);
        }
        out.push_str(&line[body.len()..]);
    }
    out
}

/// The empty fragment entries a probe appends to the list module ([`empty_fragment_lists`]).
const EMPTY_ENTRIES: &str = r#"
// The probe's empty fragment entries (bench only): `drawer/diag.rs`'s `empty_fragment_lists`.
@fragment
fn fs_tri_empty(in: VOut) -> @location(0) vec4<u32> {
    if (in.local != 0xffffffffu) {
        discard;
    }
    return vec4<u32>(0u);
}

@fragment
fn fs_layer_empty(in: LayerOut) -> @location(0) vec4<u32> {
    if (in.local != 0xffffffffu) {
        discard;
    }
    return vec4<u32>(0u);
}

@fragment
fn fs_block_empty(in: VOut) -> @location(0) vec4<u32> {
    if (in.local != 0xffffffffu) {
        discard;
    }
    return vec4<u32>(0u);
}
"#;

/// The list module with an empty fragment entry beside each of its own (`fs_tri_empty`,
/// `fs_layer_empty`, `fs_block_empty`: each fragment discarded, nothing read): drawn with the
/// drawer's own vertex entries, a pass costs its vertex stage, its rasterizer, its driver and the
/// smallest fragment stage, against [`discard_first_lists`], whose fragment stage leaves as early
/// but is still the whole entry, as large to compile and to hold. Drawn only while
/// [`Drawer::set_probe`] sets [`Probe::EmptyFragment`].
pub fn empty_fragment_lists() -> String {
    format!("{LISTS}{EMPTY_ENTRIES}")
}

/// One site's count over one pass ([`Drawer::take_counts`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SiteCount {
    /// `file:line` of the loop's header, or one of [`BOUND_SITES`].
    pub site: String,
    /// The most counted in one invocation, and that invocation's `[x, y, item]`.
    pub max: u32,
    pub at: [u32; 3],
    /// The counts summed over the pass's invocations, and the invocations that counted.
    pub sum: u64,
    pub invocations: u32,
}

/// The sites one pass reached, from the counters' words ([`SITE_WORDS`] a site, in `sites`'
/// order).
pub fn site_counts(sites: &[String], words: &[u32]) -> Vec<SiteCount> {
    sites
        .iter()
        .zip(words.chunks_exact(SITE_WORDS))
        .filter(|(_, w)| w[6] > 0)
        .map(|(site, w)| SiteCount {
            site: site.clone(),
            max: w[0],
            at: [w[1], w[2], w[3]],
            sum: u64::from(w[4]) | u64::from(w[5]) << 32,
            invocations: w[6],
        })
        .collect()
}

/// One split pass's words from a counted draw ([`Drawer::take_counts`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassCounts {
    /// The pass's step name ([`super::PassTime::name`]).
    pub pass: String,
    pub sites: Vec<SiteCount>,
    /// Per producer ([`PRODUCERS`]), [`KIND_WORDS`].
    pub fragments: [[u32; 2]; 3],
    /// Per producer, [`VERTEX_WORDS`], where the module counts its vertex stage.
    pub vertex: Option<[[u32; 11]; 3]>,
    /// Each path layer the pass reached, by its index, with [`LAYER_PROBE`].
    pub layers: Vec<(u32, [u32; 17])>,
}

/// `words` (one pass's counters' buffer) read as `counted` lays them out.
pub fn pass_counts(counted: &Counted, pass: &str, words: &[u32]) -> PassCounts {
    let at = |k: usize| words.get(k).copied().unwrap_or(0);
    let group = |base: usize, n: usize| -> Vec<u32> { (base..base + n).map(at).collect() };
    let fragments = std::array::from_fn(|p| {
        let g = group(counted.kinds_at() + p * KIND_WORDS.len(), KIND_WORDS.len());
        [g[0], g[1]]
    });
    let vertex = counted.vertex.then(|| {
        std::array::from_fn(|p| {
            let g = group(counted.vertex_at() + p * VERTEX_WORDS.len(), VERTEX_WORDS.len());
            std::array::from_fn(|k| g[k])
        })
    });
    let n = LAYER_PROBE.len();
    let layers = words
        .get(counted.layers_at()..)
        .unwrap_or(&[])
        .chunks_exact(n)
        .enumerate()
        .filter(|(_, w)| w.iter().any(|&x| x != 0))
        .map(|(k, w)| (k as u32, std::array::from_fn(|i| w[i])))
        .collect();
    PassCounts {
        pass: pass.to_string(),
        sites: site_counts(&counted.sites, words),
        fragments,
        vertex,
        layers,
    }
}

/// What the list passes are drawn with while a probe is set ([`Drawer::set_probe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// [`counted_lists`], with its vertex counts where the device lets a vertex stage write
    /// storage (`wgpu::Features::VERTEX_WRITABLE_STORAGE`, which [`Drawer::open_timed`] asks
    /// for: outside WebGPU's core, bench only).
    Counted,
    /// [`discard_first_lists`].
    DiscardFirst,
    /// [`empty_fragment_lists`].
    EmptyFragment,
}

/// A probe's list pipelines on one device, made the first time a drawer there sets it.
pub(super) struct ProbePipes {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    lists: [[OnceLock<wgpu::RenderPipeline>; 3]; 2],
    counted: Option<Counted>,
    /// What its fragment entries' names add to the drawer's own (`_empty`, or nothing).
    suffix: &'static str,
}

impl ProbePipes {
    fn pipeline(
        &self,
        device: &wgpu::Device,
        arm: super::Arm,
        kind: usize,
    ) -> &wgpu::RenderPipeline {
        self.lists[arm.index()][kind].get_or_init(|| {
            let (vs, fs) = [
                ("vs_tri", "fs_tri"),
                ("vs_layer", "fs_layer"),
                ("vs_block", "fs_block"),
            ][kind];
            pipeline(
                device,
                &self.pipeline_layout,
                &self.module,
                vs,
                &format!("{fs}{}", self.suffix),
                &constants_of(arm),
                wgpu::ColorWrites::empty(),
            )
        })
    }
}

fn constants_of(arm: super::Arm) -> [(&'static str, f64); 1] {
    match arm {
        super::Arm::Exact => [("EXACT", 1.0)],
        super::Arm::Approximate => [("EXACT", 0.0)],
    }
}

/// A drawer's probe while one is set: its pipelines, a counted probe's buffer, and each split
/// pass's words read so far.
pub(super) struct ProbeState {
    pipes: Arc<ProbePipes>,
    buffer: Option<wgpu::Buffer>,
    readings: Mutex<Vec<(String, Vec<u32>)>>,
}

impl Drawer {
    fn probe_pipes(&self, probe: Probe) -> Arc<ProbePipes> {
        static ALL: Mutex<Vec<(usize, Probe, Arc<ProbePipes>)>> = Mutex::new(Vec::new());
        let key = Arc::as_ptr(&self.opened.drawer) as usize;
        let mut all = ALL.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, _, p)) = all.iter().find(|(k, q, _)| *k == key && *q == probe) {
            return Arc::clone(p);
        }
        let device = &self.opened.device;
        let (source, counted) = match probe {
            Probe::Counted => {
                let vertex = device
                    .features()
                    .contains(wgpu::Features::VERTEX_WRITABLE_STORAGE);
                let c = counted_lists(vertex);
                (c.source.clone(), Some(c))
            }
            Probe::DiscardFirst => (discard_first_lists(), None),
            Probe::EmptyFragment => (empty_fragment_lists(), None),
        };
        let layout = layout_of(
            device,
            match &counted {
                Some(c) if c.vertex => Layout::Counted,
                Some(_) => Layout::CountedFragment,
                None => Layout::Lists,
            },
        );
        let pipeline_layout = pipeline_layout(device, &layout);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("drawer probed lists"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let p = Arc::new(ProbePipes {
            layout,
            pipeline_layout,
            module,
            lists: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
            counted,
            suffix: if probe == Probe::EmptyFragment {
                "_empty"
            } else {
                ""
            },
        });
        all.push((key, probe, Arc::clone(&p)));
        p
    }

    /// The list passes drawn with `probe`'s pipelines, or with the drawer's own (`None`); a
    /// counted probe with room for `layers` path layers' words ([`LAYER_PROBE`]; a layer past
    /// them is counted in the sites and producers alone). Under
    /// [`super::Tuning::split_passes`] a counted probe's words are read after each pass
    /// ([`Drawer::take_counts`]). The drawer's own pipelines are untouched either way.
    pub fn set_probe(&mut self, probe: Option<Probe>, layers: usize) {
        let Some(probe) = probe else {
            self.probe = None;
            return;
        };
        let pipes = self.probe_pipes(probe);
        let buffer = pipes.counted.as_ref().map(|c| {
            let words = c.layers_at() + layers * LAYER_PROBE.len();
            self.opened.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("drawer probe counters"),
                size: (words as u64 * 4).max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        self.probe = Some(ProbeState {
            pipes,
            buffer,
            readings: Mutex::new(Vec::new()),
        });
    }

    /// Whether the counted probe's module counts its vertex stages here.
    pub fn counts_vertices(&self) -> Option<bool> {
        let state = self.probe.as_ref()?;
        state.pipes.counted.as_ref().map(|c| c.vertex)
    }

    /// The counts of each split pass a counted probe saw since it was set or last taken, the
    /// passes in order by their step names.
    pub fn take_counts(&mut self) -> Vec<PassCounts> {
        let Some(state) = &self.probe else {
            return Vec::new();
        };
        let Some(counted) = &state.pipes.counted else {
            return Vec::new();
        };
        let read = std::mem::take(&mut *state.readings.lock().unwrap_or_else(PoisonError::into_inner));
        read.into_iter()
            .map(|(name, words)| pass_counts(counted, &name, &words))
            .collect()
    }

    /// Each split pass's draws' GPU times under [`super::Tuning::split_draws`] since they were
    /// last taken: per pass, its step name and each draw's label and time.
    pub fn take_draw_times(&mut self) -> Vec<(String, Vec<(String, Duration)>)> {
        std::mem::take(&mut *self.draw_times.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// The count and list passes drawn inside `[x, y, width, height]` alone (clipped to the
    /// frame); `None`, the whole frame.
    pub fn set_scissor(&mut self, rect: Option<[u32; 4]>) {
        let (w, h) = self.size();
        self.scissor = rect.map(|[x, y, rw, rh]| {
            let (x, y) = (x.min(w), y.min(h));
            [x, y, rw.min(w - x), rh.min(h - y)]
        });
    }

    /// The bind group layout of the list passes, and a counted probe's buffer at binding 8.
    pub(super) fn lists_binding(&self) -> (&wgpu::BindGroupLayout, Option<&wgpu::Buffer>) {
        match &self.probe {
            Some(state) => (&state.pipes.layout, state.buffer.as_ref()),
            None => (&self.pipes.lists_layout, None),
        }
    }

    /// The list pipeline of producer `kind` for this drawer's arm: the probe's while one is
    /// set.
    pub(super) fn lists_pipeline(&self, kind: usize) -> &wgpu::RenderPipeline {
        match &self.probe {
            Some(state) => state.pipes.pipeline(&self.opened.device, self.arm, kind),
            None => &self.pipes.lists[self.arm.index()][kind],
        }
    }

    pub(super) fn scissor_pass(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some([x, y, w, h]) = self.scissor {
            pass.set_scissor_rect(x, y, w, h);
        }
    }

    /// After split step `name`: its draws' times kept where they were stamped apart; a counted
    /// probe's words read and cleared, kept where the step reached any.
    pub(super) fn after_pass(
        &self,
        name: &str,
        draws: Vec<(String, Duration)>,
    ) -> Result<(), DrawError> {
        if !draws.is_empty() {
            self.draw_times
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((name.to_string(), draws));
        }
        let Some((state, buffer)) = self
            .probe
            .as_ref()
            .and_then(|s| s.buffer.as_ref().map(|b| (s, b)))
        else {
            return Ok(());
        };
        let bytes = buffer.size();
        let staging = self.opened.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("drawer probe counters read"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.encoder();
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
        encoder.clear_buffer(buffer, 0, None);
        let index = self.opened.queue.submit(Some(encoder.finish()));
        let words = super::words_of(&self.map(&staging, index)?);
        if words.iter().any(|&w| w != 0) {
            state
                .readings
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((name.to_string(), words));
        }
        Ok(())
    }
}
