//! A conventional baseline for the drawer's cost (bench only): what the GPU does with a prepared
//! frame's mesh triangles drawn the ordinary way, on a device of its own, timed as the drawer is
//! timed (the vertices uploaded, the passes drawn, the frame read back, the CPU's wait included).
//! **A baseline, not a proposal**: it keeps nothing of the core's coverage at its 16 order points,
//! its per-pixel order, its ties or its compositing, so its frame is not the core's.
//!
//! - **opaque**: every triangle in one pass with a 32-bit depth buffer (nearer wins), its colour
//!   at its corners;
//! - **wboit**: weighted blended order-independent transparency (McGuire and Bavoil, 2013), the
//!   cheapest single-pass stand-in for see-through surfaces: the opaque triangles with depth, the
//!   see-through ones accumulated over that depth (RGBA16F weighted sums, R16F revealage) in one
//!   pass, then composited over the opaque frame in a full-frame pass.
//!
//! A triangle's depth is its plane read at each corner, scaled into the depth buffer's range over
//! the frame's corners; its colour its flat colour, or its colour planes read at each corner.
//! Path layers and point blocks are not drawn (the reading counts them).

use std::time::{Duration, Instant};

use arachne_core::prepared::PreparedData;
use wgpu::util::DeviceExt;

use crate::device::{Door, bench_device};

const SHADER: &str = r#"
struct V {
    @builtin(position) pos: vec4<f32>,
    @location(0) colour: vec4<f32>,
}

@vertex
fn vs(@location(0) at: vec3<f32>, @location(1) colour: vec4<f32>) -> V {
    var v: V;
    v.pos = vec4<f32>(at, 1.0);
    v.colour = colour;
    return v;
}

@fragment
fn fs_opaque(v: V) -> @location(0) vec4<f32> {
    return vec4<f32>(v.colour.rgb, 1.0);
}

struct Sums {
    @location(0) sum: vec4<f32>,
    @location(1) reveal: vec4<f32>,
}

@fragment
fn fs_accumulate(v: V) -> Sums {
    let a = v.colour.a;
    let w = a * clamp(3000.0 * pow(1.0 - v.pos.z, 3.0), 0.01, 3000.0);
    var s: Sums;
    s.sum = vec4<f32>(v.colour.rgb * a, a) * w;
    s.reveal = vec4<f32>(a);
    return s;
}

@group(0) @binding(0) var sums: texture_2d<f32>;
@group(0) @binding(1) var reveals: texture_2d<f32>;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(pos.xy);
    let s = textureLoad(sums, at, 0);
    let r = textureLoad(reveals, at, 0).r;
    return vec4<f32>(s.rgb / max(s.a, 0.00001), 1.0 - r);
}
"#;

/// One timed lap: its wall time (the upload, the passes, the read-back and the CPU's wait), and
/// each pass's time between the GPU's timestamps where the device writes them.
#[derive(Clone, Debug, PartialEq)]
pub struct Lap {
    pub wall: Duration,
    pub passes: Vec<(String, Option<Duration>)>,
}

/// The baseline of one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub adapter: String,
    pub timestamps: bool,
    pub triangles: u64,
    pub opaque_triangles: u64,
    /// The rows it does not draw.
    pub layers: u64,
    pub blocks: u64,
    /// The first lap of each (its pipelines' first draw), then the timed laps.
    pub opaque_first: Duration,
    pub opaque: Vec<Lap>,
    pub wboit_first: Duration,
    pub wboit: Vec<Lap>,
}

/// `data`'s triangles drawn both ways, `laps` timed laps each after one untimed; `software`
/// picks the testing door's adapter, as the drawer under measurement does.
pub fn measure(data: &PreparedData, software: bool, laps: usize) -> Result<Reading, String> {
    let door = if software {
        Door::Software
    } else {
        Door::Ordinary
    };
    let (device, queue, adapter, granted) = bench_device(door, wgpu::Features::TIMESTAMP_QUERY)?;
    let timestamps = granted.contains(wgpu::Features::TIMESTAMP_QUERY);
    let [w, h] = data.size;
    // Each corner: clip x, y, z in [0, 1] (nearer smaller), and its colour (straight, alpha).
    let read_plane = |p: &[f64; 4], x: f64, y: f64| p[0] + p[1] * x + p[2] * y;
    let mut depths = Vec::with_capacity(data.triangles.len() * 3);
    for t in &data.triangles {
        for c in t.corners {
            depths.push(read_plane(&t.depth, c[0] as f64 / 256.0, c[1] as f64 / 256.0));
        }
    }
    let lo = depths.iter().copied().filter(|d| d.is_finite()).fold(f64::INFINITY, f64::min);
    let hi = depths.iter().copied().filter(|d| d.is_finite()).fold(f64::NEG_INFINITY, f64::max);
    let span = if hi > lo { hi - lo } else { 1.0 };
    let mut opaque: Vec<[f32; 7]> = Vec::new();
    let mut clear: Vec<[f32; 7]> = Vec::new();
    for (i, t) in data.triangles.iter().enumerate() {
        let alpha = if t.colour == 0 {
            f64::from(t.flat[3]) / 255.0
        } else {
            t.alpha
        };
        for (k, c) in t.corners.iter().enumerate() {
            let (x, y) = (c[0] as f64 / 256.0, c[1] as f64 / 256.0);
            let rgb: [f64; 3] = if t.colour == 0 {
                // Premultiplied bytes: back to straight colour.
                let a = f64::from(t.flat[3]).max(1.0);
                std::array::from_fn(|j| f64::from(t.flat[j]) / a)
            } else {
                std::array::from_fn(|j| read_plane(&t.channels[j], x, y).clamp(0.0, 1.0))
            };
            let z = ((depths[3 * i + k] - lo) / span).clamp(0.0, 1.0);
            let v = [
                (x / f64::from(w) * 2.0 - 1.0) as f32,
                (1.0 - y / f64::from(h) * 2.0) as f32,
                z as f32,
                rgb[0] as f32,
                rgb[1] as f32,
                rgb[2] as f32,
                alpha.clamp(0.0, 1.0) as f32,
            ];
            if t.opaque {
                opaque.push(v);
            } else {
                clear.push(v);
            }
        }
    }
    let all: Vec<[f32; 7]> = opaque.iter().chain(clear.iter()).copied().collect();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bench baseline"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let texture = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    use wgpu::TextureFormat as F;
    use wgpu::TextureUsages as U;
    let target = texture("bench baseline target", F::Rgba8Unorm, U::RENDER_ATTACHMENT | U::COPY_SRC);
    let depth = texture("bench baseline depth", F::Depth32Float, U::RENDER_ATTACHMENT);
    let sums = texture("bench baseline sums", F::Rgba16Float, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING);
    let reveals = texture("bench baseline reveals", F::R16Float, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING);
    let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
    let (target_view, depth_view, sums_view, reveals_view) =
        (view(&target), view(&depth), view(&sums), view(&reveals));
    let empty_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let texture_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let composite_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bench baseline composite"),
        entries: &[texture_entry(0), texture_entry(1)],
    });
    let composite_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bench baseline composite"),
        layout: &composite_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&sums_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&reveals_view),
            },
        ],
    });
    let composite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&composite_group_layout)],
        immediate_size: 0,
    });
    let vertex_layout = [Some(wgpu::VertexBufferLayout {
        array_stride: 28,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4],
    })];
    let depth_state = |write: bool| wgpu::DepthStencilState {
        format: F::Depth32Float,
        depth_write_enabled: Some(write),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    };
    let add = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let keep_unrevealed = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::OneMinusSrc,
        operation: wgpu::BlendOperation::Add,
    };
    let geometry = |label: &str, fs: &str, targets: &[Option<wgpu::ColorTargetState>], write: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&empty_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &vertex_layout,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fs),
                compilation_options: Default::default(),
                targets,
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(depth_state(write)),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let opaque_pipe = geometry(
        "bench baseline opaque",
        "fs_opaque",
        &[Some(wgpu::ColorTargetState {
            format: F::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })],
        true,
    );
    let accumulate_pipe = geometry(
        "bench baseline accumulate",
        "fs_accumulate",
        &[
            Some(wgpu::ColorTargetState {
                format: F::Rgba16Float,
                blend: Some(wgpu::BlendState {
                    color: add,
                    alpha: add,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: F::R16Float,
                blend: Some(wgpu::BlendState {
                    color: keep_unrevealed,
                    alpha: keep_unrevealed,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ],
        false,
    );
    let composite_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bench baseline composite"),
        layout: Some(&composite_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_full"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_composite"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: F::Rgba8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let align = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let padded = (u64::from(w) * 4).div_ceil(align) * align;
    let stamps = 6u32;
    let query = timestamps.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("bench baseline stamps"),
            ty: wgpu::QueryType::Timestamp,
            count: stamps,
        })
    });
    let period = f64::from(queue.get_timestamp_period());
    // One lap: the vertices uploaded, the passes, the frame read back; `wboit` the three passes,
    // else the one opaque pass of every triangle.
    let lap = |wboit: bool| -> Result<Lap, String> {
        let t = Instant::now();
        let contents: &[[f32; 7]] = if wboit { &opaque } else { &all };
        let vertices = |v: &[[f32; 7]]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bench baseline vertices"),
                contents: bytemuck::cast_slice(if v.is_empty() { &[[0f32; 7]][..] } else { v }),
                usage: wgpu::BufferUsages::VERTEX,
            })
        };
        let first = vertices(contents);
        let second = vertices(&clear);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench baseline read-back"),
            size: padded * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let resolved = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench baseline stamps resolved"),
            size: u64::from(stamps) * 8,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stamp_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench baseline stamps read"),
            size: u64::from(stamps) * 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let writes = |k: u32| {
            query.as_ref().map(|q| wgpu::RenderPassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: Some(2 * k),
                end_of_pass_write_index: Some(2 * k + 1),
            })
        };
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let mut names = vec!["opaque pass (depth-buffered)".to_string()];
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: writes(0),
                multiview_mask: None,
            });
            pass.set_pipeline(&opaque_pipe);
            pass.set_vertex_buffer(0, first.slice(..));
            pass.draw(0..contents.len() as u32, 0..1);
        }
        if wboit {
            names.push("accumulation pass (see-through triangles)".into());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &sums_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &reveals_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    occlusion_query_set: None,
                    timestamp_writes: writes(1),
                    multiview_mask: None,
                });
                pass.set_pipeline(&accumulate_pipe);
                pass.set_vertex_buffer(0, second.slice(..));
                pass.draw(0..clear.len() as u32, 0..1);
            }
            names.push("composite pass".into());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: writes(2),
                multiview_mask: None,
            });
            pass.set_pipeline(&composite_pipe);
            pass.set_bind_group(0, &composite_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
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
        let used = 2 * names.len() as u32;
        if let Some(q) = &query {
            encoder.resolve_query_set(q, 0..used, &resolved, 0);
            encoder.copy_buffer_to_buffer(&resolved, 0, &stamp_read, 0, u64::from(used) * 8);
        }
        let index = queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .map_err(|e| e.to_string())?;
        receiver
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let frame = slice.get_mapped_range().map_err(|e| e.to_string())?.to_vec();
        staging.unmap();
        let wall = t.elapsed();
        std::hint::black_box(&frame);
        let mut times: Vec<Option<Duration>> = vec![None; names.len()];
        if query.is_some() {
            let slice = stamp_read.slice(..u64::from(used) * 8);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = sender.send(r);
            });
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|e| e.to_string())?;
            receiver
                .recv()
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            let bytes = slice.get_mapped_range().map_err(|e| e.to_string())?.to_vec();
            stamp_read.unmap();
            let tick = |k: usize| {
                u64::from_le_bytes(bytes[8 * k..8 * k + 8].try_into().expect("8 bytes"))
            };
            for (p, time) in times.iter_mut().enumerate() {
                let ticks = tick(2 * p + 1).saturating_sub(tick(2 * p));
                *time = Some(Duration::from_secs_f64(ticks as f64 * period * 1e-9));
            }
        }
        Ok(Lap {
            wall,
            passes: names.into_iter().zip(times).collect(),
        })
    };
    let opaque_first = lap(false)?.wall;
    let opaque_laps = (0..laps.max(1)).map(|_| lap(false)).collect::<Result<Vec<_>, _>>()?;
    let wboit_first = lap(true)?.wall;
    let wboit_laps = (0..laps.max(1)).map(|_| lap(true)).collect::<Result<Vec<_>, _>>()?;
    Ok(Reading {
        adapter: format!("{} ({})", adapter.name, adapter.driver_info),
        timestamps,
        triangles: data.triangles.len() as u64,
        opaque_triangles: (opaque.len() / 3) as u64,
        layers: data.layers.len() as u64,
        blocks: data.blocks.len() as u64,
        opaque_first,
        opaque: opaque_laps,
        wboit_first,
        wboit: wboit_laps,
    })
}
