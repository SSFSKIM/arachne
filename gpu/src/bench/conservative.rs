//! The box against native conservative rasterisation (C5.4.9's rule 5): the drawer makes a mesh
//! triangle's fragments by drawing the triangle's box of whole pixels and testing each pixel
//! (`lists.wgsl`'s `vs_tri`); a native conservative rasteriser would visit only the pixels the
//! triangle touches. This draws a prepared frame's triangles both ways on a device of its own,
//! with a fragment stage that only counts, and reports the pixels each visits and its time.
//!
//! `CONSERVATIVE_RASTERIZATION` is outside WebGPU's core. It is requested here, on the bench
//! device alone ([`crate::device::bench_device`]), as a measurement: nothing that draws a frame
//! ever asks for it. Where the adapter does not offer it, the reading says so by name.

use std::time::{Duration, Instant};

use arachne_core::prepared::PreparedData;
use wgpu::util::DeviceExt;

use crate::device::{Door, bench_device};

/// The counting shader: each fragment adds one to `counts[0]`.
const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> counts: array<atomic<u32>, 2>;

@vertex
fn vs(@location(0) at: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(at, 0.5, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    atomicAdd(&counts[0], 1u);
    return vec4<f32>(0.0);
}
"#;

/// One way of drawing the triangles: the fragments its stage ran, and its draws' wall times
/// (submission to completion, the count's read-back apart).
#[derive(Clone, Debug, PartialEq)]
pub struct Visited {
    pub fragments: u64,
    pub laps: Vec<Duration>,
}

/// The reading, or why there is none.
#[derive(Clone, Debug, PartialEq)]
pub enum Reading {
    Unavailable {
        reason: String,
        adapter: String,
    },
    Measured {
        adapter: String,
        triangles: u64,
        /// The triangles' boxes' pixels, from the prepared frame's rows (what the drawer's
        /// triangle pass visits), and the same boxes drawn here.
        box_pixels: u64,
        boxes: Visited,
        /// The triangles themselves, drawn with conservative rasterisation, and drawn plainly
        /// (pixel centres), for scale.
        conservative: Visited,
        plain: Visited,
    },
}

/// The prepared frame's triangles, measured both ways, `laps` times each; `software` picks the
/// testing door's adapter, as the drawer under measurement does.
pub fn measure(data: &PreparedData, software: bool, laps: usize) -> Result<Reading, String> {
    let door = if software {
        Door::Software
    } else {
        Door::Ordinary
    };
    let (device, queue, adapter, granted) =
        bench_device(door, wgpu::Features::CONSERVATIVE_RASTERIZATION)?;
    let adapter = format!("{} ({})", adapter.name, adapter.driver_info);
    if !granted.contains(wgpu::Features::CONSERVATIVE_RASTERIZATION) {
        return Ok(Reading::Unavailable {
            reason: "the adapter does not offer CONSERVATIVE_RASTERIZATION (a feature outside \
                     WebGPU's core)"
                .into(),
            adapter,
        });
    }
    let [w, h] = data.size;
    // Corners are in 1/256 pixel, rows top first; clip space has y up.
    let clip = |x: f64, y: f64| -> [f32; 2] {
        [
            (x / 256.0 / f64::from(w) * 2.0 - 1.0) as f32,
            (1.0 - y / 256.0 / f64::from(h) * 2.0) as f32,
        ]
    };
    let mut tris: Vec<[f32; 2]> = Vec::with_capacity(data.triangles.len() * 3);
    let mut boxes: Vec<[f32; 2]> = Vec::with_capacity(data.triangles.len() * 6);
    let mut box_pixels = 0u64;
    for t in &data.triangles {
        for c in t.corners {
            tris.push(clip(c[0] as f64, c[1] as f64));
        }
        let [x0, y0, x1, y1] = t.bbox;
        box_pixels += u64::from(x1.saturating_sub(x0)) * u64::from(y1.saturating_sub(y0));
        let (a, b) = (
            clip(f64::from(x0) * 256.0, f64::from(y0) * 256.0),
            clip(f64::from(x1) * 256.0, f64::from(y1) * 256.0),
        );
        boxes.extend([
            [a[0], a[1]],
            [b[0], a[1]],
            [b[0], b[1]],
            [a[0], a[1]],
            [b[0], b[1]],
            [a[0], b[1]],
        ]);
    }
    let vertices = |label: &str, v: &[[f32; 2]]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(if v.is_empty() { &[[0f32; 2]][..] } else { v }),
            usage: wgpu::BufferUsages::VERTEX,
        })
    };
    let tri_buffer = vertices("bench triangles", &tris);
    let box_buffer = vertices("bench boxes", &boxes);
    let counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench counts"),
        size: 8,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench counts read-back"),
        size: 8,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench target"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bench counts"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bench counts"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: counts.as_entire_binding(),
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bench count"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = |conservative: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if conservative {
                "bench conservative"
            } else {
                "bench plain"
            }),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                })],
            }),
            primitive: wgpu::PrimitiveState {
                conservative,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let (plain_pipe, conservative_pipe) = (pipeline(false), pipeline(true));
    let run =
        |pipe: &wgpu::RenderPipeline, buffer: &wgpu::Buffer, n: u32| -> Result<Visited, String> {
            let mut out = Visited {
                fragments: 0,
                laps: Vec::new(),
            };
            for _ in 0..laps.max(1) {
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                encoder.clear_buffer(&counts, 0, None);
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &group, &[]);
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    if n > 0 {
                        pass.draw(0..n, 0..1);
                    }
                }
                let t = Instant::now();
                let index = queue.submit(Some(encoder.finish()));
                device
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(index),
                        timeout: None,
                    })
                    .map_err(|e| e.to_string())?;
                out.laps.push(t.elapsed());
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                encoder.copy_buffer_to_buffer(&counts, 0, &staging, 0, 8);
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
                let bytes = slice
                    .get_mapped_range()
                    .map_err(|e| e.to_string())?
                    .to_vec();
                staging.unmap();
                out.fragments =
                    u64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
            }
            Ok(out)
        };
    let boxes_visited = run(&plain_pipe, &box_buffer, boxes.len() as u32)?;
    let conservative = run(&conservative_pipe, &tri_buffer, tris.len() as u32)?;
    let plain = run(&plain_pipe, &tri_buffer, tris.len() as u32)?;
    Ok(Reading::Measured {
        adapter,
        triangles: data.triangles.len() as u64,
        box_pixels,
        boxes: boxes_visited,
        conservative,
        plain,
    })
}
