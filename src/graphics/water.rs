//! Water rendering: a large radial water plane drawn in the transparent pass.
//!
//! The plane is defined in the XZ plane at y = 0. The vertex shader adds
//! `water_level` and the Gerstner wave displacement, so the mesh itself is static.
//! Bindings match `shaders/water.vert.wgsl` and `shaders/water.frag.wgsl`:
//! - group 0: camera, light, global and water uniforms
//! - group 1: normal maps, foam, caustics, reflection, refraction, depth placeholder
//!   and two samplers

use crate::graphics::camera::Camera;
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use wgpu::*;
use std::sync::Arc;

/// Water vertex: position in the XZ plane (y = 0) and texture UV.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WaterVertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
}

impl WaterVertex {
    pub fn desc() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: std::mem::size_of::<WaterVertex>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &[
                VertexAttribute { offset: 0, shader_location: 0, format: VertexFormat::Float32x3 },
                VertexAttribute { offset: 12, shader_location: 1, format: VertexFormat::Float32x2 },
            ],
        }
    }
}

/// Water plane mesh: a radial grid that is dense near the center and coarse far away.
pub struct WaterMesh {
    vertices: Vec<WaterVertex>,
    indices: Vec<u32>,
}

impl WaterMesh {
    /// Create a radial water plane around the world origin.
    /// Ring radius grows like (i / rings)^2.5, so vertices are close together near the center.
    pub fn radial(radius: f32, rings: u32, sectors: u32) -> Self {
        let mut vertices = Vec::with_capacity(((rings + 1) * (sectors + 1)) as usize);
        let mut indices = Vec::with_capacity((rings * sectors * 6) as usize);

        for i in 0..=rings {
            let t = i as f32 / rings as f32;
            let r = radius * t.powf(2.5);
            for j in 0..=sectors {
                let a = j as f32 / sectors as f32 * std::f32::consts::TAU;
                let x = r * a.cos();
                let z = r * a.sin();
                vertices.push(WaterVertex {
                    position: [x, 0.0, z],
                    uv: [x * 0.05, z * 0.05],
                });
            }
        }

        let stride = sectors + 1;
        for i in 0..rings {
            for j in 0..sectors {
                let a = i * stride + j;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                // Skip degenerate triangles at the center ring
                if i > 0 {
                    indices.extend_from_slice(&[a, c, b]);
                }
                indices.extend_from_slice(&[b, c, d]);
            }
        }

        Self { vertices, indices }
    }

    pub fn vertices(&self) -> &[WaterVertex] {
        &self.vertices
    }

    pub fn indices(&self) -> &[u32] {
        &self.indices
    }
}

/// Uniforms for the water shader. Layout matches `WaterUniform` in `water.vert.wgsl`
/// and `water.frag.wgsl` (224 bytes; vec3 fields are 16-byte aligned in WGSL).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WaterUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    time: f32,
    water_level: f32,
    wave_amplitude: f32,
    wave_frequency: f32,
    wave_speed: f32,
    water_color_shallow: [f32; 3],
    _pad_shallow: f32,
    water_color_deep: [f32; 3],
    fresnel_power: f32,
    fresnel_scale: f32,
    refractive_index: f32,
    depth_scale: f32,
    _pad_end: [f32; 5],
}

const _: () = assert!(std::mem::size_of::<WaterUniform>() == 224);

/// Water renderer: owns the pipeline, bind groups, buffers and water parameters.
pub struct WaterRenderer {
    pipeline: RenderPipeline,
    bind_group_0: BindGroup,
    bind_group_1: BindGroup,
    water_buffer: Buffer,
    uniform: WaterUniform,
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,

    water_level: f32,
    wave_amplitude: f32,
    wave_frequency: f32,
    wave_speed: f32,
    water_color_shallow: Vec3,
    water_color_deep: Vec3,
    fresnel_power: f32,
    fresnel_scale: f32,
    refractive_index: f32,
    depth_scale: f32,
}

impl WaterRenderer {
    /// Create the water renderer.
    /// `format` and `sample_count` must match the scene color target (HDR + MSAA).
    pub fn new(
        device: &Arc<Device>,
        queue: &Queue,
        format: TextureFormat,
        sample_count: u32,
        camera_buffer: &Buffer,
        light_buffer: &Buffer,
        global_buffer: &Buffer,
        water_level: f32,
    ) -> Self {
        // Group 0: camera, light, global, water uniforms
        let group0_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Water Uniform Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });

        // Group 1: water textures and samplers
        let texture_entry = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Sampler(SamplerBindingType::Filtering),
            count: None,
        };
        let group1_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Water Texture Layout"),
            entries: &[
                texture_entry(0), // normal map 0
                texture_entry(1), // normal map 1
                texture_entry(2), // foam
                texture_entry(3), // caustics
                texture_entry(4), // reflection
                texture_entry(5), // refraction
                texture_entry(6), // depth placeholder (unused by the shader)
                sampler_entry(7), // linear sampler
                sampler_entry(8), // repeat sampler
            ],
        });

        // Placeholder textures (Rgba8Unorm, linear values)
        let normal_0 = Self::create_texture(device, queue, "Water Normal 0", 1, 1, &[128, 128, 255, 255]);
        let normal_1 = Self::create_texture(device, queue, "Water Normal 1", 1, 1, &[128, 128, 255, 255]);
        let foam = Self::create_texture(device, queue, "Water Foam", 1, 1, &[0, 0, 0, 255]);
        let caustics = Self::create_texture(device, queue, "Water Caustics", 1, 1, &[0, 0, 0, 255]);
        let reflection = Self::create_sky_texture(device, queue, "Water Reflection");
        let refraction = Self::create_texture(device, queue, "Water Refraction", 1, 1, &[8, 40, 64, 255]);
        let depth_placeholder = Self::create_texture(device, queue, "Water Depth Placeholder", 1, 1, &[255, 255, 255, 255]);

        let linear_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Water Linear Sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Nearest,
            ..Default::default()
        });
        let repeat_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Water Repeat Sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let uniform = WaterUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            view: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 0.0],
            time: 0.0,
            water_level,
            wave_amplitude: 0.35,
            wave_frequency: 0.12,
            wave_speed: 1.2,
            water_color_shallow: [0.05, 0.28, 0.42],
            _pad_shallow: 0.0,
            water_color_deep: [0.01, 0.05, 0.12],
            fresnel_power: 5.0,
            fresnel_scale: 1.0,
            refractive_index: 1.33,
            depth_scale: 10.0,
            _pad_end: [0.0; 5],
        };

        let water_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Water Uniform Buffer"),
            size: std::mem::size_of::<WaterUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_0 = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Water Uniform Bind Group"),
            layout: &group0_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: light_buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: global_buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: water_buffer.as_entire_binding() },
            ],
        });

        let bind_group_1 = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Water Texture Bind Group"),
            layout: &group1_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&normal_0) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&normal_1) },
                BindGroupEntry { binding: 2, resource: BindingResource::TextureView(&foam) },
                BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&caustics) },
                BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&reflection) },
                BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&refraction) },
                BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&depth_placeholder) },
                BindGroupEntry { binding: 7, resource: BindingResource::Sampler(&linear_sampler) },
                BindGroupEntry { binding: 8, resource: BindingResource::Sampler(&repeat_sampler) },
            ],
        });

        // Pipeline
        let water_vertex = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Water Vertex Shader"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/water.vert.wgsl").into()),
        });
        let water_fragment = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Water Fragment Shader"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/water.frag.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Water Pipeline Layout"),
            bind_group_layouts: &[&group0_layout, &group1_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Water Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &water_vertex,
                entry_point: Some("vs_main"),
                buffers: &[WaterVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &water_fragment,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: CompareFunction::LessEqual,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Plane mesh: dense near the origin (test scene is in the 240 x 240 box near it)
        let mesh = WaterMesh::radial(4000.0, 200, 128);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Vertex Buffer"),
            contents: bytemuck::cast_slice(mesh.vertices()),
            usage: BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Index Buffer"),
            contents: bytemuck::cast_slice(mesh.indices()),
            usage: BufferUsages::INDEX,
        });

        Self {
            pipeline,
            bind_group_0,
            bind_group_1,
            water_buffer,
            uniform,
            vertex_buffer,
            index_buffer,
            index_count: mesh.indices().len() as u32,
            water_level,
            wave_amplitude: 0.35,
            wave_frequency: 0.12,
            wave_speed: 1.2,
            water_color_shallow: Vec3::new(0.05, 0.28, 0.42),
            water_color_deep: Vec3::new(0.01, 0.05, 0.12),
            fresnel_power: 5.0,
            fresnel_scale: 1.0,
            refractive_index: 1.33,
            depth_scale: 10.0,
        }
    }

    /// Create a small Rgba8Unorm texture from raw pixel bytes and return its view.
    fn create_texture(device: &Arc<Device>, queue: &Queue, label: &str, width: u32, height: u32, data: &[u8]) -> TextureView {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );
        texture.create_view(&TextureViewDescriptor::default())
    }

    /// A simple sky gradient used as the water reflection source: bright horizon, blue zenith.
    fn create_sky_texture(device: &Arc<Device>, queue: &Queue, label: &str) -> TextureView {
        const W: u32 = 4;
        const H: u32 = 64;
        let mut data = Vec::with_capacity((W * H * 4) as usize);
        for y in 0..H {
            // v = 0 is the zenith, v = 1 is the horizon (same mapping as calc_reflection_uv)
            let t = y as f32 / (H - 1) as f32;
            let r = 0.05 + 0.15 * t;
            let g = 0.12 + 0.24 * t;
            let b = 0.30 + 0.32 * t;
            for _ in 0..W {
                data.extend_from_slice(&[
                    (r * 255.0) as u8,
                    (g * 255.0) as u8,
                    (b * 255.0) as u8,
                    255,
                ]);
            }
        }
        Self::create_texture(device, queue, label, W, H, &data)
    }

    /// Update the water uniform from the camera and time
    pub fn update(&mut self, camera: &Camera, time: &crate::engine::time::Time, queue: &Queue) {
        self.uniform.view_proj = camera.view_proj_matrix().to_cols_array_2d();
        self.uniform.view = camera.view_matrix().to_cols_array_2d();
        self.uniform.camera_pos = camera.position.into();
        self.uniform.time = time.total_seconds();
        self.uniform.water_level = self.water_level;
        self.uniform.wave_amplitude = self.wave_amplitude;
        self.uniform.wave_frequency = self.wave_frequency;
        self.uniform.wave_speed = self.wave_speed;
        self.uniform.water_color_shallow = self.water_color_shallow.into();
        self.uniform.water_color_deep = self.water_color_deep.into();
        self.uniform.fresnel_power = self.fresnel_power;
        self.uniform.fresnel_scale = self.fresnel_scale;
        self.uniform.refractive_index = self.refractive_index;
        self.uniform.depth_scale = self.depth_scale;
        queue.write_buffer(&self.water_buffer, 0, bytemuck::bytes_of(&self.uniform));
    }

    /// Draw the water plane into the transparent pass
    pub fn render(&self, render_pass: &mut RenderPass<'_>) {
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group_0, &[]);
        render_pass.set_bind_group(1, &self.bind_group_1, &[]);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.set_index_buffer(self.index_buffer.slice(..), IndexFormat::Uint32);
        render_pass.draw_indexed(0..self.index_count, 0, 0..1);
    }

    /// Set water level (world height of the plane)
    #[allow(dead_code)]
    pub fn set_water_level(&mut self, level: f32) {
        self.water_level = level;
    }

    /// Check if camera is underwater
    #[allow(dead_code)]
    pub fn is_camera_underwater(&self, camera: &Camera) -> bool {
        camera.position.y < self.water_level
    }
}
