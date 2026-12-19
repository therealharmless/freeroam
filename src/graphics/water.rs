//! Water rendering system

use crate::graphics::camera::Camera;
use wgpu::{*, util::DeviceExt};
use glam::{Vec2, Vec3, Mat4};

/// Water rendering system
pub struct WaterRenderer {
    // Pipelines
    water_pipeline: RenderPipeline,
    underwater_pipeline: RenderPipeline,

    // Bind group layouts
    water_bind_group_layout: BindGroupLayout,

    // Bind groups
    water_bind_group: BindGroup,

    // Textures
    normal_map_0: Texture,
    normal_map_1: Texture,
    normal_view_0: TextureView,
    normal_view_1: TextureView,
    foam_texture: Texture,
    foam_view: TextureView,
    caustics_texture: Texture,
    caustics_view: TextureView,
    reflection_texture: Option<Texture>,
    refraction_texture: Option<Texture>,

    // Samplers
    linear_sampler: Sampler,
    repeat_sampler: Sampler,

    // Uniforms
    water_uniform: WaterUniform,
    water_buffer: Buffer,

    // Water properties
    water_level: f32,
    wave_amplitude: f32,
    wave_frequency: f32,
    wave_speed: f32,
    water_color_shallow: Vec3,
    water_color_deep: Vec3,
    fresnel_power: f32,
    fresnel_scale: f32,
    refractive_index: f32,
}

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
    water_color_deep: [f32; 3],
    fresnel_power: f32,
    fresnel_scale: f32,
    refractive_index: f32,
    depth_scale: f32,
    _padding: [f32; 2],
}

impl WaterRenderer {
    pub fn new(device: &Device, format: TextureFormat) -> Self {
        // Create bind group layout
        let water_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Water Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Normal map 0
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Normal map 1
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Foam texture
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Caustics texture
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Reflection texture
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Refraction texture
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Depth texture
                BindGroupLayoutEntry {
                    binding: 7,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Samplers
                BindGroupLayoutEntry {
                    binding: 8,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // Create placeholder textures
        let normal_map_0 = Self::create_normal_map(device, 512, 512, "Water Normal 0");
        let normal_view_0 = normal_map_0.create_view(&TextureViewDescriptor::default());

        let normal_map_1 = Self::create_normal_map(device, 512, 512, "Water Normal 1");
        let normal_view_1 = normal_map_1.create_view(&TextureViewDescriptor::default());

        let foam_texture = Self::create_placeholder_texture(device, 512, 512, TextureFormat::Rgba8Unorm, "Water Foam");
        let foam_view = foam_texture.create_view(&TextureViewDescriptor::default());

        let caustics_texture = Self::create_placeholder_texture(device, 512, 512, TextureFormat::Rgba8Unorm, "Water Caustics");
        let caustics_view = caustics_texture.create_view(&TextureViewDescriptor::default());

        // Samplers
        let linear_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Water Linear Sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            ..Default::default()
        });

        let repeat_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Water Repeat Sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        // Uniform buffer
        let water_uniform = WaterUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            view: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 0.0],
            time: 0.0,
            water_level: 0.0,
            wave_amplitude: 0.5,
            wave_frequency: 1.0,
            wave_speed: 1.0,
            water_color_shallow: [0.1, 0.4, 0.6],
            water_color_deep: [0.0, 0.1, 0.3],
            fresnel_power: 5.0,
            fresnel_scale: 1.0,
            refractive_index: 1.33,
            depth_scale: 10.0,
            _padding: [0.0, 0.0],
        };

        let water_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Water Uniform Buffer"),
            size: std::mem::size_of::<WaterUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let water_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Water Bind Group"),
            layout: &water_bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: water_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&normal_view_0),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&normal_view_1),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&foam_view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(&caustics_view),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(&foam_view), // Placeholder
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::TextureView(&foam_view), // Placeholder
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::TextureView(&foam_view), // Placeholder for depth
                },
                BindGroupEntry {
                    binding: 8,
                    resource: BindingResource::Sampler(&linear_sampler),
                },
            ],
        });

        // Create pipelines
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
            bind_group_layouts: &[&water_bind_group_layout],
            push_constant_ranges: &[],
        });

        let water_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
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
                cull_mode: Some(Face::Back),
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let underwater_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Underwater Shader"),
            source: ShaderSource::Wgsl(
                r#"
                @vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
                    let pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
                    return vec4<f32>(pos[idx], 0.0, 1.0);
                }
                @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 0.2, 0.4, 1.0); }
            "#
                .into(),
            ),
        });

        let underwater_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Underwater Layout"),
            bind_group_layouts: &[&water_bind_group_layout],
            push_constant_ranges: &[],
        });

        let underwater_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Underwater Pipeline"),
            layout: Some(&underwater_layout),
            vertex: VertexState {
                module: &underwater_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &underwater_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format: TextureFormat::Bgra8UnormSrgb,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            water_pipeline,
            underwater_pipeline,
            water_bind_group_layout,
            water_bind_group,
            normal_map_0,
            normal_map_1,
            normal_view_0,
            normal_view_1,
            foam_texture,
            foam_view,
            caustics_texture,
            caustics_view,
            reflection_texture: None,
            refraction_texture: None,
            linear_sampler,
            repeat_sampler,
            water_uniform,
            water_buffer,
            water_level: 0.0,
            wave_amplitude: 0.5,
            wave_frequency: 1.0,
            wave_speed: 1.0,
            water_color_shallow: Vec3::new(0.1, 0.4, 0.6),
            water_color_deep: Vec3::new(0.0, 0.1, 0.3),
            fresnel_power: 5.0,
            fresnel_scale: 1.0,
            refractive_index: 1.33,
        }
    }

    fn create_placeholder_texture(device: &Device, width: u32, height: u32, format: TextureFormat, label: &str) -> Texture {
        device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_normal_map(device: &Device, width: u32, height: u32, label: &str) -> Texture {
        // Create a procedural normal map would be better
        Self::create_placeholder_texture(device, width, height, TextureFormat::Rgba8Unorm, label)
    }

    /// Update water parameters
    pub fn update(&mut self, camera: &Camera, time: &crate::engine::time::Time, queue: &Queue) {
        self.water_uniform.view_proj = camera.view_proj_matrix().to_cols_array_2d();
        self.water_uniform.view = camera.view_matrix().to_cols_array_2d();
        self.water_uniform.camera_pos = camera.position.into();
        self.water_uniform.time = time.total_seconds();
        self.water_uniform.water_level = self.water_level;
        self.water_uniform.wave_amplitude = self.wave_amplitude;
        self.water_uniform.wave_frequency = self.wave_frequency;
        self.water_uniform.wave_speed = self.wave_speed;
        self.water_uniform.water_color_shallow = self.water_color_shallow.into();
        self.water_uniform.water_color_deep = self.water_color_deep.into();
        self.water_uniform.fresnel_power = self.fresnel_power;
        self.water_uniform.fresnel_scale = self.fresnel_scale;
        self.water_uniform.refractive_index = self.refractive_index;

        queue.write_buffer(&self.water_buffer, 0, bytemuck::bytes_of(&self.water_uniform));
    }

    /// Render water plane
    pub fn render(&self, render_pass: &mut RenderPass<'_>) {
        render_pass.set_pipeline(&self.water_pipeline);
        render_pass.set_bind_group(0, &self.water_bind_group, &[]);
        // Draw full-screen quad or water mesh
        render_pass.draw(0..6, 0..1); // 2 triangles
    }

    /// Set water level
    pub fn set_water_level(&mut self, level: f32) {
        self.water_level = level;
    }

    /// Check if camera is underwater
    pub fn is_camera_underwater(&self, camera: &Camera) -> bool {
        camera.position.y < self.water_level
    }
}

/// Water vertex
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

/// Water plane mesh generator
pub struct WaterMesh {
    vertices: Vec<WaterVertex>,
    indices: Vec<u32>,
}

impl WaterMesh {
    /// Create a water plane mesh with given size and tessellation
    pub fn new(size: f32, tessellation: u32) -> Self {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let half = size * 0.5;
        let step = size / tessellation as f32;

        for z in 0..=tessellation {
            for x in 0..=tessellation {
                let px = -half + x as f32 * step;
                let pz = -half + z as f32 * step;
                let u = x as f32 / tessellation as f32;
                let v = z as f32 / tessellation as f32;

                vertices.push(WaterVertex {
                    position: [px, 0.0, pz],
                    uv: [u, v],
                });
            }
        }

        let stride = tessellation + 1;
        for gz in 0..tessellation {
            for gx in 0..tessellation {
                let a = gz * stride + gx;
                let b = gz * stride + gx + 1;
                let c = (gz + 1) * stride + gx;
                let d = (gz + 1) * stride + gx + 1;

                indices.push(a);
                indices.push(c);
                indices.push(b);
                indices.push(b);
                indices.push(c);
                indices.push(d);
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

/// Ocean system for large bodies of water
pub struct OceanSystem {
    water_renderer: WaterRenderer,
    water_mesh: WaterMesh,
    tile_size: f32,
    tiles: Vec<OceanTile>,
}

struct OceanTile {
    position: Vec2,
    mesh: WaterMesh,
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
}

impl OceanSystem {
    pub fn new(device: &Device, _queue: &Queue, format: TextureFormat, tile_size: f32, grid_size: u32) -> Self {
        let water_renderer = WaterRenderer::new(device, format);
        let water_mesh = WaterMesh::new(tile_size, 64);

        // Create buffers
        let _vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Vertex Buffer"),
            contents: bytemuck::cast_slice(&water_mesh.vertices),
            usage: BufferUsages::VERTEX,
        });

        let _index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Index Buffer"),
            contents: bytemuck::cast_slice(&water_mesh.indices),
            usage: BufferUsages::INDEX,
        });

        let mut tiles = Vec::new();
        let half_grid = grid_size as i32 / 2;

        for gz in -half_grid..=half_grid {
            for gx in -half_grid..=half_grid {
                tiles.push(OceanTile {
                    position: Vec2::new(gx as f32, gz as f32),
                    mesh: WaterMesh::new(tile_size, 32), // Lower res for distant tiles
                    vertex_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&format!("Water Vertex Buffer {:?}", (gx, gz))),
                        contents: bytemuck::cast_slice(&water_mesh.vertices),
                        usage: BufferUsages::VERTEX,
                    }),
                    index_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&format!("Water Index Buffer {:?}", (gx, gz))),
                        contents: bytemuck::cast_slice(&water_mesh.indices),
                        usage: BufferUsages::INDEX,
                    }),
                    index_count: water_mesh.indices.len() as u32,
                });
            }
        }

        Self {
            water_renderer,
            water_mesh,
            tile_size,
            tiles,
        }
    }

    pub fn update(&mut self, camera: &Camera, time: &crate::engine::time::Time, queue: &Queue) {
        self.water_renderer.update(camera, time, queue);

        // Update visible tiles based on camera position
        // Tiles near camera use high-res mesh, far tiles use low-res
    }

    pub fn render(&self, render_pass: &mut RenderPass<'_>) {
        self.water_renderer.render(render_pass);
    }
}