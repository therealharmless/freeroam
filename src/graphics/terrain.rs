//! Terrain rendering system with LOD and streaming

use crate::graphics::camera::Camera;
use crate::utils::noise::Perlin;
use wgpu::{*, util::DeviceExt};
use glam::{Vec2, Vec3, Vec4, Mat4};
use anyhow::Result;
use std::collections::HashMap;

/// Terrain tile/LOD chunk
#[derive(Debug)]
pub struct TerrainTile {
    pub position: Vec2,        // Tile coordinates (x, z)
    pub lod: u32,              // Level of detail (0 = highest)
    pub bounds: [Vec3; 2],     // Min, max world bounds
    pub vertex_buffer: Option<Buffer>,
    pub index_buffer: Option<Buffer>,
    pub index_count: u32,
    pub needs_upload: bool,
    pub vertices: Vec<TerrainVertex>,
    pub indices: Vec<u32>,
}

/// Terrain vertex
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],       // Vertex color for biome blending
    pub layer_weights: [f32; 4], // Texture layer weights (splat map)
}

/// Terrain configuration
#[derive(Debug, Clone)]
pub struct TerrainConfig {
    pub tile_size: f32,           // World size of each tile
    pub tile_resolution: u32,     // Vertices per tile edge (power of 2 + 1)
    pub max_lod: u32,             // Maximum LOD levels
    pub lod_distances: [f32; 5],  // Distance thresholds for each LOD
    pub height_scale: f32,        // Height multiplier
    pub uv_scale: f32,            // Texture tiling
    pub chunk_distance: u32,      // Render distance in chunks
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            tile_size: 256.0,
            tile_resolution: 65, // 65x65 = 4096 vertices per tile
            max_lod: 4,
            lod_distances: [128.0, 256.0, 512.0, 1024.0, 2048.0],
            height_scale: 250.0, // Hills up to about 75 m so terrain casts visible shadows
            uv_scale: 1.0 / 256.0,
            chunk_distance: 8,
        }
    }
}

/// Terrain render system
pub struct TerrainRenderer {
    pub config: TerrainConfig,
    pub tiles: HashMap<(i32, i32), TerrainTile>,
    pub heightmap: HeightmapSampler,

    // Pipelines
    pub terrain_pipeline: RenderPipeline,
    pub wireframe_pipeline: RenderPipeline,

    // Bind group layouts
    pub terrain_bind_group_layout: BindGroupLayout,
    pub material_bind_group_layout: BindGroupLayout,

    // Bind groups (per tile or global)
    pub terrain_bind_group: BindGroup,
    pub material_bind_group: BindGroup,

    // Textures
    pub splat_map: Texture,
    pub splat_view: TextureView,
    pub layer_textures: [Texture; 4], // Albedo for each layer
    pub layer_views: [TextureView; 4],

    // Samplers
    pub linear_sampler: Sampler,
    pub anisotropic_sampler: Sampler,

    // Uniforms
    pub terrain_uniform: TerrainUniform,
    pub terrain_buffer: Buffer,

    // Shadow mapping (one cascade fitted around the camera)
    #[allow(dead_code)]
    shadow_texture: Texture,
    pub shadow_view: TextureView,
    pub shadow_sampler: Sampler,
    pub shadow_uniform_buffer: Buffer,
    shadow_bind_group: BindGroup,
    shadow_pass_bind_group: BindGroup,
    _shadow_dummy_texture: Texture,
    pub shadow_pipeline: RenderPipeline,
    /// Layout for object shadow passes: binding 0 = shared shadow uniform, binding 1 = object model matrix
    pub object_shadow_layout: BindGroupLayout,

    // Frustum culling
    pub frustum_planes: [Vec4; 6],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowUniform {
    light_view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    _padding1: f32,
    tile_size: f32,
    height_scale: f32,
    uv_scale: f32,
    max_lod: u32,
    chunk_distance: u32,
    // Pad so lod_distances starts at offset 176 (16-byte alignment in WGSL)
    _padding2: [f32; 3],
    // Stride 16 bytes per vec4<f32> in WGSL; 8 floats = 2 vec4s
    lod_distances: [f32; 8],
    time: f32,
    // Pad the struct to 240 bytes to match WGSL
    _padding3: [f32; 7],
}

impl TerrainRenderer {
    pub fn new(device: &Device, queue: &Queue, format: TextureFormat, config: TerrainConfig, sample_count: u32, camera_buffer: &Buffer) -> Result<Self> {
        // Create bind group layouts
        let terrain_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Terrain Bind Group Layout"),
            entries: &[
                // Camera uniform (binding 0)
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
                // Terrain uniform (binding 1)
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let material_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Terrain Material Bind Group Layout"),
            entries: &[
                // Splat map
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Layer 0 albedo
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
                // Layer 1 albedo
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
                // Layer 2 albedo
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
                // Layer 3 albedo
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
                // Layer normals (array or separate)
                // Samplers
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // Create small solid-color placeholder textures (would load from assets)
        const PLACEHOLDER_SIZE: u32 = 16;
        let splat_map = Self::create_placeholder_texture(device, queue, PLACEHOLDER_SIZE, PLACEHOLDER_SIZE, TextureFormat::Rgba8Unorm, "Splat Map", [255, 255, 255, 255]);
        let splat_view = splat_map.create_view(&TextureViewDescriptor::default());

        let mut layer_textures = Vec::new();
        let mut layer_views = Vec::new();

        for i in 0..4 {
            let tex = Self::create_placeholder_texture(device, queue, PLACEHOLDER_SIZE, PLACEHOLDER_SIZE, TextureFormat::Rgba8UnormSrgb, &format!("Layer {} Albedo", i), [255, 255, 255, 255]);
            let view = tex.create_view(&TextureViewDescriptor::default());
            layer_textures.push(tex);
            layer_views.push(view);
        }

        // Samplers
        let linear_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Terrain Linear Sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            ..Default::default()
        });

        let anisotropic_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Terrain Anisotropic Sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        // Uniform buffer
        // Pad lod_distances to 8 elements for 16-byte alignment
        let mut lod_distances = [0.0; 8];
        lod_distances[..5].copy_from_slice(&config.lod_distances);

        let terrain_uniform = TerrainUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            view: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 0.0],
            _padding1: 0.0,
            tile_size: config.tile_size,
            height_scale: config.height_scale,
            uv_scale: config.uv_scale,
            max_lod: config.max_lod,
            chunk_distance: config.chunk_distance,
            _padding2: [0.0; 3],
            lod_distances,
            time: 0.0,
            _padding3: [0.0; 7],
        };

        let terrain_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Terrain Uniform Buffer"),
            size: std::mem::size_of::<TerrainUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let terrain_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Terrain Bind Group"),
            layout: &terrain_bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: terrain_buffer.as_entire_binding() },
            ],
        });

        // Create pipelines (placeholder shaders)
        let terrain_vertex = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Terrain Vertex Shader"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/terrain.vert.wgsl").into()),
        });

        let terrain_fragment = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Terrain Fragment Shader"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/terrain.frag.wgsl").into()),
        });

        // Shadow map resources: 4096 x 4096 keeps the same world texel size (about 0.2 m)
        // as the old 2048 map over 400 m, but covers an 800 m box
        let shadow_map_size: u32 = 4096;
        let shadow_texture = device.create_texture(&TextureDescriptor {
            label: Some("Terrain Shadow Map"),
            size: Extent3d { width: shadow_map_size, height: shadow_map_size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_texture.create_view(&TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Terrain Shadow Sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Nearest,
            // Lit when the stored occluder depth is >= the fragment depth (ref <= stored).
            compare: Some(CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_uniform = ShadowUniform { light_view_proj: Mat4::IDENTITY.to_cols_array_2d() };
        let shadow_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Terrain Shadow Uniform Buffer"),
            contents: bytemuck::bytes_of(&shadow_uniform),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let shadow_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Terrain Shadow Bind Group Layout"),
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
                    ty: BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension: TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let shadow_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Terrain Shadow Bind Group"),
            layout: &shadow_bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: shadow_uniform_buffer.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&shadow_view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&shadow_sampler) },
            ],
        });
        // The shadow pass writes to the shadow map, so it must not also bind it as a resource.
        // A 1x1 dummy depth texture fills binding 1 for that pass (the fragment stage is unused).
        let shadow_dummy_texture = device.create_texture(&TextureDescriptor {
            label: Some("Shadow Pass Dummy Depth"),
            size: Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_dummy_view = shadow_dummy_texture.create_view(&TextureViewDescriptor::default());
        let shadow_pass_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Terrain Shadow Pass Bind Group"),
            layout: &shadow_bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: shadow_uniform_buffer.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&shadow_dummy_view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&shadow_sampler) },
            ],
        });

        // Object shadow passes bind the shared shadow uniform plus the object's model matrix at group 0
        let object_shadow_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Object Shadow Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Terrain Pipeline Layout"),
            bind_group_layouts: &[&terrain_bind_group_layout, &material_bind_group_layout, &shadow_bind_group_layout],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Terrain Shadow Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &terrain_vertex,
                entry_point: Some("vs_shadow"),
                buffers: &[TerrainVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: None,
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
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
            multiview: None,
            cache: None,
        });

        let terrain_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Terrain Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &terrain_vertex,
                entry_point: Some("vs_main"),
                buffers: &[TerrainVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &terrain_fragment,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::REPLACE),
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
            multisample: MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let wireframe_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Terrain Wireframe Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &terrain_vertex,
                entry_point: Some("vs_main"),
                buffers: &[TerrainVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &terrain_fragment,
                entry_point: Some("fs_wireframe"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::REPLACE),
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
                polygon_mode: PolygonMode::Line,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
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

        // Heightmap sampler (procedural for now)
        let heightmap = HeightmapSampler::new(config.tile_size, config.height_scale);

        // Create material bind group
        let material_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Terrain Material Bind Group"),
            layout: &material_bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&splat_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&layer_views[0]) },
                BindGroupEntry { binding: 2, resource: BindingResource::TextureView(&layer_views[1]) },
                BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&layer_views[2]) },
                BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&layer_views[3]) },
                BindGroupEntry { binding: 5, resource: BindingResource::Sampler(&linear_sampler) },
            ],
        });

        Ok(Self {
            config,
            tiles: HashMap::new(),
            heightmap,
            terrain_pipeline,
            wireframe_pipeline,
            terrain_bind_group_layout,
            material_bind_group_layout,
            terrain_bind_group,
            material_bind_group,
            splat_map,
            splat_view,
            layer_textures: layer_textures.try_into().unwrap(),
            layer_views: layer_views.try_into().unwrap(),
            linear_sampler,
            anisotropic_sampler,
            terrain_uniform,
            terrain_buffer,
            shadow_texture,
            shadow_view,
            shadow_sampler,
            shadow_uniform_buffer,
            shadow_bind_group,
            shadow_pass_bind_group,
            _shadow_dummy_texture: shadow_dummy_texture,
            shadow_pipeline,
            object_shadow_layout,
            frustum_planes: [Vec4::ZERO; 6],
        })
    }

    /// Surface height of the rendered terrain mesh at (x, z)
    pub fn ground_height(&self, x: f32, z: f32) -> f32 {
        self.heightmap.mesh_height(x, z, self.config.tile_size, self.config.tile_resolution)
    }

    /// Fit the shadow projection around the camera and write the light matrix
    pub fn update_shadow(&self, queue: &Queue, camera: &Camera, light: &crate::graphics::light::DirectionalLight) {
        let fwd = camera.forward();
        let flat_fwd = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
        // Center the shadow box slightly ahead of the camera
        let center = camera.position + flat_fwd * 100.0;
        let eye = center - light.direction * 500.0;
        let view = Mat4::look_at_rh(eye, center, Vec3::Y);
        let half_extent = 400.0_f32;
        let proj = Mat4::orthographic_rh(-half_extent, half_extent, -half_extent, half_extent, 1.0, 1000.0);
        let vp = proj * view;
        let uniform = ShadowUniform { light_view_proj: vp.to_cols_array_2d() };
        queue.write_buffer(&self.shadow_uniform_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// Render terrain and object depth from the light's point of view into the shadow map.
    /// `draw_objects` runs in the same pass so objects write depth into the same map.
    pub fn render_shadow<'a>(&'a self, encoder: &'a mut CommandEncoder, draw_objects: impl FnOnce(&mut RenderPass<'a>)) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Terrain Shadow Pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, &self.terrain_bind_group, &[]);
        pass.set_bind_group(1, &self.material_bind_group, &[]);
        pass.set_bind_group(2, &self.shadow_pass_bind_group, &[]);

        for tile in self.tiles.values() {
            let (Some(vertex_buffer), Some(index_buffer)) = (&tile.vertex_buffer, &tile.index_buffer) else {
                continue;
            };
            if tile.index_count == 0 {
                continue;
            }
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..tile.index_count, 0, 0..1);
        }

        draw_objects(&mut pass);
    }

    fn create_placeholder_texture(device: &Device, queue: &Queue, width: u32, height: u32, format: TextureFormat, label: &str, fill: [u8; 4]) -> Texture {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // Fill with a solid color so the shader reads valid data
        let data: Vec<u8> = fill.iter().copied().cycle().take((width * height * 4) as usize).collect();
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );

        texture
    }

    /// Update visible tiles based on camera position
    pub fn update(&mut self, camera: &Camera, queue: &Queue) {
        // Update frustum planes
        let planes = camera.frustum_planes();
        self.frustum_planes = [
            Vec4::from(planes[0]),
            Vec4::from(planes[1]),
            Vec4::from(planes[2]),
            Vec4::from(planes[3]),
            Vec4::from(planes[4]),
            Vec4::from(planes[5]),
        ];

        // Determine visible tile coordinates
        let cam_tile_x = (camera.position.x / self.config.tile_size).floor() as i32;
        let cam_tile_z = (camera.position.z / self.config.tile_size).floor() as i32;
        let dist = self.config.chunk_distance as i32;

        // Collect tiles to keep
        let mut visible_tiles = std::collections::HashSet::new();

        // First pass: ensure all tiles exist
        for z in cam_tile_z - dist..=cam_tile_z + dist {
            for x in cam_tile_x - dist..=cam_tile_x + dist {
                visible_tiles.insert((x, z));

                if !self.tiles.contains_key(&(x, z)) {
                    let new_tile = self.create_tile(x, z);
                    self.tiles.insert((x, z), new_tile);
                }
            }
        }

        // Second pass: update LOD for visible tiles
        // Extract config data to avoid borrow conflict
        let lod_distances = self.config.lod_distances;
        let max_lod = self.config.max_lod;

        for coord in &visible_tiles {
            if let Some(tile) = self.tiles.get_mut(coord) {
                Self::update_tile_lod_static(tile, camera, lod_distances, max_lod);
            }
        }

        // Remove tiles outside render distance (or mark for unload)
        self.tiles.retain(|coord, _| visible_tiles.contains(coord));

        // Update uniform buffer
        self.terrain_uniform.view_proj = camera.view_proj_matrix().to_cols_array_2d();
        self.terrain_uniform.view = camera.view_matrix().to_cols_array_2d();
        self.terrain_uniform.camera_pos = camera.position.into();
        queue.write_buffer(&self.terrain_buffer, 0, bytemuck::bytes_of(&self.terrain_uniform));
    }

    fn create_tile(&self, tx: i32, tz: i32) -> TerrainTile {
        let world_x = tx as f32 * self.config.tile_size;
        let world_z = tz as f32 * self.config.tile_size;
        let res = self.config.tile_resolution;

        let mut vertices = Vec::with_capacity((res * res) as usize);
        let mut indices = Vec::with_capacity(((res - 1) * (res - 1) * 6) as usize);

        let half_tile = self.config.tile_size * 0.5;

        for z in 0..res {
            for x in 0..res {
                let ux = x as f32 / (res - 1) as f32;
                let uz = z as f32 / (res - 1) as f32;

                let wx = world_x + ux * self.config.tile_size - half_tile;
                let wz = world_z + uz * self.config.tile_size - half_tile;

                // Sample height
                let height = self.heightmap.sample(wx, wz);

                // Calculate normal (finite difference)
                let eps = self.config.tile_size / (res - 1) as f32;
                let hx = self.heightmap.sample(wx + eps, wz);
                let hz = self.heightmap.sample(wx, wz + eps);
                let normal = Vec3::new(height - hx, eps * 2.0, height - hz).normalize();

                // Biome color/weights (simplified)
                let biome = self.get_biome_weights(wx, wz);

                vertices.push(TerrainVertex {
                    position: [wx, height, wz],
                    normal: normal.into(),
                    uv: [ux * self.config.tile_size * self.config.uv_scale, uz * self.config.tile_size * self.config.uv_scale],
                    color: biome.color,
                    layer_weights: biome.weights,
                });
            }
        }

        // Generate indices
        for gz in 0..res - 1 {
            for gx in 0..res - 1 {
                let a = gz * res + gx;
                let b = gz * res + gx + 1;
                let c = (gz + 1) * res + gx;
                let d = (gz + 1) * res + gx + 1;

                indices.push(a);
                indices.push(c);
                indices.push(b);
                indices.push(b);
                indices.push(c);
                indices.push(d);
            }
        }

        let bounds = [
            Vec3::new(world_x - half_tile, -1000.0, world_z - half_tile),
            Vec3::new(world_x + half_tile, 1000.0, world_z + half_tile),
        ];

        TerrainTile {
            position: Vec2::new(tx as f32, tz as f32),
            lod: 0,
            bounds,
            vertex_buffer: None,
            index_buffer: None,
            index_count: indices.len() as u32,
            needs_upload: true,
            vertices,
            indices,
        }
    }

    #[allow(dead_code)]
    fn update_tile_lod(&self, tile: &mut TerrainTile, camera: &Camera) {
        Self::update_tile_lod_static(tile, camera, self.config.lod_distances, self.config.max_lod);
    }

    fn update_tile_lod_static(tile: &mut TerrainTile, camera: &Camera, lod_distances: [f32; 5], max_lod: u32) {
        let tile_center = (tile.bounds[0] + tile.bounds[1]) * 0.5;
        let dist = (camera.position - tile_center).length();

        // Find appropriate LOD
        let mut lod = 0usize;
        for (i, &lod_dist) in lod_distances.iter().enumerate() {
            if dist > lod_dist {
                lod = i + 1;
            } else {
                break;
            }
        }
        tile.lod = (lod.min(max_lod as usize)) as u32;
    }

    fn get_biome_weights(&self, x: f32, z: f32) -> BiomeData {
        // Simplified biome blending based on noise
        let _noise_val = self.heightmap.noise.get([x as f64 * 0.001, z as f64 * 0.001]);
        let h = self.heightmap.sample(x, z);

        // Determine biome weights (grass, dirt, rock, sand)
        let mut weights = [0.0, 0.0, 0.0, 0.0];
        let color;

        // Heights are relative to the world origin (height 0 = origin level)
        if h < 3.0 {
            // Beach/sand near the lowest ground
            weights[3] = 1.0;
            color = [0.72, 0.64, 0.46, 1.0];
        } else if h < 60.0 {
            // Grass
            weights[0] = 1.0;
            color = [0.22, 0.45, 0.15, 1.0];
        } else if h < 130.0 {
            // Dirt/forest
            weights[1] = 1.0;
            color = [0.35, 0.28, 0.19, 1.0];
        } else {
            // Rock
            weights[2] = 1.0;
            color = [0.45, 0.45, 0.45, 1.0];
        }

        BiomeData { weights, color }
    }

    /// Render visible tiles
    pub fn render(&self, render_pass: &mut RenderPass<'_>, wireframe: bool) {
        if wireframe {
            render_pass.set_pipeline(&self.wireframe_pipeline);
        } else {
            render_pass.set_pipeline(&self.terrain_pipeline);
        }

        render_pass.set_bind_group(0, &self.terrain_bind_group, &[]);
        render_pass.set_bind_group(1, &self.material_bind_group, &[]);
        render_pass.set_bind_group(2, &self.shadow_bind_group, &[]);

        // Render each tile
        for tile in self.tiles.values() {
            // Frustum culling
            if !self.tile_in_frustum(tile) {
                continue;
            }

            // Skip tiles that have not been uploaded yet
            let (Some(vertex_buffer), Some(index_buffer)) = (&tile.vertex_buffer, &tile.index_buffer) else {
                continue;
            };
            if tile.index_count == 0 {
                continue;
            }

            render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            render_pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
            render_pass.draw_indexed(0..tile.index_count, 0, 0..1);
        }
    }

    fn tile_in_frustum(&self, tile: &TerrainTile) -> bool {
        // Check AABB against frustum planes
        for plane in &self.frustum_planes {
            // Find positive corner
            let x = if plane.x > 0.0 { tile.bounds[1].x } else { tile.bounds[0].x };
            let y = if plane.y > 0.0 { tile.bounds[1].y } else { tile.bounds[0].y };
            let z = if plane.z > 0.0 { tile.bounds[1].z } else { tile.bounds[0].z };

            let distance = plane.x * x + plane.y * y + plane.z * z + plane.w;
            if distance < 0.0 {
                return false;
            }
        }
        true
    }

    /// Upload tile buffers to GPU
    pub fn upload_tiles(&mut self, device: &Device) {
        for tile in self.tiles.values_mut() {
            if tile.needs_upload {
                // Create vertex buffer
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("Terrain Vertex Buffer {:?}", tile.position)),
                    contents: bytemuck::cast_slice(&tile.vertices),
                    usage: BufferUsages::VERTEX,
                });

                // Create index buffer
                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("Terrain Index Buffer {:?}", tile.position)),
                    contents: bytemuck::cast_slice(&tile.indices),
                    usage: BufferUsages::INDEX,
                });

                tile.vertex_buffer = Some(vertex_buffer);
                tile.index_buffer = Some(index_buffer);
                tile.needs_upload = false;

                // Clear CPU data to save memory
                tile.vertices.clear();
                tile.indices.clear();
            }
        }
    }
}

impl TerrainVertex {
    pub fn desc() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: std::mem::size_of::<TerrainVertex>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &[
                VertexAttribute { offset: 0, shader_location: 0, format: VertexFormat::Float32x3 }, // position
                VertexAttribute { offset: 12, shader_location: 1, format: VertexFormat::Float32x3 }, // normal
                VertexAttribute { offset: 24, shader_location: 2, format: VertexFormat::Float32x2 }, // uv
                VertexAttribute { offset: 32, shader_location: 3, format: VertexFormat::Float32x4 }, // color
                VertexAttribute { offset: 48, shader_location: 4, format: VertexFormat::Float32x4 }, // layer_weights
            ],
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BiomeData {
    weights: [f32; 4],
    color: [f32; 4],
}

/// Procedural heightmap sampler
#[allow(dead_code)]
pub struct HeightmapSampler {
    tile_size: f32,
    height_scale: f32,
    noise: Perlin,
    origin_height: f32,
}

impl HeightmapSampler {
    pub fn new(tile_size: f32, height_scale: f32) -> Self {
        let noise = Perlin::new(42);
        let mut sampler = Self { tile_size, height_scale, noise, origin_height: 0.0 };
        // Shift the terrain so the height at the world origin is 0.
        // This keeps the start camera above the ground.
        sampler.origin_height = sampler.raw_height(0.0, 0.0);
        sampler
    }

    fn raw_height(&self, x: f32, z: f32) -> f32 {
        // Multi-octave noise for terrain
        let freq = 0.002;
        let mut height = 0.0;
        let mut amplitude = 1.0;
        let mut frequency = freq;

        for _ in 0..6 {
            let n = self.noise.get([(x * frequency) as f64, (z * frequency) as f64]) as f32;
            height += n * amplitude;
            amplitude *= 0.5;
            frequency *= 2.0;
        }

        // Add some large-scale features
        let large_scale = self.noise.get([x as f64 * 0.0001, z as f64 * 0.0001]) as f32;

        (height * 0.5 + large_scale * 0.15) * self.height_scale
    }

    pub fn sample(&self, x: f32, z: f32) -> f32 {
        self.raw_height(x, z) - self.origin_height
    }

    /// Height of the rendered terrain mesh at (x, z): exact interpolation over the tile grid triangles.
    pub fn mesh_height(&self, x: f32, z: f32, tile_size: f32, resolution: u32) -> f32 {
        let step = tile_size / (resolution.saturating_sub(1).max(1)) as f32;
        let half = tile_size * 0.5;
        // Grid points are at k * step - half in world space (same layout as create_tile)
        let gx = (x + half) / step;
        let gz = (z + half) / step;
        let x0 = gx.floor();
        let z0 = gz.floor();
        let fx = gx - x0;
        let fz = gz - z0;
        let wx0 = x0 * step - half;
        let wz0 = z0 * step - half;
        let ha = self.sample(wx0, wz0);
        let hb = self.sample(wx0 + step, wz0);
        let hc = self.sample(wx0, wz0 + step);
        let hd = self.sample(wx0 + step, wz0 + step);
        // Triangles are (a, c, b) and (b, c, d), diagonal b-c
        if fx + fz <= 1.0 {
            ha + (hb - ha) * fx + (hc - ha) * fz
        } else {
            hd + (hc - hd) * (1.0 - fx) + (hb - hd) * (1.0 - fz)
        }
    }
}

/// Terrain LOD system for seamless transitions
pub struct TerrainLOD {
    pub morph_factor: f32,
    pub transition_distance: f32,
}

impl TerrainLOD {
    pub fn new() -> Self {
        Self {
            morph_factor: 0.0,
            transition_distance: 50.0,
        }
    }

    /// Calculate morph factor for geomorphing between LODs
    pub fn calculate_morph(&self, distance: f32, lod_distance: f32) -> f32 {
        let t = (distance - lod_distance + self.transition_distance) / self.transition_distance;
        t.clamp(0.0, 1.0)
    }
}