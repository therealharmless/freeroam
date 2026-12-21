//! Terrain rendering system with LOD and streaming

use crate::graphics::camera::Camera;
use crate::graphics::culling::frustum_planes_from_view_proj;
use crate::utils::noise::Perlin;
use crate::world::elevation::RealElevation;
use crate::world::map::{MapChunk, MapUpdate, WorldMap};
use crate::world::streaming::ChunkCoord;
use wgpu::{*, util::DeviceExt};
use glam::{Vec2, Vec3, Mat4};
use anyhow::Result;
use std::collections::HashMap;
use tracing::warn;

/// Number of terrain LOD levels tracked in stats and generated meshes.
pub const MAX_TERRAIN_LODS: usize = 5;

/// Terrain LOD mesh resolution (vertices per tile edge) for a base resolution and LOD.
pub fn terrain_lod_resolution(base_resolution: u32, lod: u32) -> u32 {
    let base = base_resolution.max(2);
    let shift = lod.min(16);
    (((base - 1) >> shift) + 1).max(2)
}

/// Pick a terrain LOD from a horizontal camera-to-tile distance.
pub fn terrain_lod_for_distance(distance_xz: f32, lod_distances: &[f32; 5], max_lod: u32) -> u32 {
    let mut lod = 0usize;
    for (index, &threshold) in lod_distances.iter().enumerate() {
        if distance_xz > threshold {
            lod = index + 1;
        } else {
            break;
        }
    }
    lod.min(max_lod as usize) as u32
}

/// Terrain mesh stats after the last `update`/`upload_tiles`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TerrainStats {
    pub loaded_tiles: usize,
    pub lod_counts: [usize; MAX_TERRAIN_LODS],
    /// Tiles uploaded to the GPU since the last `update`.
    pub uploads: usize,
}

/// Terrain draw counts for one render pass.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TerrainRenderStats {
    pub tiles_drawn: usize,
    pub tiles_culled: usize,
    pub draw_calls: usize,
    pub triangles_drawn: u64,
}

/// Terrain heights for one loaded map chunk. Terrain tiles build their vertices
/// from this data when the tile covers a loaded chunk.
#[derive(Debug, Clone)]
pub struct TerrainChunkData {
    pub coord: ChunkCoord,
    pub size: f32,
    pub resolution: u32,
    pub heights: Vec<f32>,
    pub min_height: f32,
    pub max_height: f32,
    pub water_level: f32,
    pub has_water: bool,
    revision: u64,
}

impl TerrainChunkData {
    /// Copy terrain data from a loaded map chunk. `revision` identifies this
    /// snapshot so terrain tiles rebuild when the source chunk changes.
    pub fn from_map_chunk(chunk: &MapChunk, revision: u64) -> Self {
        Self {
            coord: chunk.coord,
            size: chunk.size,
            resolution: chunk.resolution,
            heights: chunk.heights.clone(),
            min_height: chunk.min_height,
            max_height: chunk.max_height,
            water_level: chunk.water_level,
            has_water: chunk.has_water,
            revision,
        }
    }

    /// Revision number of this chunk snapshot; zero means no chunk data.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Height at world (x, z) using the same triangle split as `MapChunk`,
    /// the terrain mesh and the physics heightfield. Returns `None` outside.
    pub fn height_at(&self, world_x: f32, world_z: f32) -> Option<f32> {
        let res = self.resolution;
        let max = (res - 1) as f32;
        let x0 = self.coord.x as f32 * self.size;
        let z0 = self.coord.z as f32 * self.size;
        let u = (world_x - x0) / self.size * max;
        let v = (world_z - z0) / self.size * max;
        if !(0.0..=max).contains(&u) || !(0.0..=max).contains(&v) {
            return None;
        }
        let ix = (u.floor() as u32).min(res - 2);
        let iz = (v.floor() as u32).min(res - 2);
        let fx = (u - ix as f32).clamp(0.0, 1.0);
        let fz = (v - iz as f32).clamp(0.0, 1.0);
        let h = |x: u32, z: u32| self.heights[(z * res + x) as usize];
        let ha = h(ix, iz);
        let hb = h(ix + 1, iz);
        let hc = h(ix, iz + 1);
        let hd = h(ix + 1, iz + 1);
        if fx + fz <= 1.0 {
            Some(ha + (hb - ha) * fx + (hc - ha) * fz)
        } else {
            Some(hd + (hc - hd) * (1.0 - fx) + (hb - hd) * (1.0 - fz))
        }
    }

    /// Height at a vertex of a terrain LOD grid. LOD grids are subsets of the
    /// chunk grid (for example 65 -> 33 -> 17 -> 9 -> 5), so LOD vertices keep
    /// exact chunk heights at shared tile edges.
    pub fn grid_height(&self, grid_x: u32, grid_z: u32, grid_resolution: u32) -> f32 {
        let res = self.resolution;
        let max_chunk = (res - 1) as f32;
        let grid_max = (grid_resolution.max(2) - 1) as f32;
        let cx = (grid_x as f32 / grid_max * max_chunk).clamp(0.0, max_chunk);
        let cz = (grid_z as f32 / grid_max * max_chunk).clamp(0.0, max_chunk);
        let ix = (cx.floor() as u32).min(res - 2);
        let iz = (cz.floor() as u32).min(res - 2);
        let fx = (cx - ix as f32).clamp(0.0, 1.0);
        let fz = (cz - iz as f32).clamp(0.0, 1.0);
        let h = |x: u32, z: u32| self.heights[(z * res + x) as usize];
        let ha = h(ix, iz);
        let hb = h(ix + 1, iz);
        let hc = h(ix, iz + 1);
        let hd = h(ix + 1, iz + 1);
        ha * (1.0 - fx) * (1.0 - fz)
            + hb * fx * (1.0 - fz)
            + hc * (1.0 - fx) * fz
            + hd * fx * fz
    }
}

/// Height of one terrain LOD grid vertex. Loaded chunk data replaces the
/// heightmap sample when the tile covers a loaded chunk with matching size.
pub fn terrain_vertex_height(
    chunk: Option<&TerrainChunkData>,
    sampler: &HeightmapSampler,
    tile_x: i32,
    tile_z: i32,
    tile_size: f32,
    lod_resolution: u32,
    grid_x: u32,
    grid_z: u32,
) -> f32 {
    let res = lod_resolution.max(2);
    let grid_max = (res - 1) as f32;
    if let Some(chunk) = chunk {
        if (chunk.size - tile_size).abs() <= 1e-3 {
            return chunk.grid_height(grid_x, grid_z, res);
        }
    }
    let wx = tile_x as f32 * tile_size + grid_x as f32 / grid_max * tile_size;
    let wz = tile_z as f32 * tile_size + grid_z as f32 / grid_max * tile_size;
    sampler.sample(wx, wz)
}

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
    /// Loaded chunk snapshot revision used to build this tile; 0 = heightmap fallback.
    pub source_revision: u64,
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

/// Water height of the procedural fallback terrain in meters.
pub const PROCEDURAL_SEA_LEVEL: f32 = 45.0;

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
    /// Terrain heights for loaded map chunks, keyed by chunk coordinate.
    chunks: HashMap<ChunkCoord, TerrainChunkData>,
    next_chunk_revision: u64,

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

    // Shadow mapping (one sun shadow map fitted around the camera)
    #[allow(dead_code)]
    shadow_texture: Texture,
    pub shadow_view: TextureView,
    pub shadow_sampler: Sampler,
    pub shadow_uniform_buffer: Buffer,
    shadow_bind_group: BindGroup,
    // Shadow pass group: binding 0 = shadow uniform only (no depth texture feedback)
    shadow_pass_bind_group: BindGroup,
    pub shadow_pipeline: RenderPipeline,
    /// Layout for object shadow passes: binding 0 = shared shadow uniform, binding 1 = object model matrix
    pub object_shadow_layout: BindGroupLayout,

    // Frustum culling
    pub frustum_planes: [[f32; 4]; 6],
    shadow_frustum_planes: [[f32; 4]; 6],
    /// Absolute origin offset of the floating-origin local frame (x, 0, z).
    render_origin: Vec3,
    stats: TerrainStats,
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
    pub fn new(device: &Device, queue: &Queue, format: TextureFormat, config: TerrainConfig, sample_count: u32, camera_buffer: &Buffer, heightmap: HeightmapSampler) -> Result<Self> {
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
        // The shadow pass writes to the shadow map, so its pipeline uses a uniform-only
        // layout at group 2. It does not bind the depth texture it renders into.
        let shadow_pass_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Terrain Shadow Pass Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let shadow_pass_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Terrain Shadow Pass Bind Group"),
            layout: &shadow_pass_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: shadow_uniform_buffer.as_entire_binding() },
            ],
        });

        // Object shadow passes bind only the shared shadow uniform at group 0.
        // Each object's model matrix comes from its per-instance vertex buffer.
        let object_shadow_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Object Shadow Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });

        let tile_offset_range = PushConstantRange {
            stages: ShaderStages::VERTEX,
            range: 0..16,
        };
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Terrain Pipeline Layout"),
            bind_group_layouts: &[&terrain_bind_group_layout, &material_bind_group_layout, &shadow_bind_group_layout],
            push_constant_ranges: &[tile_offset_range.clone()],
        });
        let shadow_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Terrain Shadow Pipeline Layout"),
            bind_group_layouts: &[&terrain_bind_group_layout, &material_bind_group_layout, &shadow_pass_layout],
            push_constant_ranges: &[tile_offset_range],
        });

        let shadow_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Terrain Shadow Pipeline"),
            layout: Some(&shadow_pipeline_layout),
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
            chunks: HashMap::new(),
            next_chunk_revision: 0,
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
            shadow_pipeline,
            object_shadow_layout,
            frustum_planes: [[0.0; 4]; 6],
            shadow_frustum_planes: [[0.0; 4]; 6],
            render_origin: Vec3::ZERO,
            stats: TerrainStats::default(),
        })
    }

    /// Terrain LOD and upload stats from the last frame update.
    pub fn stats(&self) -> TerrainStats {
        self.stats
    }

    /// Number of loaded map chunks available to terrain tiles.
    pub fn loaded_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Copy loaded chunk terrain from a map update. Tiles that cover a changed
    /// chunk rebuild their bounds and mesh on the next `update`.
    pub fn apply_map_update(&mut self, update: &MapUpdate, map: &WorldMap) {
        for coord in &update.unloaded {
            self.chunks.remove(coord);
        }
        for coord in &update.loaded {
            self.chunks.remove(coord);
            let Some(chunk) = map.chunk(*coord) else { continue; };
            if (chunk.size - self.config.tile_size).abs() > 1e-3 {
                warn!(
                    "Chunk ({}, {}) size {} does not match terrain tile size {}; using the heightmap for this area",
                    coord.x, coord.z, chunk.size, self.config.tile_size
                );
                continue;
            }
            self.next_chunk_revision = self.next_chunk_revision.wrapping_add(1).max(1);
            let data = TerrainChunkData::from_map_chunk(chunk, self.next_chunk_revision);
            self.chunks.insert(*coord, data);
        }
    }

    /// Surface height of the rendered terrain mesh at (x, z). Loaded chunks use
    /// their stored triangle mesh; unloaded areas use the heightmap mesh grid.
    pub fn ground_height(&self, x: f32, z: f32) -> f32 {
        let coord = ChunkCoord::from_position(Vec3::new(x, 0.0, z), self.config.tile_size);
        if let Some(chunk) = self.chunks.get(&coord) {
            if let Some(height) = chunk.height_at(x, z) {
                return height;
            }
        }
        self.heightmap.mesh_height(x, z, self.config.tile_size, self.config.tile_resolution)
    }

    /// Fit the shadow projection around the camera, write the light matrix and
    /// store the shadow frustum planes for terrain culling.
    pub fn update_shadow(&mut self, queue: &Queue, camera: &Camera, light: &crate::graphics::light::DirectionalLight) {
        let fwd = camera.forward();
        let flat_fwd = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
        // Center the shadow box slightly ahead of the camera
        let center = camera.position + flat_fwd * 100.0;
        let eye = center - light.direction * 500.0;
        let view = Mat4::look_at_rh(eye, center, Vec3::Y);
        let half_extent = 400.0_f32;
        let proj = Mat4::orthographic_rh(-half_extent, half_extent, -half_extent, half_extent, 1.0, 1000.0);
        let vp = proj * view;
        self.shadow_frustum_planes = frustum_planes_from_view_proj(vp);
        let uniform = ShadowUniform { light_view_proj: vp.to_cols_array_2d() };
        queue.write_buffer(&self.shadow_uniform_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// Render terrain and object depth from the light's point of view into the shadow map.
    /// `draw_objects` runs in the same pass so objects write depth into the same map.
    /// Only terrain tiles inside the shadow box are drawn.
    pub fn render_shadow<'a>(&'a self, encoder: &'a mut CommandEncoder, draw_objects: impl FnOnce(&mut RenderPass<'a>)) -> TerrainRenderStats {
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
        // Uniform-only group: the pass writes to the shadow map and must not sample it
        pass.set_bind_group(2, &self.shadow_pass_bind_group, &[]);

        let mut stats = TerrainRenderStats::default();
        for tile in self.tiles.values() {
            if !self.tile_in_planes(tile, &self.shadow_frustum_planes) {
                stats.tiles_culled += 1;
                continue;
            }
            let (Some(vertex_buffer), Some(index_buffer)) = (&tile.vertex_buffer, &tile.index_buffer) else {
                continue;
            };
            if tile.index_count == 0 {
                continue;
            }
            let offset = tile_local_offset(tile, self.render_origin);
            pass.set_push_constants(ShaderStages::VERTEX, 0, bytemuck::bytes_of(&offset));
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..tile.index_count, 0, 0..1);
            stats.tiles_drawn += 1;
            stats.draw_calls += 1;
            stats.triangles_drawn += (tile.index_count / 3) as u64;
        }

        draw_objects(&mut pass);
        stats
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

    /// Update visible tiles based on the local camera position and floating-origin offset.
    /// Tiles are generated around the absolute camera (`camera.position + origin`) and
    /// store tile-center-local vertices; the vertex shader adds the per-tile local offset.
    pub fn update(&mut self, camera: &Camera, queue: &Queue, origin: Vec3) {
        self.render_origin = origin;

        // Update frustum planes (camera-local view-projection)
        self.frustum_planes = camera.frustum_planes();

        // Determine visible tile coordinates from the absolute camera position
        let abs_cam_x = camera.position.x + origin.x;
        let abs_cam_z = camera.position.z + origin.z;
        let cam_tile_x = (abs_cam_x / self.config.tile_size).floor() as i32;
        let cam_tile_z = (abs_cam_z / self.config.tile_size).floor() as i32;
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

        // Switch tile sources when a loaded map chunk arrives or unloads. The tile
        // bounds and mesh depend on the chunk heights, so mark it for a rebuild.
        for coord in &visible_tiles {
            let chunk_coord = ChunkCoord::new(coord.0, coord.1);
            let chunk = self.chunks.get(&chunk_coord);
            let desired_revision = chunk.map(|c| c.revision()).unwrap_or(0);
            let needs_source = self
                .tiles
                .get(coord)
                .map(|tile| tile.source_revision != desired_revision)
                .unwrap_or(false);
            if !needs_source {
                continue;
            }
            let bounds = Self::tile_bounds(&self.config, &self.heightmap, coord.0, coord.1, chunk);
            if let Some(tile) = self.tiles.get_mut(coord) {
                tile.source_revision = desired_revision;
                tile.bounds = bounds;
                tile.needs_upload = true;
                tile.vertices.clear();
                tile.indices.clear();
            }
        }

        // Second pass: update LOD for visible tiles (horizontal distance, so deep
        // ocean bathymetry does not push coastal tiles to a far LOD).
        // Extract config data to avoid borrow conflict.
        let lod_distances = self.config.lod_distances;
        let max_lod = self.config.max_lod;

        for coord in &visible_tiles {
            if let Some(tile) = self.tiles.get_mut(coord) {
                Self::update_tile_lod_static(tile, camera, lod_distances, max_lod, origin);
            }
        }

        // Remove tiles outside render distance after their LOD state is set.
        self.tiles.retain(|coord, _| visible_tiles.contains(coord));

        // Third pass: build real LOD geometry for new tiles or tiles whose LOD changed.
        let to_build: Vec<(i32, i32)> = self
            .tiles
            .iter()
            .filter(|(_, tile)| tile.needs_upload && (tile.vertices.is_empty() || tile.indices.is_empty()))
            .map(|(coord, _)| *coord)
            .collect();
        for coord in to_build {
            let Some(tile) = self.tiles.get(&coord) else { continue; };
            let resolution = terrain_lod_resolution(self.config.tile_resolution, tile.lod);
            let (vertices, indices) = self.build_tile_geometry(coord.0, coord.1, resolution);
            if let Some(tile) = self.tiles.get_mut(&coord) {
                tile.index_count = indices.len() as u32;
                tile.vertices = vertices;
                tile.indices = indices;
                tile.needs_upload = true;
            }
        }

        // Record LOD counts and loaded tile count for stats.
        let mut lod_counts = [0usize; MAX_TERRAIN_LODS];
        for tile in self.tiles.values() {
            let index = (tile.lod as usize).min(MAX_TERRAIN_LODS - 1);
            lod_counts[index] += 1;
        }
        self.stats = TerrainStats {
            loaded_tiles: self.tiles.len(),
            lod_counts,
            uploads: 0,
        };

        // Update uniform buffer
        self.terrain_uniform.view_proj = camera.view_proj_matrix().to_cols_array_2d();
        self.terrain_uniform.view = camera.view_matrix().to_cols_array_2d();
        self.terrain_uniform.camera_pos = camera.position.into();
        queue.write_buffer(&self.terrain_buffer, 0, bytemuck::bytes_of(&self.terrain_uniform));
    }

    /// Tile coordinates are chunk coordinates: tile (x, z) covers world XZ from
    /// `(x * tile_size, z * tile_size)` to `((x + 1) * tile_size, (z + 1) * tile_size)`.
    fn create_tile(&self, tx: i32, tz: i32) -> TerrainTile {
        let chunk = self.chunks.get(&ChunkCoord::new(tx, tz));
        let bounds = Self::tile_bounds(&self.config, &self.heightmap, tx, tz, chunk);
        TerrainTile {
            position: Vec2::new(tx as f32, tz as f32),
            lod: 0,
            bounds,
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
            needs_upload: true,
            vertices: Vec::new(),
            indices: Vec::new(),
            source_revision: chunk.map(|c| c.revision()).unwrap_or(0),
        }
    }

    /// World-space bounds for one tile. Loaded chunk data supplies exact min/max
    /// heights; without chunk data a coarse sample grid covers the fallback heights.
    fn tile_bounds(
        config: &TerrainConfig,
        heightmap: &HeightmapSampler,
        tx: i32,
        tz: i32,
        chunk: Option<&TerrainChunkData>,
    ) -> [Vec3; 2] {
        let world_x = tx as f32 * config.tile_size;
        let world_z = tz as f32 * config.tile_size;
        let max_x = world_x + config.tile_size;
        let max_z = world_z + config.tile_size;
        let margin = config.tile_size / (config.tile_resolution.saturating_sub(1).max(1)) as f32;
        if let Some(chunk) = chunk {
            return [
                Vec3::new(world_x, chunk.min_height - margin, world_z),
                Vec3::new(max_x, chunk.max_height + margin, max_z),
            ];
        }

        // Bounds use a coarse sample grid. The margin covers terrain between samples.
        let bounds_res = 17.min(config.tile_resolution).max(2);
        let bounds_margin = config.tile_size / (bounds_res - 1) as f32;
        let mut min_height = f32::INFINITY;
        let mut max_height = f32::NEG_INFINITY;
        for z in 0..bounds_res {
            for x in 0..bounds_res {
                let ux = x as f32 / (bounds_res - 1) as f32;
                let uz = z as f32 / (bounds_res - 1) as f32;
                let height = heightmap.sample(world_x + ux * config.tile_size, world_z + uz * config.tile_size);
                min_height = min_height.min(height);
                max_height = max_height.max(height);
            }
        }
        [
            Vec3::new(world_x, min_height - bounds_margin, world_z),
            Vec3::new(max_x, max_height + bounds_margin, max_z),
        ]
    }

    /// Height used for terrain normals. Loaded chunks use their triangle mesh,
    /// including the neighboring loaded chunk across a tile edge.
    fn source_height(&self, x: f32, z: f32) -> f32 {
        let coord = ChunkCoord::from_position(Vec3::new(x, 0.0, z), self.config.tile_size);
        if let Some(chunk) = self.chunks.get(&coord) {
            if let Some(height) = chunk.height_at(x, z) {
                return height;
            }
        }
        self.heightmap.sample(x, z)
    }

    /// Build the terrain mesh for one LOD resolution. Vertices stay local to the tile
    /// center; heights come from loaded chunk data when present, otherwise the
    /// heightmap. Normals and biome colors sample absolute world space.
    fn build_tile_geometry(&self, tx: i32, tz: i32, resolution: u32) -> (Vec<TerrainVertex>, Vec<u32>) {
        let world_x = tx as f32 * self.config.tile_size;
        let world_z = tz as f32 * self.config.tile_size;
        let chunk = self.chunks.get(&ChunkCoord::new(tx, tz));
        let res = resolution.max(2);
        let grid_max = (res - 1) as f32;
        let mut vertices = Vec::with_capacity((res * res) as usize);
        let mut indices = Vec::with_capacity(((res - 1) * (res - 1) * 6) as usize);
        let eps = self.config.tile_size / grid_max;

        let mut heights = vec![0.0f32; (res * res) as usize];
        for z in 0..res {
            for x in 0..res {
                heights[(z * res + x) as usize] = terrain_vertex_height(
                    chunk,
                    &self.heightmap,
                    tx,
                    tz,
                    self.config.tile_size,
                    res,
                    x,
                    z,
                );
            }
        }

        for z in 0..res {
            for x in 0..res {
                let ux = x as f32 / grid_max;
                let uz = z as f32 / grid_max;
                let local_x = (ux - 0.5) * self.config.tile_size;
                let local_z = (uz - 0.5) * self.config.tile_size;
                let wx = world_x + ux * self.config.tile_size;
                let wz = world_z + uz * self.config.tile_size;

                let height = heights[(z * res + x) as usize];
                let hx = self.source_height(wx + eps, wz);
                let hz = self.source_height(wx, wz + eps);
                let normal = Vec3::new(height - hx, eps * 2.0, height - hz).normalize_or_zero();
                let biome = self.get_biome_weights(wx, wz, height);

                vertices.push(TerrainVertex {
                    position: [local_x, height, local_z],
                    normal: normal.into(),
                    uv: [ux * self.config.tile_size * self.config.uv_scale, uz * self.config.tile_size * self.config.uv_scale],
                    color: biome.color,
                    layer_weights: biome.weights,
                });
            }
        }

        for gz in 0..res - 1 {
            for gx in 0..res - 1 {
                let a = gz * res + gx;
                let b = gz * res + gx + 1;
                let c = (gz + 1) * res + gx;
                let d = (gz + 1) * res + gx + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        (vertices, indices)
    }

    #[allow(dead_code)]
    fn update_tile_lod(&self, tile: &mut TerrainTile, camera: &Camera) {
        Self::update_tile_lod_static(tile, camera, self.config.lod_distances, self.config.max_lod, self.render_origin);
    }

    fn update_tile_lod_static(tile: &mut TerrainTile, camera: &Camera, lod_distances: [f32; 5], max_lod: u32, origin: Vec3) {
        // Horizontal distance from the camera to the nearest point of the tile bounds.
        let cam_x = camera.position.x + origin.x;
        let cam_z = camera.position.z + origin.z;
        let nearest_x = cam_x.clamp(tile.bounds[0].x, tile.bounds[1].x);
        let nearest_z = cam_z.clamp(tile.bounds[0].z, tile.bounds[1].z);
        let dx = cam_x - nearest_x;
        let dz = cam_z - nearest_z;
        let distance_xz = (dx * dx + dz * dz).sqrt();
        let new_lod = terrain_lod_for_distance(distance_xz, &lod_distances, max_lod);
        if new_lod != tile.lod {
            tile.lod = new_lod;
            tile.needs_upload = true;
            tile.vertices.clear();
            tile.indices.clear();
        }
    }

    fn get_biome_weights(&self, x: f32, z: f32, h: f32) -> BiomeData {
        // Simplified biome blending based on noise
        let _noise_val = self.heightmap.noise.get([x as f64 * 0.001, z as f64 * 0.001]);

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

    /// Render visible tiles and return draw counts for stats.
    pub fn render(&self, render_pass: &mut RenderPass<'_>, wireframe: bool) -> TerrainRenderStats {
        if wireframe {
            render_pass.set_pipeline(&self.wireframe_pipeline);
        } else {
            render_pass.set_pipeline(&self.terrain_pipeline);
        }

        render_pass.set_bind_group(0, &self.terrain_bind_group, &[]);
        render_pass.set_bind_group(1, &self.material_bind_group, &[]);
        render_pass.set_bind_group(2, &self.shadow_bind_group, &[]);

        let mut stats = TerrainRenderStats::default();
        for tile in self.tiles.values() {
            // Frustum culling
            if !self.tile_in_planes(tile, &self.frustum_planes) {
                stats.tiles_culled += 1;
                continue;
            }

            // Skip tiles that have not been uploaded yet
            let (Some(vertex_buffer), Some(index_buffer)) = (&tile.vertex_buffer, &tile.index_buffer) else {
                continue;
            };
            if tile.index_count == 0 {
                continue;
            }

            let offset = tile_local_offset(tile, self.render_origin);
            render_pass.set_push_constants(ShaderStages::VERTEX, 0, bytemuck::bytes_of(&offset));
            render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            render_pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
            render_pass.draw_indexed(0..tile.index_count, 0, 0..1);
            stats.tiles_drawn += 1;
            stats.draw_calls += 1;
            stats.triangles_drawn += (tile.index_count / 3) as u64;
        }
        stats
    }

    fn tile_in_planes(&self, tile: &TerrainTile, planes: &[[f32; 4]; 6]) -> bool {
        // Check the local-space AABB against local-space frustum planes
        let ox = self.render_origin.x;
        let oz = self.render_origin.z;
        let min_x = tile.bounds[0].x - ox;
        let max_x = tile.bounds[1].x - ox;
        let min_z = tile.bounds[0].z - oz;
        let max_z = tile.bounds[1].z - oz;
        for plane in planes {
            let x = if plane[0] >= 0.0 { max_x } else { min_x };
            let y = if plane[1] >= 0.0 { tile.bounds[1].y } else { tile.bounds[0].y };
            let z = if plane[2] >= 0.0 { max_z } else { min_z };
            let distance = plane[0] * x + plane[1] * y + plane[2] * z + plane[3];
            if distance < 0.0 {
                return false;
            }
        }
        true
    }

    /// Upload new or LOD-changed tile buffers to the GPU.
    pub fn upload_tiles(&mut self, device: &Device) {
        for tile in self.tiles.values_mut() {
            if tile.needs_upload && !tile.vertices.is_empty() && !tile.indices.is_empty() {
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
                self.stats.uploads += 1;

                // Clear CPU data to save memory
                tile.vertices.clear();
                tile.indices.clear();
            }
        }
    }
}

/// Per-tile push constant: tile-center offset from absolute tile space into the local frame,
/// padded to 16 bytes for the WGSL `TileOffset` struct.
fn tile_local_offset(tile: &TerrainTile, origin: Vec3) -> [f32; 4] {
    let center = (tile.bounds[0] + tile.bounds[1]) * 0.5;
    [center.x - origin.x, 0.0, center.z - origin.z, 0.0]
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

/// Where the height samples come from.
#[derive(Clone)]
#[allow(dead_code)]
enum HeightmapSource {
    Procedural { origin_height: f32 },
    Real(RealElevation),
}

/// Terrain heightmap sampler: real elevation data or the procedural fallback.
#[derive(Clone)]
#[allow(dead_code)]
pub struct HeightmapSampler {
    tile_size: f32,
    height_scale: f32,
    noise: Perlin,
    source: HeightmapSource,
    sea_level: f32,
}

impl HeightmapSampler {
    /// Procedural fallback terrain, shifted so the height at the world origin is 0.
    pub fn new(tile_size: f32, height_scale: f32) -> Self {
        let noise = Perlin::new(42);
        let mut sampler = Self {
            tile_size,
            height_scale,
            noise,
            source: HeightmapSource::Procedural { origin_height: 0.0 },
            sea_level: PROCEDURAL_SEA_LEVEL,
        };
        let origin_height = sampler.raw_height(0.0, 0.0);
        if let HeightmapSource::Procedural { origin_height: h } = &mut sampler.source {
            *h = origin_height;
        }
        sampler
    }

    /// Real elevation terrain. Heights are in meters above sea level.
    pub fn from_real(elevation: RealElevation) -> Self {
        let sea_level = elevation.sea_level();
        Self {
            tile_size: 256.0,
            height_scale: 1.0,
            noise: Perlin::new(42),
            source: HeightmapSource::Real(elevation),
            sea_level,
        }
    }

    /// Water plane height in meters for this terrain.
    pub fn sea_level(&self) -> f32 {
        self.sea_level
    }

    /// True when heights come from a real elevation raster, not the procedural fallback.
    pub fn is_real_elevation(&self) -> bool {
        matches!(self.source, HeightmapSource::Real(_))
    }

    /// The real elevation raster, when this sampler uses one.
    pub fn real_elevation(&self) -> Option<&RealElevation> {
        match &self.source {
            HeightmapSource::Real(elevation) => Some(elevation),
            HeightmapSource::Procedural { .. } => None,
        }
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
        match &self.source {
            HeightmapSource::Procedural { origin_height } => self.raw_height(x, z) - *origin_height,
            // Real ocean cells that clamp to sea level get synthetic seabed depth
            // so flat open ocean sits below the water surface.
            HeightmapSource::Real(elevation) => elevation.sample_seabed(x, z),
        }
    }

    /// Height of the rendered terrain mesh at (x, z): exact interpolation over the tile grid triangles.
    pub fn mesh_height(&self, x: f32, z: f32, tile_size: f32, resolution: u32) -> f32 {
        let step = tile_size / (resolution.saturating_sub(1).max(1)) as f32;
        // Grid points are at k * step in world space (tiles start at chunk boundaries).
        let gx = x / step;
        let gz = z / step;
        let x0 = gx.floor();
        let z0 = gz.floor();
        let fx = gx - x0;
        let fz = gz - z0;
        let wx0 = x0 * step;
        let wz0 = z0 * step;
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