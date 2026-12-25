//! Water rendering: a water surface drawn in the transparent pass.
//!
//! Loaded map chunks supply water level and water presence. The water mesh is built
//! from one surface grid per loaded chunk with water, plus outer ocean slabs around
//! the loaded chunk bounds at the sampler sea level. Vertical edge strips close steps
//! where adjacent water levels differ, and a depth-only pre-pass keeps overlapping
//! water layers from darkening those steps. Each vertex bakes its chunk water level as
//! an offset from the base sea level; the vertex shader adds the base `water_level` and
//! the Gerstner wave displacement. Without loaded chunks, the mesh is a radial plane at
//! the base water level.
//! A single-sample scene depth copy feeds the water shader, so shallow and deep
//! color, shore foam, refraction and caustics use the real distance to the ground.
//! The shader falls back to deep water for a zero water column, while shallow
//! shelves below sea level keep their real depth.
//! Bindings match `shaders/water.vert.wgsl` and `shaders/water.frag.wgsl`:
//! - group 0: camera, light, global and water uniforms, and inverse view-projection
//! - group 1: normal maps, foam, caustics, reflection, refraction and two samplers
//! - group 2: single-sample scene depth copy

use crate::graphics::camera::Camera;
use crate::world::map::{MapUpdate, WorldMap};
use crate::world::streaming::ChunkCoord;
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use wgpu::*;
use std::collections::HashMap;
use std::sync::Arc;

/// Water vertex: local XZ position, base height offset (chunk water level minus
/// the base sea level; 0 for outer ocean) and texture UV.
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

/// Water data for one loaded map chunk, used to build the water surface mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkWaterSurface {
    pub coord: ChunkCoord,
    pub size: f32,
    pub water_level: f32,
    pub has_water: bool,
}

/// Grid segments per chunk water surface (16 m cells for 256 m chunks).
const WATER_CHUNK_SEGMENTS: u32 = 16;
/// How far outer ocean slabs extend beyond the loaded chunk bounds.
const OUTER_OCEAN_EXTENT: f32 = 6000.0;

/// Format of the single-sample scene depth copy sampled by water shading.
pub const WATER_SCENE_DEPTH_FORMAT: TextureFormat = TextureFormat::R32Float;

/// Water fragment shader source.
pub const WATER_FRAGMENT_SHADER: &str = include_str!("../../shaders/water.frag.wgsl");

/// Shader source for the scene depth copy pass. A multisampled depth source needs
/// a different WGSL texture type than a single-sample source.
pub fn scene_depth_copy_shader(sample_count: u32) -> &'static str {
    if sample_count > 1 {
        include_str!("../../shaders/water_depth_copy_msaa.wgsl")
    } else {
        include_str!("../../shaders/water_depth_copy.wgsl")
    }
}

/// Build the water mesh from loaded chunk data. Each loaded chunk with water gets
/// a grid at its own water level; outer ocean slabs cover everything outside the
/// loaded chunk bounds at `base_level`. An empty chunk list falls back to the
/// radial plane at `base_level`. `origin` is the floating-origin offset.
pub fn build_water_geometry(
    chunks: &[ChunkWaterSurface],
    base_level: f32,
    origin: Vec3,
) -> (Vec<WaterVertex>, Vec<u32>) {
    if chunks.is_empty() {
        let mesh = WaterMesh::radial(4000.0, 200, 128);
        let vertices = mesh
            .vertices()
            .iter()
            .map(|vertex| WaterVertex {
                position: [
                    vertex.position[0] - origin.x,
                    vertex.position[1],
                    vertex.position[2] - origin.z,
                ],
                uv: vertex.uv,
            })
            .collect();
        return (vertices, mesh.indices.clone());
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    let mut hole_min_x = f32::INFINITY;
    let mut hole_min_z = f32::INFINITY;
    let mut hole_max_x = f32::NEG_INFINITY;
    let mut hole_max_z = f32::NEG_INFINITY;
    for chunk in chunks {
        let x0 = chunk.coord.x as f32 * chunk.size;
        let z0 = chunk.coord.z as f32 * chunk.size;
        hole_min_x = hole_min_x.min(x0);
        hole_min_z = hole_min_z.min(z0);
        hole_max_x = hole_max_x.max(x0 + chunk.size);
        hole_max_z = hole_max_z.max(z0 + chunk.size);
    }

    // Chunk water surfaces at their own water levels.
    for chunk in chunks {
        if !chunk.has_water {
            continue;
        }
        let x0 = chunk.coord.x as f32 * chunk.size;
        let z0 = chunk.coord.z as f32 * chunk.size;
        let xs = linear_coords(x0, x0 + chunk.size, WATER_CHUNK_SEGMENTS);
        let zs = linear_coords(z0, z0 + chunk.size, WATER_CHUNK_SEGMENTS);
        append_water_grid(
            &mut vertices,
            &mut indices,
            &xs,
            &zs,
            chunk.water_level - base_level,
            origin,
        );
    }

    // Outer ocean slabs around the loaded chunk bounds (no overlap with the hole).
    let far_min_x = hole_min_x - OUTER_OCEAN_EXTENT;
    let far_max_x = hole_max_x + OUTER_OCEAN_EXTENT;
    let far_min_z = hole_min_z - OUTER_OCEAN_EXTENT;
    let far_max_z = hole_max_z + OUTER_OCEAN_EXTENT;
    // Match the chunk water grid spacing along the hole boundary so the outer
    // slabs share edge vertices with the chunk grids into which waves interpolate.
    let min_chunk_size = chunks
        .iter()
        .map(|chunk| chunk.size)
        .fold(f32::INFINITY, f32::min)
        .max(1e-3);
    let cell = (min_chunk_size / WATER_CHUNK_SEGMENTS as f32).max(0.25);
    let segments_x = ((hole_max_x - hole_min_x) / cell).round().clamp(1.0, 512.0) as u32;
    let segments_z = ((hole_max_z - hole_min_z) / cell).round().clamp(1.0, 512.0) as u32;
    let full_x = axis_coords(hole_min_x, hole_max_x, far_min_x, far_max_x, segments_x);
    let inner_z = linear_coords(hole_min_z, hole_max_z, segments_z);

    let z_step = ((hole_max_z - hole_min_z) / segments_z as f32).max(1.0);
    let x_step = ((hole_max_x - hole_min_x) / segments_x as f32).max(1.0);

    // North and south slabs span the full X range; west and east span the inner Z range.
    let north = expand_coords(hole_max_z, far_max_z, z_step, 1.25);
    append_water_grid(&mut vertices, &mut indices, &full_x, &north, 0.0, origin);
    let mut south = expand_coords(hole_min_z, far_min_z, z_step, 1.25);
    south.reverse();
    append_water_grid(&mut vertices, &mut indices, &full_x, &south, 0.0, origin);
    let mut west = expand_coords(hole_min_x, far_min_x, x_step, 1.25);
    west.reverse();
    append_water_grid(&mut vertices, &mut indices, &west, &inner_z, 0.0, origin);
    let east = expand_coords(hole_max_x, far_max_x, x_step, 1.25);
    append_water_grid(&mut vertices, &mut indices, &east, &inner_z, 0.0, origin);

    // Close the vertical faces at chunk-to-chunk and chunk-to-outer-ocean
    // boundaries where the water levels differ. Each strip shares its top and
    // bottom edges with the adjacent water grids so shading is continuous.
    let by_coord: HashMap<ChunkCoord, ChunkWaterSurface> =
        chunks.iter().map(|chunk| (chunk.coord, *chunk)).collect();
    for chunk in chunks {
        if !chunk.has_water {
            continue;
        }
        let x0 = chunk.coord.x as f32 * chunk.size;
        let x1 = x0 + chunk.size;
        let z0 = chunk.coord.z as f32 * chunk.size;
        let z1 = z0 + chunk.size;
        let level_offset = chunk.water_level - base_level;
        let sides = [
            (-1, 0, x0 <= hole_min_x + 1e-3, [x0, z0], [x0, z1]),
            (1, 0, x1 >= hole_max_x - 1e-3, [x1, z0], [x1, z1]),
            (0, -1, z0 <= hole_min_z + 1e-3, [x0, z0], [x1, z0]),
            (0, 1, z1 >= hole_max_z - 1e-3, [x0, z1], [x1, z1]),
        ];
        for (dx, dz, on_hole_edge, start, end) in sides {
            let neighbor_coord = ChunkCoord::new(chunk.coord.x + dx, chunk.coord.z + dz);
            let edge_level = if let Some(neighbor) = by_coord.get(&neighbor_coord) {
                if !neighbor.has_water
                    || (chunk.coord.x, chunk.coord.z) >= (neighbor.coord.x, neighbor.coord.z)
                {
                    continue;
                }
                neighbor.water_level - base_level
            } else if on_hole_edge {
                0.0
            } else {
                continue;
            };
            append_water_edge(
                &mut vertices,
                &mut indices,
                start,
                end,
                level_offset,
                edge_level,
                origin,
            );
        }
    }

    (vertices, indices)
}

fn linear_coords(start: f32, end: f32, segments: u32) -> Vec<f32> {
    let segments = segments.max(1);
    (0..=segments)
        .map(|i| start + (end - start) * i as f32 / segments as f32)
        .collect()
}

/// Coordinates starting at `start` and extending outward to `far` with growing steps.
fn expand_coords(start: f32, far: f32, first_step: f32, growth: f32) -> Vec<f32> {
    if (far - start).abs() <= f32::EPSILON {
        return vec![start];
    }
    let dir = if far > start { 1.0 } else { -1.0 };
    let mut coords = vec![start];
    let mut step = first_step.max(1e-3);
    let mut distance = step;
    loop {
        let value = start + dir * distance;
        if (dir > 0.0 && value >= far) || (dir < 0.0 && value <= far) {
            break;
        }
        coords.push(value);
        step *= growth;
        distance += step;
    }
    coords.push(far);
    coords
}

/// Axis coordinates covering `far_min..far_max` with denser points around the hole.
fn axis_coords(hole_min: f32, hole_max: f32, far_min: f32, far_max: f32, segments: u32) -> Vec<f32> {
    let start_step = ((hole_max - hole_min) / segments.max(1) as f32).max(1.0);
    let mut coords = expand_coords(hole_min, far_min, start_step, 1.25);
    coords.reverse();
    for i in 1..=segments {
        coords.push(hole_min + (hole_max - hole_min) * i as f32 / segments as f32);
    }
    coords.extend(expand_coords(hole_max, far_max, start_step, 1.25).into_iter().skip(1));
    coords
}

/// Append a vertical water edge strip from `start` to `end` (world XZ) between two
/// water-level offsets (relative to the base sea level). The strip is split into
/// `WATER_CHUNK_SEGMENTS` quads so its top and bottom edges match the chunk water grids.
fn append_water_edge(
    vertices: &mut Vec<WaterVertex>,
    indices: &mut Vec<u32>,
    start: [f32; 2],
    end: [f32; 2],
    level_a: f32,
    level_b: f32,
    origin: Vec3,
) {
    if (level_a - level_b).abs() <= 1e-4 {
        return;
    }
    let segments = WATER_CHUNK_SEGMENTS;
    let base = vertices.len() as u32;
    for i in 0..=segments {
        let t = i as f32 / segments as f32;
        let x = start[0] + (end[0] - start[0]) * t;
        let z = start[1] + (end[1] - start[1]) * t;
        let uv = [x * 0.05, z * 0.05];
        vertices.push(WaterVertex {
            position: [x - origin.x, level_a, z - origin.z],
            uv,
        });
        vertices.push(WaterVertex {
            position: [x - origin.x, level_b, z - origin.z],
            uv,
        });
    }
    for i in 0..segments {
        let a = base + i * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        indices.extend_from_slice(&[a, c, b, b, c, d]);
    }
}

fn append_water_grid(
    vertices: &mut Vec<WaterVertex>,
    indices: &mut Vec<u32>,
    xs: &[f32],
    zs: &[f32],
    height_offset: f32,
    origin: Vec3,
) {
    if xs.len() < 2 || zs.len() < 2 {
        return;
    }
    let base = vertices.len() as u32;
    for &z in zs {
        for &x in xs {
            vertices.push(WaterVertex {
                position: [x - origin.x, height_offset, z - origin.z],
                uv: [x * 0.05, z * 0.05],
            });
        }
    }
    let nx = xs.len() as u32;
    for iz in 0..(zs.len() - 1) as u32 {
        for ix in 0..(xs.len() - 1) as u32 {
            let a = base + iz * nx + ix;
            let b = a + 1;
            let c = a + nx;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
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
    _pad_origin: f32,
    /// Absolute XZ position of the local origin (x, 0, z), so waves and foam stay world-anchored.
    origin: [f32; 3],
    _pad_end: f32,
    /// Recent water entry and exit splashes: [absolute x, absolute z, age in seconds, strength].
    splashes: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<WaterUniform>() == 288);

/// Lifetime of a splash ripple in seconds.
pub const SPLASH_LIFETIME: f32 = 2.5;
/// Number of splash slots in the water uniform.
pub const SPLASH_SLOTS: usize = 4;

/// Tracks recent water entry and exit splashes. Each slot is
/// `[absolute x, absolute z, age in seconds, strength]`; strength 0 marks a free slot.
#[derive(Debug, Clone, Copy, Default)]
pub struct SplashTracker {
    slots: [[f32; 4]; SPLASH_SLOTS],
    next: usize,
}

impl SplashTracker {
    /// Record a splash at absolute XZ with the given strength (0..1). Oldest slots are reused.
    pub fn add(&mut self, x: f32, z: f32, strength: f32) {
        let strength = strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            return;
        }
        self.slots[self.next] = [x, z, 0.0, strength];
        self.next = (self.next + 1) % SPLASH_SLOTS;
    }

    /// Age all active splashes and clear the ones that outlived `SPLASH_LIFETIME`.
    pub fn advance(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        for slot in &mut self.slots {
            if slot[3] <= 0.0 {
                continue;
            }
            slot[2] += dt;
            if slot[2] >= SPLASH_LIFETIME {
                *slot = [0.0; 4];
            }
        }
    }

    /// Copy of the splash slots for the water uniform.
    pub fn entries(&self) -> [[f32; 4]; SPLASH_SLOTS] {
        self.slots
    }

    /// Number of splashes still playing.
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot[3] > 0.0).count()
    }
}

/// Depth of a camera below the local water surface in meters (0 when the camera
/// is above the surface or over dry ground). `water_depth` is the water column
/// depth at the camera XZ, so dry land stays dry even below the sea-level height.
pub fn camera_underwater_depth(camera_y: f32, water_level: f32, water_depth: f32) -> f32 {
    if water_depth > 0.0 && camera_y < water_level {
        water_level - camera_y
    } else {
        0.0
    }
}

/// Smooth the camera depth below the surface over time so crossing the surface
/// blends instead of snapping. Returns the new depth and never overshoots `target`.
pub fn smooth_underwater_depth(current: f32, target: f32, dt: f32) -> f32 {
    let current = current.max(0.0);
    let target = target.max(0.0);
    if target <= 0.0 && current < 0.01 {
        return 0.0;
    }
    if dt <= 0.0 {
        return current;
    }
    let blend = 1.0 - (-12.0 * dt).exp();
    let next = current + (target - current) * blend;
    if (target - next).abs() < 0.005 {
        target
    } else {
        next
    }
}

/// Gerstner wave settings shared by the water shader (`shaders/water.vert.wgsl`)
/// and the CPU surface height sampler, so swimming and the underwater camera test
/// follow the same waves that are drawn.
pub const WAVE_AMPLITUDE: f32 = 0.35;
pub const WAVE_FREQUENCY: f32 = 0.12;
pub const WAVE_SPEED: f32 = 1.2;

/// Vertical Gerstner wave displacement at absolute world XZ and time, in meters.
/// Matches the four wave sums in `gerstner_waves` (`shaders/water.vert.wgsl`).
pub fn wave_height_at(x: f32, z: f32, time: f32) -> f32 {
    let wave = |dir: [f32; 2], k: f32, w: f32, a: f32, offset: f32| {
        let phase = (dir[0] * x + dir[1] * z) * k + time * w + offset;
        a * phase.sin()
    };
    let amplitude = WAVE_AMPLITUDE;
    let frequency = WAVE_FREQUENCY;
    let speed = WAVE_SPEED;
    // Directions are normalized like the shader constants.
    let d1 = normalize2(0.8, 0.6);
    let d2 = normalize2(-0.3, 0.95);
    let d3 = normalize2(0.6, -0.8);
    let d4 = normalize2(-0.9, -0.4);
    wave(d1, frequency * 0.5, speed * 0.7, amplitude * 1.0, 0.0)
        + wave(d2, frequency * 1.2, speed * 1.1, amplitude * 0.4, 2.1)
        + wave(d3, frequency * 3.0, speed * 1.8, amplitude * 0.15, 4.7)
        + wave(d4, frequency * 8.0, speed * 3.0, amplitude * 0.05, 1.3)
}

fn normalize2(x: f32, z: f32) -> [f32; 2] {
    let len = (x * x + z * z).sqrt().max(1e-6);
    [x / len, z / len]
}

/// Water surface height at absolute world XZ and time: the water level plus wave displacement.
pub fn water_surface_height_at(water_level: f32, x: f32, z: f32, time: f32) -> f32 {
    water_level + wave_height_at(x, z, time)
}

/// Water depths where underwater visibility starts to dim and where it is fully deep, in meters.
pub const UNDERWATER_CLEAR_DEPTH: f32 = 2.0;
pub const UNDERWATER_DEEP_DEPTH: f32 = 40.0;

/// Deepness of a water column, 0 in clear shallow water and 1 in deep ocean.
/// The post and water shaders use the same smoothstep to scale fog density, fog color
/// and the blue tint, so shallow shelves stay bright and deep water gets darker.
pub fn underwater_depth_factor(water_column_depth: f32) -> f32 {
    let t = ((water_column_depth - UNDERWATER_CLEAR_DEPTH) / (UNDERWATER_DEEP_DEPTH - UNDERWATER_CLEAR_DEPTH))
        .clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Water renderer: owns the pipeline, bind groups, buffers and water parameters.
pub struct WaterRenderer {
    pipeline: RenderPipeline,
    depth_pipeline: RenderPipeline,
    bind_group_0: BindGroup,
    bind_group_1: BindGroup,
    scene_depth_layout: BindGroupLayout,
    scene_depth_bind_group: BindGroup,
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
    splashes: SplashTracker,

    /// Water level, size and has-water flag of each loaded map chunk.
    chunks: HashMap<ChunkCoord, ChunkWaterSurface>,
    mesh_dirty: bool,
    mesh_origin: Vec3,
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
        inv_view_proj_buffer: &Buffer,
        scene_depth_view: &TextureView,
        water_level: f32,
    ) -> Self {
        // Group 0: camera, light, global, water uniforms and inverse view-projection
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
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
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
                sampler_entry(7), // linear sampler
                sampler_entry(8), // repeat sampler
            ],
        });
        let scene_depth_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Water Scene Depth Layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });

        // Placeholder textures (Rgba8Unorm, linear values)
        let normal_0 = Self::create_texture(device, queue, "Water Normal 0", 1, 1, &[128, 128, 255, 255]);
        let normal_1 = Self::create_texture(device, queue, "Water Normal 1", 1, 1, &[128, 128, 255, 255]);
        let foam = Self::create_texture(device, queue, "Water Foam", 1, 1, &[0, 0, 0, 255]);
        let caustics = Self::create_texture(device, queue, "Water Caustics", 1, 1, &[0, 0, 0, 255]);
        let reflection = Self::create_sky_texture(device, queue, "Water Reflection");
        let refraction = Self::create_texture(device, queue, "Water Refraction", 1, 1, &[8, 40, 64, 255]);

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
            wave_amplitude: WAVE_AMPLITUDE,
            wave_frequency: WAVE_FREQUENCY,
            wave_speed: WAVE_SPEED,
            water_color_shallow: [0.05, 0.28, 0.42],
            _pad_shallow: 0.0,
            water_color_deep: [0.01, 0.05, 0.12],
            fresnel_power: 5.0,
            fresnel_scale: 1.0,
            refractive_index: 1.33,
            depth_scale: 10.0,
            _pad_origin: 0.0,
            origin: [0.0; 3],
            _pad_end: 0.0,
            splashes: [[0.0; 4]; 4],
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
                BindGroupEntry { binding: 4, resource: inv_view_proj_buffer.as_entire_binding() },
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
                BindGroupEntry { binding: 7, resource: BindingResource::Sampler(&linear_sampler) },
                BindGroupEntry { binding: 8, resource: BindingResource::Sampler(&repeat_sampler) },
            ],
        });
        let scene_depth_bind_group = Self::create_scene_depth_bind_group(device, &scene_depth_layout, scene_depth_view);

        // Pipeline
        let water_vertex = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Water Vertex Shader"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/water.vert.wgsl").into()),
        });
        let water_fragment = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Water Fragment Shader"),
            source: ShaderSource::Wgsl(WATER_FRAGMENT_SHADER.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Water Pipeline Layout"),
            bind_group_layouts: &[&group0_layout, &group1_layout, &scene_depth_layout],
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

        // Depth-only pre-pass pipeline: writes the nearest water depth with a trivial
        // fragment shader so the color pass does not blend overlapping water layers
        // at level steps.
        let depth_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Water Depth Pre-pass Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &water_vertex,
                entry_point: Some("vs_main"),
                buffers: &[WaterVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &water_fragment,
                entry_point: Some("fs_depth"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: None,
                    write_mask: ColorWrites::empty(),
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
                depth_write_enabled: true,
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
            depth_pipeline,
            bind_group_0,
            bind_group_1,
            scene_depth_layout,
            scene_depth_bind_group,
            water_buffer,
            uniform,
            vertex_buffer,
            index_buffer,
            index_count: mesh.indices().len() as u32,
            water_level,
            wave_amplitude: WAVE_AMPLITUDE,
            wave_frequency: WAVE_FREQUENCY,
            wave_speed: WAVE_SPEED,
            water_color_shallow: Vec3::new(0.05, 0.28, 0.42),
            water_color_deep: Vec3::new(0.01, 0.05, 0.12),
            fresnel_power: 5.0,
            fresnel_scale: 1.0,
            refractive_index: 1.33,
            depth_scale: 10.0,
            splashes: SplashTracker::default(),
            chunks: HashMap::new(),
            mesh_dirty: false,
            mesh_origin: Vec3::ZERO,
        }
    }

    /// Copy loaded chunk water data from a map update. The mesh is rebuilt on the
    /// next `update` so chunk water levels and water flags take effect.
    pub fn apply_map_update(&mut self, update: &MapUpdate, map: &WorldMap) {
        let mut changed = false;
        for coord in &update.unloaded {
            if self.chunks.remove(coord).is_some() {
                changed = true;
            }
        }
        for coord in &update.loaded {
            if let Some(chunk) = map.chunk(*coord) {
                self.chunks.insert(
                    *coord,
                    ChunkWaterSurface {
                        coord: *coord,
                        size: chunk.size,
                        water_level: chunk.water_level,
                        has_water: chunk.has_water,
                    },
                );
                changed = true;
            }
        }
        if changed {
            self.mesh_dirty = true;
        }
    }

    /// Number of loaded map chunks available to water rendering.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Point the water shader at a new single-sample scene depth texture, such as
    /// after a resize.
    pub fn set_scene_depth_view(&mut self, device: &Device, view: &TextureView) {
        self.scene_depth_bind_group = Self::create_scene_depth_bind_group(device, &self.scene_depth_layout, view);
    }

    fn create_scene_depth_bind_group(device: &Device, layout: &BindGroupLayout, view: &TextureView) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Water Scene Depth Bind Group"),
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(view),
            }],
        })
    }

    fn rebuild_mesh(&mut self, device: &Device, origin: Vec3) {
        let surfaces: Vec<ChunkWaterSurface> = self.chunks.values().copied().collect();
        let (vertices, indices) = build_water_geometry(&surfaces, self.water_level, origin);
        if vertices.is_empty() || indices.is_empty() {
            self.index_count = 0;
            self.mesh_origin = origin;
            self.mesh_dirty = false;
            return;
        }
        self.vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: BufferUsages::VERTEX,
        });
        self.index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Water Index Buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: BufferUsages::INDEX,
        });
        self.index_count = indices.len() as u32;
        self.mesh_origin = origin;
        self.mesh_dirty = false;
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

    /// Rebuild the water mesh when chunk data or the floating origin changes, then
    /// update the water uniform from the camera, time and floating-origin offset.
    pub fn update(
        &mut self,
        device: &Device,
        camera: &Camera,
        time: &crate::engine::time::Time,
        queue: &Queue,
        origin: Vec3,
    ) {
        let origin_changed = (origin.x - self.mesh_origin.x).abs() > 1e-3
            || (origin.z - self.mesh_origin.z).abs() > 1e-3;
        if self.mesh_dirty || origin_changed {
            self.rebuild_mesh(device, origin);
        }
        self.uniform.view_proj = camera.view_proj_matrix().to_cols_array_2d();
        self.uniform.view = camera.view_matrix().to_cols_array_2d();
        self.uniform.camera_pos = camera.position.into();
        self.uniform.origin = [origin.x, 0.0, origin.z];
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
        self.splashes.advance(time.delta_seconds().clamp(0.0, 0.1));
        self.uniform.splashes = self.splashes.entries();
        queue.write_buffer(&self.water_buffer, 0, bytemuck::bytes_of(&self.uniform));
    }

    /// Add a splash ripple at absolute world XZ (strength 0..1).
    pub fn add_splash(&mut self, x: f32, z: f32, strength: f32) {
        self.splashes.add(x, z, strength);
    }

    /// Draw the water plane into the transparent pass
    pub fn render(&self, render_pass: &mut RenderPass<'_>) {
        if self.index_count == 0 {
            return;
        }
        render_pass.set_bind_group(0, &self.bind_group_0, &[]);
        render_pass.set_bind_group(1, &self.bind_group_1, &[]);
        render_pass.set_bind_group(2, &self.scene_depth_bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.set_index_buffer(self.index_buffer.slice(..), IndexFormat::Uint32);
        render_pass.set_pipeline(&self.depth_pipeline);
        render_pass.draw_indexed(0..self.index_count, 0, 0..1);
        render_pass.set_pipeline(&self.pipeline);
        render_pass.draw_indexed(0..self.index_count, 0, 0..1);
    }

    /// Set the base water level (outer ocean height)
    #[allow(dead_code)]
    pub fn set_water_level(&mut self, level: f32) {
        self.water_level = level;
        self.mesh_dirty = true;
    }

    /// Check if camera is underwater
    #[allow(dead_code)]
    pub fn is_camera_underwater(&self, camera: &Camera) -> bool {
        camera.position.y < self.water_level
    }
}
