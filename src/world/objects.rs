//! Streamed chunk object meshes: buildings, roads, props and signs.
//!
//! Meshes come from chunk object records: either collected from the region layout
//! and terrain height, or loaded from a chunk file. `ChunkObjectStreamer` uploads
//! them when a chunk loads and removes them when the chunk unloads.

use crate::graphics::pipeline::Vertex;
use crate::world::chunk_format::{
    ChunkBuilding, ChunkObjectRecords, ChunkProp, ChunkPropKind, ChunkRoad, ChunkSign,
};
use crate::world::map_layout::{RegionLayout, Road, RoadClass};
use crate::world::streaming::ChunkCoord;
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::sync::{Mutex, OnceLock};

/// Height above the terrain height map for road surfaces.
pub const ROAD_SURFACE_OFFSET: f32 = 0.08;

/// Mesh detail level for streamed chunk objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkObjectLod {
    /// Full detail: roads, buildings with roofs and crates, road props and signs.
    Full,
    /// Far detail: roads and building wall boxes only. Small props, crates, roofs and signs are dropped.
    Far,
}

/// Test scene areas that streamed buildings must not cover.
const TEST_CLEAR_ZONES: [(f32, f32, f32); 5] = [
    (26.0, 113.0, 44.0),  // player and car spawn
    (28.0, 106.0, 12.0),  // test monument
    (33.5, 105.0, 14.0),  // material test panels
    (20.0, 140.0, 20.0),  // colored test cubes
    (22.6, 133.9, 14.0),  // white test cube
];

/// Material of one generated chunk mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChunkMaterial {
    /// Road surface with the given texture path under `assets/`.
    Road(&'static str),
    /// Sign face with the given texture path under `assets/`.
    SignFace(&'static str),
    /// Building wall color from the wall palette.
    BuildingWall(u8),
    BuildingRoof,
    SignPost,
    Crate,
    Barrier,
    LampPost,
    LampGlow,
}

impl ChunkMaterial {
    pub fn name(self) -> &'static str {
        match self {
            ChunkMaterial::Road(_) => "road",
            ChunkMaterial::SignFace(_) => "sign_face",
            ChunkMaterial::BuildingWall(_) => "building_wall",
            ChunkMaterial::BuildingRoof => "building_roof",
            ChunkMaterial::SignPost => "sign_post",
            ChunkMaterial::Crate => "crate",
            ChunkMaterial::Barrier => "barrier",
            ChunkMaterial::LampPost => "lamp_post",
            ChunkMaterial::LampGlow => "lamp_glow",
        }
    }
}

/// Object counts for one chunk or for all active chunks.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ObjectCounts {
    pub road_segments: usize,
    pub buildings: usize,
    pub props: usize,
    pub signs: usize,
}

impl ObjectCounts {
    pub fn add(&mut self, other: &ObjectCounts) {
        self.road_segments += other.road_segments;
        self.buildings += other.buildings;
        self.props += other.props;
        self.signs += other.signs;
    }
}

/// A static box collider for one streamed object (building, prop or sign part).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkCollider {
    pub center: Vec3,
    pub half_extents: Vec3,
    /// Yaw around Y in radians.
    pub yaw: f32,
}

/// One generated mesh with a single material.
#[derive(Debug, Clone)]
pub struct ChunkMesh {
    pub name: String,
    pub material: ChunkMaterial,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// All generated object meshes and static colliders for one map chunk.
#[derive(Debug, Clone)]
pub struct ChunkObjects {
    pub coord: ChunkCoord,
    pub meshes: Vec<ChunkMesh>,
    /// Static box colliders for buildings, props and sign panels/posts.
    pub colliders: Vec<ChunkCollider>,
    pub counts: ObjectCounts,
}

impl ChunkObjects {
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty() && self.colliders.is_empty()
    }
}

/// Vertex and index data for one material layer.
#[derive(Debug, Default)]
struct MeshBuffers {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

/// Collects geometry into one buffer pair per material.
#[derive(Debug, Default)]
struct ChunkBuilder {
    layers: Vec<(ChunkMaterial, MeshBuffers)>,
}

impl ChunkBuilder {
    fn layer(&mut self, material: ChunkMaterial) -> &mut MeshBuffers {
        if let Some(index) = self.layers.iter().position(|(key, _)| *key == material) {
            return &mut self.layers[index].1;
        }
        self.layers.push((material, MeshBuffers::default()));
        &mut self.layers.last_mut().unwrap().1
    }

    fn finish(self, coord: ChunkCoord) -> Vec<ChunkMesh> {
        let mut meshes = Vec::new();
        for (material, buffers) in self.layers {
            if buffers.indices.is_empty() {
                continue;
            }
            meshes.push(ChunkMesh {
                name: format!("chunk_{}_{}_{}", coord.x, coord.z, material.name()),
                material,
                vertices: buffers.vertices,
                indices: buffers.indices,
            });
        }
        meshes
    }
}

/// Intern a texture path so `ChunkMaterial` can keep static string references.
/// Unique paths are stored once for the lifetime of the process.
fn intern_texture(path: &str) -> &'static str {
    static CACHE: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(existing) = guard.get(path) {
        return *existing;
    }
    let leaked: &'static str = Box::leak(path.to_string().into_boxed_str());
    guard.insert(path.to_string(), leaked);
    leaked
}

/// Build all object meshes for one chunk.
///
/// Roads are clipped to the chunk bounds so each road segment is built exactly
/// once. Buildings are generated deterministically from the chunk coordinate.
/// Signs come from the region layout. Props are placed beside roads and buildings.
pub fn build_chunk_objects(
    coord: ChunkCoord,
    chunk_size: f32,
    layout: &RegionLayout,
    water_level: f32,
    height_at: impl Fn(f32, f32) -> f32,
) -> ChunkObjects {
    build_chunk_objects_lod(coord, chunk_size, layout, water_level, height_at, ChunkObjectLod::Full)
}

/// Build chunk objects at a chosen mesh detail level. The far level keeps roads
/// and building wall boxes, and drops small props, crates, roofs and signs.
/// Far meshes have no colliders; physics uses the full building colliders.
pub fn build_chunk_objects_lod(
    coord: ChunkCoord,
    chunk_size: f32,
    layout: &RegionLayout,
    water_level: f32,
    height_at: impl Fn(f32, f32) -> f32,
    lod: ChunkObjectLod,
) -> ChunkObjects {
    let records = collect_chunk_object_records(coord, chunk_size, layout, water_level, &height_at);
    build_chunk_objects_from_records(coord, &records, height_at, lod)
}

/// Build meshes for one chunk from stored object records, for example records
/// loaded from a chunk file. The records carry absolute world coordinates.
pub fn build_chunk_objects_from_records(
    coord: ChunkCoord,
    records: &ChunkObjectRecords,
    height_at: impl Fn(f32, f32) -> f32,
    lod: ChunkObjectLod,
) -> ChunkObjects {
    let mut builder = ChunkBuilder::default();
    let mut counts = ObjectCounts::default();

    build_roads_from_records(&mut builder, &mut counts, &records.roads, &height_at);
    match lod {
        ChunkObjectLod::Full => {
            build_props_from_records(&mut builder, &mut counts, &records.props);
            build_buildings_from_records(&mut builder, &mut counts, &records.buildings, lod);
            build_signs_from_records(&mut builder, &mut counts, &records.signs);
        }
        ChunkObjectLod::Far => {
            build_buildings_from_records(&mut builder, &mut counts, &records.buildings, lod);
        }
    }

    let meshes = builder.finish(coord);
    let colliders = if lod == ChunkObjectLod::Full {
        records.colliders.clone()
    } else {
        Vec::new()
    };
    ChunkObjects { coord, meshes, colliders, counts }
}

/// Collect the road, building, sign, prop and collider records for one chunk
/// from the region layout and terrain height. Used by generated chunks and by
/// chunk file exporters.
pub fn collect_chunk_object_records(
    coord: ChunkCoord,
    chunk_size: f32,
    layout: &RegionLayout,
    water_level: f32,
    height_at: impl Fn(f32, f32) -> f32,
) -> ChunkObjectRecords {
    let x0 = coord.x as f32 * chunk_size;
    let z0 = coord.z as f32 * chunk_size;
    let min = Vec2::new(x0, z0);
    let max = Vec2::new(x0 + chunk_size, z0 + chunk_size);

    let mut records = ChunkObjectRecords::default();
    collect_roads(&mut records.roads, layout, min, max);
    collect_road_props(
        &mut records.props,
        &mut records.colliders,
        layout,
        min,
        max,
        water_level,
        &height_at,
    );
    collect_buildings(
        coord,
        chunk_size,
        layout,
        water_level,
        &height_at,
        &mut records.buildings,
        &mut records.props,
        &mut records.colliders,
    );
    collect_signs(
        layout,
        coord,
        chunk_size,
        &height_at,
        &mut records.signs,
        &mut records.colliders,
    );
    records
}

fn road_segment_count(road: &Road) -> usize {
    if road.points.len() < 2 {
        return 0;
    }
    if road.closed { road.points.len() } else { road.points.len() - 1 }
}

/// Clip a 2D segment to an axis-aligned rectangle. Returns the parameter range on the segment.
fn clip_segment(a: Vec2, b: Vec2, min: Vec2, max: Vec2) -> Option<(f32, f32)> {
    let d = b - a;
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    let checks = [
        (-d.x, a.x - min.x),
        (d.x, max.x - a.x),
        (-d.y, a.y - min.y),
        (d.y, max.y - a.y),
    ];
    for (p, q) in checks {
        if p.abs() < 1e-8 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((t0, t1))
}

/// Collect road segments clipped to the chunk bounds.
fn collect_roads(roads: &mut Vec<ChunkRoad>, layout: &RegionLayout, min: Vec2, max: Vec2) {
    for road in &layout.roads {
        let seg_count = road_segment_count(road);
        if seg_count == 0 {
            continue;
        }
        let tile_length = match road.class {
            RoadClass::Dirt => road.width.max(1.0),
            _ => (road.width * 2.0).max(1.0),
        };
        for i in 0..seg_count {
            let a = road.points[i];
            let b = road.points[(i + 1) % road.points.len()];
            let s0 = road.cumulative_lengths[i];
            let s1 = if i + 1 < road.cumulative_lengths.len() {
                road.cumulative_lengths[i + 1]
            } else {
                road.length
            };
            let a2 = Vec2::new(a.x, a.z);
            let b2 = Vec2::new(b.x, b.z);
            let Some((t0, t1)) = clip_segment(a2, b2, min, max) else {
                continue;
            };
            let p0 = a2.lerp(b2, t0);
            let p1 = a2.lerp(b2, t1);
            if (p1 - p0).length() < 1e-4 {
                continue;
            }
            let v0 = (s0 + (s1 - s0) * t0) / tile_length;
            let v1 = (s0 + (s1 - s0) * t1) / tile_length;
            roads.push(ChunkRoad {
                surface_texture: road.surface_texture.to_string(),
                width: road.width,
                start: [p0.x, p0.y],
                end: [p1.x, p1.y],
                v_start: v0,
                v_end: v1,
            });
        }
    }
}

/// Build road ribbon quads from stored road segment records.
fn build_roads_from_records(
    builder: &mut ChunkBuilder,
    counts: &mut ObjectCounts,
    roads: &[ChunkRoad],
    height_at: &impl Fn(f32, f32) -> f32,
) {
    for road in roads {
        let p0 = Vec2::from_array(road.start);
        let p1 = Vec2::from_array(road.end);
        let length = (p1 - p0).length();
        if length < 1e-4 {
            continue;
        }
        let dir = (p1 - p0) / length;
        let side = Vec2::new(-dir.y, dir.x);
        let half_width = road.width * 0.5;
        let left0 = p0 - side * half_width;
        let right0 = p0 + side * half_width;
        let left1 = p1 - side * half_width;
        let right1 = p1 + side * half_width;
        let v0 = road.v_start;
        let v1 = road.v_end;
        let tangent = [dir.x, 0.0, dir.y, 1.0];
        let normal = [0.0, 1.0, 0.0];
        let corners = [
            (left0, [0.0, v0]),
            (right0, [1.0, v0]),
            (right1, [1.0, v1]),
            (left1, [0.0, v1]),
        ];

        let layer = builder.layer(ChunkMaterial::Road(intern_texture(&road.surface_texture)));
        let base = layer.vertices.len() as u32;
        for (corner, uv) in corners {
            layer.vertices.push(Vertex {
                position: [corner.x, height_at(corner.x, corner.y) + ROAD_SURFACE_OFFSET, corner.y],
                normal,
                tangent,
                uv,
                uv2: [0.0, 0.0],
            });
        }
        layer.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        counts.road_segments += 1;
    }
}

/// Place lamps and barriers beside road segments. Segment selection is based on the
/// full road index so each prop belongs to exactly one chunk.
fn collect_road_props(
    props: &mut Vec<ChunkProp>,
    colliders: &mut Vec<ChunkCollider>,
    layout: &RegionLayout,
    min: Vec2,
    max: Vec2,
    water_level: f32,
    height_at: &impl Fn(f32, f32) -> f32,
) {
    for road in &layout.roads {
        let seg_count = road_segment_count(road);
        if seg_count == 0 {
            continue;
        }
        for i in 0..seg_count {
            let is_lamp = i % 16 == 8;
            let is_barrier = i % 16 == 4;
            if !is_lamp && !is_barrier {
                continue;
            }
            let a = road.points[i];
            let b = road.points[(i + 1) % road.points.len()];
            let mid = Vec2::new((a.x + b.x) * 0.5, (a.z + b.z) * 0.5);
            if mid.x < min.x || mid.x > max.x || mid.y < min.y || mid.y > max.y {
                continue;
            }
            let delta = Vec2::new(b.x - a.x, b.z - a.z);
            let length = delta.length();
            if length < 1e-4 {
                continue;
            }
            let dir = delta / length;
            let side_vec = Vec2::new(-dir.y, dir.x);
            let side = if (i / 16) % 2 == 0 { 1.0 } else { -1.0 };
            let half_width = road.width * 0.5;

            if is_lamp {
                let pos = mid + side_vec * side * (half_width + 1.3);
                let ground = height_at(pos.x, pos.y);
                if ground < water_level + 0.25 {
                    continue;
                }
                // Local +X of the arm points toward the road
                let toward_road = -side_vec * side;
                let yaw = (-toward_road.y).atan2(toward_road.x);
                props.push(ChunkProp {
                    kind: ChunkPropKind::LampPost,
                    center: [pos.x, ground + 3.0, pos.y],
                    half_extents: [0.09, 3.0, 0.09],
                    yaw: 0.0,
                });
                props.push(ChunkProp {
                    kind: ChunkPropKind::LampArm,
                    center: [
                        pos.x + toward_road.x * 0.55,
                        ground + 5.9,
                        pos.y + toward_road.y * 0.55,
                    ],
                    half_extents: [0.6, 0.06, 0.06],
                    yaw,
                });
                props.push(ChunkProp {
                    kind: ChunkPropKind::LampGlow,
                    center: [
                        pos.x + toward_road.x * 1.05,
                        ground + 5.72,
                        pos.y + toward_road.y * 1.05,
                    ],
                    half_extents: [0.24, 0.08, 0.16],
                    yaw,
                });
                colliders.push(ChunkCollider {
                    center: Vec3::new(pos.x, ground + 3.0, pos.y),
                    half_extents: Vec3::new(0.09, 3.0, 0.09),
                    yaw: 0.0,
                });
            } else {
                let pos = mid + side_vec * side * (half_width + 0.9);
                let ground = height_at(pos.x, pos.y);
                if ground < water_level + 0.25 {
                    continue;
                }
                let yaw = (-dir.y).atan2(dir.x);
                let center = [pos.x, ground + 0.42, pos.y];
                let half_extents = [0.9, 0.45, 0.18];
                props.push(ChunkProp { kind: ChunkPropKind::Barrier, center, half_extents, yaw });
                colliders.push(ChunkCollider {
                    center: Vec3::from_array(center),
                    half_extents: Vec3::from_array(half_extents),
                    yaw,
                });
            }
        }
    }
}

/// Build prop boxes from stored prop records. Each lamp glow, barrier and crate
/// counts as one logical prop.
fn build_props_from_records(
    builder: &mut ChunkBuilder,
    counts: &mut ObjectCounts,
    props: &[ChunkProp],
) {
    for prop in props {
        let material = match prop.kind {
            ChunkPropKind::Crate => ChunkMaterial::Crate,
            ChunkPropKind::Barrier => ChunkMaterial::Barrier,
            ChunkPropKind::LampPost | ChunkPropKind::LampArm => ChunkMaterial::LampPost,
            ChunkPropKind::LampGlow => ChunkMaterial::LampGlow,
        };
        let layer = builder.layer(material);
        push_box(
            layer,
            Vec3::from_array(prop.center),
            Vec3::from_array(prop.half_extents),
            prop.yaw,
        );
        if prop.kind.counts_as_prop() {
            counts.props += 1;
        }
    }
}

/// Deterministic hash for chunk-local placement decisions.
fn hash_chunk(coord: ChunkCoord, salt: u32) -> u32 {
    let mut h = (coord.x as u32).wrapping_mul(0x9E37_79B1)
        ^ (coord.z as u32).wrapping_mul(0x85EB_CA77)
        ^ salt.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

/// Rotate an XZ offset by `yaw` around Y (same convention as `Quat::from_rotation_y`).
fn rotate_yaw(x: f32, z: f32, yaw: f32) -> Vec2 {
    let (sin, cos) = yaw.sin_cos();
    Vec2::new(cos * x + sin * z, -sin * x + cos * z)
}

struct BuildingSpot {
    center: Vec2,
    half: Vec2,
    yaw: f32,
    base_y: f32,
    height: f32,
    wall: u8,
    hash: u32,
}

/// Place a few procedural buildings in dry spots clear of roads and the test scene.
/// Building and crate colliders are collected in the same order as the old builder.
fn collect_buildings(
    coord: ChunkCoord,
    chunk_size: f32,
    layout: &RegionLayout,
    water_level: f32,
    height_at: &impl Fn(f32, f32) -> f32,
    buildings: &mut Vec<ChunkBuilding>,
    props: &mut Vec<ChunkProp>,
    colliders: &mut Vec<ChunkCollider>,
) {
    let x0 = coord.x as f32 * chunk_size;
    let z0 = coord.z as f32 * chunk_size;
    let mut spots: Vec<BuildingSpot> = Vec::new();

    for i in 0..16u32 {
        if spots.len() >= 3 {
            break;
        }
        let h = hash_chunk(coord, 0x100 + i);
        let size_bits = hash_chunk(coord, 0x300 + i);
        // 4 x 4 jittered candidate grid across the chunk interior
        let cell_x = 0.2 + 0.6 * ((i % 4) as f32 + 0.5) / 4.0;
        let cell_z = 0.2 + 0.6 * ((i / 4) as f32 + 0.5) / 4.0;
        let fx = cell_x + 0.07 * ((h & 0xff) as f32 / 255.0 - 0.5);
        let fz = cell_z + 0.07 * (((h >> 8) & 0xff) as f32 / 255.0 - 0.5);
        let cx = x0 + fx * chunk_size;
        let cz = z0 + fz * chunk_size;
        let width = 7.0 + (size_bits & 3) as f32 * 2.0;
        let depth = 7.0 + ((size_bits >> 4) & 3) as f32 * 2.0;
        let height = 6.0 + ((size_bits >> 8) & 7) as f32 * 2.0;
        let yaw = (((size_bits >> 12) & 3) as f32) * FRAC_PI_2;
        let wall = ((size_bits >> 16) & 3) as u8;
        let half = Vec2::new(width * 0.5, depth * 0.5);
        let radius = half.x.max(half.y);
        let margin = radius * 1.2 + 2.0;
        if cx < x0 + margin || cx > x0 + chunk_size - margin || cz < z0 + margin || cz > z0 + chunk_size - margin {
            continue;
        }
        let center = Vec2::new(cx, cz);
        if height_at(cx, cz) < water_level + 0.6 {
            continue;
        }

        // Corners of the rotated footprint
        let mut corners = [Vec2::ZERO; 4];
        let corner_positions = [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        for (corner, (sx, sz)) in corners.iter_mut().zip(corner_positions.iter()) {
            *corner = center + rotate_yaw(half.x * *sx, half.y * *sz, yaw);
        }
        if corners.iter().any(|c| height_at(c.x, c.y) < water_level - 0.2) {
            continue;
        }

        // Keep clear of roads and the test objects
        let road_clear = layout
            .nearest_road(cx, cz)
            .map(|(road, distance)| distance - (road.width * 0.5 + 1.5 + radius))
            .unwrap_or(f32::MAX);
        if road_clear < 0.0 {
            continue;
        }
        if TEST_CLEAR_ZONES
            .iter()
            .any(|&(zx, zz, zone_radius)| center.distance(Vec2::new(zx, zz)) < zone_radius + radius)
        {
            continue;
        }
        if spots.iter().any(|spot| {
            let min_distance = spot.half.x.max(spot.half.y) + radius + 2.0;
            spot.center.distance(center) < min_distance
        }) {
            continue;
        }

        let min_ground = corners
            .iter()
            .map(|c| height_at(c.x, c.y))
            .fold(f32::INFINITY, f32::min);
        spots.push(BuildingSpot {
            center,
            half,
            yaw,
            base_y: min_ground - 0.4,
            height,
            wall,
            hash: h,
        });
    }

    for spot in &spots {
        let center_y = spot.base_y + spot.height * 0.5;
        buildings.push(ChunkBuilding {
            center: [spot.center.x, spot.center.y],
            half_extents: [spot.half.x, spot.half.y],
            base_y: spot.base_y,
            height: spot.height,
            yaw: spot.yaw,
            wall: spot.wall,
            detail_seed: spot.hash,
        });
        colliders.push(ChunkCollider {
            center: Vec3::new(spot.center.x, center_y, spot.center.y),
            half_extents: Vec3::new(spot.half.x, spot.height * 0.5, spot.half.y),
            yaw: spot.yaw,
        });

        // Crates beside the building
        let crate_count = 1 + (spot.hash & 1) as usize;
        for c in 0..crate_count {
            let along = if c == 0 { spot.half.y - 1.0 } else { -(spot.half.y - 1.0) };
            let offset = rotate_yaw(spot.half.x + 1.3 + c as f32 * 1.0, along, spot.yaw);
            let cx = spot.center.x + offset.x;
            let cz = spot.center.y + offset.y;
            if cx < x0 || cx > x0 + chunk_size || cz < z0 || cz > z0 + chunk_size {
                continue;
            }
            let ground = height_at(cx, cz);
            if ground < water_level + 0.25 || layout.road_distance(cx, cz) < 2.0 {
                continue;
            }
            let yaw = (((spot.hash >> (8 + c * 2)) & 3) as f32) * FRAC_PI_2;
            let center = [cx, ground + 0.6, cz];
            let half_extents = [0.65, 0.65, 0.65];
            props.push(ChunkProp { kind: ChunkPropKind::Crate, center, half_extents, yaw });
            colliders.push(ChunkCollider {
                center: Vec3::from_array(center),
                half_extents: Vec3::from_array(half_extents),
                yaw,
            });
        }
    }
}

/// Build building wall boxes (and roofs at full detail) from stored records.
fn build_buildings_from_records(
    builder: &mut ChunkBuilder,
    counts: &mut ObjectCounts,
    buildings: &[ChunkBuilding],
    lod: ChunkObjectLod,
) {
    for building in buildings {
        let center_y = building.base_y + building.height * 0.5;
        let wall_layer = builder.layer(ChunkMaterial::BuildingWall(building.wall));
        push_box(
            wall_layer,
            Vec3::new(building.center[0], center_y, building.center[1]),
            Vec3::new(building.half_extents[0], building.height * 0.5, building.half_extents[1]),
            building.yaw,
        );
        counts.buildings += 1;
        if lod == ChunkObjectLod::Far {
            continue;
        }

        let roof_layer = builder.layer(ChunkMaterial::BuildingRoof);
        push_box(
            roof_layer,
            Vec3::new(building.center[0], building.base_y + building.height + 0.2, building.center[1]),
            Vec3::new(building.half_extents[0] + 0.45, 0.25, building.half_extents[1] + 0.45),
            building.yaw,
        );
    }
}

/// Collect signs whose base lies in this chunk and their panel and post colliders.
fn collect_signs(
    layout: &RegionLayout,
    coord: ChunkCoord,
    chunk_size: f32,
    height_at: &impl Fn(f32, f32) -> f32,
    signs: &mut Vec<ChunkSign>,
    colliders: &mut Vec<ChunkCollider>,
) {
    for sign in &layout.signs {
        if ChunkCoord::from_position(sign.position, chunk_size) != coord {
            continue;
        }
        // Anchor the sign to the rendered terrain mesh height, not the smoother
        // continuous sample stored in the region layout.
        let base_y = height_at(sign.position.x, sign.position.z);
        signs.push(ChunkSign {
            position: [sign.position.x, base_y, sign.position.z],
            facing_yaw: sign.facing_yaw,
            width_m: sign.width_m,
            height_m: sign.height_m,
            texture: sign.texture.to_string(),
        });

        let yaw = sign.facing_yaw;
        let right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
        let normal = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let width = sign.width_m;
        let height = sign.height_m;
        let bottom = base_y + 2.0;
        let top = bottom + height;
        let center_y = bottom + height * 0.5;
        let panel_center = Vec3::new(sign.position.x, center_y, sign.position.z);
        let panel_center_minus = panel_center - normal * 0.045;
        colliders.push(ChunkCollider {
            center: panel_center_minus,
            half_extents: Vec3::new(width * 0.5, height * 0.5, 0.06),
            yaw,
        });
        let post_top = top - 0.15;
        let post_height = (post_top - base_y).max(0.3);
        let post_center_y = base_y + post_height * 0.5;
        let offsets: &[f32] = if width < 2.0 { &[0.0] } else { &[-width * 0.32, width * 0.32] };
        for offset in offsets {
            let p = panel_center + right * *offset - normal * 0.12;
            let post_center = Vec3::new(p.x, post_center_y, p.z);
            let post_half = Vec3::new(0.07, post_height * 0.5, 0.07);
            colliders.push(ChunkCollider { center: post_center, half_extents: post_half, yaw });
        }
    }
}

/// Build sign faces, back panels and posts from stored sign records.
fn build_signs_from_records(
    builder: &mut ChunkBuilder,
    counts: &mut ObjectCounts,
    signs: &[ChunkSign],
) {
    for sign in signs {
        let base_y = sign.position[1];
        let base = Vec3::new(sign.position[0], base_y, sign.position[2]);
        let yaw = sign.facing_yaw;
        let right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
        let normal = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let width = sign.width_m;
        let height = sign.height_m;
        let bottom = base_y + 2.0;
        let top = bottom + height;
        let center_y = bottom + height * 0.5;
        let panel_center = Vec3::new(base.x, center_y, base.z);
        let face_center = panel_center + normal * 0.02;
        let half_right = right * (width * 0.5);
        let half_up = Vec3::Y * (height * 0.5);

        let face_layer = builder.layer(ChunkMaterial::SignFace(intern_texture(&sign.texture)));
        let base_index = face_layer.vertices.len() as u32;
        let corners = [
            (face_center - half_right - half_up, [0.0, 1.0]),
            (face_center + half_right - half_up, [1.0, 1.0]),
            (face_center + half_right + half_up, [1.0, 0.0]),
            (face_center - half_right + half_up, [0.0, 0.0]),
        ];
        for (position, uv) in corners {
            face_layer.vertices.push(Vertex {
                position: position.into(),
                normal: normal.into(),
                tangent: [right.x, right.y, right.z, 1.0],
                uv,
                uv2: [0.0, 0.0],
            });
        }
        face_layer.indices.extend_from_slice(&[
            base_index,
            base_index + 1,
            base_index + 2,
            base_index,
            base_index + 2,
            base_index + 3,
        ]);

        // Back panel and posts
        let post_layer = builder.layer(ChunkMaterial::SignPost);
        let panel_center_minus = panel_center - normal * 0.045;
        let panel_half = Vec3::new(width * 0.5, height * 0.5, 0.035);
        push_box(post_layer, panel_center_minus, panel_half, yaw);
        let post_top = top - 0.15;
        let post_height = (post_top - base_y).max(0.3);
        let post_center_y = base_y + post_height * 0.5;
        let offsets: &[f32] = if width < 2.0 { &[0.0] } else { &[-width * 0.32, width * 0.32] };
        for offset in offsets {
            let p = panel_center + right * *offset - normal * 0.12;
            let post_center = Vec3::new(p.x, post_center_y, p.z);
            let post_half = Vec3::new(0.07, post_height * 0.5, 0.07);
            push_box(post_layer, post_center, post_half, yaw);
        }
        counts.signs += 1;
    }
}

/// Append a rotated box with six faces, outward normals and CCW winding.
fn push_box(buffers: &mut MeshBuffers, center: Vec3, half: Vec3, yaw: f32) {
    let (sin, cos) = yaw.sin_cos();
    let rotate = |v: Vec3| Vec3::new(cos * v.x + sin * v.z, v.y, -sin * v.x + cos * v.z);

    // Each face lists four corners in CCW order seen from outside the box.
    let faces: [([Vec3; 4], Vec3, Vec3); 6] = [
        (
            [
                Vec3::new(-1.0, -1.0, 1.0),
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(-1.0, 1.0, 1.0),
            ],
            Vec3::Z,
            Vec3::X,
        ),
        (
            [
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(-1.0, 1.0, -1.0),
                Vec3::new(1.0, 1.0, -1.0),
            ],
            Vec3::NEG_Z,
            Vec3::NEG_X,
        ),
        (
            [
                Vec3::new(-1.0, 1.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(-1.0, 1.0, -1.0),
            ],
            Vec3::Y,
            Vec3::X,
        ),
        (
            [
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(-1.0, -1.0, 1.0),
            ],
            Vec3::NEG_Y,
            Vec3::X,
        ),
        (
            [
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(1.0, 1.0, 1.0),
            ],
            Vec3::X,
            Vec3::NEG_Z,
        ),
        (
            [
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(-1.0, -1.0, 1.0),
                Vec3::new(-1.0, 1.0, 1.0),
                Vec3::new(-1.0, 1.0, -1.0),
            ],
            Vec3::NEG_X,
            Vec3::Z,
        ),
    ];
    let face_uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    for (corners, normal, tangent) in faces {
        let rotated_normal = rotate(normal);
        let rotated_tangent = rotate(tangent);
        let base = buffers.vertices.len() as u32;
        for (corner, uv) in corners.iter().zip(face_uvs.iter()) {
            let local = Vec3::new(corner.x * half.x, corner.y * half.y, corner.z * half.z);
            let position = center + rotate(local);
            buffers.vertices.push(Vertex {
                position: position.into(),
                normal: rotated_normal.into(),
                tangent: [rotated_tangent.x, rotated_tangent.y, rotated_tangent.z, 1.0],
                uv: *uv,
                uv2: [0.0, 0.0],
            });
        }
        buffers
            .indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}
