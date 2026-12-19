//! World chunk system

use crate::world::streaming::{ChunkCoord, ChunkMetadata, ChunkLoadState, ChunkPriority};
use glam::{Vec3, Vec2};
use anyhow::Result;
use std::collections::HashMap;

/// World chunk containing all data for a region
pub struct WorldChunk {
    metadata: ChunkMetadata,
    terrain: Option<TerrainData>,
    objects: HashMap<u64, ChunkObject>,
    vegetation: VegetationData,
    navmesh: Option<NavMeshData>,
    streaming_bounds: StreamingBounds,
}

#[derive(Debug, Clone)]
pub struct TerrainData {
    pub heightmap: Vec<f32>,
    pub resolution: u32,
    pub scale: Vec3,
    pub splatmap: Option<SplatmapData>,
    pub normal_map: Option<NormalMapData>,
    pub gpu_resources: Option<TerrainGpuResources>,
}

#[derive(Debug, Clone)]
pub struct SplatmapData {
    pub layers: Vec<SplatLayer>,
    pub texture: Vec<u8>, // RGBA8 per pixel
    pub resolution: u32,
}

#[derive(Debug, Clone)]
pub struct SplatLayer {
    pub name: String,
    pub albedo_texture: String,
    pub normal_texture: String,
    pub metallic: f32,
    pub roughness: f32,
}

#[derive(Debug, Clone)]
pub struct NormalMapData {
    pub data: Vec<u8>, // RG8 or RGBA8
    pub resolution: u32,
}

#[derive(Debug, Clone)]
pub struct TerrainGpuResources {
    pub heightmap_texture: u64, // Placeholder for GPU handle
    pub splatmap_texture: u64,
    pub normalmap_texture: u64,
    pub vertex_buffer: u64,
    pub index_buffer: u64,
}

#[derive(Debug, Clone)]
pub struct ChunkObject {
    pub id: u64,
    pub model_path: String,
    pub position: Vec3,
    pub rotation: glam::Quat,
    pub scale: Vec3,
    pub lod_level: u32,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
    pub static_object: bool,
    pub components: Vec<ObjectComponent>,
}

#[derive(Debug, Clone)]
pub enum ObjectComponent {
    Collider(ColliderData),
    AudioSource(AudioSourceData),
    Light(LightData),
    Script(ScriptData),
    ParticleSystem(ParticleSystemData),
}

#[derive(Debug, Clone)]
pub struct ColliderData {
    pub shape: ColliderShape,
    pub mass: f32,
    pub friction: f32,
    pub restitution: f32,
    pub is_trigger: bool,
}

#[derive(Debug, Clone)]
pub enum ColliderShape {
    Box { half_extents: Vec3 },
    Sphere { radius: f32 },
    Capsule { half_height: f32, radius: f32 },
    Mesh { path: String },
    ConvexHull { points: Vec<Vec3> },
}

#[derive(Debug, Clone)]
pub struct AudioSourceData {
    pub clip: String,
    pub volume: f32,
    pub pitch: f32,
    pub looped: bool,
    pub spatial: bool,
    pub min_distance: f32,
    pub max_distance: f32,
}

#[derive(Debug, Clone)]
pub struct LightData {
    pub light_type: LightType,
    pub color: Vec3,
    pub intensity: f32,
    pub range: f32,
    pub spot_angle: f32,
    pub cast_shadows: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightType {
    Point,
    Spot,
    Directional,
    Area,
}

#[derive(Debug, Clone)]
pub struct ScriptData {
    pub script_path: String,
    pub properties: HashMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct ParticleSystemData {
    pub template: String,
    pub auto_play: bool,
    pub duration: f32,
}

#[derive(Debug, Clone)]
pub struct VegetationData {
    pub instances: Vec<VegetationInstance>,
    pub biomes: Vec<BiomeData>,
    pub gpu_resources: Option<VegetationGpuResources>,
}

#[derive(Debug, Clone)]
pub struct VegetationInstance {
    pub prototype_id: u32,
    pub position: Vec3,
    pub rotation: f32,
    pub scale: Vec3,
    pub color_variation: Vec3,
    pub wind_offset: f32,
}

#[derive(Debug, Clone)]
pub struct BiomeData {
    pub name: String,
    pub prototypes: Vec<VegetationPrototype>,
    pub density: f32,
    pub min_scale: f32,
    pub max_scale: f32,
}

#[derive(Debug, Clone)]
pub struct VegetationPrototype {
    pub id: u32,
    pub model_path: String,
    pub lod_models: Vec<String>,
    pub billboard_texture: Option<String>,
    pub min_scale: f32,
    pub max_scale: f32,
    pub alignment: Alignment,
    pub wind_reactivity: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Alignment {
    Vertical,
    TerrainNormal,
    Random,
}

#[derive(Debug, Clone)]
pub struct VegetationGpuResources {
    pub instance_buffers: Vec<u64>,
    pub index_buffer: u64,
    pub vertex_buffer: u64,
}

#[derive(Debug, Clone)]
pub struct NavMeshData {
    pub tiles: Vec<NavMeshTile>,
    pub bounds: [Vec3; 2],
}

#[derive(Debug, Clone)]
pub struct NavMeshTile {
    pub poly_refs: Vec<u64>,
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub bounds: [Vec3; 2],
}

#[derive(Debug, Clone)]
pub struct StreamingBounds {
    pub load_bounds: [Vec3; 2],
    pub render_bounds: [Vec3; 2],
    pub priority_zones: Vec<PriorityZone>,
}

#[derive(Debug, Clone)]
pub struct PriorityZone {
    pub bounds: [Vec3; 2],
    pub priority: ChunkPriority,
    pub condition: ZoneCondition,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZoneCondition {
    Always,
    PlayerNear,
    MissionActive,
    TimeOfDay(f32, f32), // start, end
    Weather(WeatherType),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeatherType {
    Clear,
    Rain,
    Snow,
    Fog,
    Storm,
}

impl WorldChunk {
    pub fn new(coord: ChunkCoord, chunk_size: f32) -> Self {
        let bounds = [
            Vec3::new(coord.x as f32 * chunk_size, -1000.0, coord.z as f32 * chunk_size),
            Vec3::new((coord.x + 1) as f32 * chunk_size, 1000.0, (coord.z + 1) as f32 * chunk_size),
        ];

        Self {
            metadata: ChunkMetadata {
                coord,
                bounds,
                state: ChunkLoadState::Unloaded,
                priority: ChunkPriority::Background,
                last_used: 0.0,
                load_time: 0.0,
                dependencies: Vec::new(),
                size_bytes: 0,
            },
            terrain: None,
            objects: HashMap::new(),
            vegetation: VegetationData {
                instances: Vec::new(),
                biomes: Vec::new(),
                gpu_resources: None,
            },
            navmesh: None,
            streaming_bounds: StreamingBounds {
                load_bounds: bounds,
                render_bounds: bounds,
                priority_zones: Vec::new(),
            },
        }
    }

    pub fn metadata(&self) -> &ChunkMetadata {
        &self.metadata
    }

    pub fn metadata_mut(&mut self) -> &mut ChunkMetadata {
        &mut self.metadata
    }

    pub fn set_terrain(&mut self, terrain: TerrainData) {
        self.terrain = Some(terrain);
    }

    pub fn terrain(&self) -> Option<&TerrainData> {
        self.terrain.as_ref()
    }

    pub fn terrain_mut(&mut self) -> Option<&mut TerrainData> {
        self.terrain.as_mut()
    }

    pub fn add_object(&mut self, object: ChunkObject) {
        self.objects.insert(object.id, object);
    }

    pub fn remove_object(&mut self, id: u64) -> Option<ChunkObject> {
        self.objects.remove(&id)
    }

    pub fn object(&self, id: u64) -> Option<&ChunkObject> {
        self.objects.get(&id)
    }

    pub fn objects(&self) -> &HashMap<u64, ChunkObject> {
        &self.objects
    }

    pub fn objects_mut(&mut self) -> &mut HashMap<u64, ChunkObject> {
        &mut self.objects
    }

    pub fn set_vegetation(&mut self, vegetation: VegetationData) {
        self.vegetation = vegetation;
    }

    pub fn vegetation(&self) -> &VegetationData {
        &self.vegetation
    }

    pub fn vegetation_mut(&mut self) -> &mut VegetationData {
        &mut self.vegetation
    }

    pub fn set_navmesh(&mut self, navmesh: NavMeshData) {
        self.navmesh = Some(navmesh);
    }

    pub fn navmesh(&self) -> Option<&NavMeshData> {
        self.navmesh.as_ref()
    }

    pub fn bounds(&self) -> [Vec3; 2] {
        self.metadata.bounds
    }

    pub fn update_bounds(&mut self) {
        // Recalculate bounds based on content
        let mut min = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut max = Vec3::new(f32::MIN, f32::MIN, f32::MIN);

        for obj in self.objects.values() {
            min = min.min(obj.position - obj.scale);
            max = max.max(obj.position + obj.scale);
        }

        for inst in &self.vegetation.instances {
            min = min.min(inst.position - inst.scale);
            max = max.max(inst.position + inst.scale);
        }

        if let Some(terrain) = &self.terrain {
            let res = terrain.resolution as f32;
            let scale = terrain.scale;
            min = min.min(Vec3::new(0.0, 0.0, 0.0) * scale);
            max = max.max(Vec3::new(res, terrain.heightmap.iter().fold(0.0f32, |a, &b| a.max(b)), res) * scale);
        }

        self.metadata.bounds = [min, max];
    }

    pub fn memory_usage(&self) -> u64 {
        let mut bytes = 0;

        if let Some(terrain) = &self.terrain {
            bytes += terrain.heightmap.len() as u64 * 4;
            if let Some(splat) = &terrain.splatmap {
                bytes += splat.texture.len() as u64;
            }
            if let Some(normal) = &terrain.normal_map {
                bytes += normal.data.len() as u64;
            }
        }

        for obj in self.objects.values() {
            bytes += std::mem::size_of_val(obj) as u64;
            bytes += obj.model_path.len() as u64;
        }

        for inst in &self.vegetation.instances {
            bytes += std::mem::size_of_val(inst) as u64;
        }

        if let Some(navmesh) = &self.navmesh {
            for tile in &navmesh.tiles {
                bytes += tile.vertices.len() as u64 * 12;
                bytes += tile.indices.len() as u64 * 4;
            }
        }

        bytes
    }
}

/// Chunk manager for coordinating multiple chunks
pub struct ChunkManager {
    chunks: HashMap<ChunkCoord, WorldChunk>,
    chunk_size: f32,
    active_center: ChunkCoord,
    load_radius: u32,
}

impl ChunkManager {
    pub fn new(chunk_size: f32, load_radius: u32) -> Self {
        Self {
            chunks: HashMap::new(),
            chunk_size,
            active_center: ChunkCoord::new(0, 0),
            load_radius,
        }
    }

    pub fn get_or_create(&mut self, coord: ChunkCoord) -> &mut WorldChunk {
        self.chunks.entry(coord).or_insert_with(|| WorldChunk::new(coord, self.chunk_size))
    }

    pub fn get(&self, coord: ChunkCoord) -> Option<&WorldChunk> {
        self.chunks.get(&coord)
    }

    pub fn get_mut(&mut self, coord: ChunkCoord) -> Option<&mut WorldChunk> {
        self.chunks.get_mut(&coord)
    }

    pub fn remove(&mut self, coord: ChunkCoord) -> Option<WorldChunk> {
        self.chunks.remove(&coord)
    }

    pub fn set_active_center(&mut self, center: ChunkCoord) {
        self.active_center = center;
    }

    pub fn active_chunks(&self) -> impl Iterator<Item = (&ChunkCoord, &WorldChunk)> {
        self.chunks.iter().filter(|(coord, _)| {
            coord.distance_to(&self.active_center) <= self.load_radius
        })
    }

    pub fn update_active_center(&mut self, position: Vec3) {
        let new_center = ChunkCoord::from_position(position, self.chunk_size);
        if new_center != self.active_center {
            self.active_center = new_center;
        }
    }
}