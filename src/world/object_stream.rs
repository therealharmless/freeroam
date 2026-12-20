//! Spawns and despawns chunk object meshes when map chunks load or unload.

use crate::assets::manager::{AlphaMode, AssetManager, Handle, MaterialData, MeshData, ModelAsset, TextureAsset};
use crate::graphics::culling::{CHUNK_OBJECT_DRAW_DISTANCE, CHUNK_OBJECT_LOD_DISTANCE};
use crate::graphics::renderer::{ModelHandle, Renderer};
use crate::world::chunk_format::ChunkObjectRecords;
use crate::world::map::{MapUpdate, WorldMap};
use crate::world::map_layout::RegionLayout;
use crate::world::objects::{
    build_chunk_objects_from_records, build_chunk_objects_lod, ChunkMaterial, ChunkObjectLod,
    ChunkObjects, ObjectCounts,
};
use crate::world::streaming::ChunkCoord;
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use tracing::{error, info, warn};

/// Building wall colors by palette index.
const WALL_COLORS: [[f32; 3]; 4] = [
    [0.76, 0.65, 0.50],
    [0.62, 0.57, 0.50],
    [0.68, 0.40, 0.30],
    [0.52, 0.58, 0.64],
];

struct SpawnedChunk {
    handle: ModelHandle,
    counts: ObjectCounts,
}

/// Owns the map material textures and keeps the renderer in sync with loaded map chunks.
pub struct ChunkObjectStreamer {
    textures: HashMap<String, Handle<TextureAsset>>,
    missing_textures: HashSet<String>,
    spawned: HashMap<ChunkCoord, SpawnedChunk>,
}

impl ChunkObjectStreamer {
    /// Load the road and sign textures used by chunk object meshes.
    pub fn new(layout: &RegionLayout, asset_manager: &mut AssetManager) -> Self {
        let mut paths: Vec<&'static str> = layout.roads.iter().map(|road| road.surface_texture).collect();
        paths.extend(layout.signs.iter().map(|sign| sign.texture));
        paths.sort_unstable();
        paths.dedup();

        let mut textures = HashMap::new();
        let mut loaded = 0usize;
        for path in &paths {
            match asset_manager.load::<TextureAsset>(Path::new(path)) {
                Ok(handle) => {
                    textures.insert(path.to_string(), handle);
                    loaded += 1;
                }
                Err(e) => error!("Failed to load map texture {}: {}", path, e),
            }
        }
        info!(
            "Map textures loaded: {}/{} ({} roads, {} signs)",
            loaded,
            paths.len(),
            layout.roads.len(),
            layout.signs.len()
        );
        Self { textures, missing_textures: HashSet::new(), spawned: HashMap::new() }
    }

    /// Load a road or sign texture named by a chunk file record. Each unique path is
    /// tried once; missing textures keep the plain fallback material.
    fn ensure_texture(&mut self, path: &str, asset_manager: &mut AssetManager) {
        if self.textures.contains_key(path) || self.missing_textures.contains(path) {
            return;
        }
        match asset_manager.load::<TextureAsset>(Path::new(path)) {
            Ok(handle) => {
                self.textures.insert(path.to_string(), handle);
            }
            Err(e) => {
                error!("Failed to load chunk texture {}: {}", path, e);
                self.missing_textures.insert(path.to_string());
            }
        }
    }

    fn ensure_records_textures(&mut self, records: &ChunkObjectRecords, asset_manager: &mut AssetManager) {
        for road in &records.roads {
            self.ensure_texture(&road.surface_texture, asset_manager);
        }
        for sign in &records.signs {
            self.ensure_texture(&sign.texture, asset_manager);
        }
    }

    /// Number of textures loaded for chunk objects.
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Number of chunks with spawned object meshes.
    pub fn active_chunks(&self) -> usize {
        self.spawned.len()
    }

    /// Total object counts across all active chunks.
    pub fn active_counts(&self) -> ObjectCounts {
        let mut totals = ObjectCounts::default();
        for spawned in self.spawned.values() {
            totals.add(&spawned.counts);
        }
        totals
    }

    /// True when the chunk currently has spawned object meshes.
    pub fn is_spawned(&self, coord: ChunkCoord) -> bool {
        self.spawned.contains_key(&coord)
    }

    /// Despawn objects for unloaded chunks and spawn objects for newly loaded chunks.
    /// `render_origin` is the floating-origin offset: chunk meshes are stored local to
    /// their chunk center and placed at `chunk_center - render_origin`.
    pub fn apply_update(
        &mut self,
        update: &MapUpdate,
        map: &WorldMap,
        asset_manager: &mut AssetManager,
        render_origin: Vec3,
        renderer: &mut Renderer,
    ) {
        let mut despawned = 0usize;
        for coord in &update.unloaded {
            if let Some(spawned) = self.spawned.remove(coord) {
                if renderer.remove_model(spawned.handle) {
                    despawned += 1;
                }
            }
        }

        let mut spawned_chunks = 0usize;
        let mut spawned_counts = ObjectCounts::default();
        for coord in &update.loaded {
            if self.spawned.contains_key(coord) {
                continue;
            }
            // File-backed chunks may name textures that are not in the region layout.
            if let Some(chunk) = map.chunk(*coord) {
                if chunk.from_file {
                    self.ensure_records_textures(&chunk.objects, asset_manager);
                }
            }

            // Snap objects to the rendered terrain mesh height so roads and buildings sit on the surface.
            let chunk_size = map.chunk_size();
            let center_x = (coord.x as f32 + 0.5) * chunk_size;
            let center_z = (coord.z as f32 + 0.5) * chunk_size;
            let (model_full, model_far, counts) = {
                let renderer_ref: &Renderer = renderer;
                let height_at = |x: f32, z: f32| renderer_ref.ground_height(x, z);
                // File-backed chunks use their stored records (even when empty).
                let build = |lod: ChunkObjectLod| match map.chunk(*coord) {
                    Some(chunk) if chunk.from_file => {
                        build_chunk_objects_from_records(*coord, &chunk.objects, &height_at, lod)
                    }
                    _ => build_chunk_objects_lod(
                        *coord,
                        chunk_size,
                        map.layout(),
                        map.water_level(),
                        &height_at,
                        lod,
                    ),
                };
                let objects = build(ChunkObjectLod::Full);
                if objects.is_empty() {
                    continue;
                }
                let counts = objects.counts;
                let far_objects = build(ChunkObjectLod::Far);
                (
                    self.build_model(objects, center_x, center_z),
                    self.build_model(far_objects, center_x, center_z),
                    counts,
                )
            };
            let transform = Mat4::from_translation(Vec3::new(
                center_x - render_origin.x,
                0.0,
                center_z - render_origin.z,
            ));
            match renderer.add_model_instanced_lod(
                &[&model_full, &model_far],
                &[CHUNK_OBJECT_LOD_DISTANCE],
                CHUNK_OBJECT_DRAW_DISTANCE,
                asset_manager,
                &[transform],
            ) {
                Ok(handle) => {
                    self.spawned.insert(*coord, SpawnedChunk { handle, counts });
                    spawned_chunks += 1;
                    spawned_counts.add(&counts);
                }
                Err(e) => warn!("Failed to spawn chunk objects at {:?}: {}", coord, e),
            }
        }

        if spawned_chunks > 0 || despawned > 0 {
            info!(
                "Chunk objects: spawned {} chunk(s) ({} building(s), {} road segment(s), {} prop(s), {} sign(s)), despawned {}; active chunks {}, renderer models {}",
                spawned_chunks,
                spawned_counts.buildings,
                spawned_counts.road_segments,
                spawned_counts.props,
                spawned_counts.signs,
                despawned,
                self.spawned.len(),
                renderer.model_count()
            );
        }
    }

    /// Convert one chunk's generated meshes into a renderer model asset.
    /// Mesh vertices stay local to the chunk center so coordinates remain small
    /// when the player is far from the absolute world origin.
    fn build_model(&self, objects: ChunkObjects, center_x: f32, center_z: f32) -> ModelAsset {
        let mut material_keys: Vec<ChunkMaterial> = Vec::new();
        let mut materials: Vec<MaterialData> = Vec::new();
        let mut meshes: Vec<MeshData> = Vec::with_capacity(objects.meshes.len());

        for mut mesh in objects.meshes {
            for vertex in &mut mesh.vertices {
                vertex.position[0] -= center_x;
                vertex.position[2] -= center_z;
            }
            let material_index = match material_keys.iter().position(|key| *key == mesh.material) {
                Some(index) => index,
                None => {
                    material_keys.push(mesh.material);
                    materials.push(self.material_data(mesh.material));
                    material_keys.len() - 1
                }
            };
            let (min, max) = mesh_bounds(&mesh.vertices);
            meshes.push(MeshData {
                name: mesh.name,
                vertices: mesh.vertices,
                indices: mesh.indices,
                material_index: Some(material_index),
                bounds: (min, max),
            });
        }

        ModelAsset { meshes, materials, nodes: Vec::new(), animations: Vec::new() }
    }

    fn material_data(&self, key: ChunkMaterial) -> MaterialData {
        let mut material = MaterialData {
            name: key.name().to_string(),
            albedo_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 0.0,
            roughness_factor: 0.8,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            albedo_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
        };
        match key {
            ChunkMaterial::Road(path) => {
                material.roughness_factor = 0.9;
                material.albedo_texture = self.textures.get(path).copied();
            }
            ChunkMaterial::SignFace(path) => {
                material.roughness_factor = 0.5;
                material.double_sided = true;
                material.albedo_texture = self.textures.get(path).copied();
            }
            ChunkMaterial::BuildingWall(index) => {
                let color = WALL_COLORS[index as usize % WALL_COLORS.len()];
                material.albedo_factor = [color[0], color[1], color[2], 1.0];
                material.roughness_factor = 0.85;
            }
            ChunkMaterial::BuildingRoof => {
                material.albedo_factor = [0.22, 0.23, 0.25, 1.0];
                material.roughness_factor = 0.8;
            }
            ChunkMaterial::SignPost => {
                material.albedo_factor = [0.42, 0.44, 0.47, 1.0];
                material.metallic_factor = 0.6;
                material.roughness_factor = 0.45;
            }
            ChunkMaterial::Crate => {
                material.albedo_factor = [0.55, 0.36, 0.18, 1.0];
                material.roughness_factor = 0.9;
            }
            ChunkMaterial::Barrier => {
                material.albedo_factor = [0.68, 0.66, 0.60, 1.0];
                material.roughness_factor = 0.95;
            }
            ChunkMaterial::LampPost => {
                material.albedo_factor = [0.14, 0.15, 0.17, 1.0];
                material.metallic_factor = 0.7;
                material.roughness_factor = 0.45;
            }
            ChunkMaterial::LampGlow => {
                material.albedo_factor = [1.0, 0.9, 0.65, 1.0];
                material.emissive_factor = [3.0, 2.4, 1.4];
                material.roughness_factor = 0.4;
            }
        }
        material
    }
}

fn mesh_bounds(vertices: &[crate::graphics::pipeline::Vertex]) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);
    for vertex in vertices {
        let p = Vec3::from(vertex.position);
        min = min.min(p);
        max = max.max(p);
    }
    if vertices.is_empty() {
        (Vec3::ZERO, Vec3::ZERO)
    } else {
        (min, max)
    }
}
