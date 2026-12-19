//! Level of Detail (LOD) system

use glam::{Vec3, Mat4};
use anyhow::Result;
use std::collections::HashMap;
use tracing::{debug, info};

/// LOD configuration
#[derive(Debug, Clone)]
pub struct LODConfig {
    pub distances: [f32; 5],      // Distance thresholds for each LOD level
    pub screen_size_thresholds: [f32; 5], // Screen space size thresholds
    pub max_lod_level: u32,
    pub fade_distance: f32,       // Crossfade distance between LODs
    pub enable_hlod: bool,        // Hierarchical LOD
    pub hlod_cluster_size: f32,   // Cluster size for HLOD
}

impl Default for LODConfig {
    fn default() -> Self {
        Self {
            distances: [50.0, 150.0, 400.0, 1000.0, 2000.0],
            screen_size_thresholds: [0.5, 0.25, 0.1, 0.05, 0.01],
            max_lod_level: 4,
            fade_distance: 10.0,
            enable_hlod: true,
            hlod_cluster_size: 64.0,
        }
    }
}

/// LOD level
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LODLevel {
    LOD0 = 0,  // Highest detail
    LOD1 = 1,
    LOD2 = 2,
    LOD3 = 3,
    LOD4 = 4,  // Lowest detail / Impostor
    Culled = 5,
}

impl LODLevel {
    pub fn from_distance(distance: f32, config: &LODConfig) -> Self {
        for (i, &dist) in config.distances.iter().enumerate() {
            if distance < dist {
                return match i {
                    0 => LODLevel::LOD0,
                    1 => LODLevel::LOD1,
                    2 => LODLevel::LOD2,
                    3 => LODLevel::LOD3,
                    4 => LODLevel::LOD4,
                    _ => LODLevel::Culled,
                };
            }
        }
        LODLevel::Culled
    }
}

/// LOD model data
#[derive(Debug, Clone)]
pub struct LODModel {
    pub name: String,
    pub lods: Vec<LODMesh>,
    pub bounds: [Vec3; 2], // World space bounds
    pub screen_size: f32,  // Reference screen size at 1 unit distance
}

#[derive(Debug, Clone)]
pub struct LODMesh {
    pub level: LODLevel,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub vertex_buffer: Option<u64>, // GPU handle
    pub index_buffer: Option<u64>,
    pub material_id: Option<u64>,
    pub transition_data: Option<TransitionData>,
}

#[derive(Debug, Clone)]
pub struct TransitionData {
    pub morph_targets: Vec<MorphTarget>,
    pub vertex_mapping: Vec<u32>, // Maps LOD0 vertices to this LOD
}

#[derive(Debug, Clone)]
pub struct MorphTarget {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
}

/// HLOD (Hierarchical LOD) cluster
#[derive(Debug, Clone)]
pub struct HLODCluster {
    pub id: u64,
    pub bounds: [Vec3; 2],
    pub lods: Vec<HLODMesh>,
    pub child_clusters: Vec<u64>,
    pub is_leaf: bool,
}

#[derive(Debug, Clone)]
pub struct HLODMesh {
    pub level: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub vertex_buffer: Option<u64>,
    pub index_buffer: Option<u64>,
    pub material_id: Option<u64>,
}

/// LOD system for managing level of detail
pub struct LODSystem {
    config: LODConfig,
    models: HashMap<String, LODModel>,
    hlod_clusters: HashMap<u64, HLODCluster>,
    lod_selection_cache: HashMap<u64, LODLevel>,
    camera_position: Vec3,
    camera_frustum: [Vec4; 6],
}

impl LODSystem {
    pub fn new(config: LODConfig) -> Self {
        info!("Initializing LOD system");
        Self {
            config,
            models: HashMap::new(),
            hlod_clusters: HashMap::new(),
            lod_selection_cache: HashMap::new(),
            camera_position: Vec3::ZERO,
            camera_frustum: [Vec4::ZERO; 6],
        }
    }

    /// Register a model with LODs
    pub fn register_model(&mut self, model: LODModel) {
        self.models.insert(model.name.clone(), model);
    }

    /// Get model
    pub fn get_model(&self, name: &str) -> Option<&LODModel> {
        self.models.get(name)
    }

    /// Update camera for frustum culling
    pub fn update_camera(&mut self, position: Vec3, frustum_planes: [Vec4; 6]) {
        self.camera_position = position;
        self.camera_frustum = frustum_planes;
        self.lod_selection_cache.clear();
    }

    /// Select LOD level for an object
    pub fn select_lod(
        &mut self,
        object_id: u64,
        model_name: &str,
        world_position: Vec3,
        world_bounds: [Vec3; 2],
        screen_size: f32,
    ) -> LODLevel {
        let cache_key = object_id;

        // Check cache
        if let Some(&cached) = self.lod_selection_cache.get(&cache_key) {
            return cached;
        }

        // Frustum culling
        if !self.bounds_in_frustum(world_bounds) {
            self.lod_selection_cache.insert(cache_key, LODLevel::Culled);
            return LODLevel::Culled;
        }

        // Distance-based LOD
        let distance = (world_position - self.camera_position).length();
        let lod = LODLevel::from_distance(distance, &self.config);

        // Screen size override (more accurate)
        let screen_lod = self.screen_size_to_lod(screen_size);
        let final_lod = lod.max(screen_lod);

        self.lod_selection_cache.insert(cache_key, final_lod);
        final_lod
    }

    fn screen_size_to_lod(&self, screen_size: f32) -> LODLevel {
        for (i, &threshold) in self.config.screen_size_thresholds.iter().enumerate() {
            if screen_size > threshold {
                return match i {
                    0 => LODLevel::LOD0,
                    1 => LODLevel::LOD1,
                    2 => LODLevel::LOD2,
                    3 => LODLevel::LOD3,
                    4 => LODLevel::LOD4,
                    _ => LODLevel::Culled,
                };
            }
        }
        LODLevel::Culled
    }

    fn bounds_in_frustum(&self, bounds: [Vec3; 2]) -> bool {
        for plane in &self.camera_frustum {
            let x = if plane.x > 0.0 { bounds[1].x } else { bounds[0].x };
            let y = if plane.y > 0.0 { bounds[1].y } else { bounds[0].y };
            let z = if plane.z > 0.0 { bounds[1].z } else { bounds[0].z };

            let distance = plane.x * x + plane.y * y + plane.z * z + plane.w;
            if distance < 0.0 {
                return false;
            }
        }
        true
    }

    /// Build HLOD clusters from models
    pub fn build_hlod(&mut self, models: &[&LODModel], cluster_size: f32) -> Result<()> {
        info!("Building HLOD clusters with size {}", cluster_size);

        // Group models into spatial clusters
        let mut clusters = HashMap::new();

        for model in models {
            let center = (model.bounds[0] + model.bounds[1]) * 0.5;
            let cluster_x = (center.x / cluster_size).floor() as i32;
            let cluster_z = (center.z / cluster_size).floor() as i32;
            let key = (cluster_x, cluster_z);

            clusters.entry(key).or_insert_with(Vec::new).push(model);
        }

        // Build HLOD for each cluster
        let mut cluster_id = 0u64;
        for (_, cluster_models) in clusters {
            // Convert Vec<&&LODModel> to Vec<&LODModel>
            let models_ref: Vec<&LODModel> = cluster_models.into_iter().map(|m| *m).collect();
            let bounds = self.compute_cluster_bounds(&models_ref);
            let hlod_cluster = self.build_cluster_hlod(cluster_id, &models_ref, bounds)?;
            self.hlod_clusters.insert(cluster_id, hlod_cluster);
            cluster_id += 1;
        }

        info!("Built {} HLOD clusters", self.hlod_clusters.len());
        Ok(())
    }

    fn compute_cluster_bounds(&self, models: &[&LODModel]) -> [Vec3; 2] {
        let mut min = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut max = Vec3::new(f32::MIN, f32::MIN, f32::MIN);

        for model in models {
            min = min.min(model.bounds[0]);
            max = max.max(model.bounds[1]);
        }

        [min, max]
    }

    fn build_cluster_hlod(
        &self,
        id: u64,
        models: &[&LODModel],
        bounds: [Vec3; 2],
    ) -> Result<HLODCluster> {
        // For each LOD level, combine meshes
        let mut hlod_lods = Vec::new();
        let max_lod = self.config.max_lod_level;

        for lod_level in 0..=max_lod {
            let level = match lod_level {
                0 => LODLevel::LOD0,
                1 => LODLevel::LOD1,
                2 => LODLevel::LOD2,
                3 => LODLevel::LOD3,
                4 => LODLevel::LOD4,
                _ => LODLevel::Culled,
            };

            // Combine meshes at this LOD level
            let mut total_vertices = 0;
            let mut total_triangles = 0;
            let mut material_id = None;

            for model in models {
                if let Some(lod_mesh) = model.lods.iter().find(|m| m.level == level) {
                    total_vertices += lod_mesh.vertex_count;
                    total_triangles += lod_mesh.triangle_count;
                    material_id = material_id.or(lod_mesh.material_id);
                }
            }

            if total_vertices > 0 {
                hlod_lods.push(HLODMesh {
                    level: lod_level,
                    vertex_count: total_vertices,
                    triangle_count: total_triangles,
                    vertex_buffer: None, // Would be created at runtime
                    index_buffer: None,
                    material_id,
                });
            }
        }

        Ok(HLODCluster {
            id,
            bounds,
            lods: hlod_lods,
            child_clusters: Vec::new(),
            is_leaf: true,
        })
    }

    /// Get HLOD for distance
    pub fn get_hlod(&self, distance: f32) -> Option<&HLODCluster> {
        // Find appropriate cluster for camera position
        // This is simplified - real implementation would use spatial index
        self.hlod_clusters.values().next()
    }

    /// Calculate screen size of object
    pub fn calculate_screen_size(&self, bounds: [Vec3; 2], projection: &Mat4) -> f32 {
        // Project bounds to screen space and calculate size
        let center = (bounds[0] + bounds[1]) * 0.5;
        let radius = (bounds[1] - bounds[0]).length() * 0.5;

        // Project center using glam's Vec4 (dereference projection first)
        let clip = *projection * glam::Vec4::new(center.x, center.y, center.z, 1.0);
        if clip.w <= 0.0 {
            return 0.0;
        }

        let ndc = Vec3::new(clip.x, clip.y, clip.z) / clip.w;

        // Approximate screen size using projection's first row x component
        let projected_radius = radius * projection.x_axis.x / clip.w.abs();
        (projected_radius * 2.0).abs()
    }

    /// LOD crossfade factor (0.0 to 1.0)
    pub fn crossfade_factor(&self, distance: f32, lod: LODLevel) -> f32 {
        if lod as u32 >= self.config.max_lod_level {
            return 1.0;
        }

        let next_dist = self.config.distances[lod as usize];
        let current_dist = if lod as u32 == 0 { 0.0 } else { self.config.distances[lod as usize - 1] };
        let fade_start = next_dist - self.config.fade_distance;

        if distance < fade_start {
            1.0
        } else if distance > next_dist {
            0.0
        } else {
            1.0 - (distance - fade_start) / self.config.fade_distance
        }
    }

    /// Get LOD statistics
    pub fn stats(&self) -> LODStats {
        let mut stats = LODStats::default();
        for (_, model) in &self.models {
            stats.total_models += 1;
            stats.total_lods += model.lods.len();
            for lod in &model.lods {
                stats.total_vertices += lod.vertex_count as u64;
                stats.total_triangles += lod.triangle_count as u64;
            }
        }
        stats.hlod_clusters = self.hlod_clusters.len();
        stats.cached_selections = self.lod_selection_cache.len();
        stats
    }
}

/// LOD statistics
#[derive(Debug, Default, Clone)]
pub struct LODStats {
    pub total_models: usize,
    pub total_lods: usize,
    pub total_vertices: u64,
    pub total_triangles: u64,
    pub hlod_clusters: usize,
    pub cached_selections: usize,
}

/// Impostor system for very distant objects
pub struct ImpostorSystem {
    impostors: HashMap<String, ImpostorData>,
    atlas_size: u32,
    views_per_impostor: u32,
}

#[derive(Debug, Clone)]
pub struct ImpostorData {
    pub name: String,
    pub textures: Vec<ImpostorTexture>, // One per view angle
    pub depth_textures: Vec<ImpostorTexture>,
    pub bounds: [Vec3; 2],
    pub view_angles: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ImpostorTexture {
    pub width: u32,
    pub height: u32,
    pub gpu_handle: u64,
}

impl ImpostorSystem {
    pub fn new(atlas_size: u32, views: u32) -> Self {
        Self {
            impostors: HashMap::new(),
            atlas_size,
            views_per_impostor: views,
        }
    }

    /// Generate impostor from model
    pub fn generate_impostor(
        &mut self,
        model_name: &str,
        model: &LODModel,
        renderer: &dyn ImpostorRenderer,
    ) -> Result<()> {
        // Render model from multiple angles
        let angle_step = 360.0 / self.views_per_impostor as f32;
        let mut textures = Vec::new();
        let mut depth_textures = Vec::new();
        let mut view_angles = Vec::new();

        for i in 0..self.views_per_impostor {
            let angle = i as f32 * angle_step;
            view_angles.push(angle);

            // Render from this angle
            let (color, depth) = renderer.render_impostor_view(model, angle, self.atlas_size)?;
            textures.push(color);
            depth_textures.push(depth);
        }

        self.impostors.insert(model_name.to_string(), ImpostorData {
            name: model_name.to_string(),
            textures,
            depth_textures,
            bounds: model.bounds,
            view_angles,
        });

        Ok(())
    }

    /// Render impostor
    pub fn render_impostor(
        &self,
        name: &str,
        camera_position: Vec3,
        camera_forward: Vec3,
        renderer: &dyn ImpostorRenderer,
    ) -> Result<()> {
        if let Some(impostor) = self.impostors.get(name) {
            // Calculate view angle
            let to_object = (impostor.bounds[0] + impostor.bounds[1]) * 0.5 - camera_position;
            let angle = to_object.x.atan2(to_object.z).to_degrees();

            // Find closest pre-rendered view
            let mut best_idx = 0;
            let mut best_diff = f32::MAX;

            for (i, &view_angle) in impostor.view_angles.iter().enumerate() {
                let diff = (angle - view_angle).abs();
                let diff = diff.min(360.0 - diff);
                if diff < best_diff {
                    best_diff = diff;
                    best_idx = i;
                }
            }

            // Render billboard with selected texture
            renderer.render_impostor_billboard(
                &impostor.textures[best_idx],
                &impostor.depth_textures[best_idx],
                impostor.bounds,
                camera_position,
                camera_forward,
            )?;
        }
        Ok(())
    }
}

/// Trait for impostor rendering
pub trait ImpostorRenderer: Send + Sync {
    fn render_impostor_view(
        &self,
        model: &LODModel,
        angle: f32,
        resolution: u32,
    ) -> Result<(ImpostorTexture, ImpostorTexture)>;

    fn render_impostor_billboard(
        &self,
        color_texture: &ImpostorTexture,
        depth_texture: &ImpostorTexture,
        bounds: [Vec3; 2],
        camera_position: Vec3,
        camera_forward: Vec3,
    ) -> Result<()>;
}

/// 4D vector for frustum planes
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 0.0 };

    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }
}