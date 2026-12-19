//! Vegetation system for procedural foliage

use crate::world::chunk::{VegetationData, VegetationInstance, BiomeData, VegetationPrototype, Alignment};
use crate::utils::noise::Perlin;
use glam::{Vec3, Vec4, FloatExt};
use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use tracing::info;

/// Vegetation configuration
#[derive(Debug, Clone)]
pub struct VegetationConfig {
    pub max_instances_per_chunk: u32,
    pub instance_culling: bool,
    pub wind_enabled: bool,
    pub wind_speed: f32,
    pub wind_strength: f32,
    pub lod_distances: [f32; 4],
    pub billboard_distance: f32,
    pub density_multiplier: f32,
}

impl Default for VegetationConfig {
    fn default() -> Self {
        Self {
            max_instances_per_chunk: 50000,
            instance_culling: true,
            wind_enabled: true,
            wind_speed: 1.0,
            wind_strength: 0.5,
            lod_distances: [50.0, 150.0, 400.0, 1000.0],
            billboard_distance: 200.0,
            density_multiplier: 1.0,
        }
    }
}

/// Vegetation prototype registry
pub struct VegetationRegistry {
    prototypes: HashMap<u32, VegetationPrototype>,
    next_id: u32,
}

impl VegetationRegistry {
    pub fn new() -> Self {
        Self {
            prototypes: HashMap::new(),
            next_id: 1,
        }
    }

    pub fn register(&mut self, mut prototype: VegetationPrototype) -> u32 {
        let id = self.next_id;
        prototype.id = id;
        self.prototypes.insert(id, prototype);
        self.next_id += 1;
        id
    }

    pub fn get(&self, id: u32) -> Option<&VegetationPrototype> {
        self.prototypes.get(&id)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut VegetationPrototype> {
        self.prototypes.get_mut(&id)
    }

    pub fn all(&self) -> impl Iterator<Item = (&u32, &VegetationPrototype)> {
        self.prototypes.iter()
    }
}

/// Vegetation system for procedural placement and rendering
#[allow(dead_code)]
pub struct VegetationSystem {
    config: VegetationConfig,
    registry: VegetationRegistry,
    biomes: HashMap<String, BiomeData>,
    instance_buffers: HashMap<u32, InstanceBuffer>,
    wind_time: f32,
}

#[derive(Debug, Clone)]
pub struct InstanceBuffer {
    pub prototype_id: u32,
    pub positions: Vec<Vec3>,
    pub rotations: Vec<f32>,
    pub scales: Vec<Vec3>,
    pub colors: Vec<Vec3>,
    pub wind_offsets: Vec<f32>,
    pub gpu_buffer: Option<u64>,
    pub instance_count: u32,
    pub bounds: [Vec3; 2],
}

impl VegetationSystem {
    pub fn new(config: VegetationConfig) -> Self {
        info!("Initializing vegetation system");
        Self {
            config,
            registry: VegetationRegistry::new(),
            biomes: HashMap::new(),
            instance_buffers: HashMap::new(),
            wind_time: 0.0,
        }
    }

    /// Add a biome
    pub fn add_biome(&mut self, name: String, biome: BiomeData) {
        self.biomes.insert(name, biome);
    }

    /// Get biome
    pub fn biome(&self, name: &str) -> Option<&BiomeData> {
        self.biomes.get(name)
    }

    /// Generate vegetation for a chunk
    pub fn generate_chunk_vegetation(
        &mut self,
        chunk_bounds: [Vec3; 2],
        biome_name: &str,
        heightmap: &[f32],
        heightmap_resolution: u32,
        seed: u64,
    ) -> Result<VegetationData> {
        let biome = self.biomes.get(biome_name)
            .ok_or_else(|| anyhow::anyhow!("Biome not found: {}", biome_name))?;

        let mut instances = Vec::new();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let chunk_min = chunk_bounds[0];
        let chunk_max = chunk_bounds[1];
        let chunk_size = chunk_max - chunk_min;

        // Calculate number of instances based on density
        let area = chunk_size.x * chunk_size.z;
        let target_count = (area * biome.density * self.config.density_multiplier) as u32;
        let count = target_count.min(self.config.max_instances_per_chunk);

        for _ in 0..count {
            // Poisson disk sampling would be better, using simple random for now
            let x = rng.gen_range(chunk_min.x..chunk_max.x);
            let z = rng.gen_range(chunk_min.z..chunk_max.z);

            // Sample heightmap
            let y = self.sample_heightmap(x, z, chunk_min, chunk_max, heightmap, heightmap_resolution);

            // Check slope (reject steep terrain)
            let slope = self.sample_slope(x, z, chunk_min, chunk_max, heightmap, heightmap_resolution);
            if slope > 0.7 { // ~35 degrees
                continue;
            }

            // Select prototype based on biome weights
            let prototype = self.select_prototype(&biome, &mut rng);
            if let Some(proto) = prototype {
                let scale = rng.gen_range(biome.min_scale..biome.max_scale) * proto.min_scale.lerp(proto.max_scale, rng.gen::<f32>());

                // Alignment
                let rotation = match proto.alignment {
                    Alignment::Vertical => 0.0,
                    Alignment::TerrainNormal => {
                        let normal = self.sample_normal(x, z, chunk_min, chunk_max, heightmap, heightmap_resolution);
                        normal.x.atan2(normal.z)
                    }
                    Alignment::Random => rng.gen_range(0.0..std::f32::consts::TAU),
                };

                let instance = VegetationInstance {
                    prototype_id: proto.id,
                    position: Vec3::new(x, y, z),
                    rotation,
                    scale: Vec3::splat(scale),
                    color_variation: Vec3::new(
                        rng.gen_range(0.9..1.1),
                        rng.gen_range(0.9..1.1),
                        rng.gen_range(0.9..1.1),
                    ),
                    wind_offset: rng.gen_range(0.0..100.0),
                };

                instances.push(instance);
            }
        }

        Ok(VegetationData {
            instances,
            biomes: vec![biome.clone()],
            gpu_resources: None,
        })
    }

    fn sample_heightmap(
        &self,
        x: f32,
        z: f32,
        chunk_min: Vec3,
        chunk_max: Vec3,
        heightmap: &[f32],
        resolution: u32,
    ) -> f32 {
        let u = ((x - chunk_min.x) / (chunk_max.x - chunk_min.x)).clamp(0.0, 1.0);
        let v = ((z - chunk_min.z) / (chunk_max.z - chunk_min.z)).clamp(0.0, 1.0);

        let fx = u * (resolution - 1) as f32;
        let fz = v * (resolution - 1) as f32;

        let x0 = fx.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(resolution as usize - 1);
        let z1 = (z0 + 1).min(resolution as usize - 1);

        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;

        let h00 = heightmap[z0 * resolution as usize + x0];
        let h10 = heightmap[z0 * resolution as usize + x1];
        let h01 = heightmap[z1 * resolution as usize + x0];
        let h11 = heightmap[z1 * resolution as usize + x1];

        // Bilinear interpolation
        let h0 = h00 * (1.0 - tx) + h10 * tx;
        let h1 = h01 * (1.0 - tx) + h11 * tx;
        h0 * (1.0 - tz) + h1 * tz
    }

    fn sample_slope(
        &self,
        x: f32,
        z: f32,
        chunk_min: Vec3,
        chunk_max: Vec3,
        heightmap: &[f32],
        resolution: u32,
    ) -> f32 {
        let eps = 1.0;
        let h = self.sample_heightmap(x, z, chunk_min, chunk_max, heightmap, resolution);
        let hx = self.sample_heightmap(x + eps, z, chunk_min, chunk_max, heightmap, resolution);
        let hz = self.sample_heightmap(x, z + eps, chunk_min, chunk_max, heightmap, resolution);

        let normal = Vec3::new(hx - h, eps, hz - h).normalize();
        1.0 - normal.y // 0 = flat, 1 = vertical
    }

    fn sample_normal(
        &self,
        x: f32,
        z: f32,
        chunk_min: Vec3,
        chunk_max: Vec3,
        heightmap: &[f32],
        resolution: u32,
    ) -> Vec3 {
        let eps = 1.0;
        let h = self.sample_heightmap(x, z, chunk_min, chunk_max, heightmap, resolution);
        let hx = self.sample_heightmap(x + eps, z, chunk_min, chunk_max, heightmap, resolution);
        let hz = self.sample_heightmap(x, z + eps, chunk_min, chunk_max, heightmap, resolution);

        Vec3::new(hx - h, eps * 2.0, hz - h).normalize()
    }

    fn select_prototype<'a>(&'a self, biome: &'a BiomeData, rng: &mut ChaCha8Rng) -> Option<&'a VegetationPrototype> {
        if biome.prototypes.is_empty() {
            return None;
        }

        // Weighted random selection
        let total_weight: f32 = biome.prototypes.iter().map(|p| p.max_scale).sum(); // Use scale as weight proxy
        let mut target = rng.gen::<f32>() * total_weight;

        for proto in &biome.prototypes {
            target -= proto.max_scale;
            if target <= 0.0 {
                return Some(proto);
            }
        }

        biome.prototypes.last()
    }

    /// Update wind
    pub fn update_wind(&mut self, dt: f32) {
        self.wind_time += dt * self.config.wind_speed;
    }

    /// Get wind vector at position
    pub fn wind_at(&self, position: Vec3) -> Vec3 {
        let noise = self.wind_noise(position * 0.01 + Vec3::new(self.wind_time, 0.0, 0.0));
        Vec3::new(noise.x, 0.0, noise.y) * self.config.wind_strength
    }

    fn wind_noise(&self, p: Vec3) -> Vec2 {
        // Simple noise for wind
        let x = (p.x * 12.9898 + p.y * 78.233 + p.z * 43.758).sin() * 43758.5453;
        let y = (p.x * 39.346 + p.y * 11.135 + p.z * 83.235).sin() * 43758.5453;
        Vec2::new(x.fract() * 2.0 - 1.0, y.fract() * 2.0 - 1.0)
    }

    /// Build GPU instance buffers
    pub fn build_instance_buffers(&mut self, vegetation: &mut VegetationData) -> Result<()> {
        // Group instances by prototype
        let mut by_prototype: HashMap<u32, Vec<&VegetationInstance>> = HashMap::new();

        for instance in &vegetation.instances {
            by_prototype.entry(instance.prototype_id).or_default().push(instance);
        }

        // Create instance buffer for each prototype
        for (proto_id, instances) in by_prototype {
            let mut buffer = InstanceBuffer {
                prototype_id: proto_id,
                positions: Vec::with_capacity(instances.len()),
                rotations: Vec::with_capacity(instances.len()),
                scales: Vec::with_capacity(instances.len()),
                colors: Vec::with_capacity(instances.len()),
                wind_offsets: Vec::with_capacity(instances.len()),
                gpu_buffer: None,
                instance_count: instances.len() as u32,
                bounds: [Vec3::new(f32::MAX, f32::MAX, f32::MAX), Vec3::new(f32::MIN, f32::MIN, f32::MIN)],
            };

            for inst in instances {
                buffer.positions.push(inst.position);
                buffer.rotations.push(inst.rotation);
                buffer.scales.push(inst.scale);
                buffer.colors.push(inst.color_variation);
                buffer.wind_offsets.push(inst.wind_offset);

                buffer.bounds[0] = buffer.bounds[0].min(inst.position - inst.scale);
                buffer.bounds[1] = buffer.bounds[1].max(inst.position + inst.scale);
            }

            // In a real implementation, upload to GPU here
            self.instance_buffers.insert(proto_id, buffer);
        }

        Ok(())
    }

    /// Cull instances against frustum
    pub fn cull_instances(&self, frustum_planes: &[Vec4; 6]) -> HashMap<u32, Vec<u32>> {
        let mut visible = HashMap::new();

        for (proto_id, buffer) in &self.instance_buffers {
            let mut visible_indices = Vec::new();

            for (i, pos) in buffer.positions.iter().enumerate() {
                let mut in_frustum = true;
                let scale = buffer.scales[i];

                for plane in frustum_planes {
                    let distance = plane.x * pos.x + plane.y * pos.y + plane.z * pos.z + plane.w;
                    if distance < -scale.length() {
                        in_frustum = false;
                        break;
                    }
                }

                if in_frustum {
                    visible_indices.push(i as u32);
                }
            }

            if !visible_indices.is_empty() {
                visible.insert(*proto_id, visible_indices);
            }
        }

        visible
    }

    /// LOD selection for instances
    pub fn select_lod(&self, position: Vec3, camera_pos: Vec3, config: &VegetationConfig) -> u32 {
        let dist = (position - camera_pos).length();

        for (i, &lod_dist) in config.lod_distances.iter().enumerate() {
            if dist < lod_dist {
                return i as u32;
            }
        }

        // Billboard LOD
        if dist < config.billboard_distance {
            return config.lod_distances.len() as u32;
        }

        u32::MAX // Culled
    }

    /// Statistics
    pub fn stats(&self) -> VegetationStats {
        let mut stats = VegetationStats::default();
        for buffer in self.instance_buffers.values() {
            stats.total_instances += buffer.instance_count as u64;
            stats.total_prototypes += 1;
            stats.memory_bytes += (buffer.positions.len() * std::mem::size_of::<Vec3>() * 5) as u64;
        }
        stats
    }
}

/// 2D vector for wind noise
#[derive(Debug, Clone, Copy)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// Vegetation statistics
#[derive(Debug, Default, Clone)]
pub struct VegetationStats {
    pub total_instances: u64,
    pub total_prototypes: usize,
    pub memory_bytes: u64,
}

/// Procedural vegetation placement using noise
#[allow(dead_code)]
pub struct ProceduralVegetation {
    noise: Perlin,
    seed: u32,
}

impl ProceduralVegetation {
    pub fn new(seed: u32) -> Self {
        let noise = Perlin::new(seed);
        Self { noise, seed }
    }

    /// Get density at position (0.0 to 1.0)
    pub fn density_at(&self, x: f32, z: f32, scale: f32) -> f32 {
        let n = self.noise.get([(x * scale) as f64, (z * scale) as f64]) as f32;
        (n * 0.5 + 0.5).clamp(0.0, 1.0)
    }

    /// Get biome type at position
    pub fn biome_at(&self, x: f32, z: f32) -> BiomeType {
        let n1 = self.noise.get([x as f64 * 0.001, z as f64 * 0.001]) as f32;
        let n2 = self.noise.get([x as f64 * 0.0005, z as f64 * 0.0005]) as f32;

        let biome_val = (n1 * 0.7 + n2 * 0.3) * 0.5 + 0.5;

        if biome_val < 0.2 {
            BiomeType::Desert
        } else if biome_val < 0.4 {
            BiomeType::Grassland
        } else if biome_val < 0.6 {
            BiomeType::Forest
        } else if biome_val < 0.8 {
            BiomeType::Mountains
        } else {
            BiomeType::Urban
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BiomeType {
    Desert,
    Grassland,
    Forest,
    Mountains,
    Urban,
    Swamp,
    Beach,
    Snow,
}

/// Predefined biome configurations
pub fn create_default_biomes() -> HashMap<String, BiomeData> {
    let mut biomes = HashMap::new();

    // Forest biome
    biomes.insert("forest".to_string(), BiomeData {
        name: "Forest".to_string(),
        prototypes: vec![
            VegetationPrototype {
                id: 0,
                model_path: "models/trees/oak_lod0.gltf".to_string(),
                lod_models: vec![
                    "models/trees/oak_lod1.gltf".to_string(),
                    "models/trees/oak_lod2.gltf".to_string(),
                    "models/trees/oak_billboard.gltf".to_string(),
                ],
                billboard_texture: Some("textures/trees/oak_billboard.png".to_string()),
                min_scale: 0.8,
                max_scale: 1.2,
                alignment: Alignment::TerrainNormal,
                wind_reactivity: 0.3,
            },
            VegetationPrototype {
                id: 0,
                model_path: "models/trees/pine_lod0.gltf".to_string(),
                lod_models: vec![
                    "models/trees/pine_lod1.gltf".to_string(),
                    "models/trees/pine_lod2.gltf".to_string(),
                    "models/trees/pine_billboard.gltf".to_string(),
                ],
                billboard_texture: Some("textures/trees/pine_billboard.png".to_string()),
                min_scale: 0.9,
                max_scale: 1.3,
                alignment: Alignment::TerrainNormal,
                wind_reactivity: 0.2,
            },
            VegetationPrototype {
                id: 0,
                model_path: "models/plants/fern.gltf".to_string(),
                lod_models: vec![],
                billboard_texture: None,
                min_scale: 0.5,
                max_scale: 1.0,
                alignment: Alignment::Vertical,
                wind_reactivity: 0.8,
            },
        ],
        density: 0.0002,
        min_scale: 0.8,
        max_scale: 1.2,
    });

    // Grassland biome
    biomes.insert("grassland".to_string(), BiomeData {
        name: "Grassland".to_string(),
        prototypes: vec![
            VegetationPrototype {
                id: 0,
                model_path: "models/grass/tall_grass.gltf".to_string(),
                lod_models: vec![],
                billboard_texture: None,
                min_scale: 0.5,
                max_scale: 1.5,
                alignment: Alignment::Vertical,
                wind_reactivity: 1.0,
            },
            VegetationPrototype {
                id: 0,
                model_path: "models/plants/wildflower.gltf".to_string(),
                lod_models: vec![],
                billboard_texture: None,
                min_scale: 0.3,
                max_scale: 0.8,
                alignment: Alignment::Vertical,
                wind_reactivity: 0.9,
            },
        ],
        density: 0.001,
        min_scale: 0.5,
        max_scale: 1.5,
    });

    // Desert biome
    biomes.insert("desert".to_string(), BiomeData {
        name: "Desert".to_string(),
        prototypes: vec![
            VegetationPrototype {
                id: 0,
                model_path: "models/plants/cactus_large.gltf".to_string(),
                lod_models: vec![
                    "models/plants/cactus_medium.gltf".to_string(),
                    "models/plants/cactus_small.gltf".to_string(),
                ],
                billboard_texture: Some("textures/plants/cactus_billboard.png".to_string()),
                min_scale: 0.7,
                max_scale: 1.3,
                alignment: Alignment::Vertical,
                wind_reactivity: 0.1,
            },
            VegetationPrototype {
                id: 0,
                model_path: "models/plants/dead_bush.gltf".to_string(),
                lod_models: vec![],
                billboard_texture: None,
                min_scale: 0.4,
                max_scale: 0.8,
                alignment: Alignment::Vertical,
                wind_reactivity: 0.5,
            },
        ],
        density: 0.00005,
        min_scale: 0.7,
        max_scale: 1.3,
    });

    // Urban biome
    biomes.insert("urban".to_string(), BiomeData {
        name: "Urban".to_string(),
        prototypes: vec![
            VegetationPrototype {
                id: 0,
                model_path: "models/urban/street_lamp.gltf".to_string(),
                lod_models: vec![],
                billboard_texture: None,
                min_scale: 1.0,
                max_scale: 1.0,
                alignment: Alignment::Vertical,
                wind_reactivity: 0.0,
            },
            VegetationPrototype {
                id: 0,
                model_path: "models/urban/park_tree.gltf".to_string(),
                lod_models: vec![
                    "models/urban/park_tree_lod1.gltf".to_string(),
                ],
                billboard_texture: Some("textures/urban/park_tree_billboard.png".to_string()),
                min_scale: 0.8,
                max_scale: 1.2,
                alignment: Alignment::Vertical,
                wind_reactivity: 0.2,
            },
        ],
        density: 0.0001,
        min_scale: 0.8,
        max_scale: 1.2,
    });

    biomes
}