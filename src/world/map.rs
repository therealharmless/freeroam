//! World map: heights, water and chunk streaming generated from the terrain heightmap.
//!
//! The map uses the same tile size and grid resolution as the terrain renderer
//! (`TerrainConfig` defaults: 256 m tiles, 65 x 65 vertices), so a map chunk matches
//! one terrain tile. `WorldMap` keeps the chunks around a focus point (usually the
//! camera or player) and unloads the rest.

use crate::graphics::terrain::HeightmapSampler;
use crate::world::map_layout::RegionLayout;
use crate::world::streaming::ChunkCoord;
use glam::Vec3;
use std::collections::HashMap;

/// Generated map data for one chunk.
#[derive(Debug, Clone)]
pub struct MapChunk {
    pub coord: ChunkCoord,
    /// Vertices per edge (same as the chunk size on the ground)
    pub resolution: u32,
    /// World size of the chunk in x and z
    pub size: f32,
    /// Heights in meters, row-major in x: index = z * resolution + x
    pub heights: Vec<f32>,
    pub min_height: f32,
    pub max_height: f32,
    /// True when any point of the chunk is below the water level
    pub has_water: bool,
    /// Fraction of the chunk that is under water (0..1)
    pub water_fraction: f32,
}

impl MapChunk {
    /// World position of the chunk's minimum corner (x, z)
    pub fn min_corner(&self) -> (f32, f32) {
        (self.coord.x as f32 * self.size, self.coord.z as f32 * self.size)
    }

    /// Bilinear height lookup in world space. Returns `None` outside the chunk.
    pub fn height_at(&self, world_x: f32, world_z: f32) -> Option<f32> {
        let (x0, z0) = self.min_corner();
        let u = (world_x - x0) / self.size * (self.resolution - 1) as f32;
        let v = (world_z - z0) / self.size * (self.resolution - 1) as f32;
        if u < 0.0 || v < 0.0 || u > (self.resolution - 1) as f32 || v > (self.resolution - 1) as f32 {
            return None;
        }
        let res = self.resolution;
        let ix = (u.floor() as u32).min(res - 2);
        let iz = (v.floor() as u32).min(res - 2);
        let fx = u - ix as f32;
        let fz = v - iz as f32;
        let h = |x: u32, z: u32| self.heights[(z * res + x) as usize];
        let ha = h(ix, iz);
        let hb = h(ix + 1, iz);
        let hc = h(ix, iz + 1);
        let hd = h(ix + 1, iz + 1);
        Some(ha * (1.0 - fx) * (1.0 - fz) + hb * fx * (1.0 - fz) + hc * (1.0 - fx) * fz + hd * fx * fz)
    }
}

/// Chunks loaded or unloaded in one `WorldMap::update` call.
#[derive(Debug, Default, Clone)]
pub struct MapUpdate {
    pub loaded: Vec<ChunkCoord>,
    pub unloaded: Vec<ChunkCoord>,
}

impl MapUpdate {
    pub fn is_empty(&self) -> bool {
        self.loaded.is_empty() && self.unloaded.is_empty()
    }
}

/// Streams generated map chunks around a focus position.
pub struct WorldMap {
    sampler: HeightmapSampler,
    layout: RegionLayout,
    chunk_size: f32,
    resolution: u32,
    load_radius: i32,
    water_level: f32,
    chunks: HashMap<ChunkCoord, MapChunk>,
    center: Option<ChunkCoord>,
}

impl WorldMap {
    /// Create a map that streams chunks of `chunk_size` meters with `resolution` vertices
    /// per edge, `load_radius` chunks around the focus, and the given water level.
    pub fn new(tile_size: f32, height_scale: f32, chunk_size: f32, resolution: u32, load_radius: i32, water_level: f32) -> Self {
        let sampler = HeightmapSampler::new(tile_size, height_scale);
        let layout = RegionLayout::new(&sampler);
        Self {
            sampler,
            layout,
            chunk_size,
            resolution: resolution.max(2),
            load_radius: load_radius.max(0),
            water_level,
            chunks: HashMap::new(),
            center: None,
        }
    }

    /// Hand-modelled region layout (roads, junctions and signs) for this terrain.
    pub fn layout(&self) -> &RegionLayout {
        &self.layout
    }

    /// Terrain height at any world point (continuous heightmap sample)
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        self.sampler.sample(x, z)
    }

    /// True when the terrain at (x, z) is below the water level
    pub fn is_water(&self, x: f32, z: f32) -> bool {
        self.height_at(x, z) < self.water_level
    }

    pub fn water_level(&self) -> f32 {
        self.water_level
    }

    pub fn chunk_size(&self) -> f32 {
        self.chunk_size
    }

    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    /// Generate one chunk from the heightmap
    fn generate_chunk(&self, coord: ChunkCoord) -> MapChunk {
        let res = self.resolution;
        let mut heights = Vec::with_capacity((res * res) as usize);
        let mut min_height = f32::MAX;
        let mut max_height = f32::MIN;
        let mut below_water = 0u32;
        let x0 = coord.x as f32 * self.chunk_size;
        let z0 = coord.z as f32 * self.chunk_size;
        for iz in 0..res {
            for ix in 0..res {
                let wx = x0 + ix as f32 / (res - 1) as f32 * self.chunk_size;
                let wz = z0 + iz as f32 / (res - 1) as f32 * self.chunk_size;
                let h = self.sampler.sample(wx, wz);
                heights.push(h);
                min_height = min_height.min(h);
                max_height = max_height.max(h);
                if h < self.water_level {
                    below_water += 1;
                }
            }
        }
        let water_fraction = below_water as f32 / (res * res) as f32;
        MapChunk {
            coord,
            resolution: res,
            size: self.chunk_size,
            heights,
            min_height,
            max_height,
            has_water: below_water > 0,
            water_fraction,
        }
    }

    /// Update chunk streaming around `focus`. Loads missing chunks in the load radius
    /// and unloads chunks outside it. Returns the chunks that changed.
    pub fn update(&mut self, focus: Vec3) -> MapUpdate {
        let center = ChunkCoord::from_position(focus, self.chunk_size);
        let mut result = MapUpdate::default();

        if self.center == Some(center) {
            return result;
        }
        self.center = Some(center);

        // Unload chunks outside the radius
        let keep: Vec<ChunkCoord> = self
            .chunks
            .keys()
            .copied()
            .filter(|c| c.distance_to(&center) > self.load_radius as u32)
            .collect();
        for coord in keep {
            self.chunks.remove(&coord);
            result.unloaded.push(coord);
        }

        // Load missing chunks inside the radius (sorted near to far)
        let mut missing = Vec::new();
        for dz in -self.load_radius..=self.load_radius {
            for dx in -self.load_radius..=self.load_radius {
                let coord = ChunkCoord::new(center.x + dx, center.z + dz);
                if !self.chunks.contains_key(&coord) {
                    missing.push(coord);
                }
            }
        }
        missing.sort_by_key(|c| c.distance_to(&center));
        for coord in missing {
            self.chunks.insert(coord, self.generate_chunk(coord));
            result.loaded.push(coord);
        }

        result
    }

    /// Chunk at a coordinate, if loaded
    pub fn chunk(&self, coord: ChunkCoord) -> Option<&MapChunk> {
        self.chunks.get(&coord)
    }

    /// Chunk that contains the world point (x, z), if loaded
    pub fn chunk_at(&self, x: f32, z: f32) -> Option<&MapChunk> {
        let coord = ChunkCoord::from_position(Vec3::new(x, 0.0, z), self.chunk_size);
        self.chunks.get(&coord)
    }

    /// All loaded chunks
    pub fn loaded_chunks(&self) -> impl Iterator<Item = &MapChunk> {
        self.chunks.values()
    }

    pub fn loaded_count(&self) -> usize {
        self.chunks.len()
    }

    /// Center chunk of the last update
    pub fn center(&self) -> Option<ChunkCoord> {
        self.center
    }

    /// Total water-covered area of the loaded chunks in square meters
    pub fn water_area(&self) -> f32 {
        self.chunks
            .values()
            .map(|c| c.water_fraction * self.chunk_size * self.chunk_size)
            .sum()
    }
}
