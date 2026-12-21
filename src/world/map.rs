//! World map: heights, water and chunk streaming generated from the terrain heightmap.
//!
//! The map uses the same tile size and grid resolution as the terrain renderer
//! (`TerrainConfig` defaults: 256 m tiles, 65 x 65 vertices), so a map chunk matches
//! one terrain tile. `WorldMap` keeps the chunks around a focus point (usually the
//! camera or player) and unloads the rest. A chunk provider can supply chunk files
//! instead of generated chunks; missing or invalid files fall back to generation.

use crate::graphics::terrain::HeightmapSampler;
use crate::world::chunk_format::{ChunkData, ChunkObjectRecords, ChunkProvider};
use crate::world::map_layout::RegionLayout;
use crate::world::streaming::ChunkCoord;
use anyhow::{bail, Result};
use crossbeam::channel::{unbounded, Receiver, Sender, TryRecvError};
use glam::Vec3;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::thread::JoinHandle;
use tracing::warn;

/// Map data for one chunk (generated or loaded from a chunk file).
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
    /// Water plane height in meters for this chunk.
    pub water_level: f32,
    /// True when any point of the chunk is at or below the water level
    pub has_water: bool,
    /// Fraction of the chunk that is at or below the water level (0..1)
    pub water_fraction: f32,
    /// Road, building, sign, prop and collider records (from a chunk file when `from_file` is true).
    pub objects: ChunkObjectRecords,
    /// True when this chunk came from a chunk file instead of the terrain generator.
    pub from_file: bool,
}

impl MapChunk {
    /// World position of the chunk's minimum corner (x, z)
    pub fn min_corner(&self) -> (f32, f32) {
        (self.coord.x as f32 * self.size, self.coord.z as f32 * self.size)
    }

    /// Height of the chunk terrain surface in world space, using the same
    /// triangle split as the rendered terrain mesh and the physics heightfield.
    /// Returns `None` outside the chunk.
    pub fn height_at(&self, world_x: f32, world_z: f32) -> Option<f32> {
        let (x0, z0) = self.min_corner();
        let res = self.resolution;
        let max = (res - 1) as f32;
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
        // Triangles are (a, c, b) and (b, c, d), diagonal b-c.
        if fx + fz <= 1.0 {
            Some(ha + (hb - ha) * fx + (hc - ha) * fz)
        } else {
            Some(hd + (hc - hd) * (1.0 - fx) + (hb - hd) * (1.0 - fz))
        }
    }

    /// Build a map chunk from file chunk data. The data must match the map's chunk
    /// size and grid resolution. The file's water level is kept for this chunk.
    pub fn from_chunk_data(data: ChunkData, chunk_size: f32, resolution: u32) -> Result<Self> {
        data.validate()?;
        if (data.chunk_size - chunk_size).abs() > 1e-3 {
            bail!(
                "chunk size {} does not match map chunk size {}",
                data.chunk_size,
                chunk_size
            );
        }
        if data.resolution != resolution {
            bail!(
                "chunk resolution {} does not match map resolution {}",
                data.resolution,
                resolution
            );
        }
        Ok(Self {
            coord: data.coord,
            resolution: data.resolution,
            size: data.chunk_size,
            heights: data.heights,
            min_height: data.min_height,
            max_height: data.max_height,
            water_level: data.water_level,
            has_water: data.has_water,
            water_fraction: data.water_fraction,
            objects: data.objects,
            from_file: true,
        })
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

/// Generate one chunk from the heightmap.
fn generate_chunk(
    coord: ChunkCoord,
    chunk_size: f32,
    resolution: u32,
    water_level: f32,
    sampler: &HeightmapSampler,
) -> MapChunk {
    let res = resolution;
    let mut heights = Vec::with_capacity((res * res) as usize);
    let mut min_height = f32::MAX;
    let mut max_height = f32::MIN;
    let mut below_water = 0u32;
    let x0 = coord.x as f32 * chunk_size;
    let z0 = coord.z as f32 * chunk_size;
    for iz in 0..res {
        for ix in 0..res {
            let wx = x0 + ix as f32 / (res - 1) as f32 * chunk_size;
            let wz = z0 + iz as f32 / (res - 1) as f32 * chunk_size;
            let h = sampler.sample(wx, wz);
            heights.push(h);
            min_height = min_height.min(h);
            max_height = max_height.max(h);
            if h <= water_level {
                below_water += 1;
            }
        }
    }
    let water_fraction = below_water as f32 / (res * res) as f32;
    MapChunk {
        coord,
        resolution: res,
        size: chunk_size,
        heights,
        min_height,
        max_height,
        water_level,
        has_water: below_water > 0,
        water_fraction,
        objects: ChunkObjectRecords::default(),
        from_file: false,
    }
}

/// Load a chunk from the file provider when its file exists, otherwise generate it
/// from the terrain heightmap. Invalid or unreadable files log a warning and fall back.
fn load_or_generate_chunk(
    coord: ChunkCoord,
    chunk_size: f32,
    resolution: u32,
    water_level: f32,
    sampler: &HeightmapSampler,
    provider: Option<&Arc<dyn ChunkProvider>>,
) -> MapChunk {
    if let Some(provider) = provider {
        if provider.chunk_exists(coord) {
            match provider.load_chunk(coord) {
                Ok(data) => match MapChunk::from_chunk_data(data, chunk_size, resolution) {
                    Ok(chunk) => return chunk,
                    Err(error) => warn!(
                        "Chunk file for ({}, {}) does not match this map: {}; generating instead",
                        coord.x, coord.z, error
                    ),
                },
                Err(error) => warn!(
                    "Failed to load chunk file for ({}, {}): {}; generating instead",
                    coord.x, coord.z, error
                ),
            }
        }
    }
    generate_chunk(coord, chunk_size, resolution, water_level, sampler)
}

/// Work item sent to a background chunk worker.
struct ChunkJob {
    coord: ChunkCoord,
}

/// Streams generated map chunks around a focus position.
///
/// `update` loads and unloads chunks on the calling thread.
/// `update_async` generates chunks on worker threads and commits finished chunks
/// on the calling thread within a per-frame budget, so chunk borders do not stall a frame.
pub struct WorldMap {
    sampler: HeightmapSampler,
    layout: RegionLayout,
    chunk_size: f32,
    resolution: u32,
    load_radius: i32,
    water_level: f32,
    provider: Option<Arc<dyn ChunkProvider>>,
    chunks: HashMap<ChunkCoord, MapChunk>,
    center: Option<ChunkCoord>,
    /// Chunks queued on a worker thread or waiting to be committed.
    requested: HashSet<ChunkCoord>,
    jobs_tx: Option<Sender<ChunkJob>>,
    results_rx: Option<Receiver<MapChunk>>,
    workers: Vec<JoinHandle<()>>,
}

impl Drop for WorldMap {
    fn drop(&mut self) {
        // Close the job queue so the workers finish and exit
        self.jobs_tx.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

impl WorldMap {
    /// Create a map that streams chunks of `chunk_size` meters with `resolution` vertices
    /// per edge, `load_radius` chunks around the focus, and the given water level.
    pub fn new(tile_size: f32, height_scale: f32, chunk_size: f32, resolution: u32, load_radius: i32, water_level: f32) -> Self {
        let sampler = HeightmapSampler::new(tile_size, height_scale);
        Self::with_sampler(sampler, chunk_size, resolution, load_radius, water_level)
    }

    /// Create a map for the given heightmap sampler (real elevation or procedural
    /// fallback). The water level comes from `sampler.sea_level()`.
    pub fn from_sampler(chunk_size: f32, resolution: u32, load_radius: i32, sampler: HeightmapSampler) -> Self {
        let water_level = sampler.sea_level();
        Self::with_sampler(sampler, chunk_size, resolution, load_radius, water_level)
    }

    fn with_sampler(sampler: HeightmapSampler, chunk_size: f32, resolution: u32, load_radius: i32, water_level: f32) -> Self {
        let layout = RegionLayout::new(&sampler);
        Self {
            sampler,
            layout,
            chunk_size,
            resolution: resolution.max(2),
            load_radius: load_radius.max(0),
            water_level,
            provider: None,
            chunks: HashMap::new(),
            center: None,
            requested: HashSet::new(),
            jobs_tx: None,
            results_rx: None,
            workers: Vec::new(),
        }
    }

    /// Use a chunk provider (for example `FileChunkProvider`). Chunks whose files
    /// exist load from the provider; missing or invalid files fall back to the terrain
    /// generator.
    pub fn with_chunk_provider(mut self, provider: Arc<dyn ChunkProvider>) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Chunk provider attached to this map, if any.
    pub fn chunk_provider(&self) -> Option<&Arc<dyn ChunkProvider>> {
        self.provider.as_ref()
    }

    /// Hand-modelled region layout (roads, junctions and signs) for this terrain.
    pub fn layout(&self) -> &RegionLayout {
        &self.layout
    }

    /// Terrain height at any world point. Loaded chunks use their rendered
    /// triangle surface; unloaded areas use the continuous heightmap sample.
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        if let Some(chunk) = self.chunk_at(x, z) {
            if let Some(height) = chunk.height_at(x, z) {
                return height;
            }
        }
        self.sampler.sample(x, z)
    }

    /// True when the terrain at (x, z) is at or below the water level of its
    /// loaded chunk, or the map water level outside loaded chunks. Real ocean
    /// cells can be exactly at sea level (0 m), so equality counts as water.
    pub fn is_water(&self, x: f32, z: f32) -> bool {
        if let Some(chunk) = self.chunk_at(x, z) {
            if let Some(height) = chunk.height_at(x, z) {
                return height <= chunk.water_level;
            }
        }
        self.sampler.sample(x, z) <= self.water_level
    }

    /// Water surface height at (x, z), using the loaded chunk level when present.
    pub fn water_level_at(&self, x: f32, z: f32) -> f32 {
        self.chunk_at(x, z).map(|chunk| chunk.water_level).unwrap_or(self.water_level)
    }

    /// Depth of water at any world point in meters: 0 on dry land.
    pub fn water_depth_at(&self, x: f32, z: f32) -> f32 {
        (self.water_level_at(x, z) - self.height_at(x, z)).max(0.0)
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

    /// Update chunk streaming around `focus` on the calling thread. Loads missing chunks
    /// in the load radius and unloads chunks outside it. Returns the chunks that changed.
    pub fn update(&mut self, focus: Vec3) -> MapUpdate {
        let center = ChunkCoord::from_position(focus, self.chunk_size);
        let mut result = MapUpdate::default();
        self.center = Some(center);

        // A synchronous update supplies every wanted chunk itself, so async work is no longer needed
        self.requested.clear();
        self.drain_results();

        self.unload_outside(center, &mut result);
        for coord in self.missing_chunks(center) {
            let chunk = load_or_generate_chunk(
                coord,
                self.chunk_size,
                self.resolution,
                self.water_level,
                &self.sampler,
                self.provider.as_ref(),
            );
            self.chunks.insert(coord, chunk);
            result.loaded.push(coord);
        }

        result
    }

    /// Update chunk streaming around `focus` without blocking on chunk generation.
    ///
    /// The first call after the focus enters a new chunk unloads chunks outside the
    /// radius and queues the missing chunks on worker threads. Every call then
    /// commits at most `commit_budget` finished chunks on the calling thread.
    /// The returned update lists the chunks loaded and unloaded by this call.
    pub fn update_async(&mut self, focus: Vec3, commit_budget: usize) -> MapUpdate {
        self.ensure_workers();
        if self.jobs_tx.is_none() {
            // No worker thread could start: keep working on the main thread
            return self.update(focus);
        }

        let center = ChunkCoord::from_position(focus, self.chunk_size);
        let radius = self.load_radius as u32;
        let mut result = MapUpdate::default();

        if self.center != Some(center) {
            self.center = Some(center);

            // Unload chunks outside the radius right away
            self.unload_outside(center, &mut result);

            // Drop queued requests that left the radius; late results are ignored on arrival
            self.requested.retain(|c| c.distance_to(&center) <= radius);

            // Queue missing chunks inside the radius, nearest first
            let missing = self.missing_chunks(center);
            if let Some(jobs) = &self.jobs_tx {
                for coord in missing {
                    self.requested.insert(coord);
                    let _ = jobs.send(ChunkJob { coord });
                }
            }
        }

        // Commit finished chunks from the workers, up to the per-frame budget
        if let Some(results) = &self.results_rx {
            let mut committed = 0usize;
            while committed < commit_budget {
                match results.try_recv() {
                    Ok(chunk) => {
                        let coord = chunk.coord;
                        if !self.requested.remove(&coord) {
                            continue; // stale result from an older focus
                        }
                        let wanted = self.center.map(|c| coord.distance_to(&c) <= radius).unwrap_or(false);
                        if wanted && !self.chunks.contains_key(&coord) {
                            self.chunks.insert(coord, chunk);
                            result.loaded.push(coord);
                            committed += 1;
                        }
                    }
                    Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
                }
            }
        }

        result
    }

    /// Remove loaded chunks outside the load radius around `center`
    fn unload_outside(&mut self, center: ChunkCoord, result: &mut MapUpdate) {
        let radius = self.load_radius as u32;
        let outside: Vec<ChunkCoord> = self
            .chunks
            .keys()
            .copied()
            .filter(|c| c.distance_to(&center) > radius)
            .collect();
        for coord in outside {
            self.chunks.remove(&coord);
            result.unloaded.push(coord);
        }
    }

    /// Chunks inside the load radius that are neither loaded nor requested, nearest first
    fn missing_chunks(&self, center: ChunkCoord) -> Vec<ChunkCoord> {
        let mut missing = Vec::new();
        for dz in -self.load_radius..=self.load_radius {
            for dx in -self.load_radius..=self.load_radius {
                let coord = ChunkCoord::new(center.x + dx, center.z + dz);
                if !self.chunks.contains_key(&coord) && !self.requested.contains(&coord) {
                    missing.push(coord);
                }
            }
        }
        missing.sort_by_key(|c| c.distance_to(&center));
        missing
    }

    /// Drop finished results that are no longer tracked by `requested`
    fn drain_results(&mut self) {
        if let Some(results) = &self.results_rx {
            while results.try_recv().is_ok() {}
        }
    }

    /// Chunks that are queued on a worker or waiting to be committed
    pub fn pending_count(&self) -> usize {
        self.requested.len()
    }

    /// True when no async chunk work is queued or in flight
    pub fn is_idle(&self) -> bool {
        self.requested.is_empty()
    }

    /// Start the worker threads on first use
    fn ensure_workers(&mut self) {
        if self.jobs_tx.is_some() || !self.workers.is_empty() {
            return;
        }

        let worker_count = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(1))
            .unwrap_or(1)
            .clamp(1, 4);
        let (job_tx, job_rx) = unbounded::<ChunkJob>();
        let (result_tx, result_rx) = unbounded::<MapChunk>();
        let mut workers = Vec::with_capacity(worker_count);
        let chunk_size = self.chunk_size;
        let resolution = self.resolution;
        let water_level = self.water_level;
        let sampler = self.sampler.clone();
        let provider = self.provider.clone();

        for index in 0..worker_count {
            let jobs = job_rx.clone();
            let results = result_tx.clone();
            let sampler = sampler.clone();
            let provider = provider.clone();
            match std::thread::Builder::new()
                .name(format!("map-chunk-{index}"))
                .spawn(move || {
                    for job in jobs.iter() {
                        let chunk = load_or_generate_chunk(
                            job.coord,
                            chunk_size,
                            resolution,
                            water_level,
                            &sampler,
                            provider.as_ref(),
                        );
                        if results.send(chunk).is_err() {
                            break;
                        }
                    }
                })
            {
                Ok(handle) => workers.push(handle),
                Err(error) => warn!("Could not start map chunk worker: {}", error),
            }
        }

        self.results_rx = Some(result_rx);
        self.workers = workers;
        if !self.workers.is_empty() {
            self.jobs_tx = Some(job_tx);
        } else {
            warn!("No map chunk worker started; async streaming falls back to the main thread");
        }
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
