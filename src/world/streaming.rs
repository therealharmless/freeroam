//! World streaming system for open world

use crate::graphics::camera::Camera;
use glam::{Vec2, Vec3};
use anyhow::Result;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tracing::{info, debug};

/// Streaming configuration
#[derive(Debug, Clone)]
pub struct StreamingConfig {
    pub chunk_size: f32,
    pub render_distance_chunks: u32,
    pub load_distance_chunks: u32,
    pub unload_distance_chunks: u32,
    pub max_chunks_loaded: usize,
    pub async_loading: bool,
    pub priority_levels: u32,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            chunk_size: 500.0,
            render_distance_chunks: 4,
            load_distance_chunks: 5,
            unload_distance_chunks: 6,
            max_chunks_loaded: 100,
            async_loading: true,
            priority_levels: 4,
        }
    }
}

/// Chunk priority for streaming
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChunkPriority {
    Critical = 0,    // Player's current chunk
    High = 1,        // Adjacent chunks
    Medium = 2,      // Near chunks
    Low = 3,         // Far chunks
    Background = 4,  // Preload
}

/// Chunk load state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChunkLoadState {
    Unloaded,
    Loading,
    Loaded,
    Unloading,
    Error,
}

/// World chunk metadata
#[derive(Debug, Clone)]
pub struct ChunkMetadata {
    pub coord: ChunkCoord,
    pub bounds: [Vec3; 2], // min, max
    pub state: ChunkLoadState,
    pub priority: ChunkPriority,
    pub last_used: f32,
    pub load_time: f32,
    pub dependencies: Vec<ChunkCoord>,
    pub size_bytes: u64,
}

/// Chunk coordinate
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkCoord {
    pub x: i32,
    pub z: i32,
}

impl ChunkCoord {
    pub fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }

    pub fn from_position(pos: Vec3, chunk_size: f32) -> Self {
        Self {
            x: (pos.x / chunk_size).floor() as i32,
            z: (pos.z / chunk_size).floor() as i32,
        }
    }

    pub fn to_position(&self, chunk_size: f32) -> Vec3 {
        Vec3::new(
            self.x as f32 * chunk_size,
            0.0,
            self.z as f32 * chunk_size,
        )
    }

    pub fn distance_to(&self, other: &ChunkCoord) -> u32 {
        let dx = (self.x - other.x).abs() as u32;
        let dz = (self.z - other.z).abs() as u32;
        dx.max(dz)
    }

    pub fn neighbors(&self) -> [ChunkCoord; 8] {
        [
            ChunkCoord::new(self.x - 1, self.z - 1),
            ChunkCoord::new(self.x,     self.z - 1),
            ChunkCoord::new(self.x + 1, self.z - 1),
            ChunkCoord::new(self.x - 1, self.z),
            ChunkCoord::new(self.x + 1, self.z),
            ChunkCoord::new(self.x - 1, self.z + 1),
            ChunkCoord::new(self.x,     self.z + 1),
            ChunkCoord::new(self.x + 1, self.z + 1),
        ]
    }
}

/// Streaming request
pub struct StreamingRequest {
    pub coord: ChunkCoord,
    pub priority: ChunkPriority,
    pub request_type: StreamingRequestType,
    pub callback: Option<Box<dyn FnOnce(Result<ChunkData>) + Send>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StreamingRequestType {
    Load,
    Unload,
    Reload,
}

/// Chunk data container
#[derive(Debug, Clone)]
pub struct ChunkData {
    pub coord: ChunkCoord,
    pub terrain: Option<TerrainChunkData>,
    pub objects: Vec<ObjectChunkData>,
    pub navmesh: Option<NavMeshChunkData>,
    pub streaming_info: StreamingInfo,
}

#[derive(Debug, Clone)]
pub struct TerrainChunkData {
    pub heightmap: Vec<f32>,
    pub splatmap: Vec<u8>,
    pub normal_map: Vec<u8>,
    pub resolution: u32,
}

#[derive(Debug, Clone)]
pub struct ObjectChunkData {
    pub id: u64,
    pub model_path: String,
    pub position: Vec3,
    pub rotation: glam::Quat,
    pub scale: Vec3,
    pub lod_levels: Vec<LodModelData>,
}

#[derive(Debug, Clone)]
pub struct LodModelData {
    pub distance: f32,
    pub model_path: String,
    pub vertex_count: u32,
}

#[derive(Debug, Clone)]
pub struct NavMeshChunkData {
    pub tiles: Vec<NavMeshTileData>,
}

#[derive(Debug, Clone)]
pub struct NavMeshTileData {
    pub bounds: [Vec3; 2],
    pub poly_data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct StreamingInfo {
    pub version: u32,
    pub checksum: u64,
    pub dependencies: Vec<ChunkCoord>,
    pub estimated_load_time_ms: u32,
}

/// World streamer
pub struct WorldStreamer {
    config: StreamingConfig,
    loaded_chunks: HashMap<ChunkCoord, ChunkMetadata>,
    load_queue: VecDeque<StreamingRequest>,
    worker_thread: Option<thread::JoinHandle<()>>,
    shutdown: Arc<Mutex<bool>>,
    current_chunk: ChunkCoord,
    time: f32,
}

impl WorldStreamer {
    pub fn new(config: StreamingConfig) -> Self {
        info!("Initializing world streamer");

        Self {
            config,
            loaded_chunks: HashMap::new(),
            load_queue: VecDeque::new(),
            worker_thread: None,
            shutdown: Arc::new(Mutex::new(false)),
            current_chunk: ChunkCoord::new(0, 0),
            time: 0.0,
        }
    }

    pub fn start(&mut self) {
        let shutdown = self.shutdown.clone();
        let _config = self.config.clone();

        // In a real implementation, this would spawn a worker thread
        // For now, we'll process on the main thread
        info!("World streamer started");
    }

    pub fn stop(&mut self) {
        *self.shutdown.lock().unwrap() = true;
        if let Some(handle) = self.worker_thread.take() {
            handle.join().ok();
        }
        info!("World streamer stopped");
    }

    /// Update streaming based on camera position
    pub fn update(&mut self, dt: f32, camera: &Camera) {
        self.time += dt;

        // Determine current chunk
        let new_chunk = ChunkCoord::from_position(camera.position, self.config.chunk_size);

        if new_chunk != self.current_chunk {
            self.current_chunk = new_chunk;
            self.update_chunk_priorities();
        }

        // Process load queue
        self.process_load_queue(dt);

        // Check for unloads
        self.check_unloads();
    }

    fn update_chunk_priorities(&mut self) {
        let render_dist = self.config.render_distance_chunks as u32;
        let load_dist = self.config.load_distance_chunks as u32;

        // Update existing chunks
        for (coord, metadata) in &mut self.loaded_chunks {
            let dist = coord.distance_to(&self.current_chunk);

            if dist <= render_dist {
                metadata.priority = if dist == 0 {
                    ChunkPriority::Critical
                } else if dist == 1 {
                    ChunkPriority::High
                } else {
                    ChunkPriority::Medium
                };
            } else if dist <= load_dist {
                metadata.priority = ChunkPriority::Low;
            } else {
                metadata.priority = ChunkPriority::Background;
            }
        }

        // Queue missing chunks within load distance
        for x in (self.current_chunk.x - load_dist as i32)..=(self.current_chunk.x + load_dist as i32) {
            for z in (self.current_chunk.z - load_dist as i32)..=(self.current_chunk.z + load_dist as i32) {
                let coord = ChunkCoord::new(x, z);
                let dist = coord.distance_to(&self.current_chunk);

                if dist <= load_dist && !self.loaded_chunks.contains_key(&coord) {
                    let priority = if dist <= render_dist {
                        if dist == 0 { ChunkPriority::Critical }
                        else if dist == 1 { ChunkPriority::High }
                        else { ChunkPriority::Medium }
                    } else {
                        ChunkPriority::Low
                    };

                    self.queue_load(coord, priority);
                }
            }
        }
    }

    fn queue_load(&mut self, coord: ChunkCoord, priority: ChunkPriority) {
        // Check if already queued
        if self.load_queue.iter().any(|r| r.coord == coord && r.request_type == StreamingRequestType::Load) {
            return;
        }

        // Check if already loaded
        if let Some(meta) = self.loaded_chunks.get(&coord) {
            if meta.state == ChunkLoadState::Loaded || meta.state == ChunkLoadState::Loading {
                return;
            }
        }

        self.load_queue.push_back(StreamingRequest {
            coord,
            priority,
            request_type: StreamingRequestType::Load,
            callback: None,
        });

        // Sort by priority
        self.load_queue.make_contiguous().sort_by_key(|r| r.priority);
    }

    fn process_load_queue(&mut self, dt: f32) {
        // Process up to 1 request per frame (or more if async)
        let max_per_frame = if self.config.async_loading { 2 } else { 1 };

        for _ in 0..max_per_frame {
            if let Some(request) = self.load_queue.pop_front() {
                self.execute_request(request);
            }
        }
    }

    fn execute_request(&mut self, request: StreamingRequest) {
        match request.request_type {
            StreamingRequestType::Load => self.load_chunk(request.coord, request.priority),
            StreamingRequestType::Unload => self.unload_chunk(request.coord),
            StreamingRequestType::Reload => {
                self.unload_chunk(request.coord);
                self.load_chunk(request.coord, request.priority);
            }
        }
    }

    fn load_chunk(&mut self, coord: ChunkCoord, priority: ChunkPriority) {
        info!("Loading chunk {:?} with priority {:?}", coord, priority);

        // Compute bounds before entry to avoid borrow conflict
        let bounds = self.chunk_bounds(coord);

        // Update metadata
        let metadata = self.loaded_chunks.entry(coord).or_insert_with(|| ChunkMetadata {
            coord,
            bounds,
            state: ChunkLoadState::Unloaded,
            priority,
            last_used: self.time,
            load_time: 0.0,
            dependencies: Vec::new(),
            size_bytes: 0,
        });

        metadata.state = ChunkLoadState::Loading;
        metadata.priority = priority;
        metadata.load_time = self.time;

        // In a real implementation, this would:
        // 1. Check disk cache
        // 2. Load from archive/individual files
        // 3. Decompress/deserialize
        // 4. Upload to GPU
        // 5. Build navmesh
        // 6. Spawn objects

        // Simulate loading
        metadata.state = ChunkLoadState::Loaded;
        metadata.last_used = self.time;
    }

    fn unload_chunk(&mut self, coord: ChunkCoord) {
        if let Some(metadata) = self.loaded_chunks.get_mut(&coord) {
            if metadata.state == ChunkLoadState::Loaded {
                info!("Unloading chunk {:?}", coord);
                metadata.state = ChunkLoadState::Unloading;

                // In a real implementation:
                // 1. Despawn objects
                // 2. Free GPU resources
                // 3. Unload navmesh
                // 4. Clear terrain data

                metadata.state = ChunkLoadState::Unloaded;
            }
        }
    }

    fn check_unloads(&mut self) {
        let unload_dist = self.config.unload_distance_chunks as u32;
        let max_loaded = self.config.max_chunks_loaded;

        // If over limit, unload furthest chunks
        if self.loaded_chunks.len() > max_loaded {
            let mut chunks_by_distance: Vec<_> = self.loaded_chunks.iter()
                .filter(|(_, m)| m.state == ChunkLoadState::Loaded)
                .map(|(c, m)| (*c, c.distance_to(&self.current_chunk), m.last_used))
                .collect();

            chunks_by_distance.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.partial_cmp(&b.2).unwrap()));

            for (coord, _, _) in chunks_by_distance.iter().take(self.loaded_chunks.len() - max_loaded) {
                if coord.distance_to(&self.current_chunk) > unload_dist {
                    self.queue_unload(*coord);
                }
            }
        }
    }

    fn queue_unload(&mut self, coord: ChunkCoord) {
        if let Some(meta) = self.loaded_chunks.get(&coord) {
            if meta.state == ChunkLoadState::Loaded {
                self.load_queue.push_back(StreamingRequest {
                    coord,
                    priority: ChunkPriority::Background,
                    request_type: StreamingRequestType::Unload,
                    callback: None,
                });
            }
        }
    }

    fn chunk_bounds(&self, coord: ChunkCoord) -> [Vec3; 2] {
        let min = coord.to_position(self.config.chunk_size);
        let max = min + Vec3::new(self.config.chunk_size, 1000.0, self.config.chunk_size);
        [min, max]
    }

    /// Get loaded chunks
    pub fn loaded_chunks(&self) -> impl Iterator<Item = (&ChunkCoord, &ChunkMetadata)> {
        self.loaded_chunks.iter().filter(|(_, m)| m.state == ChunkLoadState::Loaded)
    }

    /// Get chunk metadata
    pub fn chunk_metadata(&self, coord: ChunkCoord) -> Option<&ChunkMetadata> {
        self.loaded_chunks.get(&coord)
    }

    /// Force load a chunk
    pub fn force_load(&mut self, coord: ChunkCoord) {
        self.queue_load(coord, ChunkPriority::Critical);
    }

    /// Get streaming stats
    pub fn stats(&self) -> StreamingStats {
        let mut stats = StreamingStats::default();
        for meta in self.loaded_chunks.values() {
            match meta.state {
                ChunkLoadState::Loaded => stats.loaded += 1,
                ChunkLoadState::Loading => stats.loading += 1,
                ChunkLoadState::Unloading => stats.unloading += 1,
                ChunkLoadState::Error => stats.errors += 1,
                _ => {}
            }
        }
        stats.queued = self.load_queue.len();
        stats
    }
}

/// Streaming statistics
#[derive(Debug, Default, Clone)]
pub struct StreamingStats {
    pub loaded: usize,
    pub loading: usize,
    pub unloading: usize,
    pub errors: usize,
    pub queued: usize,
}

/// Chunk data provider trait (for custom loading)
pub trait ChunkProvider: Send + Sync {
    fn load_chunk(&self, coord: ChunkCoord) -> Result<ChunkData>;
    fn save_chunk(&self, chunk: &ChunkData) -> Result<()>;
    fn chunk_exists(&self, coord: ChunkCoord) -> bool;
}

/// File-based chunk provider
pub struct FileChunkProvider {
    base_path: std::path::PathBuf,
}

impl FileChunkProvider {
    pub fn new(base_path: std::path::PathBuf) -> Self {
        Self { base_path }
    }

    fn chunk_path(&self, coord: ChunkCoord) -> std::path::PathBuf {
        self.base_path.join(format!("chunk_{}_{}.bin", coord.x, coord.z))
    }
}

impl ChunkProvider for FileChunkProvider {
    fn load_chunk(&self, coord: ChunkCoord) -> Result<ChunkData> {
        let path = self.chunk_path(coord);
        // Load from file
        Err(anyhow::anyhow!("Not implemented"))
    }

    fn save_chunk(&self, chunk: &ChunkData) -> Result<()> {
        let path = self.chunk_path(chunk.coord);
        // Save to file
        Err(anyhow::anyhow!("Not implemented"))
    }

    fn chunk_exists(&self, coord: ChunkCoord) -> bool {
        self.chunk_path(coord).exists()
    }
}