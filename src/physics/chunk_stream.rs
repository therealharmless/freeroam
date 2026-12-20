//! Streams terrain heightfields and static object colliders with map chunks.
//!
//! Each loaded `MapChunk` gets one fixed heightfield body that covers the chunk
//! bounds. Static box colliders for streamed buildings, props and signs come from
//! the chunk file when the chunk is file-backed, otherwise from `ChunkObjects`.
//! They are removed again when the chunk unloads.

use crate::physics::world::{BodyID, PhysicsLayer, PhysicsWorld, Shape};
use crate::world::map::{MapChunk, MapUpdate, WorldMap};
use crate::world::objects::build_chunk_objects;
use crate::world::streaming::ChunkCoord;
use glam::{Quat, Vec3};
use std::collections::HashMap;
use tracing::{info, warn};

struct PhysicsChunk {
    terrain: BodyID,
    statics: Vec<BodyID>,
}

/// Keeps physics terrain and static chunk colliders in sync with the loaded map chunks.
#[derive(Default)]
pub struct ChunkPhysics {
    chunks: HashMap<ChunkCoord, PhysicsChunk>,
}

impl ChunkPhysics {
    pub fn new() -> Self {
        Self { chunks: HashMap::new() }
    }

    /// Number of chunks with active physics colliders.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Number of active static object collider bodies across all chunks.
    pub fn static_collider_count(&self) -> usize {
        self.chunks.values().map(|chunk| chunk.statics.len()).sum()
    }

    /// True when the chunk has active physics colliders.
    pub fn is_chunk_loaded(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
    }

    /// Terrain heightfield body for a loaded chunk, if any.
    pub fn terrain_body(&self, coord: ChunkCoord) -> Option<BodyID> {
        self.chunks.get(&coord).map(|chunk| chunk.terrain)
    }

    /// Remove physics for unloaded chunks and add physics for newly loaded chunks.
    ///
    /// `ground_height` is the surface height used to place chunk object colliders.
    /// Pass `Renderer::ground_height` so colliders line up with the drawn objects.
    /// `world_origin` is the absolute origin offset: bodies are created in local
    /// coordinates (`absolute - world_origin`), like all other physics bodies.
    pub fn apply_update(
        &mut self,
        update: &MapUpdate,
        map: &WorldMap,
        ground_height: impl Fn(f32, f32) -> f32,
        world_origin: Vec3,
        physics: &mut PhysicsWorld,
    ) {
        let mut despawned = 0usize;
        for coord in &update.unloaded {
            if let Some(chunk) = self.chunks.remove(coord) {
                physics.remove_body(chunk.terrain);
                for body in chunk.statics {
                    physics.remove_body(body);
                }
                despawned += 1;
            }
        }

        let mut spawned = 0usize;
        let mut added_statics = 0usize;
        for coord in &update.loaded {
            if self.chunks.contains_key(coord) {
                continue;
            }
            let Some(map_chunk) = map.chunk(*coord) else {
                warn!("Physics chunk {:?} is not loaded in the map", coord);
                continue;
            };
            let terrain = create_terrain_body(physics, map_chunk, world_origin);
            let colliders = if map_chunk.from_file {
                map_chunk.objects.colliders.clone()
            } else {
                build_chunk_objects(
                    *coord,
                    map.chunk_size(),
                    map.layout(),
                    map.water_level(),
                    |x, z| ground_height(x, z),
                )
                .colliders
            };
            let mut statics = Vec::with_capacity(colliders.len());
            for collider in &colliders {
                let shape = Shape::r#box(collider.half_extents);
                let rotation = Quat::from_rotation_y(collider.yaw);
                let body = physics.create_static_body(shape, collider.center - world_origin, rotation, PhysicsLayer::Static);
                statics.push(body);
                added_statics += 1;
            }
            self.chunks.insert(*coord, PhysicsChunk { terrain, statics });
            spawned += 1;
        }

        if spawned > 0 || despawned > 0 {
            info!(
                "Physics chunks: spawned {} (1 terrain heightfield + {} static object collider(s)), despawned {}; active chunks {}, terrain bodies {}, static object bodies {}",
                spawned,
                added_statics,
                despawned,
                self.chunks.len(),
                self.chunks.len(),
                self.static_collider_count()
            );
        }
    }
}

/// Create one fixed heightfield body that covers the chunk bounds.
fn create_terrain_body(physics: &mut PhysicsWorld, chunk: &MapChunk, world_origin: Vec3) -> BodyID {
    let center = Vec3::new(
        (chunk.coord.x as f32 + 0.5) * chunk.size - world_origin.x,
        0.0,
        (chunk.coord.z as f32 + 0.5) * chunk.size - world_origin.z,
    );
    let shape = Shape::height_field(
        &chunk.heights,
        chunk.resolution,
        chunk.resolution,
        Vec3::new(chunk.size, 1.0, chunk.size),
    );
    physics.create_static_body(shape, center, Quat::IDENTITY, PhysicsLayer::Static)
}
