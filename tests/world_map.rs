//! Checks for world map generation and chunk streaming.

use freeroam::world::map::WorldMap;
use freeroam::world::streaming::ChunkCoord;
use glam::Vec3;
use std::collections::HashSet;
use std::time::{Duration, Instant};

fn new_map() -> WorldMap {
    WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0)
}

#[test]
fn map_streams_chunks_around_focus() {
    let mut map = new_map();
    let update = map.update(Vec3::new(26.0, 50.0, 113.0));
    assert_eq!(update.loaded.len(), 25, "3x3 radius 2 gives 25 chunks");
    assert!(update.unloaded.is_empty());
    assert_eq!(map.loaded_count(), 25);
    assert!(map.chunk(ChunkCoord::new(0, 0)).is_some());

    // Same focus again: nothing changes
    let again = map.update(Vec3::new(30.0, 50.0, 120.0));
    assert!(again.is_empty());

    // Move far away: old chunks unload, new chunks load
    let far = map.update(Vec3::new(3000.0, 50.0, -2000.0));
    assert_eq!(far.loaded.len(), 25);
    assert_eq!(far.unloaded.len(), 25);
    assert_eq!(map.loaded_count(), 25);
    assert!(map.chunk(ChunkCoord::new(0, 0)).is_none());
    assert!(map.chunk(ChunkCoord::new(11, -8)).is_some());
}

#[test]
fn chunk_heights_match_sampler_and_water() {
    let mut map = new_map();
    map.update(Vec3::new(26.0, 50.0, 113.0));
    let chunk = map.chunk(ChunkCoord::new(0, 0)).expect("center chunk loaded");
    assert_eq!(chunk.heights.len(), 65 * 65);
    assert!(chunk.min_height <= chunk.max_height);

    // Chunk triangle height agrees with the map height query
    for (x, z) in [(22.6f32, 133.9f32), (20.0, 140.0), (100.0, 200.0)] {
        let a = chunk.height_at(x, z).expect("point inside chunk");
        let b = map.height_at(x, z);
        assert!((a - b).abs() < 1.0, "chunk height {a} vs map height {b} at ({x},{z})");
    }
    assert!(chunk.height_at(-10.0, 10.0).is_none(), "outside chunk gives None");

    // Water flag and fraction agree with height_at / is_water
    let res = chunk.resolution;
    let mut below = 0u32;
    for iz in 0..res {
        for ix in 0..res {
            let wx = ix as f32 / (res - 1) as f32 * 256.0;
            let wz = iz as f32 / (res - 1) as f32 * 256.0;
            if map.is_water(wx, wz) {
                below += 1;
            }
        }
    }
    assert_eq!(chunk.has_water, below > 0);
    let expected_fraction = below as f32 / (res * res) as f32;
    assert!((chunk.water_fraction - expected_fraction).abs() < 1e-6);
    assert!(map.water_area() >= 0.0);
}

#[test]
fn map_streams_chunks_async_with_commit_budget() {
    let focus = Vec3::new(26.0, 50.0, 113.0);
    let mut map = new_map();

    // The first call queues work for the worker threads and commits at most the budget
    let first = map.update_async(focus, 2);
    assert!(first.unloaded.is_empty());
    assert!(first.loaded.len() <= 2, "first call committed {} chunks", first.loaded.len());

    let mut seen_loaded = first.loaded.clone();
    let mut seen_unloaded = first.unloaded.clone();
    let deadline = Instant::now() + Duration::from_secs(15);
    while !map.is_idle() || map.loaded_count() < 25 {
        assert!(
            Instant::now() < deadline,
            "async chunk streaming timed out with {} of 25 chunks loaded",
            map.loaded_count()
        );
        let update = map.update_async(focus, 2);
        assert!(update.loaded.len() <= 2, "commit budget of 2 was exceeded");
        assert!(update.unloaded.is_empty());
        seen_loaded.extend(update.loaded);
        seen_unloaded.extend(update.unloaded);
        std::thread::sleep(Duration::from_millis(1));
    }

    assert!(seen_unloaded.is_empty());
    assert_eq!(seen_loaded.len(), 25, "each chunk must load exactly once");
    let unique: HashSet<ChunkCoord> = seen_loaded.iter().copied().collect();
    assert_eq!(unique.len(), 25);
    assert_eq!(map.loaded_count(), 25);
    assert!(map.pending_count() == 0);

    // Worker-generated chunks hold the same data as chunks generated on the calling thread
    let mut reference = new_map();
    reference.update(focus);
    for coord in &unique {
        let async_chunk = map.chunk(*coord).expect("async chunk is loaded");
        let sync_chunk = reference.chunk(*coord).expect("sync chunk is loaded");
        assert_eq!(async_chunk.heights, sync_chunk.heights);
        assert_eq!(async_chunk.has_water, sync_chunk.has_water);
    }

    // Moving far unloads the old chunks at once and streams the new ones in
    let far = Vec3::new(3000.0, 50.0, -2000.0);
    let moved = map.update_async(far, 2);
    assert_eq!(moved.unloaded.len(), 25, "old chunks unload on the move");
    assert!(moved.loaded.len() <= 2);
    assert!(map.chunk(ChunkCoord::new(0, 0)).is_none());

    let deadline = Instant::now() + Duration::from_secs(15);
    while !map.is_idle() || map.loaded_count() < 25 {
        assert!(Instant::now() < deadline, "async chunk streaming timed out after the move");
        let update = map.update_async(far, 2);
        assert!(update.loaded.len() <= 2, "commit budget of 2 was exceeded after the move");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(map.loaded_count(), 25);
    assert!(map.chunk(ChunkCoord::new(11, -8)).is_some());
}

#[test]
fn async_streaming_drops_stale_chunks_after_a_fast_move() {
    let mut map = new_map();
    let first_focus = Vec3::new(26.0, 50.0, 113.0);
    let far_focus = Vec3::new(3000.0, 50.0, -2000.0);

    // Queue chunks for the first focus, then move before the workers finish
    let first = map.update_async(first_focus, 2);
    let moved = map.update_async(far_focus, 2);
    assert!(moved.unloaded.len() <= first.loaded.len());

    let deadline = Instant::now() + Duration::from_secs(15);
    while !map.is_idle() || map.loaded_count() < 25 {
        assert!(Instant::now() < deadline, "async chunk streaming timed out after the fast move");
        map.update_async(far_focus, 32);
        std::thread::sleep(Duration::from_millis(1));
    }

    let center = ChunkCoord::new(11, -8);
    assert_eq!(map.loaded_count(), 25);
    for chunk in map.loaded_chunks() {
        assert!(
            chunk.coord.distance_to(&center) <= 2,
            "stale chunk {:?} was kept after the focus moved",
            chunk.coord
        );
    }
}
