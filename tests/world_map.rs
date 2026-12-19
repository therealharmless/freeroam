//! Checks for world map generation and chunk streaming.

use freeroam::world::map::WorldMap;
use freeroam::world::streaming::ChunkCoord;
use glam::Vec3;

fn map() -> WorldMap {
    WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0)
}

#[test]
fn map_streams_chunks_around_focus() {
    let mut map = map();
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
    let mut map = map();
    map.update(Vec3::new(26.0, 50.0, 113.0));
    let chunk = map.chunk(ChunkCoord::new(0, 0)).expect("center chunk loaded");
    assert_eq!(chunk.heights.len(), 65 * 65);
    assert!(chunk.min_height <= chunk.max_height);

    // Bilinear chunk height agrees with the continuous map height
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
