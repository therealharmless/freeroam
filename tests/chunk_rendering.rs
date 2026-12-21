//! Checks that terrain and water rendering data comes from loaded chunks.

use freeroam::graphics::terrain::{
    terrain_vertex_height, HeightmapSampler, TerrainChunkData,
};
use freeroam::graphics::water::{build_water_geometry, ChunkWaterSurface};
use freeroam::world::chunk_format::{ChunkData, ChunkObjectRecords};
use freeroam::world::map::MapChunk;
use freeroam::world::streaming::ChunkCoord;
use glam::Vec3;

fn file_chunk(coord: ChunkCoord, resolution: u32, water_level: f32, heights: Vec<f32>) -> MapChunk {
    let data = ChunkData::new(
        coord,
        256.0,
        resolution,
        water_level,
        heights,
        ChunkObjectRecords::default(),
    );
    MapChunk::from_chunk_data(data, 256.0, resolution).expect("valid chunk")
}

#[test]
fn terrain_lod_vertices_use_chunk_heights_instead_of_heightmap() {
    let resolution = 65;
    let mut heights = vec![123.0f32; (resolution * resolution) as usize];
    // Mark the far corner so coarse LOD sampling can be checked.
    heights[((resolution - 1) * resolution + (resolution - 1)) as usize] = 200.0;
    let chunk = file_chunk(ChunkCoord::new(0, 0), resolution, 45.0, heights);
    let terrain_chunk = TerrainChunkData::from_map_chunk(&chunk, 1);
    let sampler = HeightmapSampler::new(256.0, 250.0);

    let corner = terrain_vertex_height(
        Some(&terrain_chunk),
        &sampler,
        0,
        0,
        256.0,
        65,
        0,
        0,
    );
    assert_eq!(corner, 123.0, "loaded chunk height must replace the sampler height");
    assert!((corner - sampler.sample(0.0, 0.0)).abs() > 50.0);

    // LOD resolution 5 uses chunk grid indices 0, 16, 32, 48, 64.
    let far_corner = terrain_vertex_height(
        Some(&terrain_chunk),
        &sampler,
        0,
        0,
        256.0,
        5,
        resolution - 1,
        resolution - 1,
    );
    assert_eq!(far_corner, 200.0);
    assert_eq!(terrain_chunk.grid_height(64, 0, 5), 123.0);

    // Without chunk data the same grid vertex comes from the heightmap sampler.
    let fallback = terrain_vertex_height(None, &sampler, 0, 0, 256.0, 65, 1, 0);
    assert!((fallback - sampler.sample(4.0, 0.0)).abs() < 1e-5);

    // Triangle lookup matches the file chunk's rendered/physics surface.
    let mesh_height = terrain_chunk.height_at(43.0, 43.0).expect("inside chunk");
    let map_height = chunk.height_at(43.0, 43.0).expect("inside chunk");
    assert!((mesh_height - map_height).abs() < 1e-6);
}

#[test]
fn water_geometry_uses_chunk_levels_flags_and_outer_ocean() {
    let chunks = [
        ChunkWaterSurface {
            coord: ChunkCoord::new(0, 0),
            size: 256.0,
            water_level: 50.0,
            has_water: true,
        },
        ChunkWaterSurface {
            coord: ChunkCoord::new(1, 0),
            size: 256.0,
            water_level: 45.0,
            has_water: false,
        },
    ];
    let base_level = 45.0;
    let (vertices, indices) = build_water_geometry(&chunks, base_level, Vec3::ZERO);
    assert!(!vertices.is_empty());
    assert!(!indices.is_empty());

    // The water chunk (chunk 0) bakes its 50 m level as +5 m over the 45 m base.
    let center_index = vertices
        .iter()
        .position(|v| {
            (v.position[0] - 128.0).abs() < 1e-3
                && (v.position[2] - 128.0).abs() < 1e-3
                && (v.position[1] - 5.0).abs() < 1e-3
        })
        .expect("water vertex at the center of chunk (0, 0) should carry +5 m");
    assert_eq!(vertices[center_index].position[1], 5.0);

    // No-water chunk (1, 0) has no surface and is left out of the outer ocean hole.
    for vertex in &vertices {
        let x = vertex.position[0];
        let z = vertex.position[2];
        let inside_no_water_chunk = x > 256.0 + 1e-3 && x < 512.0 - 1e-3 && z > 1e-3 && z < 256.0 - 1e-3;
        assert!(
            !inside_no_water_chunk,
            "water vertex {:?} lies inside no-water chunk (1, 0)",
            vertex.position
        );
    }

    // Outer ocean slabs sit at the base level and extend beyond the loaded bounds.
    assert!(vertices.iter().any(|v| v.position[1] == 0.0 && v.position[0] < -1000.0));
    assert!(vertices.iter().any(|v| v.position[1] == 0.0 && v.position[2] > 1000.0));
    // Outer slabs use 16 m cells along the hole edge, matching the chunk grids.
    assert!(vertices.iter().any(|v| {
        v.position[1] == 0.0
            && (v.position[0] - 16.0).abs() < 1e-3
            && v.position[2] > 256.0 + 1e-3
    }));

    // The floating-origin offset shifts water geometry into local space.
    let origin = Vec3::new(256.0, 0.0, 128.0);
    let (local_vertices, _) = build_water_geometry(&chunks, base_level, origin);
    assert!(local_vertices.iter().any(|v| {
        (v.position[0] + 128.0).abs() < 1e-3
            && (v.position[2]).abs() < 1e-3
            && (v.position[1] - 5.0).abs() < 1e-3
    }));

    // Without loaded chunks, the mesh falls back to the radial base-level plane.
    let (fallback_vertices, fallback_indices) = build_water_geometry(&[], base_level, Vec3::ZERO);
    assert!(!fallback_vertices.is_empty());
    assert!(!fallback_indices.is_empty());
    assert!(fallback_vertices.iter().all(|v| v.position[1] == 0.0));

    // The radial fallback also moves into the local frame at a shifted origin.
    let fallback_origin = Vec3::new(256.0, 0.0, -128.0);
    let (shifted_fallback, _) = build_water_geometry(&[], base_level, fallback_origin);
    assert!(shifted_fallback.iter().any(|v| {
        (v.position[0] + fallback_origin.x).abs() < 1e-3
            && (v.position[2] + fallback_origin.z).abs() < 1e-3
            && v.position[1] == 0.0
    }));
}

#[test]
fn water_geometry_adds_edges_between_different_water_levels() {
    let base_level = 0.0;
    let high = ChunkWaterSurface {
        coord: ChunkCoord::new(0, 0),
        size: 256.0,
        water_level: 2.0,
        has_water: true,
    };
    let low = ChunkWaterSurface {
        coord: ChunkCoord::new(1, 0),
        size: 256.0,
        water_level: 0.0,
        has_water: true,
    };
    let count_at = |vertices: &[freeroam::graphics::water::WaterVertex], x: f32, z: f32, y: f32| {
        vertices
            .iter()
            .filter(|v| {
                (v.position[0] - x).abs() < 1e-3
                    && (v.position[2] - z).abs() < 1e-3
                    && (v.position[1] - y).abs() < 1e-3
            })
            .count()
    };

    // A 2 m chunk-to-chunk step gets a vertical edge strip that duplicates the
    // top and bottom boundary vertices along the shared side x = 256.
    let (vertices, indices) = build_water_geometry(&[high, low], base_level, Vec3::ZERO);
    assert!(!indices.is_empty());
    assert_eq!(count_at(&vertices, 256.0, 16.0, 2.0), 2);
    assert_eq!(count_at(&vertices, 256.0, 16.0, 0.0), 2);

    // The same strip closes the 2 m step between the chunk and the outer ocean
    // along the loaded-bounds edge z = 0.
    assert_eq!(count_at(&vertices, 16.0, 0.0, 2.0), 2);
    assert_eq!(count_at(&vertices, 16.0, 0.0, 0.0), 2);

    // Equal water levels share edges with no added strip.
    let same = ChunkWaterSurface { water_level: 2.0, ..low };
    let (same_vertices, _) = build_water_geometry(&[high, same], base_level, Vec3::ZERO);
    assert_eq!(count_at(&same_vertices, 256.0, 16.0, 2.0), 2);
    assert_eq!(count_at(&same_vertices, 256.0, 16.0, 0.0), 0);

    // A dry neighbor has no water surface, so no vertical water edge is added.
    let dry = ChunkWaterSurface { has_water: false, ..low };
    let (dry_vertices, _) = build_water_geometry(&[high, dry], base_level, Vec3::ZERO);
    assert_eq!(count_at(&dry_vertices, 256.0, 16.0, 2.0), 1);
    assert_eq!(count_at(&dry_vertices, 256.0, 16.0, 0.0), 0);
}
