//! Checks for the stable chunk data format and file-backed chunk loading.

use freeroam::physics::chunk_stream::ChunkPhysics;
use freeroam::physics::world::{PhysicsConfig, PhysicsWorld};
use freeroam::world::chunk_format::{
    ChunkBuilding, ChunkData, ChunkObjectRecords, ChunkProp, ChunkPropKind, ChunkProvider,
    ChunkRoad, ChunkSign, FileChunkProvider, CHUNK_FILE_MAGIC, CHUNK_FILE_VERSION,
};
use freeroam::world::map::WorldMap;
use freeroam::world::objects::{
    build_chunk_objects, build_chunk_objects_from_records, collect_chunk_object_records,
    ChunkCollider, ChunkMaterial, ChunkObjectLod, ChunkObjects,
};
use freeroam::world::streaming::ChunkCoord;
use glam::Vec3;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "freeroam_chunk_test_{}_{}_{}",
        name,
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn sample_records() -> ChunkObjectRecords {
    ChunkObjectRecords {
        roads: vec![ChunkRoad {
            surface_texture: "textures/roads/road_two_lane.png".to_string(),
            width: 8.0,
            start: [10.0, 40.0],
            end: [200.0, 120.0],
            v_start: 0.25,
            v_end: 1.75,
        }],
        buildings: vec![ChunkBuilding {
            center: [100.0, 120.0],
            half_extents: [6.0, 5.0],
            base_y: 50.0,
            height: 12.0,
            yaw: 0.5,
            wall: 2,
            detail_seed: 0xdead_beef,
        }],
        signs: vec![ChunkSign {
            position: [30.0, 55.0, 80.0],
            facing_yaw: 0.3,
            width_m: 4.0,
            height_m: 2.5,
            texture: "textures/signs/exit_12.png".to_string(),
        }],
        props: vec![
            ChunkProp {
                kind: ChunkPropKind::LampPost,
                center: [50.0, 53.0, 60.0],
                half_extents: [0.09, 3.0, 0.09],
                yaw: 0.0,
            },
            ChunkProp {
                kind: ChunkPropKind::LampArm,
                center: [50.5, 55.9, 60.0],
                half_extents: [0.6, 0.06, 0.06],
                yaw: 0.1,
            },
            ChunkProp {
                kind: ChunkPropKind::LampGlow,
                center: [51.0, 55.72, 60.0],
                half_extents: [0.24, 0.08, 0.16],
                yaw: 0.1,
            },
            ChunkProp {
                kind: ChunkPropKind::Barrier,
                center: [60.0, 50.42, 70.0],
                half_extents: [0.9, 0.45, 0.18],
                yaw: 0.2,
            },
            ChunkProp {
                kind: ChunkPropKind::Crate,
                center: [70.0, 50.6, 80.0],
                half_extents: [0.65, 0.65, 0.65],
                yaw: 0.3,
            },
        ],
        colliders: vec![
            ChunkCollider {
                center: Vec3::new(100.0, 56.0, 120.0),
                half_extents: Vec3::new(6.0, 6.0, 5.0),
                yaw: 0.5,
            },
            ChunkCollider {
                center: Vec3::new(60.0, 50.42, 70.0),
                half_extents: Vec3::new(0.9, 0.45, 0.18),
                yaw: 0.2,
            },
        ],
    }
}

fn sample_data() -> ChunkData {
    let resolution = 5;
    let heights: Vec<f32> = (0..resolution * resolution)
        .map(|i| 35.0 + i as f32 * 1.5)
        .collect();
    ChunkData::new(
        ChunkCoord::new(2, -3),
        256.0,
        resolution,
        45.0,
        heights,
        sample_records(),
    )
}

fn flat_file_chunk(coord: ChunkCoord, height: f32, objects: ChunkObjectRecords) -> ChunkData {
    let resolution = 65;
    ChunkData::new(
        coord,
        256.0,
        resolution,
        45.0,
        vec![height; (resolution * resolution) as usize],
        objects,
    )
}

fn total_triangles(objects: &ChunkObjects) -> usize {
    objects.meshes.iter().map(|mesh| mesh.indices.len() / 3).sum()
}

#[test]
fn chunk_data_roundtrip_and_file_provider() {
    let data = sample_data();
    assert!(data.has_water);
    assert!(data.water_fraction > 0.0 && data.water_fraction < 1.0);
    data.validate().expect("sample data should be valid");
    let bytes = data.to_bytes().expect("encode chunk");
    assert_eq!(&bytes[..4], &CHUNK_FILE_MAGIC);
    assert_eq!(
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        CHUNK_FILE_VERSION
    );

    let decoded = ChunkData::from_bytes(&bytes).expect("decode chunk");
    assert_eq!(decoded, data);
    assert_eq!(decoded.objects.roads.len(), 1);
    assert_eq!(decoded.objects.buildings.len(), 1);
    assert_eq!(decoded.objects.signs.len(), 1);
    assert_eq!(decoded.objects.props.len(), 5);
    assert_eq!(decoded.objects.colliders.len(), 2);

    let dir = temp_dir("roundtrip");
    let provider = FileChunkProvider::new(&dir);
    let coord = data.coord;
    assert!(!provider.chunk_exists(coord));
    provider.save_chunk(&data).expect("save chunk file");
    assert!(provider.chunk_exists(coord));
    assert_eq!(
        provider.chunk_path(coord),
        dir.join("chunk_2_-3.frchunk")
    );
    let loaded = provider.load_chunk(coord).expect("load chunk file");
    assert_eq!(loaded, data);
    assert!(provider.load_chunk(ChunkCoord::new(9, 9)).is_err());

    // A file copied under another coordinate name is rejected.
    let other = ChunkCoord::new(3, -3);
    fs::copy(provider.chunk_path(coord), provider.chunk_path(other)).unwrap();
    assert!(provider.load_chunk(other).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chunk_format_rejects_bad_magic_version_length_and_checksum() {
    let bytes = sample_data().to_bytes().expect("encode chunk");

    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 0xff;
    assert!(ChunkData::from_bytes(&bad_magic).is_err());

    let mut bad_version = bytes.clone();
    bad_version[4..8].copy_from_slice(&(CHUNK_FILE_VERSION + 1).to_le_bytes());
    let error = ChunkData::from_bytes(&bad_version).unwrap_err().to_string();
    assert!(error.contains("version"), "error: {error}");

    let mut bad_flags = bytes.clone();
    bad_flags[24..28].copy_from_slice(&1u32.to_le_bytes());
    assert!(ChunkData::from_bytes(&bad_flags).is_err());

    // Truncated header and truncated body.
    assert!(ChunkData::from_bytes(&bytes[..10]).is_err());
    assert!(ChunkData::from_bytes(&bytes[..bytes.len() - 12]).is_err());

    // Same length, but one payload byte changed.
    let mut corrupted = bytes.clone();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0x01;
    let error = ChunkData::from_bytes(&corrupted).unwrap_err().to_string();
    assert!(error.contains("checksum"), "error: {error}");
}

#[test]
fn chunk_validation_rejects_invalid_heights_and_records() {
    let mut data = sample_data();
    data.heights.pop();
    assert!(data.validate().is_err());
    assert!(data.to_bytes().is_err());

    let bad = ChunkData::new(
        ChunkCoord::new(0, 0),
        256.0,
        3,
        45.0,
        vec![1.0, 2.0, f32::NAN, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        ChunkObjectRecords::default(),
    );
    assert!(bad.validate().is_err());

    let mut bad_size = sample_data();
    bad_size.chunk_size = 0.0;
    assert!(bad_size.validate().is_err());

    let mut bad_summary = sample_data();
    bad_summary.min_height -= 10.0;
    assert!(bad_summary.validate().is_err());

    let mut bad_water = sample_data();
    bad_water.water_fraction = 0.0;
    assert!(bad_water.validate().is_err());

    let mut bad_road = sample_data();
    bad_road.objects.roads[0].surface_texture.clear();
    assert!(bad_road.validate().is_err());

    let mut bad_collider = sample_data();
    bad_collider.objects.colliders[0].half_extents.x = 0.0;
    assert!(bad_collider.validate().is_err());

    let mut bad_resolution = sample_data();
    bad_resolution.resolution = 1;
    assert!(bad_resolution.validate().is_err());

    let mut bad_wall = sample_data();
    bad_wall.objects.buildings[0].wall = 4;
    assert!(bad_wall.validate().is_err());
}

#[test]
fn world_map_loads_chunk_files_and_falls_back_for_missing_or_bad_files() {
    let dir = temp_dir("world_map");
    let files = FileChunkProvider::new(&dir);
    let coord = ChunkCoord::new(0, 0);
    let objects = sample_records();
    let data = flat_file_chunk(coord, 77.25, objects.clone());
    files.save_chunk(&data).expect("write center chunk");

    // A corrupt neighbor file must fall back to the terrain generator.
    let bad_coord = ChunkCoord::new(-1, -1);
    fs::write(files.chunk_path(bad_coord), b"not a chunk").unwrap();

    let mut map = WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0)
        .with_chunk_provider(Arc::new(files.clone()));
    assert!(map.chunk_provider().is_some());
    let update = map.update(Vec3::new(26.0, 50.0, 113.0));
    assert_eq!(update.loaded.len(), 25);
    assert_eq!(map.loaded_count(), 25);

    let loaded = map.chunk(coord).expect("center chunk loaded");
    assert!(loaded.from_file);
    assert_eq!(loaded.heights.len(), 65 * 65);
    assert!(loaded.heights.iter().all(|&h| h == 77.25));
    assert_eq!(loaded.min_height, 77.25);
    assert_eq!(loaded.max_height, 77.25);
    assert!(!loaded.has_water);
    assert_eq!(loaded.water_fraction, 0.0);
    assert_eq!(loaded.water_level, 45.0);
    assert_eq!(loaded.objects, objects);

    let generated = map.chunk(ChunkCoord::new(1, 0)).expect("neighbor chunk loaded");
    assert!(!generated.from_file);
    assert_eq!(generated.water_level, 45.0);
    assert!(generated.objects.roads.is_empty());
    assert!(generated.heights.iter().any(|&h| h != 77.25));

    let fallback = map.chunk(bad_coord).expect("corrupt file falls back");
    assert!(!fallback.from_file);
    assert_eq!(fallback.heights.len(), 65 * 65);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn world_map_async_update_loads_chunk_files() {
    let dir = temp_dir("async");
    let files = FileChunkProvider::new(&dir);
    let coord = ChunkCoord::new(0, 0);
    files
        .save_chunk(&flat_file_chunk(coord, 88.5, sample_records()))
        .expect("write center chunk");

    let mut map = WorldMap::new(256.0, 250.0, 256.0, 65, 1, 45.0)
        .with_chunk_provider(Arc::new(files.clone()));
    let start = Instant::now();
    loop {
        map.update_async(Vec3::new(26.0, 50.0, 113.0), 3);
        if map.loaded_count() == 9 && map.is_idle() {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "async chunks did not load in time");
        std::thread::sleep(Duration::from_millis(2));
    }
    let loaded = map.chunk(coord).expect("center chunk loaded");
    assert!(loaded.from_file);
    assert!(loaded.heights.iter().all(|&h| h == 88.5));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stored_records_drive_chunk_meshes_and_physics() {
    let dir = temp_dir("objects_physics");
    let files = FileChunkProvider::new(&dir);
    let coord = ChunkCoord::new(0, 0);
    let records = sample_records();
    files
        .save_chunk(&flat_file_chunk(coord, 60.0, records.clone()))
        .expect("write chunk");

    let mut map = WorldMap::new(256.0, 250.0, 256.0, 65, 0, 45.0)
        .with_chunk_provider(Arc::new(files.clone()));
    let update = map.update(Vec3::new(26.0, 50.0, 113.0));
    assert_eq!(update.loaded, vec![coord]);
    let chunk = map.chunk(coord).expect("chunk loaded");
    assert!(chunk.from_file);

    // Objects come from the stored records, not from the region layout.
    let height_at = |_x: f32, _z: f32| 60.0;
    let full = build_chunk_objects_from_records(coord, &chunk.objects, height_at, ChunkObjectLod::Full);
    assert_eq!(full.counts.road_segments, 1);
    assert_eq!(full.counts.buildings, 1);
    assert_eq!(full.counts.signs, 1);
    assert_eq!(full.counts.props, 3, "one lamp, one barrier and one crate");
    assert_eq!(full.colliders, records.colliders);
    let has = |material: ChunkMaterial| full.meshes.iter().any(|mesh| mesh.material == material);
    assert!(has(ChunkMaterial::Road("textures/roads/road_two_lane.png")));
    assert!(has(ChunkMaterial::BuildingWall(2)));
    assert!(has(ChunkMaterial::BuildingRoof));
    assert!(has(ChunkMaterial::SignFace("textures/signs/exit_12.png")));
    assert!(has(ChunkMaterial::SignPost));
    assert!(has(ChunkMaterial::LampPost));
    assert!(has(ChunkMaterial::LampGlow));
    assert!(has(ChunkMaterial::Barrier));
    assert!(has(ChunkMaterial::Crate));

    let far = build_chunk_objects_from_records(coord, &chunk.objects, height_at, ChunkObjectLod::Far);
    assert_eq!(far.counts.buildings, 1);
    assert_eq!(far.counts.road_segments, 1);
    assert_eq!(far.counts.props, 0);
    assert_eq!(far.counts.signs, 0);
    assert!(far.colliders.is_empty());
    assert!(total_triangles(&far) < total_triangles(&full));

    // Physics uses the stored colliders: only the one loaded chunk exists.
    let mut physics = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let mut chunk_physics = ChunkPhysics::new();
    chunk_physics.apply_update(
        &update,
        &map,
        |x, z| map.height_at(x, z),
        Vec3::ZERO,
        &mut physics,
    );
    assert_eq!(chunk_physics.chunk_count(), 1);
    assert_eq!(chunk_physics.static_collider_count(), 2);
    assert_eq!(physics.body_count(), 1 + 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn generated_chunk_records_rebuild_the_same_objects_after_a_file_roundtrip() {
    let mut map = WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0);
    let update = map.update(Vec3::new(26.0, 50.0, 113.0));
    let chunk = map.chunk(ChunkCoord::new(0, 0)).expect("center chunk");
    assert!(update.loaded.contains(&chunk.coord));
    let coord = chunk.coord;
    let chunk_size = map.chunk_size();
    let height_at = |x: f32, z: f32| map.height_at(x, z);
    let direct = build_chunk_objects(coord, chunk_size, map.layout(), map.water_level(), height_at);

    let records = collect_chunk_object_records(
        coord,
        chunk_size,
        map.layout(),
        map.water_level(),
        height_at,
    );
    let data = ChunkData::new(
        coord,
        chunk_size,
        map.resolution(),
        map.water_level(),
        chunk.heights.clone(),
        records,
    );
    let bytes = data.to_bytes().expect("encode generated chunk");
    let decoded = ChunkData::from_bytes(&bytes).expect("decode generated chunk");
    let rebuilt = build_chunk_objects_from_records(coord, &decoded.objects, height_at, ChunkObjectLod::Full);

    assert_eq!(rebuilt.counts, direct.counts);
    assert_eq!(rebuilt.colliders, direct.colliders);
    assert_eq!(total_triangles(&rebuilt), total_triangles(&direct));
    assert_eq!(rebuilt.meshes.len(), direct.meshes.len());
    for direct_mesh in &direct.meshes {
        let rebuilt_mesh = rebuilt
            .meshes
            .iter()
            .find(|mesh| mesh.material == direct_mesh.material)
            .unwrap_or_else(|| panic!("missing material {:?} after rebuild", direct_mesh.material));
        assert_eq!(rebuilt_mesh.vertices.len(), direct_mesh.vertices.len());
        assert_eq!(rebuilt_mesh.indices.len(), direct_mesh.indices.len());
    }
    assert_eq!(decoded.water_fraction, chunk.water_fraction);
    assert_eq!(decoded.has_water, chunk.has_water);
    assert_eq!(decoded.heights[0], map.height_at(0.0, 0.0));
}

#[test]
fn chunk_file_water_level_and_triangle_heights_drive_map_queries() {
    let dir = temp_dir("water_heights");
    let files = FileChunkProvider::new(&dir);
    let coord = ChunkCoord::new(0, 0);
    let resolution = 65;
    let mut heights = vec![50.0f32; (resolution * resolution) as usize];
    let index = |x: u32, z: u32| (z * resolution + x) as usize;
    // One 4 m cell with values that differ between bilinear and triangle interpolation.
    heights[index(10, 10)] = 50.0;
    heights[index(11, 10)] = 70.0;
    heights[index(10, 11)] = 90.0;
    heights[index(11, 11)] = 50.0;
    let data = ChunkData::new(
        coord,
        256.0,
        resolution,
        60.0,
        heights,
        ChunkObjectRecords::default(),
    );
    files.save_chunk(&data).expect("write chunk with custom water level");

    let mut map = WorldMap::new(256.0, 250.0, 256.0, resolution, 0, 45.0)
        .with_chunk_provider(Arc::new(files.clone()));
    let update = map.update(Vec3::new(26.0, 0.0, 113.0));
    assert_eq!(update.loaded, vec![coord]);
    let chunk = map.chunk(coord).expect("file chunk loaded");
    assert!(chunk.from_file);
    assert_eq!(chunk.water_level, 60.0, "file water level must be kept per chunk");
    assert_eq!(map.water_level(), 45.0, "map fallback water level is unchanged");
    assert!(chunk.has_water, "heights at 50 m are below the 60 m chunk water level");

    // Inside cell (10, 10), fx = fz = 0.75: triangle (b, c, d) gives 65, bilinear 61.25.
    let expected = 50.0 + (90.0 - 50.0) * 0.25 + (70.0 - 50.0) * 0.25;
    let chunk_height = chunk.height_at(43.0, 43.0).expect("inside chunk");
    assert!((chunk_height - expected).abs() < 1e-4, "chunk height {chunk_height} expected {expected}");
    let map_height = map.height_at(43.0, 43.0);
    assert!((map_height - expected).abs() < 1e-4, "map height {map_height} expected {expected}");

    // Water checks use the loaded chunk's water level, not the map fallback level.
    assert!(map.is_water(10.0, 10.0), "50 m ground is water at the 60 m chunk level");
    assert!(!map.is_water(43.0, 43.0), "65 m ground is above the 60 m chunk level");
    assert!((chunk.water_fraction - chunk.heights.iter().filter(|&&h| h <= 60.0).count() as f32 / chunk.heights.len() as f32).abs() < 1e-6);

    let _ = fs::remove_dir_all(&dir);
}
