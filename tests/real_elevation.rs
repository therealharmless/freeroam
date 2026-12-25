//! Checks for real elevation terrain: loader, sea level, roads, buildings and physics.

use freeroam::graphics::terrain::HeightmapSampler;
use freeroam::graphics::water::{camera_underwater_depth, smooth_underwater_depth, underwater_depth_factor, water_surface_height_at, wave_height_at, SplashTracker, SPLASH_LIFETIME};
use freeroam::physics::chunk_stream::ChunkPhysics;
use freeroam::physics::world::{PhysicsConfig, PhysicsLayer, PhysicsWorld};
use freeroam::world::elevation::{ElevationEncoding, RealElevation};
use freeroam::world::map::WorldMap;
use freeroam::world::map_layout::RegionLayout;
use freeroam::world::objects::{build_chunk_objects, ChunkMaterial, ROAD_SURFACE_OFFSET};
use freeroam::world::streaming::ChunkCoord;
use glam::{Vec2, Vec3};
use std::path::Path;

const ASSET_CONFIG: &str = "assets/elevation/los_angeles_region.json";

fn load_real() -> RealElevation {
    RealElevation::load(Path::new(ASSET_CONFIG)).expect("bundled real elevation asset should load")
}

fn real_sampler() -> HeightmapSampler {
    HeightmapSampler::from_real(load_real())
}

fn tile_height(sampler: &HeightmapSampler, x: f32, z: f32) -> f32 {
    sampler.mesh_height(x, z, 256.0, 65)
}

#[test]
fn real_elevation_asset_reads_terrarium_heights_and_sea_level() {
    let real = load_real();
    assert_eq!(real.encoding(), ElevationEncoding::Terrarium);
    assert_eq!(real.width(), 768);
    assert_eq!(real.height(), 768);
    assert_eq!(real.sea_level(), 0.0);
    assert_eq!(real.origin(), [-7216.0, -6680.0]);
    assert_eq!(real.size_m(), [12288.0, 12288.0]);
    assert!(
        real.min_height() < real.sea_level() - 150.0,
        "ocean bathymetry must reach real bay depths below sea level"
    );
    assert!(real.max_height() > 300.0, "regional terrain must include high hills");
    let attribution = real.attribution().unwrap_or("");
    assert!(attribution.contains("USGS"));
    assert!(attribution.contains("NOAA") && attribution.contains("Coastal Relief Model"));

    // The spawn point is dry ground, well above sea level.
    let spawn = real.sample(26.0, 113.0);
    assert!(spawn > 30.0 && spawn < 55.0, "real spawn height {}", spawn);

    // The bay uses real ocean depths below sea level; deep and shallow samples differ,
    // and a coastal channel north-west of spawn is also below sea level.
    let bay_depth = real.sample(-3371.0, 48.8);
    assert!(
        bay_depth < real.sea_level() - 5.0 && bay_depth > real.sea_level() - 100.0,
        "expected real bay depth, got {bay_depth} m"
    );
    let deep_offshore = real.sample(-6500.0, 2500.0);
    assert!(deep_offshore < -50.0, "expected deep offshore depth, got {deep_offshore} m");
    let shallow_shelf = real.sample(-5230.0, -3170.0);
    assert!(
        shallow_shelf < -0.5 && shallow_shelf > -3.0,
        "expected real shallow shelf depth, got {shallow_shelf} m"
    );
    assert!(real.sample(-311.0, -704.0) < real.sea_level());

    // Samples clamp to the raster edges outside the data bounds.
    let far_corner = real.sample(real.origin()[0] + real.size_m()[0], real.origin()[1] + real.size_m()[1]);
    assert_eq!(real.sample(1.0e6, 1.0e6), far_corner);
    assert_eq!(real.sample(-1.0e6, -1.0e6), real.sample(real.origin()[0], real.origin()[1]));
}

#[test]
fn heightmap_sampler_uses_real_data_and_keeps_procedural_fallback() {
    let real = load_real();
    let real_spawn = real.sample(26.0, 113.0);
    let sampler = HeightmapSampler::from_real(real.clone());
    assert!(sampler.is_real_elevation());
    assert_eq!(sampler.sea_level(), 0.0);
    assert_eq!(sampler.sample(26.0, 113.0), real_spawn);
    assert!(sampler.real_elevation().is_some());

    let fallback = HeightmapSampler::new(256.0, 250.0);
    assert!(!fallback.is_real_elevation());
    assert_eq!(fallback.sea_level(), 45.0);
    assert!(fallback.real_elevation().is_none());
    assert!(fallback.sample(26.0, 113.0) > fallback.sea_level());
    assert!(
        (fallback.sample(26.0, 113.0) - real_spawn).abs() > 1.0,
        "fallback and real terrain must not be the same"
    );

    // A missing elevation asset is an error, which the app turns into the procedural fallback.
    assert!(RealElevation::load(Path::new("assets/elevation/does_not_exist.json")).is_err());
}

#[test]
fn elevation_sampler_interpolates_bilinearly_and_validates_inputs() {
    let real = RealElevation::from_samples(
        "test-grid",
        2,
        2,
        vec![0.0, 10.0, 20.0, 30.0],
        [0.0, 0.0],
        [100.0, 100.0],
        2.0,
    )
    .expect("valid test grid");
    assert_eq!(real.sea_level(), 2.0);
    assert_eq!(real.min_height(), 0.0);
    assert_eq!(real.max_height(), 30.0);
    assert!((real.sample(50.0, 50.0) - 15.0).abs() < 1e-4);
    assert!((real.sample(25.0, 50.0) - 12.5).abs() < 1e-4);
    assert_eq!(real.sample(-50.0, -50.0), 0.0);
    assert_eq!(real.sample(150.0, 150.0), 30.0);

    let sampler = HeightmapSampler::from_real(real);
    assert!((tile_height(&sampler, 0.0, 0.0) - 0.0).abs() < 1e-4);

    assert!(RealElevation::from_samples(
        "wrong-count",
        2,
        2,
        vec![0.0; 3],
        [0.0, 0.0],
        [100.0, 100.0],
        0.0
    )
    .is_err());
    assert!(RealElevation::from_samples(
        "nan",
        2,
        2,
        vec![0.0, 1.0, 2.0, f32::NAN],
        [0.0, 0.0],
        [100.0, 100.0],
        0.0
    )
    .is_err());
    assert!(RealElevation::from_samples(
        "bad-size",
        2,
        2,
        vec![0.0; 4],
        [0.0, 0.0],
        [0.0, 100.0],
        0.0
    )
    .is_err());
}

#[test]
fn gray16_elevation_file_loads_with_min_max_mapping() {
    use image::{DynamicImage, ImageBuffer, ImageFormat, Luma};

    let dir = std::env::temp_dir().join(format!("freeroam_gray16_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let image_path = dir.join("gray16.png");
    let image = ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(2, 2, vec![0, 21845, 43690, 65535])
        .expect("2x2 gray16 image");
    DynamicImage::ImageLuma16(image)
        .save_with_format(&image_path, ImageFormat::Png)
        .expect("save gray16 png");
    let config_path = dir.join("gray16.json");
    std::fs::write(
        &config_path,
        r#"{
            "name": "gray16 test",
            "image": "gray16.png",
            "encoding": "gray16",
            "origin": [0.0, 0.0],
            "size_m": [100.0, 100.0],
            "sea_level": 1.0,
            "min_height": 0.0,
            "max_height": 30.0
        }"#,
    )
    .expect("write config");

    let real = RealElevation::load(&config_path).expect("gray16 elevation loads");
    assert_eq!(real.encoding(), ElevationEncoding::Gray16);
    assert_eq!(real.sea_level(), 1.0);
    assert!((real.sample(100.0, 0.0) - 10.0).abs() < 0.01);
    assert!((real.sample(0.0, 100.0) - 20.0).abs() < 0.01);
    assert!((real.sample(100.0, 100.0) - 30.0).abs() < 0.01);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn world_map_from_real_sampler_uses_sea_level_and_marks_ocean_water() {
    let sampler = real_sampler();
    let mut map = WorldMap::from_sampler(256.0, 65, 2, sampler.clone());
    assert_eq!(map.water_level(), sampler.sea_level());
    assert_eq!(map.water_level(), 0.0);

    let update = map.update(Vec3::new(26.0, 0.0, 113.0));
    assert_eq!(update.loaded.len(), 25);
    assert!(!map.is_water(26.0, 113.0));
    assert_eq!(map.water_depth_at(26.0, 113.0), 0.0, "dry spawn has no water depth");
    let spawn_chunk = map.chunk(ChunkCoord::new(0, 0)).expect("spawn chunk");
    assert!(!spawn_chunk.has_water);
    assert!(spawn_chunk.min_height > map.water_level());
    let local = map.chunk_at(26.0, 113.0).unwrap().height_at(26.0, 113.0).unwrap();
    assert!((local - sampler.sample(26.0, 113.0)).abs() < 0.5);

    // Streaming over the real ocean loads chunks at sea level that count as water.
    let ocean = Vec3::new(-3371.0, 0.0, 48.8);
    assert!(sampler.sample(ocean.x, ocean.z) <= sampler.sea_level());
    let update = map.update(ocean);
    assert!(!update.loaded.is_empty());
    assert_eq!(map.loaded_count(), 25);
    assert!(map.is_water(ocean.x, ocean.z));
    let depth = map.water_depth_at(ocean.x, ocean.z);
    assert!(depth > 5.0, "expected real ocean depth at test point, got {depth:.2} m");
    assert!((depth + map.height_at(ocean.x, ocean.z) - map.water_level()).abs() < 0.01);
    let ocean_chunk = map.chunk_at(ocean.x, ocean.z).expect("ocean chunk");
    assert!(ocean_chunk.has_water);
    assert!(ocean_chunk.water_fraction > 0.5, "ocean water fraction {}", ocean_chunk.water_fraction);
    assert!(ocean_chunk.max_height <= map.water_level() + 0.01);
    assert!(map.water_area() > 0.0);

    // Procedural fallback map still uses its own water level.
    let fallback = WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0);
    assert_eq!(fallback.water_level(), 45.0);
}

#[test]
fn roads_and_buildings_sit_on_real_elevation_terrain() {
    let sampler = real_sampler();
    let sea_level = sampler.sea_level();
    let layout = RegionLayout::new(&sampler);

    // Road and sign centres follow the real heightmap and stay on dry ground.
    for road in &layout.roads {
        for point in &road.points {
            let expected = sampler.sample(point.x, point.z);
            assert!(
                (point.y - expected).abs() < 0.01,
                "road {} point at ({:.1}, {:.1}) has y {:.2}, terrain {:.2}",
                road.name,
                point.x,
                point.z,
                point.y,
                expected
            );
            assert!(
                point.y > sea_level + 0.5,
                "road {} point at ({:.1}, {:.1}) is too low: {:.2}",
                road.name,
                point.x,
                point.z,
                point.y
            );
        }
    }
    for sign in &layout.signs {
        let expected = sampler.sample(sign.position.x, sign.position.z);
        assert!((sign.position.y - expected).abs() < 0.01);
        assert!(sign.position.y > sea_level + 0.5);
    }

    let mut map = WorldMap::from_sampler(256.0, 65, 2, sampler.clone());
    map.update(Vec3::new(26.0, 0.0, 113.0));
    let objects = build_chunk_objects(
        ChunkCoord::new(0, 0),
        256.0,
        map.layout(),
        map.water_level(),
        |x, z| tile_height(&sampler, x, z),
    );
    assert!(objects.counts.road_segments > 50);
    assert!(objects.counts.buildings >= 1, "buildings: {}", objects.counts.buildings);

    // Road mesh vertices sit on the rendered terrain mesh plus the road surface offset.
    let mut road_vertices = 0usize;
    for mesh in &objects.meshes {
        if matches!(mesh.material, ChunkMaterial::Road(_)) {
            for vertex in &mesh.vertices {
                let [x, y, z] = vertex.position;
                let expected = tile_height(&sampler, x, z) + ROAD_SURFACE_OFFSET;
                assert!(
                    (y - expected).abs() < 0.01,
                    "road vertex at ({x:.1}, {z:.1}) has y {y:.2}, terrain {expected:.2}"
                );
                road_vertices += 1;
            }
        }
    }
    assert!(road_vertices > 0);

    // Each building collider base sits on the lowest corner of its real terrain footprint.
    let mut buildings = 0usize;
    for collider in objects
        .colliders
        .iter()
        .filter(|c| c.half_extents.y >= 3.0 && c.half_extents.x.min(c.half_extents.z) >= 3.5)
    {
        buildings += 1;
        let center = Vec2::new(collider.center.x, collider.center.z);
        let (sin, cos) = collider.yaw.sin_cos();
        let mut min_corner_ground = f32::INFINITY;
        for (sx, sz) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let lx = collider.half_extents.x * sx;
            let lz = collider.half_extents.z * sz;
            let corner = center + Vec2::new(cos * lx + sin * lz, -sin * lx + cos * lz);
            min_corner_ground = min_corner_ground.min(tile_height(&sampler, corner.x, corner.y));
        }
        let bottom = collider.center.y - collider.half_extents.y;
        assert!(
            (bottom - (min_corner_ground - 0.4)).abs() < 0.02,
            "building base {:.2} should sit on min corner ground {:.2} minus 0.4",
            bottom,
            min_corner_ground
        );
        assert!(bottom > sea_level);
        let roof_y = collider.center.y + collider.half_extents.y;
        assert!(roof_y > tile_height(&sampler, collider.center.x, collider.center.z) + 5.0);
    }
    assert!(buildings >= 1, "no building colliders in spawn chunk");
}

#[test]
fn physics_heightfields_match_real_terrain_and_building_colliders() {
    let sampler = real_sampler();
    let mut map = WorldMap::from_sampler(256.0, 65, 2, sampler.clone());
    let mut physics = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let mut chunk_physics = ChunkPhysics::new();
    let update = map.update(Vec3::new(26.0, 0.0, 113.0));
    chunk_physics.apply_update(&update, &map, |x, z| tile_height(&sampler, x, z), Vec3::ZERO, &mut physics);
    physics.step(1.0 / 60.0, 1);

    assert_eq!(chunk_physics.chunk_count(), 25);
    let terrain_body = chunk_physics.terrain_body(ChunkCoord::new(0, 0)).expect("spawn terrain body");
    for (x, z) in [(26.0f32, 113.0f32), (20.0, 140.0), (28.0, 106.0)] {
        let expected = tile_height(&sampler, x, z);
        let hit = physics
            .raycast(
                Vec3::new(x, expected + 40.0, z),
                Vec3::NEG_Y,
                80.0,
                Some(PhysicsLayer::Static.mask()),
            )
            .unwrap_or_else(|| panic!("no terrain hit at ({x}, {z})"));
        assert_eq!(hit.body_id, terrain_body, "ray at ({x}, {z}) should hit the terrain");
        assert!(
            (hit.position.y - expected).abs() < 0.05,
            "physics hit {} vs rendered terrain {expected} at ({x}, {z})",
            hit.position.y
        );
    }

    let objects = build_chunk_objects(
        ChunkCoord::new(0, 0),
        256.0,
        map.layout(),
        map.water_level(),
        |x, z| tile_height(&sampler, x, z),
    );
    let building = objects
        .colliders
        .iter()
        .find(|c| c.half_extents.y >= 3.0 && c.half_extents.x.min(c.half_extents.z) >= 3.5)
        .expect("building collider in spawn chunk");
    let roof_y = building.center.y + building.half_extents.y;
    let ground = tile_height(&sampler, building.center.x, building.center.z);
    assert!(roof_y > ground + 5.0);
    let hit = physics
        .raycast(
            Vec3::new(building.center.x, roof_y + 20.0, building.center.z),
            Vec3::NEG_Y,
            60.0,
            Some(PhysicsLayer::Static.mask()),
        )
        .expect("ray should hit the building collider");
    assert!(
        (hit.position.y - roof_y).abs() < 0.05,
        "building roof hit {} vs collider top {roof_y}",
        hit.position.y
    );
}

#[test]
fn underwater_camera_depth_needs_water_and_a_camera_below_the_surface() {
    let sampler = real_sampler();
    let mut map = WorldMap::from_sampler(256.0, 65, 2, sampler);
    map.update(Vec3::new(-4000.0, 0.0, 48.8));

    // Deep ocean: the water level is sea level and the camera below it is underwater.
    let ocean_level = map.water_level_at(-4000.0, 48.8);
    let ocean_depth = map.water_depth_at(-4000.0, 48.8);
    assert!(ocean_depth > 5.0, "expected deep ocean at (-4000, 48.8), got {ocean_depth} m");
    assert_eq!(camera_underwater_depth(ocean_level - 2.0, ocean_level, ocean_depth), 2.0);
    assert_eq!(camera_underwater_depth(ocean_level, ocean_level, ocean_depth), 0.0);
    assert_eq!(camera_underwater_depth(ocean_level + 1.0, ocean_level, ocean_depth), 0.0);

    // Dry land: a camera below sea level height is not underwater.
    let land_level = map.water_level_at(26.0, 113.0);
    assert_eq!(map.water_depth_at(26.0, 113.0), 0.0);
    assert_eq!(camera_underwater_depth(land_level - 2.0, land_level, 0.0), 0.0);

    // Underwater visibility deepens with the water column: clear shallows, dark deep ocean.
    assert_eq!(underwater_depth_factor(0.0), 0.0);
    assert_eq!(underwater_depth_factor(1.0), 0.0);
    assert_eq!(underwater_depth_factor(2.0), 0.0);
    assert!(underwater_depth_factor(20.0) > 0.2 && underwater_depth_factor(20.0) < 0.9);
    assert_eq!(underwater_depth_factor(40.0), 1.0);
    assert_eq!(underwater_depth_factor(4000.0), 1.0);
    let deep_factor = underwater_depth_factor(ocean_depth);
    assert!(deep_factor > 0.5, "deep ocean at (-4000, 48.8) with {ocean_depth:.1} m should look deep, factor {deep_factor:.2}");
}

#[test]
fn waves_move_the_surface_and_drive_the_underwater_check() {
    // The four waves sum to at most amplitude * (1 + 0.4 + 0.15 + 0.05) m.
    let max_height = 0.35 * 1.6 + 0.001;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for i in 0..120 {
        let t = i as f32 * 0.25;
        for &(x, z) in &[(0.0, 0.0), (37.0, -15.0), (-4000.0, 48.8)] {
            let h = wave_height_at(x, z, t);
            assert!(h.abs() <= max_height, "wave height {h:.2} at t={t:.2} exceeds {max_height:.2}");
        }
        let h = wave_height_at(12.0, 34.0, t);
        min = min.min(h);
        max = max.max(h);
    }
    assert!(max - min > 0.15, "waves should move up and down over time, range {:.2} m", max - min);

    // At the deep-ocean point the surface height is sea level plus the wave, and the
    // underwater camera check uses that wave height.
    let sea_level = 0.0;
    let t = 3.5;
    let wave = wave_height_at(-4000.0, 48.8, t);
    assert_eq!(water_surface_height_at(sea_level, -4000.0, 48.8, t), sea_level + wave);
    assert!((camera_underwater_depth(sea_level + wave - 0.2, sea_level + wave, 23.2) - 0.2).abs() < 1e-4);
    // A camera below the flat level but above the trough is above water.
    let above_wave = camera_underwater_depth(sea_level + 0.1, sea_level - 0.2, 23.2);
    assert_eq!(above_wave, 0.0);
}

#[test]
fn underwater_camera_depth_smooths_through_the_surface() {
    let dt = 1.0 / 60.0;
    // Going under: the depth rises smoothly toward the target without overshooting.
    let mut depth = 0.0;
    let mut prev = depth;
    for _ in 0..60 {
        depth = smooth_underwater_depth(depth, 2.0, dt);
        assert!(depth >= prev && depth <= 2.0, "depth should grow smoothly: {prev:.3} -> {depth:.3}");
        prev = depth;
    }
    assert!(depth > 1.9, "depth should reach the target within a second, got {depth:.3}");

    // Coming up: the depth decays and settles at exactly zero.
    let mut depth = 2.0;
    for _ in 0..120 {
        let next = smooth_underwater_depth(depth, 0.0, dt);
        assert!(next <= depth && next >= 0.0, "depth should fall smoothly: {depth:.3} -> {next:.3}");
        depth = next;
    }
    assert_eq!(depth, 0.0, "depth should settle at zero after surfacing");
    assert_eq!(smooth_underwater_depth(0.0, 0.0, dt), 0.0);
    assert_eq!(smooth_underwater_depth(1.0, 3.0, 0.0), 1.0, "zero time should not move the depth");
}

#[test]
fn splash_tracker_records_ages_and_clears_splashes() {
    let mut splashes = SplashTracker::default();
    assert_eq!(splashes.active_count(), 0);
    splashes.advance(0.5);
    assert_eq!(splashes.active_count(), 0, "no splashes to age yet");

    splashes.add(10.0, 20.0, 1.0);
    assert_eq!(splashes.active_count(), 1);
    let entry = splashes.entries()[0];
    assert_eq!((entry[0], entry[1], entry[2], entry[3]), (10.0, 20.0, 0.0, 1.0), "splash stores x, z, age and strength");

    splashes.advance(1.0);
    assert_eq!(splashes.active_count(), 1);
    assert!((splashes.entries()[0][2] - 1.0).abs() < 1e-5, "age should grow with time");

    splashes.advance(SPLASH_LIFETIME);
    assert_eq!(splashes.active_count(), 0, "an old splash should clear");
    assert_eq!(splashes.entries()[0][3], 0.0);

    // At most four splashes play at once; a fifth reuses the oldest slot.
    for i in 0..5 {
        splashes.add(i as f32, 0.0, 0.5);
    }
    assert_eq!(splashes.active_count(), 4);
    // A zero-strength splash is ignored.
    splashes.add(99.0, 99.0, 0.0);
    assert!(splashes.entries().iter().all(|slot| slot[0] < 99.0));
}

#[test]
fn ocean_buoys_float_in_the_west_bay() {
    use freeroam::gameplay::ocean::{nearest_buoy_distance, place_buoys, BUOY_MIN_DEPTH, BUOY_SITES};

    let sampler = real_sampler();
    let map = WorldMap::from_sampler(256.0, 65, 2, sampler);
    let buoys = place_buoys(&BUOY_SITES, BUOY_MIN_DEPTH, |x, z| (map.water_level_at(x, z), map.height_at(x, z)));
    assert_eq!(buoys.len(), BUOY_SITES.len(), "all buoy sites should be in deep enough water");
    for &(x, z, level) in &buoys {
        let depth = map.water_depth_at(x, z);
        assert!(depth >= BUOY_MIN_DEPTH, "buoy at ({x}, {z}) needs {BUOY_MIN_DEPTH} m of water, got {depth:.1} m");
        assert_eq!(level, map.water_level_at(x, z));
        assert!((level - map.height_at(x, z) - depth).abs() < 0.01);
    }

    // Dry sites are skipped instead of floating on land.
    let dry = place_buoys(&BUOY_SITES, BUOY_MIN_DEPTH, |_x, _z| (0.0, 2.0));
    assert!(dry.is_empty());

    // The swim display measures the horizontal distance to the nearest buoy.
    let d = nearest_buoy_distance(Vec3::new(buoys[0].0 + 30.0, 5.0, buoys[0].1 + 40.0), &buoys)
        .expect("buoys exist");
    assert!((d - 50.0).abs() < 0.01, "expected 50 m to the nearest buoy, got {d:.2}");
    assert!(nearest_buoy_distance(Vec3::ZERO, &[]).is_none());
}
