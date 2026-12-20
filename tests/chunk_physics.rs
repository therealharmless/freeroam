//! Checks for chunked physics: streamed terrain heightfields and static object colliders.

use freeroam::graphics::terrain::HeightmapSampler;
use freeroam::physics::character::{CharacterConfig, CharacterController, CharacterInput};
use freeroam::physics::chunk_stream::ChunkPhysics;
use freeroam::physics::world::{PhysicsConfig, PhysicsLayer, PhysicsWorld};
use freeroam::world::map::WorldMap;
use freeroam::world::objects::build_chunk_objects;
use freeroam::world::streaming::ChunkCoord;
use glam::{Quat, Vec3};

fn new_map() -> WorldMap {
    WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0)
}

fn stream_at(map: &mut WorldMap, physics: &mut PhysicsWorld, chunk_physics: &mut ChunkPhysics, focus: Vec3) {
    let update = map.update(focus);
    chunk_physics.apply_update(&update, map, |x, z| map.height_at(x, z), Vec3::ZERO, physics);
    physics.step(1.0 / 60.0, 1);
}

#[test]
fn chunk_physics_streams_terrain_heightfields_around_focus() {
    let mut map = new_map();
    let mut physics = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let mut chunk_physics = ChunkPhysics::new();
    stream_at(&mut map, &mut physics, &mut chunk_physics, Vec3::new(26.0, 50.0, 113.0));

    assert_eq!(chunk_physics.chunk_count(), 25);
    assert_eq!(chunk_physics.chunk_count(), map.loaded_count());
    assert!(chunk_physics.is_chunk_loaded(ChunkCoord::new(0, 0)));
    assert!(chunk_physics.is_chunk_loaded(ChunkCoord::new(-2, 2)));
    assert!(chunk_physics.static_collider_count() > 20, "static colliders: {}", chunk_physics.static_collider_count());
    assert_eq!(
        physics.body_count(),
        25 + chunk_physics.static_collider_count(),
        "one terrain body per chunk plus the static object colliders"
    );

    // Terrain raycasts hit the chunk heightfield near the map sampler height.
    let terrain_points = [
        (22.0f32, 113.0f32),
        (34.0, 140.0),
        (100.0, 150.0),
        (120.0, 120.0),
        (254.0, 100.0),
        (258.0, 100.0),
        (-100.0, 200.0),
    ];
    for (x, z) in terrain_points {
        let expected = map.height_at(x, z);
        let coord = ChunkCoord::from_position(Vec3::new(x, 0.0, z), 256.0);
        let terrain_body = chunk_physics.terrain_body(coord).expect("chunk terrain body");
        let hit = physics
            .raycast(
                Vec3::new(x, 250.0, z),
                Vec3::NEG_Y,
                600.0,
                Some(PhysicsLayer::Static.mask()),
            )
            .unwrap_or_else(|| panic!("no terrain hit at ({x}, {z})"));
        assert_eq!(hit.body_id, terrain_body, "ray at ({x}, {z}) should hit its own chunk heightfield");
        assert!(
            (hit.position.y - expected).abs() < 2.0,
            "at ({x}, {z}) hit y={} expected {expected}",
            hit.position.y
        );
        assert!(hit.normal.y > 0.3, "normal at ({x}, {z}): {:?}", hit.normal);
    }
}

#[test]
fn chunk_physics_terrain_matches_rendered_terrain_mesh() {
    let mut map = new_map();
    let mut physics = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let mut chunk_physics = ChunkPhysics::new();
    stream_at(&mut map, &mut physics, &mut chunk_physics, Vec3::new(26.0, 50.0, 113.0));

    // The terrain renderer interpolates 4 m grid cells with the diagonal (x+1, z) to (x, z+1).
    // Physics heightfields must use the same surface, otherwise visual ground and physics differ.
    let sampler = HeightmapSampler::new(256.0, 250.0);
    let mut max_error = 0.0f32;
    let mut worst = None;
    for cz in -2..=2 {
        for cx in -2..=2 {
            let coord = ChunkCoord::new(cx, cz);
            let objects = build_chunk_objects(coord, map.chunk_size(), map.layout(), map.water_level(), |x, z| {
                map.height_at(x, z)
            });
            if !objects.colliders.is_empty() {
                continue; // static building/prop boxes can stand between the ray and the terrain
            }
            let x0 = cx as f32 * 256.0;
            let z0 = cz as f32 * 256.0;
            // Points inside cells, away from corners and chunk borders, across the chunk.
            for (ox, oz, dx, dz) in [
                (20.0f32, 20.0f32, 1.0f32, 1.0f32),
                (100.0, 40.0, 3.0, 1.0),
                (40.0, 100.0, 1.0, 3.0),
                (180.0, 60.0, 2.0, 2.0),
                (60.0, 180.0, 3.5, 0.5),
                (200.0, 200.0, 0.5, 3.5),
                (128.0, 128.0, 2.0, 3.0),
            ] {
                let x = x0 + ox + dx * 4.0;
                let z = z0 + oz + dz * 4.0;
                let expected = sampler.mesh_height(x, z, 256.0, 65);
                let terrain_body = chunk_physics.terrain_body(ChunkCoord::from_position(Vec3::new(x, 0.0, z), 256.0)).unwrap();
                let Some(hit) = physics.raycast(Vec3::new(x, 250.0, z), Vec3::NEG_Y, 600.0, Some(PhysicsLayer::Static.mask())) else {
                    panic!("no terrain hit at ({x}, {z})");
                };
                assert_eq!(hit.body_id, terrain_body, "ray at ({x}, {z}) should hit the terrain, not an object");
                let error = (hit.position.y - expected).abs();
                if error > max_error {
                    max_error = error;
                    worst = Some((x, z, hit.position.y, expected));
                }
            }
        }
    }
    assert!(max_error < 0.05, "terrain mesh vs physics height error {max_error} at {worst:?}");
}

#[test]
fn chunk_physics_spawns_static_colliders_for_chunk_objects() {
    let mut map = new_map();
    let mut physics = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let mut chunk_physics = ChunkPhysics::new();
    stream_at(&mut map, &mut physics, &mut chunk_physics, Vec3::new(26.0, 50.0, 113.0));

    let coord = ChunkCoord::new(0, 0);
    let objects = build_chunk_objects(coord, map.chunk_size(), map.layout(), map.water_level(), |x, z| {
        map.height_at(x, z)
    });
    assert!(objects.colliders.len() > 10, "expected chunk object colliders");
    assert!(chunk_physics.static_collider_count() >= objects.colliders.len());

    // The tallest collider is a building: a downward ray lands on its roof height.
    let building = objects
        .colliders
        .iter()
        .max_by(|a, b| a.half_extents.y.total_cmp(&b.half_extents.y))
        .expect("building collider");
    assert!(building.half_extents.y >= 3.0, "tallest collider should be a building: {:?}", building);
    let roof_y = building.center.y + building.half_extents.y;
    let top_hit = physics
        .raycast(
            Vec3::new(building.center.x, roof_y + 50.0, building.center.z),
            Vec3::NEG_Y,
            100.0,
            Some(PhysicsLayer::Static.mask()),
        )
        .expect("ray should hit the building collider");
    assert!((top_hit.position.y - roof_y).abs() < 0.05, "roof hit y={} expected {roof_y}", top_hit.position.y);

    // A horizontal ray at mid height hits a box collider, not the terrain below.
    let radius = building.half_extents.x.max(building.half_extents.z);
    let origin = Vec3::new(building.center.x + radius + 20.0, building.center.y, building.center.z);
    let side_hit = physics
        .raycast(origin, Vec3::NEG_X, 60.0, Some(PhysicsLayer::Static.mask()))
        .expect("side ray should hit a collider");
    assert!((side_hit.position.y - building.center.y).abs() < 0.05);
    assert!(
        side_hit.position.x >= building.center.x - radius - 0.05
            && side_hit.position.x <= building.center.x + radius + 0.05,
        "side hit x={} outside building footprint radius {radius} around {}",
        side_hit.position.x,
        building.center.x
    );
}

#[test]
fn chunk_physics_unloads_far_chunks_and_spawns_new_ones() {
    let mut map = new_map();
    let mut physics = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let mut chunk_physics = ChunkPhysics::new();
    stream_at(&mut map, &mut physics, &mut chunk_physics, Vec3::new(26.0, 50.0, 113.0));

    let old_coord = ChunkCoord::new(0, 0);
    let old_terrain = chunk_physics.terrain_body(old_coord).expect("center terrain body");
    let old_body_count = physics.body_count();
    assert!(old_body_count > 25);

    // Move far away: old chunks unload, new chunks load.
    let far = Vec3::new(3000.0, 50.0, -2000.0);
    let update = map.update(far);
    assert_eq!(update.unloaded.len(), 25);
    assert_eq!(update.loaded.len(), 25);
    chunk_physics.apply_update(&update, &map, |x, z| map.height_at(x, z), Vec3::ZERO, &mut physics);
    physics.step(1.0 / 60.0, 1);

    assert!(!chunk_physics.is_chunk_loaded(old_coord));
    assert!(!physics.contains_body(old_terrain), "old terrain heightfield body must be removed");
    assert_eq!(chunk_physics.chunk_count(), 25);
    assert_eq!(physics.body_count(), 25 + chunk_physics.static_collider_count());

    // Terrain works around the new focus.
    let expected = map.height_at(far.x, far.z);
    let hit = physics
        .raycast(Vec3::new(far.x, 250.0, far.z), Vec3::NEG_Y, 600.0, Some(PhysicsLayer::Static.mask()))
        .expect("terrain should exist at the new focus");
    assert!((hit.position.y - expected).abs() < 2.0, "far hit y={} expected {expected}", hit.position.y);
}

#[test]
fn character_walks_across_chunk_border_on_streamed_terrain() {
    // Find two adjacent empty chunks around the spawn area: terrain only, no static object colliders.
    let mut map = new_map();
    let has_colliders = |map: &WorldMap, coord: ChunkCoord| {
        let objects = build_chunk_objects(coord, map.chunk_size(), map.layout(), map.water_level(), |x, z| {
            map.height_at(x, z)
        });
        !objects.colliders.is_empty()
    };
    let mut pair = None;
    for cz in -2..=2 {
        for cx in -2..=1 {
            let left = ChunkCoord::new(cx, cz);
            let right = ChunkCoord::new(cx + 1, cz);
            if !has_colliders(&map, left) && !has_colliders(&map, right) {
                pair = Some((left, right));
                break;
            }
        }
        if pair.is_some() {
            break;
        }
    }
    let (left, right) = pair.expect("two adjacent chunks without static colliders");
    let border_x = right.x as f32 * 256.0;
    let z = (left.z as f32 + 0.5) * 256.0;
    let focus = Vec3::new(border_x, 50.0, z);

    let mut physics = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let mut chunk_physics = ChunkPhysics::new();
    stream_at(&mut map, &mut physics, &mut chunk_physics, focus);
    assert!(chunk_physics.is_chunk_loaded(left));
    assert!(chunk_physics.is_chunk_loaded(right));

    // Confirm the path stays clear of static object colliders.
    for coord in [left, right] {
        let objects = build_chunk_objects(coord, map.chunk_size(), map.layout(), map.water_level(), |x, z| {
            map.height_at(x, z)
        });
        assert!(objects.colliders.is_empty());
    }
    let start_x = border_x - 8.0;
    let ground = map.height_at(start_x, z);
    let mut character = CharacterController::new(
        &mut physics,
        CharacterConfig::default(),
        Vec3::new(start_x, ground + 0.4, z),
        Quat::IDENTITY,
    )
    .unwrap();
    let dt = 1.0 / 60.0;
    let idle = CharacterInput::default();
    for _ in 0..120 {
        character.update(&mut physics, dt, idle);
        physics.step(dt, 1);
    }
    assert!(character.is_on_ground(), "character should land on the streamed terrain");

    // Walk +X across the chunk border for 3 seconds.
    let walk = CharacterInput {
        move_direction: Vec3::new(1.0, 0.0, 0.0),
        camera_yaw: 0.0,
        ..Default::default()
    };
    for frame in 0..180 {
        character.update(&mut physics, dt, walk);
        physics.step(dt, 1);
        let position = character.position(&physics);
        assert!(character.is_on_ground(), "character must stay grounded near the chunk border (frame {frame}, pos {position:?})");
        let expected = map.height_at(position.x, position.z);
        assert!(
            (position.y - expected).abs() < 0.6,
            "character feet y={} expected terrain {expected} at ({}, {})",
            position.y,
            position.x,
            position.z
        );
    }
    let end = character.position(&physics);
    assert!(end.x > border_x + 2.0, "character should cross the border, ended at x={}", end.x);
}
