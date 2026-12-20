//! Checks for floating-origin rebasing and large-world precision.

use freeroam::graphics::terrain::HeightmapSampler;
use freeroam::physics::character::{CharacterConfig, CharacterController, CharacterInput};
use freeroam::physics::chunk_stream::ChunkPhysics;
use freeroam::physics::world::{PhysicsConfig, PhysicsLayer, PhysicsWorld};
use freeroam::world::map::WorldMap;
use freeroam::world::objects::build_chunk_objects;
use freeroam::world::origin::{FloatingOrigin, DEFAULT_REBASE_DISTANCE, ORIGIN_SNAP};
use freeroam::world::streaming::ChunkCoord;
use glam::{DVec3, Quat, Vec3};

fn new_map() -> WorldMap {
    WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0)
}

fn empty_loaded_chunk(map: &WorldMap) -> ChunkCoord {
    for chunk in map.loaded_chunks() {
        let coord = chunk.coord;
        let objects = build_chunk_objects(coord, map.chunk_size(), map.layout(), map.water_level(), |x, z| {
            map.height_at(x, z)
        });
        if objects.colliders.is_empty() {
            return coord;
        }
    }
    panic!("no loaded chunk without static colliders");
}

#[test]
fn floating_origin_stays_near_camera_over_tens_of_kilometres() {
    let mut origin = FloatingOrigin::new();
    assert_eq!(origin.origin(), DVec3::ZERO);
    assert_eq!(origin.rebase_count(), 0);

    let spawn = DVec3::new(26.0, 0.0, 113.0);
    assert!(origin.maybe_rebase(spawn).is_none(), "spawn near the origin must not rebase");

    let mut rebases = 0u64;
    let mut max_local = 0.0f32;
    let mut abs_pos = spawn;
    // Walk 80 km east and 48 km north in 100 m / 60 m steps.
    for _ in 0..800 {
        abs_pos.x += 100.0;
        abs_pos.z += 60.0;
        let mut local = origin.to_local_dvec(abs_pos);
        if let Some(shift) = origin.maybe_rebase(abs_pos) {
            local -= shift;
            rebases += 1;
            assert_eq!(shift.y, 0.0);
            assert!((shift.x % ORIGIN_SNAP as f32).abs() < 1e-3, "shift x {} is not on the snap grid", shift.x);
            assert!((shift.z % ORIGIN_SNAP as f32).abs() < 1e-3, "shift z {} is not on the snap grid", shift.z);
            let offset = origin.offset();
            assert_eq!((offset.x as f64) % ORIGIN_SNAP, 0.0);
            assert_eq!((offset.z as f64) % ORIGIN_SNAP, 0.0);
        }
        let limit = DEFAULT_REBASE_DISTANCE + ORIGIN_SNAP as f32 + 1.0;
        assert!(local.x.abs() <= limit && local.z.abs() <= limit, "local position {local:?} grew too large");
        max_local = max_local.max(local.x.abs()).max(local.z.abs());

        let roundtrip = origin.absolute(local);
        assert!((roundtrip.x - abs_pos.x).abs() < 1e-3);
        assert!((roundtrip.z - abs_pos.z).abs() < 1e-3);
    }

    assert!(rebases >= 40, "expected many rebases over the far walk, got {rebases}");
    assert_eq!(origin.rebase_count(), rebases);
    assert!(max_local < 1200.0, "local coordinates must stay small, max {max_local} m");

    // Like App startup: snap the origin near a far spawn before building local positions.
    let mut far = FloatingOrigin::new();
    let far_spawn = DVec3::new(32026.0, 0.0, 32113.0);
    far.snap_to(far_spawn);
    let local = far.to_local_dvec(far_spawn);
    assert!(local.length() < 200.0, "far spawn local position {local:?}");
    assert_eq!(far.origin().y, 0.0);
    assert_eq!(far.origin().x as f64 % ORIGIN_SNAP, 0.0);
    assert_eq!(far.origin().z as f64 % ORIGIN_SNAP, 0.0);
    assert_eq!(far.rebase_count(), 0, "initial snapping is not a distance rebase");
}

#[test]
fn far_chunk_physics_uses_local_coordinates_and_survives_rebases() {
    let mut map = new_map();
    let sampler = HeightmapSampler::new(256.0, 250.0);
    let mut origin = FloatingOrigin::new();
    let abs_spawn = DVec3::new(32026.0, 0.0, 32013.0);
    origin.snap_to(abs_spawn);
    let local_spawn = origin.to_local_dvec(abs_spawn);
    assert!(local_spawn.length() < 200.0);

    let mut physics = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let mut chunk_physics = ChunkPhysics::new();
    let abs_focus = origin.absolute_vec3(local_spawn);
    let update = map.update(abs_focus);
    let origin_offset = origin.offset();
    chunk_physics.apply_update(&update, &map, |x, z| map.height_at(x, z), origin_offset, &mut physics);
    physics.step(1.0 / 60.0, 1);

    assert_eq!(chunk_physics.chunk_count(), map.loaded_count());
    assert_eq!(chunk_physics.chunk_count(), 25);
    assert_eq!(physics.body_count(), 25 + chunk_physics.static_collider_count());

    // Pick a loaded chunk without object colliders and test its local terrain body.
    let coord = empty_loaded_chunk(&map);
    let chunk_size = map.chunk_size();
    let abs_x = (coord.x as f32 + 0.5) * chunk_size;
    let abs_z = (coord.z as f32 + 0.5) * chunk_size;
    let local_center = origin.to_local(Vec3::new(abs_x, 0.0, abs_z));
    let terrain_body = chunk_physics.terrain_body(coord).expect("terrain body for chunk");
    let expected_height = sampler.mesh_height(abs_x, abs_z, 256.0, 65);
    let hit = physics
        .raycast(
            Vec3::new(local_center.x, 250.0, local_center.z),
            Vec3::NEG_Y,
            600.0,
            Some(PhysicsLayer::Static.mask()),
        )
        .expect("terrain raycast at the local chunk center");
    assert_eq!(hit.body_id, terrain_body);
    assert!((hit.position.x - local_center.x).abs() < 0.01);
    assert!((hit.position.z - local_center.z).abs() < 0.01);
    assert!((hit.position.y - expected_height).abs() < 0.1, "hit y={} expected {expected_height}", hit.position.y);

    // Let a character land on the far chunk terrain.
    let mut character = CharacterController::new(
        &mut physics,
        CharacterConfig::default(),
        Vec3::new(local_center.x, expected_height + 0.4, local_center.z),
        Quat::IDENTITY,
    )
    .unwrap();
    let dt = 1.0 / 60.0;
    let idle = CharacterInput::default();
    for _ in 0..120 {
        character.update(&mut physics, dt, idle);
        physics.step(dt, 1);
    }
    assert!(character.is_on_ground(), "character should land on far chunk terrain");
    let before = character.position(&physics);

    // Rebase 1.5 km east while the character stands on the chunk terrain.
    let rebase_abs = origin.origin() + DVec3::new(1500.0, 0.0, 0.0);
    let shift = origin.maybe_rebase(rebase_abs).expect("focus 1.5 km away must rebase");
    assert!(shift.length() > 1000.0);
    let local_spawn_after = origin.to_local_dvec(rebase_abs);
    assert!(local_spawn_after.length() < 200.0, "rebase should put local focus near zero, got {local_spawn_after:?}");

    physics.translate_all(-shift);
    let shifted = character.position(&physics);
    assert!(
        (shifted - (before - shift)).length() < 1e-3,
        "character should move with the world: before {before:?}, shifted {shifted:?}, shift {shift:?}"
    );

    // Physics queries must see the shifted terrain right away (no stale collider poses).
    let shifted_center = local_center - shift;
    let hit_after_shift = physics
        .raycast(
            Vec3::new(shifted_center.x, 250.0, shifted_center.z),
            Vec3::NEG_Y,
            600.0,
            Some(PhysicsLayer::Static.mask()),
        )
        .expect("terrain raycast after translate_all");
    assert_eq!(hit_after_shift.body_id, terrain_body);
    assert!((hit_after_shift.position.y - expected_height).abs() < 0.1);
    assert!((hit_after_shift.position.x - shifted_center.x).abs() < 0.01);

    // The character stays grounded on the rebased terrain.
    for frame in 0..60 {
        character.update(&mut physics, dt, idle);
        physics.step(dt, 1);
        assert!(character.is_on_ground(), "character left the ground after rebase at frame {frame}");
    }
    let after = character.position(&physics);
    let abs_after = origin.absolute(after);
    let expected_after = sampler.mesh_height(abs_after.x as f32, abs_after.z as f32, 256.0, 65);
    assert!(
        (after.y - expected_after).abs() < 0.5,
        "character feet y={} expected terrain {expected_after} after rebase",
        after.y
    );

    // Rebase far away (50+ km absolute), stream a new chunk set and confirm bodies follow the local origin.
    let far_abs = origin.origin() + DVec3::new(30000.0, 0.0, -18000.0);
    let shift2 = origin.maybe_rebase(far_abs).expect("far jump must rebase");
    physics.translate_all(-shift2);
    let focus_local = origin.to_local_dvec(far_abs);
    assert!(focus_local.length() < 200.0);
    let update2 = map.update(origin.absolute_vec3(focus_local));
    assert_eq!(update2.unloaded.len(), 25);
    assert_eq!(update2.loaded.len(), 25);
    chunk_physics.apply_update(&update2, &map, |x, z| map.height_at(x, z), origin.offset(), &mut physics);
    physics.step(dt, 1);

    assert!(!chunk_physics.is_chunk_loaded(coord));
    assert!(!physics.contains_body(terrain_body), "old terrain body must be removed after streaming");
    assert_eq!(chunk_physics.chunk_count(), map.loaded_count());
    // One character body plus one terrain body per chunk plus the static object colliders.
    assert_eq!(physics.body_count(), 25 + chunk_physics.static_collider_count() + 1);

    let new_coord = empty_loaded_chunk(&map);
    let new_abs_x = (new_coord.x as f32 + 0.5) * chunk_size;
    let new_abs_z = (new_coord.z as f32 + 0.5) * chunk_size;
    let new_local = origin.to_local(Vec3::new(new_abs_x, 0.0, new_abs_z));
    let new_terrain = chunk_physics.terrain_body(new_coord).expect("new terrain body");
    let new_hit = physics
        .raycast(
            Vec3::new(new_local.x, 250.0, new_local.z),
            Vec3::NEG_Y,
            600.0,
            Some(PhysicsLayer::Static.mask()),
        )
        .expect("terrain raycast at far local chunk");
    assert_eq!(new_hit.body_id, new_terrain);
    let new_expected = sampler.mesh_height(new_abs_x, new_abs_z, 256.0, 65);
    assert!((new_hit.position.y - new_expected).abs() < 0.1, "far hit y={} expected {new_expected}", new_hit.position.y);
    assert!((new_hit.position.x - new_local.x).abs() < 0.01);
}
