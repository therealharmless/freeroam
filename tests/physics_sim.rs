//! Integration checks for the Rapier3D physics world, character controller and vehicle.

use freeroam::graphics::terrain::HeightmapSampler;
use freeroam::physics::world::{PhysicsConfig, PhysicsLayer, PhysicsWorld, Shape};
use freeroam::physics::character::{CharacterConfig, CharacterController, CharacterInput};
use freeroam::physics::vehicle::{VehicleConfig, VehicleInput, VehiclePhysics};
use glam::{Quat, Vec3};

fn flat_world(size: f32) -> PhysicsWorld {
    let mut world = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let res = 17u32;
    let heights = vec![0.0f32; (res * res) as usize];
    world.add_heightfield(&heights, res, res, size, 1.0);
    world
}

fn terrain_world() -> (PhysicsWorld, HeightmapSampler) {
    let sampler = HeightmapSampler::new(256.0, 250.0);
    let res = 129u32;
    let size = 1024.0f32;
    let mut heights = vec![0.0f32; (res * res) as usize];
    for x in 0..res {
        for z in 0..res {
            let wx = (x as f32 / (res - 1) as f32 - 0.5) * size;
            let wz = (z as f32 / (res - 1) as f32 - 0.5) * size;
            heights[(z * res + x) as usize] = sampler.sample(wx, wz);
        }
    }
    let mut world = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    world.add_heightfield(&heights, res, res, size, 1.0);
    (world, sampler)
}

#[test]
fn heightfield_matches_terrain_sampler() {
    let (mut world, sampler) = terrain_world();
    // One step builds the broad phase used by scene queries
    world.step(1.0 / 60.0, 1);
    for (x, z) in [(22.6f32, 133.9f32), (20.0, 140.0), (15.0, 135.0), (-30.0, 60.0)] {
        let expected = sampler.sample(x, z);
        let hit = world
            .raycast(Vec3::new(x, 250.0, z), Vec3::NEG_Y, 600.0, None)
            .expect("raycast should hit the terrain heightfield");
        assert!((hit.position.y - expected).abs() < 2.0, "at ({x},{z}) hit y={} expected {expected}", hit.position.y);
        assert!(hit.normal.y > 0.5, "normal should point up, got {:?}", hit.normal);
    }
}

#[test]
fn dynamic_ball_falls_and_rests_on_ground() {
    let mut world = flat_world(200.0);
    let ball = world.create_dynamic_body(
        Shape::sphere(0.5),
        Vec3::new(0.0, 5.0, 0.0),
        Quat::IDENTITY,
        PhysicsLayer::Dynamic,
        10.0,
    );
    for _ in 0..300 {
        world.step(1.0 / 60.0, 1);
    }
    let (pos, _) = world.get_body_transform(ball).unwrap();
    assert!(pos.y > 0.35 && pos.y < 0.8, "ball should rest near y=0.5, got {}", pos.y);
    assert!(world.get_linear_velocity(ball).unwrap().length() < 0.2);
}

#[test]
fn character_stands_walks_and_jumps() {
    let mut world = flat_world(400.0);
    let cfg = CharacterConfig::default();
    let mut character = CharacterController::new(&mut world, cfg, Vec3::new(0.0, 0.3, 0.0), Quat::IDENTITY).unwrap();
    let dt = 1.0 / 60.0;

    // Fall and land
    let idle = CharacterInput::default();
    for _ in 0..120 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    assert!(character.is_on_ground(), "character should be on the ground");
    let landed = character.position(&world);
    assert!(landed.y.abs() < 0.25, "feet should be near ground height, got {}", landed.y);

    // Walk forward (-Z at yaw 0)
    let walk = CharacterInput { move_direction: Vec3::new(0.0, 0.0, 1.0), camera_yaw: 0.0, ..Default::default() };
    for _ in 0..120 {
        character.update(&mut world, dt, walk);
        world.step(dt, 1);
    }
    let walked = character.position(&world);
    let moved = (walked - landed).length();
    assert!(moved > 3.0, "character should walk more than 3 m in 2 s, moved {moved}");
    assert!(character.is_on_ground(), "character should stay grounded while walking");

    // Jump
    let jump = CharacterInput { jump: true, camera_yaw: 0.0, ..Default::default() };
    let mut peak = walked.y;
    for i in 0..40 {
        let input = if i < 3 { jump } else { jump };
        character.update(&mut world, dt, input);
        world.step(dt, 1);
        peak = peak.max(character.position(&world).y);
    }
    assert!(peak > walked.y + 0.5, "jump should lift the feet by at least 0.5 m, peak {peak} start {}", walked.y);
}

#[test]
fn character_stays_still_on_walkable_slope() {
    let angle = 35.0_f32.to_radians();
    let mut world = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    world.create_static_body(
        Shape::r#box(Vec3::new(50.0, 1.0, 50.0)),
        Vec3::ZERO,
        Quat::from_rotation_z(angle),
        PhysicsLayer::Static,
    );
    let mut character = CharacterController::new(
        &mut world,
        CharacterConfig::default(),
        Vec3::new(0.0, 1.0, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    let dt = 1.0 / 60.0;
    let idle = CharacterInput::default();

    // Fall onto the slope and settle
    for _ in 0..120 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    assert!(character.is_on_ground(), "character should stand on the slope");
    let before = character.position(&world);

    // Stay idle for 5 seconds: a walkable slope must not make the character slide
    for _ in 0..300 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    let after = character.position(&world);
    let drift = Vec3::new(after.x - before.x, 0.0, after.z - before.z).length();
    assert!(
        drift < 0.005,
        "character should stay still on a {:.0} degree slope, drifted {:.3} m",
        angle.to_degrees(),
        drift
    );
    assert!(character.is_on_ground(), "character should stay grounded on the slope");
}

#[test]
fn character_slides_down_slope_steeper_than_climb_limit() {
    let config = CharacterConfig::default();
    let angle = 60.0_f32.to_radians();
    assert!(angle > config.max_slope_angle, "test slope must be steeper than the climb limit");

    // Tilt the top face through the origin so the character lands on the slope and +X is downhill
    let rotation = Quat::from_rotation_z(-angle);
    let normal = rotation * Vec3::Y;
    let thickness = 1.0_f32;
    let mut world = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    world.create_static_body(
        Shape::r#box(Vec3::new(50.0, thickness, 50.0)),
        -normal * thickness,
        rotation,
        PhysicsLayer::Static,
    );
    let mut character = CharacterController::new(
        &mut world,
        config,
        Vec3::new(0.0, 1.0, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    let dt = 1.0 / 60.0;
    let idle = CharacterInput::default();

    // Fall onto the steep slope and let the character start sliding
    for _ in 0..30 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    let before = character.position(&world);

    // Stay idle for 3 seconds: the character must keep sliding down, not stick
    for _ in 0..180 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    let after = character.position(&world);
    let downhill = after.x - before.x;
    let drop = before.y - after.y;
    assert!(
        downhill > 0.5,
        "character should slide downhill on a {:.0} degree slope, moved {:.3} m",
        angle.to_degrees(),
        downhill
    );
    assert!(drop > 0.5, "character should move down the steep slope, dropped {:.3} m", drop);
}

#[test]
fn vehicle_accelerates_on_flat_ground() {
    let mut world = flat_world(600.0);
    let cfg = VehicleConfig::default();
    let mut vehicle = VehiclePhysics::new(&mut world, cfg, Vec3::new(0.0, 0.65, 0.0), Quat::IDENTITY).unwrap();
    let dt = 1.0 / 60.0;

    // Settle on the suspension
    let idle = VehicleInput::default();
    for _ in 0..90 {
        vehicle.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    let settled = vehicle.get_state(&world);
    assert!(settled.is_grounded, "vehicle wheels should touch the ground");
    assert!(settled.position.y > 0.3 && settled.position.y < 1.0, "chassis height {}", settled.position.y);

    // Accelerate forward
    let drive = VehicleInput { throttle: 1.0, ..Default::default() };
    for _ in 0..180 {
        vehicle.update(&mut world, dt, drive);
        world.step(dt, 1);
    }
    let state = vehicle.get_state(&world);
    let forward = state.rotation * Vec3::Z;
    let travelled = state.position.dot(forward);
    assert!(travelled > 5.0, "vehicle should drive more than 5 m in 3 s, went {travelled}, speed {} km/h", state.speed_kmh);
    assert!(state.position.y > 0.2 && state.position.y < 1.5, "vehicle should stay on the ground, y={}", state.position.y);
}
