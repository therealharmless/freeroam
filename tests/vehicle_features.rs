//! Checks for vehicle reverse, braking, tire slip and manual gear shifting.

use freeroam::physics::vehicle::{VehicleConfig, VehicleInput, VehiclePhysics};
use freeroam::physics::world::{PhysicsConfig, PhysicsLayer, PhysicsWorld, Shape};
use glam::{Quat, Vec3};

fn flat_world(size: f32) -> PhysicsWorld {
    let mut world = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let res = 17u32;
    let heights = vec![0.0f32; (res * res) as usize];
    world.add_heightfield(&heights, res, res, size, 1.0);
    world
}

#[test]
fn vehicle_reverses_and_brakes() {
    let mut world = flat_world(800.0);
    let cfg = VehicleConfig::default();
    let mut vehicle = VehiclePhysics::new(&mut world, cfg, Vec3::new(0.0, 0.65, 0.0), Quat::IDENTITY).unwrap();
    let dt = 1.0 / 60.0;
    let idle = VehicleInput::default();
    for _ in 0..90 {
        vehicle.update(&mut world, dt, idle);
        world.step(dt, 1);
    }

    // Hold brake at a standstill: auto gearbox engages reverse and drives backward.
    let reverse = VehicleInput { brake: 1.0, ..Default::default() };
    let start = vehicle.get_state(&world).position;
    for _ in 0..150 {
        vehicle.update(&mut world, dt, reverse);
        world.step(dt, 1);
    }
    let state = vehicle.get_state(&world);
    let forward = state.rotation * Vec3::Z;
    let moved = (state.position - start).dot(forward);
    assert_eq!(state.current_gear, -1, "holding brake at a standstill should select reverse");
    assert!(moved < -2.0, "vehicle should reverse, moved {:.2} m", moved);
    assert!(state.speed_kmh < -5.0, "reverse speed should be negative, got {:.1} km/h", state.speed_kmh);

    // Fresh car in a fresh world: accelerate, then brake for 1 second and check the speed drops sharply.
    let mut world = flat_world(800.0);
    let mut vehicle = VehiclePhysics::new(&mut world, VehicleConfig::default(), Vec3::new(0.0, 0.65, 0.0), Quat::IDENTITY).unwrap();
    for _ in 0..90 {
        vehicle.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    let drive = VehicleInput { throttle: 1.0, ..Default::default() };
    for _ in 0..180 {
        vehicle.update(&mut world, dt, drive);
        world.step(dt, 1);
    }
    let fast = vehicle.get_state(&world);
    assert!(fast.speed_kmh > 20.0, "vehicle should accelerate before braking, speed {:.1} km/h", fast.speed_kmh);
    assert!(fast.wheel_slip_ratios.iter().all(|s| s.is_finite()));
    assert!(fast.wheel_slip_angles.iter().all(|a| a.is_finite()));
    assert!(fast.wheel_slip_ratios[2] > 0.0 || fast.wheel_slip_ratios[3] > 0.0, "driven rear wheels should show positive slip under power");
    let brake = VehicleInput { brake: 1.0, ..Default::default() };
    for _ in 0..60 {
        vehicle.update(&mut world, dt, brake);
        world.step(dt, 1);
    }
    let slowed = vehicle.get_state(&world);
    assert!(
        slowed.speed_kmh < fast.speed_kmh - 15.0,
        "braking should cut speed clearly: {:.1} -> {:.1} km/h",
        fast.speed_kmh,
        slowed.speed_kmh
    );
}

#[test]
fn vehicle_manual_gearbox_shifts_on_request() {
    let mut world = flat_world(800.0);
    let mut vehicle = VehiclePhysics::new(&mut world, VehicleConfig::default(), Vec3::new(0.0, 0.65, 0.0), Quat::IDENTITY).unwrap();
    // A static obstacle on a non-solid layer must not block the car.
    world.create_static_body(
        Shape::r#box(Vec3::new(2.0, 1.0, 1.0)),
        Vec3::new(0.0, 1.0, 10.0),
        Quat::IDENTITY,
        PhysicsLayer::Trigger,
    );
    let dt = 1.0 / 60.0;
    let idle = VehicleInput::default();
    for _ in 0..90 {
        vehicle.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    vehicle.set_auto_gearbox(false);
    assert!(!vehicle.auto_gearbox_enabled());
    let drive = VehicleInput { throttle: 1.0, ..Default::default() };
    for _ in 0..60 {
        vehicle.update(&mut world, dt, drive);
        world.step(dt, 1);
    }
    assert_eq!(vehicle.get_state(&world).current_gear, 1);
    let up = VehicleInput { throttle: 1.0, gear_up: true, ..Default::default() };
    vehicle.update(&mut world, dt, up);
    world.step(dt, 1);
    assert_eq!(vehicle.get_state(&world).current_gear, 2, "gear_up should shift to second");
    // Holding the button must not shift repeatedly; release and press again.
    for _ in 0..30 {
        vehicle.update(&mut world, dt, up);
        world.step(dt, 1);
    }
    assert_eq!(vehicle.get_state(&world).current_gear, 2, "held gear_up should shift only once");
    let down = VehicleInput { throttle: 1.0, gear_down: true, ..Default::default() };
    vehicle.update(&mut world, dt, down);
    world.step(dt, 1);
    assert_eq!(vehicle.get_state(&world).current_gear, 1, "gear_down should shift back to first");
    // Keep driving through the trigger volume at z = 10; it must not block the car.
    for _ in 0..150 {
        vehicle.update(&mut world, dt, drive);
        world.step(dt, 1);
    }
    let forward = vehicle.get_state(&world).rotation * Vec3::Z;
    let travelled = vehicle.get_state(&world).position.dot(forward);
    assert!(travelled > 12.0, "trigger volume should not block the car, travelled {travelled:.2} m");
}
