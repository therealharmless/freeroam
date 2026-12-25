//! Player control checks: forward, backward, strafe, sprint, crouch, jump, camera look and car entry.

use freeroam::gameplay::player::{swim_shore_probe, Player, PlayerInput};
use freeroam::graphics::camera::Vec2;
use freeroam::physics::character::{CharacterConfig, CharacterState};
use freeroam::physics::world::{PhysicsConfig, PhysicsWorld};
use glam::{Quat, Vec3};

const DT: f32 = 1.0 / 60.0;

fn flat_world() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let res = 17u32;
    let heights = vec![0.0f32; (res * res) as usize];
    world.add_heightfield(&heights, res, res, 400.0, 1.0);
    world
}

fn spawn() -> (PhysicsWorld, Player) {
    let mut world = flat_world();
    let player = Player::new(&mut world, Vec3::new(0.0, 0.3, 0.0)).unwrap();
    let (mut world, mut player) = (world, player);
    let idle = PlayerInput::default();
    for _ in 0..90 {
        player.update(&mut world, DT, &idle);
        world.step(DT, 1);
    }
    (world, player)
}

/// Run the player for `seconds` with `input` and return the horizontal displacement.
fn run(world: &mut PhysicsWorld, player: &mut Player, input: &PlayerInput, seconds: f32) -> Vec3 {
    let start = player.position();
    for _ in 0..(seconds / DT) as usize {
        player.update(world, DT, input);
        world.step(DT, 1);
    }
    let end = player.position();
    Vec3::new(end.x - start.x, 0.0, end.z - start.z)
}

#[test]
fn walk_directions_follow_camera_yaw() {
    let input = |x: f32, z: f32| PlayerInput { move_direction: Vec3::new(x, 0.0, z), ..Default::default() };

    // At yaw 0 the camera looks along -Z, so forward (W) moves toward -Z
    let (mut world, mut player) = spawn();
    let d = run(&mut world, &mut player, &input(0.0, 1.0), 2.0);
    assert!(d.z < -4.0 && d.x.abs() < 0.2, "W should move along -Z, got {d}");

    // Backward (S) moves the other way
    let (mut world, mut player) = spawn();
    let d = run(&mut world, &mut player, &input(0.0, -1.0), 2.0);
    assert!(d.z > 4.0 && d.x.abs() < 0.2, "S should move along +Z, got {d}");

    // Strafe right (D) and left (A)
    let (mut world, mut player) = spawn();
    let d = run(&mut world, &mut player, &input(1.0, 0.0), 2.0);
    assert!(d.x > 4.0 && d.z.abs() < 0.2, "D should move along +X, got {d}");

    let (mut world, mut player) = spawn();
    let d = run(&mut world, &mut player, &input(-1.0, 0.0), 2.0);
    assert!(d.x < -4.0 && d.z.abs() < 0.2, "A should move along -X, got {d}");
}

#[test]
fn sprint_is_faster_and_crouch_is_slower() {
    let walk = PlayerInput { move_direction: Vec3::new(0.0, 0.0, 1.0), ..Default::default() };
    let sprint = PlayerInput { sprint: true, ..walk.clone() };
    let crouch = PlayerInput { crouch: true, ..walk.clone() };

    let (mut world, mut player) = spawn();
    let d_walk = run(&mut world, &mut player, &walk, 2.0).length();

    let (mut world, mut player) = spawn();
    let d_sprint = run(&mut world, &mut player, &sprint, 2.0).length();
    assert_eq!(player.character_state(), freeroam::physics::character::CharacterState::Sprinting);

    let (mut world, mut player) = spawn();
    let d_crouch = run(&mut world, &mut player, &crouch, 2.0).length();
    assert_eq!(player.character_state(), freeroam::physics::character::CharacterState::CrouchWalking);

    assert!(d_sprint > d_walk * 1.4, "sprint {d_sprint:.1} m should be clearly faster than walk {d_walk:.1} m");
    assert!(d_crouch < d_walk * 0.75, "crouch {d_crouch:.1} m should be clearly slower than walk {d_walk:.1} m");
    assert!(d_crouch > 1.0, "crouch should still move, got {d_crouch:.2} m");
}

#[test]
fn jump_leaves_the_ground_and_lands() {
    let (mut world, mut player) = spawn();
    let jump = PlayerInput { jump: true, ..Default::default() };
    let idle = PlayerInput::default();
    let start = player.position();
    let mut peak = start.y;
    let mut airborne = false;
    player.update(&mut world, DT, &jump);
    world.step(DT, 1);
    for _ in 0..90 {
        player.update(&mut world, DT, &idle);
        world.step(DT, 1);
        let p = player.position();
        peak = peak.max(p.y);
        if !player.is_on_ground() {
            airborne = true;
        }
    }
    assert!(airborne, "jump should leave the ground");
    assert!(peak > start.y + 0.6, "jump peak {peak:.2} should be at least 0.6 m above {:.2}", start.y);
    assert!(player.is_on_ground() && (player.position().y - start.y).abs() < 0.1, "player should land again");
}

#[test]
fn cannot_jump_while_crouching() {
    let (mut world, mut player) = spawn();
    let crouch_jump = PlayerInput { jump: true, crouch: true, ..Default::default() };
    let crouch = PlayerInput { crouch: true, ..Default::default() };
    let start = player.position();
    for i in 0..60 {
        // Keep jump held for the first frames, then hold crouch only
        let input = if i < 2 { &crouch_jump } else { &crouch };
        player.update(&mut world, DT, input);
        world.step(DT, 1);
        assert!(player.is_on_ground(), "crouched player must not leave the ground");
    }
    let p = player.position();
    assert!((p.y - start.y).abs() < 0.1, "crouch-jump should not lift the player: start {:.2} end {:.2}", start.y, p.y);
    assert_eq!(player.character_state(), freeroam::physics::character::CharacterState::Crouching);
}

#[test]
fn enter_car_drive_and_exit() {
    let (mut world, mut player) = spawn();
    let car_pos = Vec3::new(3.0, 0.7, 0.0);
    player.spawn_vehicle(&mut world, car_pos, Quat::IDENTITY).unwrap();

    let idle = PlayerInput::default();
    for _ in 0..90 {
        player.update(&mut world, DT, &idle);
        world.step(DT, 1);
    }
    // The car settles on its suspension near the spawn height
    let car = player.vehicle_state(&world).unwrap();
    assert!(car.is_grounded && car.position.y > 0.4 && car.position.y < 0.9, "parked car should rest on its wheels, y={}", car.position.y);

    // Too far away: F does nothing
    player.teleport(&mut world, Vec3::new(-20.0, 0.3, 0.0));
    let enter = PlayerInput { enter_vehicle: true, ..Default::default() };
    player.update(&mut world, DT, &enter);
    world.step(DT, 1);
    assert!(!player.is_in_vehicle(), "cannot enter the car from far away");

    // Walk up next to the car, then press F
    player.teleport(&mut world, Vec3::new(1.5, 0.3, 0.0));
    for _ in 0..30 {
        player.update(&mut world, DT, &idle);
        world.step(DT, 1);
    }
    player.update(&mut world, DT, &enter);
    world.step(DT, 1);
    assert!(player.is_in_vehicle(), "F next to the car should enter it");

    // Drive forward: the car moves along +Z
    let start = player.vehicle_state(&world).unwrap().position;
    let drive = PlayerInput { move_direction: Vec3::new(0.0, 0.0, 1.0), ..Default::default() };
    for _ in 0..150 {
        player.update(&mut world, DT, &drive);
        world.step(DT, 1);
    }
    let driven = player.vehicle_state(&world).unwrap();
    assert!(driven.position.z - start.z > 4.0, "car should drive forward, moved {:.2} m", driven.position.z - start.z);
    // The player position is copied before the physics step, so it trails by at most one frame of motion
    assert!(player.position().distance(driven.position) < 0.6, "player follows the car while driving, gap {:.2} m", player.position().distance(driven.position));

    // Press F again to leave the car next to it
    let car_before = driven.position;
    player.update(&mut world, DT, &enter);
    world.step(DT, 1);
    assert!(!player.is_in_vehicle(), "F while driving should exit the car");
    let feet = player.position();
    let horizontal = Vec3::new(feet.x - car_before.x, 0.0, feet.z - car_before.z).length();
    assert!(horizontal > 1.5 && horizontal < 4.0, "player should step out beside the car, distance {horizontal:.2} m");
    for _ in 0..60 {
        player.update(&mut world, DT, &idle);
        world.step(DT, 1);
    }
    assert!(player.is_on_ground(), "player should be back on foot on the ground");
    assert!(player.vehicle_state(&world).is_some(), "the car stays in the world after exit");
}

#[test]
fn camera_look_rotates_yaw_and_pitch_with_limits() {
    let (_world, mut player) = spawn();
    let cam = player.camera_mut();
    let yaw0 = cam.rotation.x;
    let pitch0 = cam.rotation.y;
    // Same signs as App: mouse right (dx > 0) turns right, mouse down (dy > 0) looks down
    cam.rotate(-100.0 * 0.0022, 0.0);
    assert!(cam.rotation.x < yaw0, "mouse right should lower yaw");
    cam.rotate(0.0, -100.0 * 0.0022);
    assert!(cam.rotation.y < pitch0, "mouse down should lower pitch");
    // Pitch stays inside the clamp
    cam.rotate(0.0, -100000.0);
    assert!(cam.rotation.y > -std::f32::consts::FRAC_PI_2, "pitch should stay above -90 degrees");
    cam.rotate(0.0, 100000.0);
    assert!(cam.rotation.y < std::f32::consts::FRAC_PI_2, "pitch should stay below 90 degrees");
    // Mouse deltas are a Vec2 field in PlayerInput
    let input = PlayerInput { mouse_delta: Vec2::new(1.0, 0.0), ..Default::default() };
    assert_eq!(input.mouse_delta.x, 1.0);
    // Character rotation is identity on flat ground
    assert!((player.rotation() - Quat::IDENTITY).length() < 1e-3);
}

#[test]
fn water_depth_drives_wading_and_swimming() {
    let (mut world, mut player) = spawn();
    let wade = PlayerInput {
        move_direction: Vec3::new(0.0, 0.0, 1.0),
        water_depth: 0.9,
        water_surface_y: 0.9,
        ..Default::default()
    };
    for _ in 0..60 {
        player.update(&mut world, DT, &wade);
        world.step(DT, 1);
    }
    assert_eq!(player.character_state(), CharacterState::Wading);
    let wade_pos = player.position();
    assert!(wade_pos.y.abs() < 0.2, "wading feet should stay on the ground, y={:.2}", wade_pos.y);

    let surface_y = 3.0;
    let swim = PlayerInput {
        move_direction: Vec3::new(0.0, 0.0, 1.0),
        water_depth: 3.0,
        water_surface_y: surface_y,
        ..Default::default()
    };
    for _ in 0..180 {
        player.update(&mut world, DT, &swim);
        world.step(DT, 1);
    }
    assert_eq!(player.character_state(), CharacterState::Swimming);
    let swim_pos = player.position();
    let expected_feet = surface_y - CharacterConfig::default().swim_float_depth;
    assert!((swim_pos.y - expected_feet).abs() < 0.15, "swimming feet should float near {expected_feet:.2} m, got {:.2} m", swim_pos.y);

    // C/Ctrl dives below the surface and Space swims back up.
    let dive = PlayerInput { crouch: true, ..swim.clone() };
    for _ in 0..90 {
        player.update(&mut world, DT, &dive);
        world.step(DT, 1);
    }
    assert_eq!(player.character_state(), CharacterState::Swimming);
    assert!(player.dive_depth() > 1.5, "holding crouch should dive, depth {:.2} m", player.dive_depth());
    let rise = PlayerInput { rise: true, ..swim.clone() };
    for _ in 0..120 {
        player.update(&mut world, DT, &rise);
        world.step(DT, 1);
    }
    assert!(player.dive_depth() < 0.05, "holding rise should surface, depth {:.2} m", player.dive_depth());
    assert!((player.position().y - expected_feet).abs() < 0.2, "feet should return to the surface float line, y={:.2}", player.position().y);
}

#[test]
fn breath_drains_underwater_refills_at_the_surface_and_runs_out() {
    let (mut world, mut player) = spawn();
    let surface_y = 5.0;
    let swim = PlayerInput {
        water_depth: 5.0,
        water_surface_y: surface_y,
        ..Default::default()
    };
    for _ in 0..180 {
        player.update(&mut world, DT, &swim);
        world.step(DT, 1);
    }
    assert_eq!(player.character_state(), CharacterState::Swimming);
    assert!(!player.is_head_underwater(), "the head stays above water at the surface");
    assert!(player.breath_fraction() > 0.99, "air is full at the surface");

    // Dive with C/Ctrl: once the head goes under, air drains and the depth display grows.
    let dive = PlayerInput { crouch: true, ..swim.clone() };
    for _ in 0..240 {
        player.update(&mut world, DT, &dive);
        world.step(DT, 1);
    }
    assert!(player.is_head_underwater(), "the head should be under water while diving");
    assert!(player.depth_below_surface() > 2.0, "depth display should show the dive, got {:.2} m", player.depth_below_surface());
    let air_after_dive = player.breath_fraction();
    assert!(air_after_dive < 0.95, "air should drain under water, left {air_after_dive:.2}");

    // Stay under water: air runs out and the player takes damage.
    for _ in 0..2100 {
        player.update(&mut world, DT, &dive);
        world.step(DT, 1);
    }
    assert_eq!(player.breath_fraction(), 0.0, "air should run out after a long dive");
    assert!(player.health() < 99.0, "running out of air should hurt, health {:.1}", player.health());

    // Surface with Space: air refills and the head leaves the water.
    let rise = PlayerInput { rise: true, ..swim.clone() };
    for _ in 0..180 {
        player.update(&mut world, DT, &rise);
        world.step(DT, 1);
    }
    assert!(!player.is_head_underwater(), "the head should be above water again");
    assert!(player.breath_fraction() > 0.95, "air should refill at the surface, got {:.2}", player.breath_fraction());
    assert!(player.dive_depth() < 0.05, "the swimmer should be back at the surface");
}

#[test]
fn swimmer_probe_finds_reachable_shore_ahead() {
    let feet = Vec3::new(0.0, -1.15, 0.0);
    let forward = Vec3::new(0.0, 0.0, 1.0);
    // Camera yaw 0 looks along -Z: pressing W probes 0.8 m toward -Z.
    // Deep water behind, then a steep bank 0.8 m above the water.
    let bank = |_x: f32, z: f32| {
        let ground = if z > -0.4 { -8.0 } else if z > -2.0 { 0.8 } else { 2.5 };
        (0.0, ground)
    };
    let target = swim_shore_probe(feet, forward, 0.0, 0.8, 1.3, 1.5, bank)
        .expect("a steep bank 0.8 m above the water is reachable");
    assert!(target.x.abs() < 1e-4 && (target.z + 0.8).abs() < 1e-4, "probe should land 0.8 m ahead along -Z, got {target}");
    assert!((target.y - 0.85).abs() < 1e-4, "feet should rest on the bank, got y={:.2}", target.y);

    // A ledge higher than the climb height is not reachable.
    let high_bank = |_x: f32, z: f32| (0.0, if z > -0.4 { -8.0 } else { 2.5 });
    assert!(swim_shore_probe(feet, forward, 0.0, 0.8, 1.3, 1.5, high_bank).is_none());
    // Deep water ahead is not a shore.
    let deep = |_x: f32, _z: f32| (0.0, -10.0);
    assert!(swim_shore_probe(feet, forward, 0.0, 0.8, 1.3, 1.5, deep).is_none());
    // No movement input means no climb.
    assert!(swim_shore_probe(feet, Vec3::ZERO, 0.0, 0.8, 1.3, 1.5, bank).is_none());

    // A shallow submerged shelf (0.8 m deep) is reachable too.
    let shelf = |_x: f32, z: f32| (0.0, if z > -0.4 { -8.0 } else { -0.8 });
    let target = swim_shore_probe(feet, forward, 0.0, 0.8, 1.3, 1.5, shelf).expect("a wadeable shelf is reachable");
    assert!((target.y - (-0.75)).abs() < 1e-4, "feet should stand on the shelf, got y={:.2}", target.y);

    // Turning the camera turns the probe: yaw 90 degrees makes W probe along -X.
    let left_bank = |x: f32, _z: f32| (0.0, if x < -0.4 { 0.4 } else { -8.0 });
    let target = swim_shore_probe(feet, forward, std::f32::consts::FRAC_PI_2, 0.8, 1.3, 1.5, left_bank)
        .expect("bank to the left is reachable");
    assert!(target.x < -0.7, "yaw 90 should probe along -X, got {target}");
}

