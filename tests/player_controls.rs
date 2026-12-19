//! Player control checks: forward, backward, strafe, sprint, crouch, jump and camera look.

use freeroam::gameplay::player::{Player, PlayerInput};
use freeroam::graphics::camera::Vec2;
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
