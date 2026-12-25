//! Checks for the completed physics core: layers, sensors, substeps, crouch and ragdolls.

use freeroam::physics::character::{CharacterConfig, CharacterController, CharacterInput, CharacterState};
use freeroam::physics::world::{PhysicsConfig, PhysicsLayer, PhysicsWorld, Shape};
use glam::{Quat, Vec3};

fn flat_world(size: f32) -> PhysicsWorld {
    let mut world = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
    let res = 17u32;
    let heights = vec![0.0f32; (res * res) as usize];
    world.add_heightfield(&heights, res, res, size, 1.0);
    world
}

fn character_on_flat_ground() -> (PhysicsWorld, CharacterController) {
    let mut world = flat_world(400.0);
    let mut character = CharacterController::new(
        &mut world,
        CharacterConfig::default(),
        Vec3::new(0.0, 0.3, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    let dt = 1.0 / 60.0;
    let idle = CharacterInput::default();
    for _ in 0..90 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    (world, character)
}

#[test]
fn collision_layers_filter_queries_and_sensors_do_not_block_bodies() {
    let mut world = flat_world(200.0);

    // A water-volume sensor above the ground. Dynamic bodies must fall through it.
    let water = world.create_static_body(
        Shape::r#box(Vec3::new(5.0, 0.5, 5.0)),
        Vec3::new(0.0, 2.0, 0.0),
        Quat::IDENTITY,
        PhysicsLayer::Water,
    );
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
    let ball_pos = world.get_body_transform(ball).unwrap().0;
    assert!(
        ball_pos.y > 0.35 && ball_pos.y < 0.9,
        "ball should fall through the water sensor and rest on the ground, y={}",
        ball_pos.y
    );

    // A kinematic character-layer marker and the static ground are hit selectively by layer mask.
    let marker = world.create_kinematic_body(
        Shape::r#box(Vec3::new(1.0, 0.2, 1.0)),
        Vec3::new(20.0, 3.0, 20.0),
        Quat::IDENTITY,
        PhysicsLayer::Character,
    );
    world.step(1.0 / 60.0, 1);
    let char_hit = world
        .raycast(Vec3::new(20.0, 10.0, 20.0), Vec3::NEG_Y, 30.0, Some(PhysicsLayer::Character.mask()))
        .expect("character-layer ray should hit the marker");
    assert_eq!(char_hit.body_id, marker);
    let static_hit = world
        .raycast(Vec3::new(20.0, 10.0, 20.0), Vec3::NEG_Y, 30.0, Some(PhysicsLayer::Static.mask()))
        .expect("static-layer ray should hit the ground");
    assert!(static_hit.position.y < 0.5, "static ray should skip the marker, got y={}", static_hit.position.y);
    let water_hit = world
        .raycast(Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y, 30.0, Some(PhysicsLayer::Water.mask()))
        .expect("water-layer ray should hit the sensor");
    assert_eq!(water_hit.body_id, water);

    // Shape queries also respect the layer mask and exclusion.
    let probe = Shape::sphere(0.4);
    assert!(world.shape_intersects(&probe, Vec3::new(20.0, 3.0, 20.0), Quat::IDENTITY, None, Some(PhysicsLayer::Character.mask())));
    assert!(!world.shape_intersects(&probe, Vec3::new(20.0, 3.0, 20.0), Quat::IDENTITY, None, Some(PhysicsLayer::Static.mask())));
    assert!(!world.shape_intersects(&probe, Vec3::new(20.0, 3.0, 20.0), Quat::IDENTITY, Some(marker), Some(PhysicsLayer::Character.mask())));
}

#[test]
fn physics_step_splits_into_substeps() {
    let run = |steps: u32| {
        let mut world = PhysicsWorld::new(PhysicsConfig::default()).unwrap();
        let ball = world.create_dynamic_body(
            Shape::sphere(0.5),
            Vec3::new(0.0, 100.0, 0.0),
            Quat::IDENTITY,
            PhysicsLayer::Dynamic,
            10.0,
        );
        for _ in 0..60 {
            world.step(1.0 / 60.0, steps);
        }
        world.get_body_transform(ball).unwrap().0.y
    };
    let single = run(1);
    let subdivided = run(4);
    assert!((100.0 - single - 4.9).abs() < 0.1, "1 s free fall should drop about 4.9 m, dropped {}", 100.0 - single);
    assert!(
        (single - subdivided).abs() < 0.02,
        "substeps should match the same total time: single {single}, subdivided {subdivided}"
    );
}

#[test]
fn character_crouch_changes_height_and_checks_headroom() {
    let mut world = flat_world(400.0);
    let dt = 1.0 / 60.0;
    // Low ceiling: bottom at y = 1.25, so a 1.8 m capsule cannot stand under it.
    world.create_static_body(
        Shape::r#box(Vec3::new(3.0, 0.2, 3.0)),
        Vec3::new(0.0, 1.45, 0.0),
        Quat::IDENTITY,
        PhysicsLayer::Static,
    );
    let mut character = CharacterController::new(&mut world, CharacterConfig::default(), Vec3::new(6.0, 0.3, 0.0), Quat::IDENTITY).unwrap();
    let idle = CharacterInput::default();
    let crouch = CharacterInput { crouch: true, ..Default::default() };
    for _ in 0..90 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    assert!((character.height() - 1.8).abs() < 0.01, "standing height {}", character.height());

    // Crouch at the open spawn: the capsule shrinks and the feet stay on the ground.
    let feet_before = character.position(&world);
    for _ in 0..15 {
        character.update(&mut world, dt, crouch);
        world.step(dt, 1);
    }
    assert!(character.is_crouched());
    assert!((character.height() - 1.0).abs() < 0.01, "crouch height {}", character.height());
    let feet_crouched = character.position(&world);
    assert!((feet_crouched.y - feet_before.y).abs() < 0.1, "feet moved during crouch: {} -> {}", feet_before.y, feet_crouched.y);
    assert!((feet_crouched - feet_before).length() < 0.15);

    // Move under the low ceiling while crouched, then ask to stand: the ceiling blocks it.
    character.set_position(&mut world, Vec3::new(0.0, 0.3, 0.0));
    for _ in 0..30 {
        character.update(&mut world, dt, crouch);
        world.step(dt, 1);
    }
    assert!(character.is_crouched() && (character.height() - 1.0).abs() < 0.01);
    for _ in 0..30 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    assert!(character.is_crouched(), "ceiling should keep the character crouched");
    assert!((character.height() - 1.0).abs() < 0.01, "height under ceiling {}", character.height());
    assert_eq!(character.state(), CharacterState::Crouching);

    // Move back into the open and release crouch: the capsule stands up again.
    character.set_position(&mut world, Vec3::new(6.0, 0.3, 0.0));
    for _ in 0..30 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    assert!(!character.is_crouched(), "character should stand in open space");
    assert!((character.height() - 1.8).abs() < 0.01, "standing height after release {}", character.height());
}

#[test]
fn character_ragdoll_creates_jointed_parts_and_cleans_up() {
    let mut world = flat_world(400.0);
    let dt = 1.0 / 60.0;
    let mut character = CharacterController::new(&mut world, CharacterConfig::default(), Vec3::new(0.0, 0.3, 0.0), Quat::IDENTITY).unwrap();
    let idle = CharacterInput::default();
    for _ in 0..90 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    let base_bodies = world.body_count();
    let base_joints = world.joint_count();

    character.enable_ragdoll(&mut world);
    assert!(character.is_ragdoll());
    assert_eq!(character.state(), CharacterState::Ragdoll);
    assert_eq!(world.body_count(), base_bodies + 6, "ragdoll should add six bodies");
    assert!(world.joint_count() >= base_joints + 5, "ragdoll should link parts with joints");
    assert_eq!(character.ragdoll().unwrap().part_names().len(), 6);

    let root_before = character.ragdoll().unwrap().root_position(&world).unwrap();
    character.apply_impulse(&mut world, Vec3::new(700.0, 0.0, 0.0));
    for _ in 0..60 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    let ragdoll = character.ragdoll().unwrap();
    let root_after = ragdoll.root_position(&world).unwrap();
    assert!((root_after - root_before).length() > 0.4, "impulse should move the ragdoll torso, moved {:.3} m", (root_after - root_before).length());
    let parts = ragdoll.part_bodies();
    let head_pos = world.get_body_transform(parts[0]).unwrap().0;
    let torso_pos = world.get_body_transform(parts[1]).unwrap().0;
    assert!(head_pos.distance(torso_pos) < 0.9, "head should stay linked to the torso, gap {:.3} m", head_pos.distance(torso_pos));

    character.disable_ragdoll(&mut world);
    assert!(!character.is_ragdoll());
    assert_eq!(world.body_count(), base_bodies, "ragdoll bodies should be removed");
    assert_eq!(world.joint_count(), base_joints, "ragdoll joints should be removed");
    for _ in 0..120 {
        character.update(&mut world, dt, idle);
        world.step(dt, 1);
    }
    assert!(character.is_on_ground(), "character should settle back on the ground");
    assert!(character.position(&world).y.abs() < 0.3, "character feet y={}", character.position(&world).y);
}

#[test]
fn character_wades_slowly_and_swims_at_the_surface() {
    let dt = 1.0 / 60.0;
    let walk = |water_depth: f32, water_surface_y: f32| CharacterInput {
        move_direction: Vec3::new(0.0, 0.0, 1.0),
        water_depth,
        water_surface_y,
        ..Default::default()
    };

    // Dry walking speed reference.
    let (mut world, mut character) = character_on_flat_ground();
    let dry_start = character.position(&world);
    for _ in 0..120 {
        character.update(&mut world, dt, walk(0.0, 0.0));
        world.step(dt, 1);
    }
    let dry_moved = (character.position(&world) - dry_start).length();
    assert_eq!(character.state(), CharacterState::Running);
    assert!(dry_moved > 8.0, "dry walk should move fast, got {dry_moved:.2} m");

    // Wading keeps the feet on the ground and slows movement.
    let (mut world, mut character) = character_on_flat_ground();
    let wade_start = character.position(&world);
    for _ in 0..120 {
        character.update(&mut world, dt, walk(0.9, 0.9));
        world.step(dt, 1);
    }
    let wade_pos = character.position(&world);
    let wade_moved = (wade_pos - wade_start).length();
    assert_eq!(character.state(), CharacterState::Wading);
    assert!(character.is_wading() && !character.is_swimming());
    assert!(character.is_on_ground(), "wading should stay grounded");
    assert!((wade_pos.y - wade_start.y).abs() < 0.15, "wading feet moved vertically: {} -> {}", wade_start.y, wade_pos.y);
    assert!(wade_moved > 2.0, "wading should still move, got {wade_moved:.2} m");
    assert!(wade_moved < dry_moved * 0.85, "wading {wade_moved:.2} m should be slower than dry walking {dry_moved:.2} m");

    // Deep water lifts the character off the sea floor and floats it near the surface.
    let (mut world, mut character) = character_on_flat_ground();
    let swim_start = character.position(&world);
    let surface_y = 2.5;
    for _ in 0..180 {
        character.update(&mut world, dt, walk(2.5, surface_y));
        world.step(dt, 1);
    }
    let swim_pos = character.position(&world);
    let expected_feet = surface_y - CharacterConfig::default().swim_float_depth;
    assert_eq!(character.state(), CharacterState::Swimming);
    assert!(character.is_swimming() && !character.is_wading());
    assert!((swim_pos.y - expected_feet).abs() < 0.15, "swimmer feet should float near {expected_feet:.2} m, got {:.2} m", swim_pos.y);
    assert!(!character.is_on_ground(), "swimmer should leave the sea floor, y={:.2}", swim_pos.y);
    let swim_moved = Vec3::new(swim_pos.x - swim_start.x, 0.0, swim_pos.z - swim_start.z).length();
    assert!(swim_moved > 2.5, "swimming should move forward, got {swim_moved:.2} m");

    // Leaving deep water ends swimming and lets the character settle on the ground again.
    let dry_idle = CharacterInput::default();
    for _ in 0..120 {
        character.update(&mut world, dt, dry_idle);
        world.step(dt, 1);
    }
    assert!(!character.is_swimming());
    assert!(character.is_on_ground(), "character should land after leaving water");
    assert!(character.position(&world).y.abs() < 0.25, "character feet y={:.2}", character.position(&world).y);
}

#[test]
fn character_dives_below_the_surface_and_surfaces_again() {
    let dt = 1.0 / 60.0;
    let surface_y = 5.0;
    let depth = 5.0;
    let float_swim = |dive: bool, rise: bool| CharacterInput {
        crouch: dive,
        rise,
        water_depth: depth,
        water_surface_y: surface_y,
        ..Default::default()
    };

    let (mut world, mut character) = character_on_flat_ground();
    let float_feet = surface_y - CharacterConfig::default().swim_float_depth;
    for _ in 0..180 {
        character.update(&mut world, dt, float_swim(false, false));
        world.step(dt, 1);
    }
    assert_eq!(character.state(), CharacterState::Swimming);
    assert!((character.position(&world).y - float_feet).abs() < 0.15, "float feet y={:.2}", character.position(&world).y);
    assert!(character.swim_dive() < 0.05);

    // Hold dive: the swimmer sinks below the float line and stays in Swimming.
    for _ in 0..90 {
        character.update(&mut world, dt, float_swim(true, false));
        world.step(dt, 1);
    }
    let deep_y = character.position(&world).y;
    let deep_dive = character.swim_dive();
    assert!(character.state() == CharacterState::Swimming, "diving keeps the Swimming state");
    assert!(deep_dive > 2.5, "holding dive should go below the surface, dive depth {:.2} m", deep_dive);
    assert!(deep_y < float_feet - 2.5, "feet should sink from {:.2} to below {:.2}, got {:.2}", float_feet, float_feet - 2.5, deep_y);
    assert!(!character.is_on_ground(), "swimmer should be off the sea floor while diving, y={:.2}", deep_y);

    // Release: neutral buoyancy holds the depth instead of snapping back up.
    for _ in 0..45 {
        character.update(&mut world, dt, float_swim(false, false));
        world.step(dt, 1);
    }
    let hold_y = character.position(&world).y;
    assert!((hold_y - deep_y).abs() < 0.35, "diver should hold depth after release: {:.2} -> {:.2}", deep_y, hold_y);

    // Hold rise: the swimmer comes back up to the surface float line.
    for _ in 0..120 {
        character.update(&mut world, dt, float_swim(false, true));
        world.step(dt, 1);
    }
    let up_y = character.position(&world).y;
    assert_eq!(character.state(), CharacterState::Swimming);
    assert!(character.swim_dive() < 0.05, "rising should reach the float line, dive {:.2} m", character.swim_dive());
    assert!((up_y - float_feet).abs() < 0.2, "feet should return to the float line {:.2}, got {:.2}", float_feet, up_y);
}

#[test]
fn swimmer_bobs_with_the_wave_surface() {
    let dt = 1.0 / 60.0;
    let (mut world, mut character) = character_on_flat_ground();
    let base_surface = 5.0;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    // A slow swell: the surface rises and falls by +/- 0.35 m every 5.2 s.
    for i in 0..600 {
        let t = i as f32 * dt;
        let surface_y = base_surface + 0.35 * (t * 1.2).sin();
        let input = CharacterInput {
            water_depth: 5.0,
            water_surface_y: surface_y,
            ..Default::default()
        };
        character.update(&mut world, dt, input);
        world.step(dt, 1);
        if i > 180 {
            let y = character.position(&world).y;
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    assert_eq!(character.state(), CharacterState::Swimming);
    assert!(max_y - min_y > 0.15, "the floating swimmer should bob with the surface, range {:.2} m", max_y - min_y);
    assert!(max_y - min_y < 0.8, "bobbing should follow the 0.7 m wave, range {:.2} m", max_y - min_y);
}

#[test]
fn swimmer_climbs_out_onto_a_shore_target() {
    let dt = 1.0 / 60.0;
    let (mut world, mut character) = character_on_flat_ground();
    let float = CharacterInput {
        water_depth: 5.0,
        water_surface_y: 5.0,
        ..Default::default()
    };
    for _ in 0..180 {
        character.update(&mut world, dt, float);
        world.step(dt, 1);
    }
    assert_eq!(character.state(), CharacterState::Swimming);

    // The app supplies a reachable ledge point: the swimmer moves onto it in one step.
    let target = Vec3::new(2.0, 1.55, 0.0);
    let climb = CharacterInput { climb_out: Some(target), ..float };
    character.update(&mut world, dt, climb);
    world.step(dt, 1);
    let pos = character.position(&world);
    assert!((pos.x - target.x).abs() < 0.05 && (pos.z - target.z).abs() < 0.05, "should move onto the shore point, got {pos}");
    assert!((pos.y - target.y).abs() < 0.15, "feet should reach the ledge {:.2}, got {:.2}", target.y, pos.y);

    // On dry ground the swimmer stops swimming and lands on the terrain.
    let mut dry = CharacterInput::default();
    dry.move_direction = Vec3::new(0.0, 0.0, 1.0);
    for _ in 0..150 {
        character.update(&mut world, dt, dry);
        world.step(dt, 1);
    }
    assert!(!character.is_swimming(), "the climber should be out of the water");
    assert!(character.is_on_ground(), "the climber should land on the ground");
    assert!(character.position(&world).y.abs() < 0.3, "climber feet y={:.2}", character.position(&world).y);
}
