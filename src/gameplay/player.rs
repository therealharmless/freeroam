//! Player controller and gameplay

use crate::physics::character::{CharacterController, CharacterConfig, CharacterInput, CharacterState};
use crate::physics::vehicle::{VehiclePhysics, VehicleInput, VehicleConfig, VehicleState};
use crate::physics::world::PhysicsWorld;
use crate::graphics::camera::{Camera, CameraController, CameraInput};
use glam::{Vec3, Quat};
use anyhow::Result;
use tracing::info;

/// Player controller managing on-foot and vehicle states
#[allow(dead_code)]
pub struct Player {
    // Character controller (on-foot)
    character: CharacterController,
    character_config: CharacterConfig,

    // Current vehicle (if any)
    current_vehicle: Option<VehiclePhysics>,

    // Camera
    camera: Camera,
    camera_controller: CameraController,

    // State
    is_in_vehicle: bool,
    vehicle_entry_cooldown: f32,
    vehicle_exit_cooldown: f32,

    // Health/Damage
    health: f32,
    max_health: f32,
    armor: f32,
    max_armor: f32,

    // Inventory
    weapons: Vec<WeaponSlot>,
    current_weapon: usize,

    // Money/Score
    money: i64,
    score: i64,

    // Position (for when not in physics)
    position: Vec3,
    rotation: Quat,

    // How far the swimmer is below the surface float line, in meters (0 above or on land)
    dive_depth: f32,

    // Air supply: remaining seconds of breath and whether the head is under water
    breath: f32,
    head_underwater: bool,
}

/// Maximum time the player can hold their breath under water, in seconds.
const MAX_BREATH: f32 = 30.0;
/// How fast air refills at the surface or on land, in seconds of breath per second.
const BREATH_REFILL_RATE: f32 = 18.0;
/// Damage per second once the air runs out under water.
const DROWN_DAMAGE_PER_SECOND: f32 = 10.0;

#[derive(Debug, Clone)]
pub struct WeaponSlot {
    pub weapon_type: WeaponType,
    pub ammo: i32,
    pub max_ammo: i32,
    pub ammo_in_reserve: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeaponType {
    None,
    Pistol,
    SMG,
    AssaultRifle,
    Shotgun,
    SniperRifle,
    RPG,
    Grenade,
    Melee,
}

impl Player {
    pub fn new(physics_world: &mut PhysicsWorld, position: Vec3) -> Result<Self> {
        let character_config = CharacterConfig::default();
        let character = CharacterController::new(physics_world, character_config.clone(), position, Quat::IDENTITY)?;

        let camera = Camera::new(
            position + Vec3::Y * 1.7,
            position + Vec3::Z * -10.0,
            16.0 / 9.0,
        );

        let mut camera_controller = CameraController::default();
        camera_controller.rotation_speed = 0.0022;

        Ok(Self {
            character,
            character_config,
            current_vehicle: None,
            camera,
            camera_controller,
            is_in_vehicle: false,
            vehicle_entry_cooldown: 0.0,
            vehicle_exit_cooldown: 0.0,
            health: 100.0,
            max_health: 100.0,
            armor: 0.0,
            max_armor: 100.0,
            weapons: vec![
                WeaponSlot {
                    weapon_type: WeaponType::Pistol,
                    ammo: 17,
                    max_ammo: 17,
                    ammo_in_reserve: 150,
                },
            ],
            current_weapon: 0,
            money: 0,
            score: 0,
            position,
            rotation: Quat::IDENTITY,
            dive_depth: 0.0,
            breath: MAX_BREATH,
            head_underwater: false,
        })
    }

    /// Update player
    pub fn update(
        &mut self,
        physics_world: &mut PhysicsWorld,
        dt: f32,
        input: &PlayerInput,
    ) {
        // Update cooldowns
        if self.vehicle_entry_cooldown > 0.0 {
            self.vehicle_entry_cooldown -= dt;
        }
        if self.vehicle_exit_cooldown > 0.0 {
            self.vehicle_exit_cooldown -= dt;
        }

        // Handle vehicle entry/exit
        if input.enter_vehicle && self.vehicle_entry_cooldown <= 0.0 {
            if self.is_in_vehicle {
                self.exit_vehicle(physics_world);
            } else {
                self.try_enter_vehicle(physics_world);
            }
        }

        if self.is_in_vehicle {
            self.update_in_vehicle(physics_world, dt, input);
            self.head_underwater = false;
            self.breath = (self.breath + BREATH_REFILL_RATE * dt).min(MAX_BREATH);
        } else {
            self.update_on_foot(physics_world, dt, input);
            // A parked car still needs gravity, suspension and brakes
            if let Some(vehicle) = &mut self.current_vehicle {
                vehicle.update(physics_world, dt, VehicleInput::default());
            }
        }

        // Update camera
        self.update_camera(physics_world, dt, input);
    }

    /// Spawn the player's car at `position` (chassis center) with `rotation`.
    pub fn spawn_vehicle(&mut self, physics_world: &mut PhysicsWorld, position: Vec3, rotation: Quat) -> Result<()> {
        let vehicle = VehiclePhysics::new(physics_world, VehicleConfig::default(), position, rotation)?;
        info!("Spawned vehicle at {:?}", position);
        self.current_vehicle = Some(vehicle);
        Ok(())
    }

    /// State of the car in the world, for rendering the car marker
    pub fn vehicle_state(&self, physics_world: &PhysicsWorld) -> Option<VehicleState> {
        self.current_vehicle.as_ref().map(|v| v.get_state(physics_world))
    }

    /// Shift the cached local player and camera positions after a floating-origin rebase.
    /// `shift` is the origin change (new origin minus old origin); local positions move by `-shift`.
    pub fn shift_local(&mut self, shift: Vec3) {
        self.position -= shift;
        self.camera.position -= shift;
        self.camera_controller.orbit_target -= shift;
    }

    /// Move the character to `position` (feet), e.g. a spawn or respawn point
    pub fn teleport(&mut self, physics_world: &mut PhysicsWorld, position: Vec3) {
        self.character.set_position(physics_world, position);
        self.position = position;
    }

    fn update_on_foot(&mut self, physics_world: &mut PhysicsWorld, dt: f32, input: &PlayerInput) {
        // Convert player input to character input
        let character_input = CharacterInput {
            move_direction: input.move_direction,
            jump: input.jump,
            crouch: input.crouch,
            sprint: input.sprint,
            interact: input.interact,
            camera_yaw: self.camera.rotation.x,
            water_depth: input.water_depth,
            water_surface_y: input.water_surface_y,
            rise: input.rise,
            climb_out: input.climb_out,
        };

        self.character.update(physics_world, dt, character_input);

        // Update position from physics
        self.position = self.character.position(physics_world);
        self.rotation = self.character.rotation(physics_world);

        // Depth below the surface float line, shown on the swim display.
        self.dive_depth = if self.character.is_swimming() {
            let freeboard = (self.character_config.height - self.character_config.swim_float_depth).max(0.1);
            let float_depth = (self.character.height() - freeboard).max(0.0);
            (input.water_surface_y - float_depth - self.position.y).max(0.0)
        } else {
            0.0
        };

        // Air drains while the head is below the water surface and refills in the air.
        let head_y = self.position.y + self.character.height() * 0.96;
        self.head_underwater = self.character.is_swimming()
            && input.water_depth > 0.0
            && head_y < input.water_surface_y;
        if self.head_underwater {
            self.breath = (self.breath - dt).max(0.0);
            if self.breath <= 0.0 {
                self.take_damage(DROWN_DAMAGE_PER_SECOND * dt);
            }
        } else {
            self.breath = (self.breath + BREATH_REFILL_RATE * dt).min(MAX_BREATH);
        }
    }

    fn update_in_vehicle(&mut self, physics_world: &mut PhysicsWorld, dt: f32, input: &PlayerInput) {
        if let Some(vehicle) = &mut self.current_vehicle {
            let vehicle_input = VehicleInput {
                throttle: input.move_direction.z.max(0.0),
                brake: input.move_direction.z.min(0.0).abs(),
                handbrake: if input.handbrake { 1.0 } else { 0.0 },
                steer: input.move_direction.x,
                clutch: 0.0,
                gear_up: input.gear_up,
                gear_down: input.gear_down,
            };

            vehicle.update(physics_world, dt, vehicle_input);

            // Update position from vehicle
            let state = vehicle.get_state(physics_world);
            self.position = state.position;
            self.rotation = state.rotation;
        }
    }

    fn try_enter_vehicle(&mut self, physics_world: &mut PhysicsWorld) {
        // Enter the car when the character stands next to it
        let Some(vehicle) = &self.current_vehicle else { return };
        let state = vehicle.get_state(physics_world);
        let delta = state.position - self.position;
        let horizontal = Vec3::new(delta.x, 0.0, delta.z).length();
        if horizontal > 4.5 || delta.y.abs() > 3.5 {
            return;
        }
        self.is_in_vehicle = true;
        self.vehicle_entry_cooldown = 0.5;

        // Disable character physics while driving
        self.character.set_active(physics_world, false);
        info!("Entered vehicle (distance {:.1} m)", horizontal);
    }

    fn exit_vehicle(&mut self, physics_world: &mut PhysicsWorld) {
        if let Some(vehicle) = &self.current_vehicle {
            let vehicle_state = vehicle.get_state(physics_world);

            // Step out on the left side of the car; the car stays in the world
            let left = vehicle_state.rotation * Vec3::new(-2.4, 0.0, 0.0);
            let feet = Vec3::new(
                vehicle_state.position.x + left.x,
                vehicle_state.position.y - 0.4,
                vehicle_state.position.z + left.z,
            );
            self.character.set_position(physics_world, feet);
            self.character.set_active(physics_world, true);
            self.position = feet;

            self.is_in_vehicle = false;
            self.vehicle_exit_cooldown = 0.5;
            info!("Exited vehicle at {:?}", feet);
        }
    }

    fn update_camera(&mut self, physics_world: &mut PhysicsWorld, dt: f32, input: &PlayerInput) {
        let camera_input = CameraInput {
            forward: false,
            backward: false,
            left: false,
            right: false,
            up: false,
            down: false,
            sprint: false,
            mouse_delta: input.mouse_delta,
            scroll_delta: input.scroll_delta,
            right_mouse_down: input.right_mouse_down,
        };

        // Mouse look (yaw / pitch) from the camera controller
        let _ = physics_world;
        self.camera_controller.update(&mut self.camera, dt, &camera_input);

        // Third-person follow camera: sit behind the pivot on the view ray
        let (pivot, distance) = if self.is_in_vehicle {
            (self.position + Vec3::Y * 1.5, 7.0)
        } else {
            (self.position + Vec3::Y * 1.5, 5.0)
        };
        let forward = Quat::from_euler(glam::EulerRot::YXZ, self.camera.rotation.x, self.camera.rotation.y, 0.0) * Vec3::NEG_Z;
        self.camera.position = pivot - forward * distance;
        self.camera.look_at(pivot);
    }

    /// Take damage
    pub fn take_damage(&mut self, amount: f32) {
        let damage = amount.max(0.0);
        if self.armor > 0.0 {
            let armor_damage = damage.min(self.armor);
            self.armor -= armor_damage;
            let remaining = damage - armor_damage;
            self.health -= remaining;
        } else {
            self.health -= damage;
        }
        self.health = self.health.clamp(0.0, self.max_health);
        self.armor = self.armor.clamp(0.0, self.max_armor);
    }

    /// Heal
    pub fn heal(&mut self, amount: f32) {
        self.health = (self.health + amount).min(self.max_health);
    }

    /// Add armor
    pub fn add_armor(&mut self, amount: f32) {
        self.armor = (self.armor + amount).min(self.max_armor);
    }

    /// Add weapon
    pub fn give_weapon(&mut self, weapon_type: WeaponType, ammo: i32) {
        // Check if already have
        for slot in &mut self.weapons {
            if slot.weapon_type == weapon_type {
                slot.ammo_in_reserve = (slot.ammo_in_reserve + ammo).min(slot.max_ammo * 5);
                return;
            }
        }

        // Add new weapon
        self.weapons.push(WeaponSlot {
            weapon_type,
            ammo: ammo.min(30),
            max_ammo: 30,
            ammo_in_reserve: ammo,
        });
    }

    /// Switch weapon
    pub fn switch_weapon(&mut self, index: usize) {
        if index < self.weapons.len() {
            self.current_weapon = index;
        }
    }

    /// Get current weapon
    pub fn current_weapon(&self) -> Option<&WeaponSlot> {
        self.weapons.get(self.current_weapon)
    }

    /// Get current weapon mut
    pub fn current_weapon_mut(&mut self) -> Option<&mut WeaponSlot> {
        self.weapons.get_mut(self.current_weapon)
    }

    /// Fire weapon
    pub fn fire_weapon(&mut self) -> bool {
        if let Some(weapon) = self.current_weapon_mut() {
            if weapon.ammo > 0 {
                weapon.ammo -= 1;
                return true;
            }
        }
        false
    }

    /// Reload weapon
    pub fn reload_weapon(&mut self) {
        if let Some(weapon) = self.current_weapon_mut() {
            let needed = weapon.max_ammo - weapon.ammo;
            let available = weapon.ammo_in_reserve.min(needed);
            weapon.ammo += available;
            weapon.ammo_in_reserve -= available;
        }
    }

    /// Add money
    pub fn add_money(&mut self, amount: i64) {
        self.money += amount;
    }

    /// Get camera
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Get camera mut
    pub fn camera_mut(&mut self) -> &mut Camera {
        &mut self.camera
    }

    /// Check if in vehicle
    pub fn is_in_vehicle(&self) -> bool {
        self.is_in_vehicle
    }

    /// Get character state
    pub fn character_state(&self) -> CharacterState {
        self.character.state()
    }

    /// True when the character stands on the ground
    pub fn is_on_ground(&self) -> bool {
        self.character.is_on_ground()
    }

    /// Get health
    pub fn health(&self) -> f32 {
        self.health
    }

    /// Get armor
    pub fn armor(&self) -> f32 {
        self.armor
    }

    /// Get money
    pub fn money(&self) -> i64 {
        self.money
    }

    /// Get position
    pub fn position(&self) -> Vec3 {
        self.position
    }

    /// How far the swimmer is below the surface float line in meters (0 above water or on land).
    pub fn dive_depth(&self) -> f32 {
        self.dive_depth
    }

    /// Depth below the water surface shown on the swim display: swim depth while
    /// swimming, water depth at the feet while wading, and 0 on land.
    pub fn depth_below_surface(&self) -> f32 {
        if self.character.is_swimming() {
            self.dive_depth
        } else if self.character.is_wading() {
            self.character.water_depth()
        } else {
            0.0
        }
    }

    /// Remaining air as a fraction of the full breath (0..1).
    pub fn breath_fraction(&self) -> f32 {
        (self.breath / MAX_BREATH).clamp(0.0, 1.0)
    }

    /// True while the player's head is below the water surface.
    pub fn is_head_underwater(&self) -> bool {
        self.head_underwater
    }

    /// True while swimming in deep water (at the surface or below it).
    pub fn is_swimming(&self) -> bool {
        self.character.is_swimming()
    }

    /// True while wading in shallow water.
    pub fn is_wading(&self) -> bool {
        self.character.is_wading()
    }

    /// Shore climb-out limit above the water surface, from the character config.
    pub fn swim_exit_climb_height(&self) -> f32 {
        self.character_config.swim_exit_climb_height
    }

    /// Swim depth threshold where wading starts, from the character config.
    pub fn swim_depth(&self) -> f32 {
        self.character_config.swim_depth
    }

    /// Get rotation
    pub fn rotation(&self) -> Quat {
        self.rotation
    }
}

/// Look for a shore the swimmer can climb onto ahead in the movement direction.
/// `move_direction` is camera-relative (x right, z forward) and `camera_yaw` is the
/// camera yaw. `sample(x, z)` returns `(water_level, ground_height)` at absolute XZ.
/// The probe succeeds when the ground ahead is shallow enough to stand in (water
/// depth below `swim_depth`) and no higher than `max_climb_above_water` above the
/// water surface. Returns the absolute feet position on that shore.
pub fn swim_shore_probe<F>(
    feet_abs: Vec3,
    move_direction: Vec3,
    camera_yaw: f32,
    probe_distance: f32,
    swim_depth: f32,
    max_climb_above_water: f32,
    sample: F,
) -> Option<Vec3>
where
    F: Fn(f32, f32) -> (f32, f32),
{
    if move_direction.length_squared() < 0.01 {
        return None;
    }
    let forward = Quat::from_rotation_y(camera_yaw) * Vec3::NEG_Z;
    let right = Quat::from_rotation_y(camera_yaw) * Vec3::X;
    let dir = (right * move_direction.x + forward * move_direction.z).normalize_or_zero();
    let probe_x = feet_abs.x + dir.x * probe_distance;
    let probe_z = feet_abs.z + dir.z * probe_distance;
    let (water_level, ground) = sample(probe_x, probe_z);
    let depth = (water_level - ground).max(0.0);
    if depth >= swim_depth || ground > water_level + max_climb_above_water {
        return None;
    }
    Some(Vec3::new(probe_x, ground + 0.05, probe_z))
}

/// Player input
#[derive(Debug, Clone, Default)]
pub struct PlayerInput {
    pub move_direction: Vec3,
    pub mouse_delta: crate::graphics::camera::Vec2,
    pub scroll_delta: f32,
    pub jump: bool,
    pub crouch: bool,
    pub sprint: bool,
    pub interact: bool,
    pub enter_vehicle: bool,
    pub handbrake: bool,
    pub gear_up: bool,
    pub gear_down: bool,
    /// Depth of water at the player's feet in meters (0 on dry land).
    pub water_depth: f32,
    /// Local Y of the water surface, used to float while swimming.
    pub water_surface_y: f32,
    /// Hold to swim up toward the surface (Space).
    pub rise: bool,
    /// Reachable shore point (local feet position) to climb onto while swimming.
    pub climb_out: Option<Vec3>,
    pub right_mouse_down: bool,
    pub fire: bool,
    pub aim: bool,
    pub reload: bool,
    pub weapon_switch: Option<usize>,
}