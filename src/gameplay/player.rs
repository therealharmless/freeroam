//! Player controller and gameplay

use crate::physics::character::{CharacterController, CharacterConfig, CharacterInput, CharacterState};
use crate::physics::vehicle::{VehiclePhysics, VehicleInput, VehicleConfig};
use crate::physics::world::PhysicsWorld;
use crate::graphics::camera::{Camera, CameraController, CameraInput};
use glam::{Vec3, Quat};
use anyhow::Result;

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
}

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
        } else {
            self.update_on_foot(physics_world, dt, input);
        }

        // Update camera
        self.update_camera(physics_world, dt, input);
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
        };

        self.character.update(physics_world, dt, character_input);

        // Update position from physics
        self.position = self.character.position(physics_world);
        self.rotation = self.character.rotation(physics_world);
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
        // Raycast to find nearby vehicle
        let forward = self.camera.forward();
        let origin = self.camera.position;

        if let Some(_result) = physics_world.raycast(origin, forward, 3.0, None) {
            // Check if it's a vehicle body
            // In a real implementation, we'd check the body's user data
            // For now, just create a new vehicle
            let vehicle_config = VehicleConfig::default();
            if let Ok(vehicle) = VehiclePhysics::new(
                physics_world,
                vehicle_config,
                self.position + Vec3::Y * 1.0,
                self.rotation,
            ) {
                self.current_vehicle = Some(vehicle);
                self.is_in_vehicle = true;
                self.vehicle_entry_cooldown = 1.0;

                // Disable character physics
                self.character.enable_ragdoll(physics_world);
            }
        }
    }

    fn exit_vehicle(&mut self, physics_world: &mut PhysicsWorld) {
        if let Some(vehicle) = self.current_vehicle.take() {
            let vehicle_state = vehicle.get_state(physics_world);

            // Remove vehicle from physics
            physics_world.remove_body(vehicle.vehicle_id());

            // Re-enable character at vehicle position
            self.character.set_position(physics_world, vehicle_state.position + Vec3::Y * 1.0);
            self.character.disable_ragdoll(physics_world);

            self.is_in_vehicle = false;
            self.vehicle_exit_cooldown = 1.0;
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

    /// Get rotation
    pub fn rotation(&self) -> Quat {
        self.rotation
    }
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
    pub right_mouse_down: bool,
    pub fire: bool,
    pub aim: bool,
    pub reload: bool,
    pub weapon_switch: Option<usize>,
}