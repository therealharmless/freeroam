//! Character controller physics on top of the Rapier3D kinematic character controller.

use crate::physics::world::{PhysicsWorld, PhysicsLayer, BodyID, Shape, ShapeRef, default_character_controller};
use rapier3d::control::KinematicCharacterController;
use glam::{Vec3, Quat, Mat4, Vec4Swizzles};
use anyhow::Result;
use tracing::info;

/// Character controller configuration
#[derive(Debug, Clone)]
pub struct CharacterConfig {
    pub height: f32,
    pub radius: f32,
    pub mass: f32,
    pub max_slope_angle: f32,
    pub step_height: f32,
    pub jump_height: f32,
    pub gravity: f32,
    pub max_speed: f32,
    pub acceleration: f32,
    pub air_acceleration: f32,
    pub friction: f32,
    pub air_friction: f32,
    pub crouch_height: f32,
    pub crouch_speed_multiplier: f32,
    pub sprint_speed_multiplier: f32,
    pub capsule_half_height: f32,
    /// Water depth where wading starts, in meters.
    pub wade_depth: f32,
    /// Water depth where the character starts swimming, in meters.
    pub swim_depth: f32,
    /// Depth of the feet below the water surface while swimming, in meters.
    pub swim_float_depth: f32,
    /// Speed multiplier at the deepest wading depth.
    pub wade_min_speed_multiplier: f32,
    /// Swimming speed without sprint, in meters per second.
    pub swim_speed: f32,
    /// Swimming speed multiplier while sprinting.
    pub swim_sprint_multiplier: f32,
    /// Downward swimming speed while holding the dive key, in meters per second.
    pub dive_speed: f32,
    /// Upward swimming speed while holding the rise key, in meters per second.
    pub rise_speed: f32,
    /// Highest shore ledge above the water surface a swimmer can climb onto, in meters.
    pub swim_exit_climb_height: f32,
}

impl Default for CharacterConfig {
    fn default() -> Self {
        Self {
            height: 1.8,
            radius: 0.4,
            mass: 80.0,
            max_slope_angle: 45.0_f32.to_radians(),
            step_height: 0.4,
            jump_height: 1.2,
            gravity: -9.81,
            max_speed: 6.0,
            acceleration: 30.0,
            air_acceleration: 10.0,
            friction: 10.0,
            air_friction: 1.0,
            crouch_height: 1.0,
            crouch_speed_multiplier: 0.5,
            sprint_speed_multiplier: 1.8,
            capsule_half_height: 0.5,
            wade_depth: 0.4,
            swim_depth: 1.3,
            swim_float_depth: 1.15,
            wade_min_speed_multiplier: 0.55,
            swim_speed: 2.4,
            swim_sprint_multiplier: 1.35,
            dive_speed: 2.6,
            rise_speed: 3.0,
            swim_exit_climb_height: 1.5,
        }
    }
}

/// Character state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CharacterState {
    Idle,
    Walking,
    Running,
    Sprinting,
    Crouching,
    CrouchWalking,
    Wading,
    Jumping,
    Falling,
    Landing,
    Swimming,
    Climbing,
    Vaulting,
    Ragdoll,
}

/// Character input
#[derive(Debug, Clone, Copy, Default)]
pub struct CharacterInput {
    pub move_direction: Vec3,
    pub jump: bool,
    pub crouch: bool,
    pub sprint: bool,
    pub interact: bool,
    pub camera_yaw: f32,
    /// Depth of water at the character's feet in meters (0 on dry land).
    pub water_depth: f32,
    /// Local Y of the water surface, used to float while swimming.
    pub water_surface_y: f32,
    /// Hold to swim up toward the surface.
    pub rise: bool,
    /// Reachable shore point (local feet position) to climb onto while swimming.
    pub climb_out: Option<Vec3>,
}

/// Character controller
pub struct CharacterController {
    config: CharacterConfig,
    body_id: BodyID,
    shape: ShapeRef,
    controller: KinematicCharacterController,
    normal_nudge_factor: f32,
    horizontal_velocity: Vec3,
    state: CharacterState,
    previous_state: CharacterState,
    on_ground: bool,
    was_on_ground: bool,
    ground_normal: Vec3,
    #[allow(dead_code)]
    ground_velocity: Vec3,
    vertical_velocity: f32,
    jump_cooldown: f32,
    current_height: f32,
    crouched: bool,
    water_depth: f32,
    wading: bool,
    swimming: bool,
    /// Wanted depth of the feet below the surface float line while swimming, in meters.
    swim_dive: f32,
    active: bool,
    ragdoll: Option<Ragdoll>,
}

impl CharacterController {
    /// Create a new character controller. `position` is the feet position.
    pub fn new(
        physics_world: &mut PhysicsWorld,
        config: CharacterConfig,
        position: Vec3,
        _rotation: Quat,
    ) -> Result<Self> {
        info!("Creating character controller at {:?}", position);

        let height = config.height;
        let shape = Self::capsule_shape(&config, height);
        let controller = default_character_controller(config.max_slope_angle, config.step_height);
        let normal_nudge_factor = controller.normal_nudge_factor;
        let center = position + Vec3::Y * (height * 0.5);
        let body_id = physics_world.create_kinematic_body(
            shape.clone(),
            center,
            Quat::IDENTITY,
            PhysicsLayer::Character,
        );

        Ok(Self {
            config,
            body_id,
            shape,
            controller,
            normal_nudge_factor,
            horizontal_velocity: Vec3::ZERO,
            state: CharacterState::Idle,
            previous_state: CharacterState::Idle,
            on_ground: true,
            was_on_ground: true,
            ground_normal: Vec3::Y,
            ground_velocity: Vec3::ZERO,
            vertical_velocity: 0.0,
            jump_cooldown: 0.0,
            current_height: height,
            crouched: false,
            water_depth: 0.0,
            wading: false,
            swimming: false,
            swim_dive: 0.0,
            active: true,
            ragdoll: None,
        })
    }

    /// Capsule shape for a total standing or crouched height.
    fn capsule_shape(config: &CharacterConfig, height: f32) -> ShapeRef {
        let half_height = (height * 0.5 - config.radius).max(0.05);
        Shape::capsule(half_height, config.radius)
    }

    /// Height of the capsule center above the feet.
    fn center_offset(&self) -> f32 {
        self.current_height * 0.5
    }

    /// True when the capsule can grow back to full height without hitting a ceiling.
    fn can_stand(&self, physics_world: &PhysicsWorld) -> bool {
        let feet = self.position(physics_world);
        let shape = Self::capsule_shape(&self.config, self.config.height);
        let rotation = self.rotation(physics_world);
        let center = feet + Vec3::Y * (self.config.height * 0.5 + 0.02);
        !physics_world.shape_intersects(&shape, center, rotation, Some(self.body_id), None)
    }

    /// Resize the capsule while keeping the feet at the same world point.
    fn set_crouched(&mut self, physics_world: &mut PhysicsWorld, crouched: bool) {
        let feet = self.position(physics_world);
        let height = if crouched { self.config.crouch_height } else { self.config.height };
        let shape = Self::capsule_shape(&self.config, height);
        let rotation = self.rotation(physics_world);
        let center = feet + Vec3::Y * (height * 0.5);
        physics_world.set_collider_shape(self.body_id, &shape);
        physics_world.set_body_transform(self.body_id, center, rotation);
        self.shape = shape;
        self.current_height = height;
        self.crouched = crouched;
    }

    /// Update character controller with collide-and-slide movement and gravity.
    pub fn update(&mut self, physics_world: &mut PhysicsWorld, dt: f32, input: CharacterInput) {
        if dt <= 0.0 || !self.active {
            return;
        }
        if self.ragdoll.is_some() {
            self.previous_state = self.state;
            self.state = CharacterState::Ragdoll;
            return;
        }
        self.was_on_ground = self.on_ground;

        // Water depth sets wading and swimming before movement for this tick.
        let feet_y = self.position(physics_world).y;
        self.water_depth = input.water_depth.max(0.0);
        let in_water = self.water_depth > 0.0 && feet_y <= input.water_surface_y + 0.05;
        self.swimming =         in_water && self.water_depth >= self.config.swim_depth;
        self.wading = in_water && self.water_depth >= self.config.wade_depth && !self.swimming;
        if !self.swimming {
            self.swim_dive = 0.0;
        }

        if self.jump_cooldown > 0.0 {
            self.jump_cooldown -= dt;
        }

        // Climb out at a steep shore: pull the swimmer up onto the reachable ledge.
        if self.swimming {
            if let Some(target) = input.climb_out {
                let center = target + Vec3::Y * self.center_offset();
                let rotation = self.rotation(physics_world);
                physics_world.set_body_transform(self.body_id, center, rotation);
                self.horizontal_velocity = Vec3::ZERO;
                self.vertical_velocity = 0.0;
                self.swim_dive = 0.0;
                self.on_ground = true;
                self.update_state(input);
                return;
            }
        }

        // Crouch changes the real capsule size. Stand up only when there is headroom.
        // Swimming ignores crouch and stands back up when there is room.
        if self.swimming {
            if self.crouched && self.can_stand(physics_world) {
                self.set_crouched(physics_world, false);
            }
        } else if input.crouch && !self.crouched {
            self.set_crouched(physics_world, true);
        } else if !input.crouch && self.crouched && self.can_stand(physics_world) {
            self.set_crouched(physics_world, false);
        }

        // Horizontal velocity: accelerate toward the wanted velocity, apply friction when idle
        let target = self.target_velocity(input);
        let accel = if self.swimming {
            self.config.acceleration * 0.6
        } else if self.on_ground {
            self.config.acceleration
        } else {
            self.config.air_acceleration
        };
        let max_change = accel * dt;
        let diff = target - self.horizontal_velocity;
        self.horizontal_velocity += diff.clamp_length_max(max_change);
        if target.length_squared() < 0.01 && (self.on_ground || self.swimming) {
            let drag = if self.swimming { 4.0 } else { self.config.friction };
            let friction = drag * dt;
            let speed = self.horizontal_velocity.length();
            if speed > 0.0 {
                self.horizontal_velocity *= ((speed - friction * speed.max(1.0)) / speed).max(0.0);
            }
        }

        // The controller nudge keeps moving characters unstuck, but while standing still
        // it pushes along the slope normal every frame and causes a slow downhill slide.
        let standing_still = (self.on_ground || self.swimming)
            && (self.swimming || !input.jump)
            && target.length_squared() < 0.01
            && self.horizontal_velocity.length_squared() < 1e-6;
        self.controller.normal_nudge_factor = if standing_still { 0.0 } else { self.normal_nudge_factor };

        // Vertical velocity: buoyancy while swimming, otherwise gravity or jump from the ground.
        if self.swimming {
            // Keep the same freeboard above water when a low ceiling keeps the capsule crouched.
            let freeboard = (self.config.height - self.config.swim_float_depth).max(0.1);
            let float_depth = (self.current_height - freeboard).max(0.0);
            // Dive with crouch (C/Ctrl), rise with Space. With neither held the player
            // stays at the current depth. The feet stay above the sea floor.
            let max_dive = (self.water_depth - float_depth - 0.05).max(0.0);
            if input.crouch && !input.rise {
                self.swim_dive = (self.swim_dive + self.config.dive_speed * dt).min(max_dive);
            } else if input.rise && !input.crouch {
                self.swim_dive = (self.swim_dive - self.config.rise_speed * dt).max(0.0);
            } else {
                self.swim_dive = self.swim_dive.min(max_dive);
            }
            let target_y = input.water_surface_y - float_depth - self.swim_dive;
            let target_vertical = ((target_y - feet_y) * 6.0).clamp(-8.0, 8.0);
            let blend = (12.0 * dt).clamp(0.0, 1.0);
            self.vertical_velocity += (target_vertical - self.vertical_velocity) * blend;
        } else if input.jump && !self.crouched && !input.crouch && self.on_ground && self.jump_cooldown <= 0.0 {
            self.vertical_velocity = (2.0 * -self.config.gravity * self.config.jump_height).sqrt();
            self.on_ground = false;
            self.jump_cooldown = 0.1;
        } else if self.on_ground && self.vertical_velocity <= 0.0 {
            // Small downward push keeps the capsule snapped to slopes
            self.vertical_velocity = -0.5;
        } else {
            self.vertical_velocity += self.config.gravity * dt;
            self.vertical_velocity = self.vertical_velocity.max(-60.0);
        }

        // Move the capsule with collide-and-slide
        let wanted_horizontal = self.horizontal_velocity;
        let desired = (wanted_horizontal + Vec3::Y * self.vertical_velocity) * dt;
        let movement = physics_world.move_character(self.body_id, &self.controller, &self.shape, desired, dt);

        // Keep the wanted horizontal velocity on walkable ground. Projecting movement onto a slope
        // lowers its horizontal part, and feeding that back would slow uphill walking. Only use
        // the actual movement when airborne or when a wall blocks progress.
        self.on_ground = movement.grounded;
        let actual_horizontal = Vec3::new(movement.translation.x, 0.0, movement.translation.z) / dt;
        let moves_along_wanted = actual_horizontal.dot(wanted_horizontal) > 0.0;
        self.horizontal_velocity = if self.on_ground && moves_along_wanted {
            wanted_horizontal
        } else {
            actual_horizontal
        };
        // While swimming, a ground snap to the sea floor is not a ceiling.
        let blocked_above = self.vertical_velocity > 0.0
            && !(self.swimming && movement.grounded)
            && movement.translation.y < desired.y * 0.5;
        if movement.grounded && self.vertical_velocity < 0.0 {
            self.vertical_velocity = 0.0;
            self.ground_normal = Vec3::Y;
        } else if blocked_above {
            // Hit a ceiling
            self.vertical_velocity = 0.0;
        } else {
            self.vertical_velocity = movement.translation.y / dt;
        }

        // Update state
        self.update_state(input);
    }

    /// Wanted horizontal velocity from input and camera yaw
    fn target_velocity(&self, input: CharacterInput) -> Vec3 {
        let target_speed = if self.swimming {
            let mut speed = self.config.swim_speed;
            if input.sprint {
                speed *= self.config.swim_sprint_multiplier;
            }
            speed
        } else {
            let mut speed = self.config.max_speed;
            if self.crouched {
                speed *= self.config.crouch_speed_multiplier;
            } else if input.sprint {
                speed *= self.config.sprint_speed_multiplier;
            }
            if self.wading {
                let span = (self.config.swim_depth - self.config.wade_depth).max(0.01);
                let t = ((self.water_depth - self.config.wade_depth) / span).clamp(0.0, 1.0);
                speed *= 1.0 - (1.0 - self.config.wade_min_speed_multiplier) * t;
            }
            speed
        };

        let forward = Quat::from_rotation_y(input.camera_yaw) * Vec3::NEG_Z;
        let right = Quat::from_rotation_y(input.camera_yaw) * Vec3::X;
        let input_dir = (right * input.move_direction.x + forward * input.move_direction.z).normalize_or_zero();
        input_dir * target_speed
    }

    fn update_state(&mut self, input: CharacterInput) {
        self.previous_state = self.state;

        if self.swimming {
            self.state = CharacterState::Swimming;
        } else if !self.on_ground {
            if self.vertical_velocity > 0.0 {
                self.state = CharacterState::Jumping;
            } else {
                self.state = CharacterState::Falling;
            }
        } else if self.was_on_ground && !self.on_ground {
            self.state = CharacterState::Falling;
        } else if !self.was_on_ground && self.on_ground {
            self.state = CharacterState::Landing;
        } else if self.crouched {
            if input.move_direction.length_squared() > 0.01 {
                self.state = CharacterState::CrouchWalking;
            } else {
                self.state = CharacterState::Crouching;
            }
        } else if self.wading {
            self.state = CharacterState::Wading;
        } else if input.sprint && input.move_direction.length_squared() > 0.01 {
            self.state = CharacterState::Sprinting;
        } else if input.move_direction.length_squared() > 0.01 {
            self.state = CharacterState::Running;
        } else {
            self.state = CharacterState::Idle;
        }
    }

    /// Get character position (feet)
    pub fn position(&self, physics_world: &PhysicsWorld) -> Vec3 {
        physics_world
            .get_body_transform(self.body_id)
            .map(|(p, _)| p - Vec3::Y * self.center_offset())
            .unwrap_or(Vec3::ZERO)
    }

    /// Get character rotation
    pub fn rotation(&self, physics_world: &PhysicsWorld) -> Quat {
        physics_world.get_body_transform(self.body_id).map(|(_, r)| r).unwrap_or(Quat::IDENTITY)
    }

    /// Set character position (teleport). `position` is the feet position.
    pub fn set_position(&mut self, physics_world: &mut PhysicsWorld, position: Vec3) {
        let center = position + Vec3::Y * self.center_offset();
        physics_world.set_body_transform(self.body_id, center, Quat::IDENTITY);
        self.horizontal_velocity = Vec3::ZERO;
        self.vertical_velocity = 0.0;
        self.swim_dive = 0.0;
    }

    /// Enable or disable the character body without changing the state (used while driving).
    pub fn set_active(&mut self, physics_world: &mut PhysicsWorld, active: bool) {
        if self.active == active {
            return;
        }
        self.active = active;
        physics_world.set_body_enabled(self.body_id, active);
        self.horizontal_velocity = Vec3::ZERO;
        self.vertical_velocity = 0.0;
        if active {
            self.on_ground = false;
        } else {
            self.water_depth = 0.0;
            self.wading = false;
            self.swimming = false;
            self.swim_dive = 0.0;
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// True while crouched (also true when a ceiling blocks standing up).
    pub fn is_crouched(&self) -> bool {
        self.crouched
    }

    /// Current capsule height in meters.
    pub fn height(&self) -> f32 {
        self.current_height
    }

    /// True while a ragdoll body set is active.
    pub fn is_ragdoll(&self) -> bool {
        self.ragdoll.is_some()
    }

    /// Access the active ragdoll, if any.
    pub fn ragdoll(&self) -> Option<&Ragdoll> {
        self.ragdoll.as_ref()
    }

    /// Get current state
    pub fn state(&self) -> CharacterState {
        self.state
    }

    /// Check if on ground
    pub fn is_on_ground(&self) -> bool {
        self.on_ground
    }

    /// True while wading in water.
    pub fn is_wading(&self) -> bool {
        self.wading
    }

    /// True while swimming in deep water.
    pub fn is_swimming(&self) -> bool {
        self.swimming
    }

    /// Water depth at the character's feet in meters (0 on dry land).
    pub fn water_depth(&self) -> f32 {
        self.water_depth
    }

    /// Wanted depth of the feet below the surface float line while swimming, in meters.
    pub fn swim_dive(&self) -> f32 {
        self.swim_dive
    }

    /// Get vertical velocity
    pub fn vertical_velocity(&self) -> f32 {
        self.vertical_velocity
    }

    /// Get body ID
    pub fn body_id(&self) -> BodyID {
        self.body_id
    }

    /// Apply external impulse. On foot this changes character velocity; in ragdoll
    /// mode it pushes the ragdoll parts.
    pub fn apply_impulse(&mut self, physics_world: &mut PhysicsWorld, impulse: Vec3) {
        if let Some(ragdoll) = &self.ragdoll {
            let center = self.position(physics_world) + Vec3::Y * 1.0;
            ragdoll.apply_impulse(physics_world, impulse, center);
            return;
        }
        let mass = self.config.mass.max(1.0);
        self.horizontal_velocity += Vec3::new(impulse.x, 0.0, impulse.z) / mass;
        self.vertical_velocity += impulse.y / mass;
        if impulse.y > 0.0 {
            self.on_ground = false;
        }
    }

    /// Start ragdoll mode: spawn jointed dynamic parts and disable the kinematic capsule.
    pub fn enable_ragdoll(&mut self, physics_world: &mut PhysicsWorld) {
        if self.ragdoll.is_some() {
            return;
        }
        let feet = self.position(physics_world);
        let rotation = self.rotation(physics_world);
        match Ragdoll::new(physics_world, self.config.clone(), feet, rotation) {
            Ok(ragdoll) => {
                self.ragdoll = Some(ragdoll);
                physics_world.set_body_enabled(self.body_id, false);
                self.horizontal_velocity = Vec3::ZERO;
                self.vertical_velocity = 0.0;
                self.on_ground = false;
                self.previous_state = self.state;
                self.state = CharacterState::Ragdoll;
            }
            Err(e) => tracing::error!("Failed to create ragdoll: {e}"),
        }
    }

    /// Stop ragdoll mode: remove the ragdoll parts and put the capsule at the torso.
    pub fn disable_ragdoll(&mut self, physics_world: &mut PhysicsWorld) {
        if let Some(ragdoll) = self.ragdoll.take() {
            let torso = ragdoll.root_position(physics_world).unwrap_or_else(|| self.position(physics_world) + Vec3::Y);
            // Put the capsule at the torso's horizontal position and height, then let it settle.
            let feet = torso;
            ragdoll.remove(physics_world);
            self.crouched = false;
            self.current_height = self.config.height;
            self.shape = Self::capsule_shape(&self.config, self.current_height);
            physics_world.set_collider_shape(self.body_id, &self.shape);
            let center = feet + Vec3::Y * (self.current_height * 0.5);
            physics_world.set_body_transform(self.body_id, center, Quat::IDENTITY);
            physics_world.set_body_enabled(self.body_id, true);
            self.horizontal_velocity = Vec3::ZERO;
            self.vertical_velocity = 0.0;
            self.on_ground = false;
        }
        self.state = CharacterState::Idle;
    }
}

/// Jointed ragdoll made of six dynamic body parts.
pub struct Ragdoll {
    body_parts: Vec<RagdollBodyPart>,
    joints: Vec<crate::physics::world::JointID>,
    root_body: BodyID,
    total_mass: f32,
}

#[derive(Debug, Clone)]
struct RagdollBodyPart {
    body_id: BodyID,
    name: String,
    mass: f32,
}

impl Ragdoll {
    pub fn new(physics_world: &mut PhysicsWorld, character_config: CharacterConfig, position: Vec3, rotation: Quat) -> Result<Self> {
        info!("Creating ragdoll at {:?}", position);
        let mass_scale = (character_config.mass / 80.0).max(0.1);
        let torso_center = position + rotation * Vec3::new(0.0, 1.0, 0.0);

        let torso_shape = Shape::capsule(0.30, 0.20);
        let torso_id = physics_world.create_dynamic_body(torso_shape, torso_center, rotation, PhysicsLayer::Ragdoll, 40.0 * mass_scale);
        let head_shape = Shape::sphere(0.15);
        let head_id = physics_world.create_dynamic_body(head_shape, position + rotation * Vec3::new(0.0, 1.65, 0.0), rotation, PhysicsLayer::Ragdoll, 6.0 * mass_scale);
        let arm_shape = Shape::capsule(0.25, 0.08);
        let larm_id = physics_world.create_dynamic_body(arm_shape.clone(), position + rotation * Vec3::new(-0.38, 1.09, 0.0), rotation, PhysicsLayer::Ragdoll, 5.0 * mass_scale);
        let rarm_id = physics_world.create_dynamic_body(arm_shape, position + rotation * Vec3::new(0.38, 1.09, 0.0), rotation, PhysicsLayer::Ragdoll, 5.0 * mass_scale);
        let leg_shape = Shape::capsule(0.35, 0.10);
        let lleg_id = physics_world.create_dynamic_body(leg_shape.clone(), position + rotation * Vec3::new(-0.14, 0.45, 0.0), rotation, PhysicsLayer::Ragdoll, 12.0 * mass_scale);
        let rleg_id = physics_world.create_dynamic_body(leg_shape, position + rotation * Vec3::new(0.14, 0.45, 0.0), rotation, PhysicsLayer::Ragdoll, 12.0 * mass_scale);

        let mut joints = Vec::new();
        let mut link = |body2: BodyID, anchor1: Vec3, anchor2: Vec3| {
            if let Some(joint) = physics_world.create_spherical_joint(torso_id, body2, anchor1, anchor2) {
                joints.push(joint);
            }
        };
        link(head_id, Vec3::new(0.0, 0.50, 0.0), Vec3::new(0.0, -0.15, 0.0));
        link(larm_id, Vec3::new(-0.25, 0.42, 0.0), Vec3::new(0.13, 0.33, 0.0));
        link(rarm_id, Vec3::new(0.25, 0.42, 0.0), Vec3::new(-0.13, 0.33, 0.0));
        link(lleg_id, Vec3::new(-0.14, -0.10, 0.0), Vec3::new(0.0, 0.45, 0.0));
        link(rleg_id, Vec3::new(0.14, -0.10, 0.0), Vec3::new(0.0, 0.45, 0.0));

        let body_parts = vec![
            RagdollBodyPart { body_id: head_id, name: "Head".to_string(), mass: 6.0 * mass_scale },
            RagdollBodyPart { body_id: torso_id, name: "Torso".to_string(), mass: 40.0 * mass_scale },
            RagdollBodyPart { body_id: larm_id, name: "LeftArm".to_string(), mass: 5.0 * mass_scale },
            RagdollBodyPart { body_id: rarm_id, name: "RightArm".to_string(), mass: 5.0 * mass_scale },
            RagdollBodyPart { body_id: lleg_id, name: "LeftLeg".to_string(), mass: 12.0 * mass_scale },
            RagdollBodyPart { body_id: rleg_id, name: "RightLeg".to_string(), mass: 12.0 * mass_scale },
        ];
        let total_mass = body_parts.iter().map(|p| p.mass).sum();

        Ok(Self {
            body_parts,
            joints,
            root_body: torso_id,
            total_mass,
        })
    }

    /// Apply a total impulse spread across the parts by mass.
    pub fn apply_impulse(&self, physics_world: &mut PhysicsWorld, impulse: Vec3, position: Vec3) {
        for part in &self.body_parts {
            let share = impulse * (part.mass / self.total_mass.max(0.01));
            physics_world.apply_impulse(part.body_id, share, position);
        }
    }

    pub fn set_pose(&self, physics_world: &mut PhysicsWorld, pose: &[Mat4]) {
        for (i, part) in self.body_parts.iter().enumerate() {
            if i < pose.len() {
                let transform = pose[i];
                let pos = transform.w_axis.xyz();
                let rot = Quat::from_mat4(&transform);
                physics_world.set_body_transform(part.body_id, pos, rot);
                physics_world.set_linear_velocity(part.body_id, Vec3::ZERO);
                physics_world.set_angular_velocity(part.body_id, Vec3::ZERO);
            }
        }
    }

    pub fn get_pose(&self, physics_world: &PhysicsWorld) -> Vec<Mat4> {
        self.body_parts.iter()
            .map(|part| {
                physics_world.get_body_transform(part.body_id)
                    .map(|(p, r)| Mat4::from_scale_rotation_translation(Vec3::ONE, r, p))
                    .unwrap_or(Mat4::IDENTITY)
            })
            .collect()
    }

    /// World position of the torso.
    pub fn root_position(&self, physics_world: &PhysicsWorld) -> Option<Vec3> {
        physics_world.get_body_transform(self.root_body).map(|(p, _)| p)
    }

    /// Body handles of all ragdoll parts, in order: head, torso, left arm, right arm, left leg, right leg.
    pub fn part_bodies(&self) -> Vec<BodyID> {
        self.body_parts.iter().map(|part| part.body_id).collect()
    }

    pub fn part_names(&self) -> Vec<&str> {
        self.body_parts.iter().map(|part| part.name.as_str()).collect()
    }

    /// Remove the ragdoll's joints and bodies from the physics world.
    pub fn remove(self, physics_world: &mut PhysicsWorld) {
        for joint in self.joints {
            physics_world.remove_joint(joint);
        }
        for part in self.body_parts {
            physics_world.remove_body(part.body_id);
        }
    }
}

/// Character animation controller
pub struct CharacterAnimationController {
    current_animation: Option<String>,
    animation_time: f32,
    playback_speed: f32,
    blend_time: f32,
    blend_timer: f32,
    target_animation: Option<String>,
}

impl CharacterAnimationController {
    pub fn new() -> Self {
        Self {
            current_animation: None,
            animation_time: 0.0,
            playback_speed: 1.0,
            blend_time: 0.2,
            blend_timer: 0.0,
            target_animation: None,
        }
    }

    pub fn update(&mut self, dt: f32, state: CharacterState, move_speed: f32, _is_on_ground: bool) {
        let desired_animation = match state {
            CharacterState::Idle => "idle",
            CharacterState::Walking => "walk",
            CharacterState::Running => "run",
            CharacterState::Sprinting => "sprint",
            CharacterState::Crouching => "crouch_idle",
            CharacterState::CrouchWalking => "crouch_walk",
            CharacterState::Jumping => "jump_start",
            CharacterState::Falling => "fall",
            CharacterState::Landing => "land",
            CharacterState::Wading => "walk",
            CharacterState::Swimming => "swim",
            _ => "idle",
        };

        if self.current_animation.as_deref() != Some(desired_animation) {
            self.target_animation = Some(desired_animation.to_string());
            self.blend_timer = self.blend_time;
        }

        if let Some(target) = &self.target_animation {
            self.blend_timer -= dt;
            if self.blend_timer <= 0.0 {
                self.current_animation = Some(target.clone());
                self.target_animation = None;
                self.animation_time = 0.0;
            }
        }

        if let Some(current) = &self.current_animation {
            self.playback_speed = match current.as_str() {
                "walk" => move_speed / 1.5,
                "run" => move_speed / 5.0,
                "sprint" => move_speed / 8.0,
                "swim" => move_speed / 2.4,
                _ => 1.0,
            }.clamp(0.5, 2.0);

            self.animation_time += dt * self.playback_speed;
        }
    }

    pub fn current_animation(&self) -> Option<&str> {
        self.current_animation.as_deref()
    }

    pub fn animation_time(&self) -> f32 {
        self.animation_time
    }

    pub fn playback_speed(&self) -> f32 {
        self.playback_speed
    }

    pub fn is_blending(&self) -> bool {
        self.target_animation.is_some()
    }

    pub fn blend_progress(&self) -> f32 {
        if self.blend_time > 0.0 {
            1.0 - (self.blend_timer / self.blend_time).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}