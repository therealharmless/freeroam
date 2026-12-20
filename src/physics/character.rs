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
    #[allow(dead_code)]
    crouch_transition: f32,
    target_height: f32,
    current_height: f32,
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
        let _crouch_height = config.crouch_height;
        let shape = Shape::capsule(config.capsule_half_height, config.radius);
        let controller = default_character_controller(config.max_slope_angle, config.step_height);
        let normal_nudge_factor = controller.normal_nudge_factor;
        let center = position + Vec3::Y * Self::center_offset(&config);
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
            crouch_transition: 0.0,
            target_height: height,
            current_height: height,
        })
    }

    /// Height of the capsule center above the feet
    fn center_offset(config: &CharacterConfig) -> f32 {
        config.capsule_half_height + config.radius
    }

    /// Update character controller with collide-and-slide movement and gravity.
    pub fn update(&mut self, physics_world: &mut PhysicsWorld, dt: f32, input: CharacterInput) {
        if dt <= 0.0 {
            return;
        }
        self.was_on_ground = self.on_ground;

        if self.jump_cooldown > 0.0 {
            self.jump_cooldown -= dt;
        }

        self.target_height = if input.crouch { self.config.crouch_height } else { self.config.height };
        let height_diff = self.target_height - self.current_height;
        self.current_height += height_diff * 10.0 * dt;
        self.current_height = self.current_height.clamp(self.config.crouch_height, self.config.height);

        // Horizontal velocity: accelerate toward the wanted velocity, apply friction when idle
        let target = self.target_velocity(input);
        let accel = if self.on_ground { self.config.acceleration } else { self.config.air_acceleration };
        let max_change = accel * dt;
        let diff = target - self.horizontal_velocity;
        self.horizontal_velocity += diff.clamp_length_max(max_change);
        if target.length_squared() < 0.01 && self.on_ground {
            let friction = self.config.friction * dt;
            let speed = self.horizontal_velocity.length();
            if speed > 0.0 {
                self.horizontal_velocity *= ((speed - friction * speed.max(1.0)) / speed).max(0.0);
            }
        }

        // The controller nudge keeps moving characters unstuck, but while standing still
        // it pushes along the slope normal every frame and causes a slow downhill slide.
        let standing_still = self.on_ground
            && !input.jump
            && target.length_squared() < 0.01
            && self.horizontal_velocity.length_squared() < 1e-6;
        self.controller.normal_nudge_factor = if standing_still { 0.0 } else { self.normal_nudge_factor };

        // Vertical velocity: gravity, or jump from the ground. No jumping while crouched.
        if input.jump && !input.crouch && self.on_ground && self.jump_cooldown <= 0.0 {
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
        if movement.grounded && self.vertical_velocity < 0.0 {
            self.vertical_velocity = 0.0;
            self.ground_normal = Vec3::Y;
        } else if self.vertical_velocity > 0.0 && movement.translation.y < desired.y * 0.5 {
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
        let mut target_speed = self.config.max_speed;
        if input.crouch {
            target_speed *= self.config.crouch_speed_multiplier;
        } else if input.sprint && !input.crouch {
            target_speed *= self.config.sprint_speed_multiplier;
        }

        let forward = Quat::from_rotation_y(input.camera_yaw) * Vec3::NEG_Z;
        let right = Quat::from_rotation_y(input.camera_yaw) * Vec3::X;
        let input_dir = (right * input.move_direction.x + forward * input.move_direction.z).normalize_or_zero();
        input_dir * target_speed
    }

    fn update_state(&mut self, input: CharacterInput) {
        self.previous_state = self.state;

        if !self.on_ground {
            if self.vertical_velocity > 0.0 {
                self.state = CharacterState::Jumping;
            } else {
                self.state = CharacterState::Falling;
            }
        } else if self.was_on_ground && !self.on_ground {
            self.state = CharacterState::Falling;
        } else if !self.was_on_ground && self.on_ground {
            self.state = CharacterState::Landing;
        } else if input.crouch {
            if input.move_direction.length_squared() > 0.01 {
                self.state = CharacterState::CrouchWalking;
            } else {
                self.state = CharacterState::Crouching;
            }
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
            .map(|(p, _)| p - Vec3::Y * Self::center_offset(&self.config))
            .unwrap_or(Vec3::ZERO)
    }

    /// Get character rotation
    pub fn rotation(&self, physics_world: &PhysicsWorld) -> Quat {
        physics_world.get_body_transform(self.body_id).map(|(_, r)| r).unwrap_or(Quat::IDENTITY)
    }

    /// Set character position (teleport). `position` is the feet position.
    pub fn set_position(&mut self, physics_world: &mut PhysicsWorld, position: Vec3) {
        let center = position + Vec3::Y * Self::center_offset(&self.config);
        physics_world.set_body_transform(self.body_id, center, Quat::IDENTITY);
        self.horizontal_velocity = Vec3::ZERO;
        self.vertical_velocity = 0.0;
    }

    /// Get current state
    pub fn state(&self) -> CharacterState {
        self.state
    }

    /// Check if on ground
    pub fn is_on_ground(&self) -> bool {
        self.on_ground
    }

    /// Get vertical velocity
    pub fn vertical_velocity(&self) -> f32 {
        self.vertical_velocity
    }

    /// Get body ID
    pub fn body_id(&self) -> BodyID {
        self.body_id
    }

    /// Apply external impulse
    pub fn apply_impulse(&mut self, physics_world: &mut PhysicsWorld, impulse: Vec3) {
        let pos = self.position(physics_world);
        physics_world.apply_impulse(self.body_id, impulse, pos);
    }

    /// Start ragdoll mode
    pub fn enable_ragdoll(&mut self, _physics_world: &mut PhysicsWorld) {
        self.state = CharacterState::Ragdoll;
    }

    /// Stop ragdoll mode
    pub fn disable_ragdoll(&mut self, _physics_world: &mut PhysicsWorld) {
        self.state = CharacterState::Idle;
    }
}

/// Ragdoll system for character physics (stubbed)
#[allow(dead_code)]
pub struct Ragdoll {
    body_parts: Vec<RagdollBodyPart>,
    root_body: BodyID,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct RagdollBodyPart {
    body_id: BodyID,
    name: String,
    local_transform: Mat4,
}

impl Ragdoll {
    pub fn new(physics_world: &mut PhysicsWorld, _character_config: CharacterConfig, position: Vec3, rotation: Quat) -> Result<Self> {
        info!("Creating ragdoll at {:?} (stubbed)", position);
        let mut body_parts = Vec::new();

        // Head
        let head_shape = Shape::sphere(0.15);
        let head_id = physics_world.create_dynamic_body(head_shape, position + Vec3::Y * 1.5, rotation, PhysicsLayer::Ragdoll, 5.0);
        body_parts.push(RagdollBodyPart { body_id: head_id, name: "Head".to_string(), local_transform: Mat4::from_translation(Vec3::Y * 0.3) });

        // Torso
        let torso_shape = Shape::capsule(0.4, 0.2);
        let torso_id = physics_world.create_dynamic_body(torso_shape, position + Vec3::Y * 1.0, rotation, PhysicsLayer::Ragdoll, 40.0);
        body_parts.push(RagdollBodyPart { body_id: torso_id, name: "Torso".to_string(), local_transform: Mat4::IDENTITY });

        // Left arm
        let larm_shape = Shape::capsule(0.3, 0.08);
        let larm_id = physics_world.create_dynamic_body(larm_shape, position + Vec3::new(-0.5, 1.2, 0.0), rotation, PhysicsLayer::Ragdoll, 3.0);
        body_parts.push(RagdollBodyPart { body_id: larm_id, name: "LeftArm".to_string(), local_transform: Mat4::from_translation(Vec3::new(-0.3, 0.3, 0.0)) });

        // Right arm
        let rarm_shape = Shape::capsule(0.3, 0.08);
        let rarm_id = physics_world.create_dynamic_body(rarm_shape, position + Vec3::new(0.5, 1.2, 0.0), rotation, PhysicsLayer::Ragdoll, 3.0);
        body_parts.push(RagdollBodyPart { body_id: rarm_id, name: "RightArm".to_string(), local_transform: Mat4::from_translation(Vec3::new(0.3, 0.3, 0.0)) });

        // Left leg
        let lleg_shape = Shape::capsule(0.4, 0.1);
        let lleg_id = physics_world.create_dynamic_body(lleg_shape, position + Vec3::new(-0.2, 0.4, 0.0), rotation, PhysicsLayer::Ragdoll, 8.0);
        body_parts.push(RagdollBodyPart { body_id: lleg_id, name: "LeftLeg".to_string(), local_transform: Mat4::from_translation(Vec3::new(-0.1, -0.6, 0.0)) });

        // Right leg
        let rleg_shape = Shape::capsule(0.4, 0.1);
        let rleg_id = physics_world.create_dynamic_body(rleg_shape, position + Vec3::new(0.2, 0.4, 0.0), rotation, PhysicsLayer::Ragdoll, 8.0);
        body_parts.push(RagdollBodyPart { body_id: rleg_id, name: "RightLeg".to_string(), local_transform: Mat4::from_translation(Vec3::new(0.1, -0.6, 0.0)) });

        Ok(Self {
            body_parts,
            root_body: torso_id,
        })
    }

    pub fn apply_impulse(&self, physics_world: &mut PhysicsWorld, impulse: Vec3, position: Vec3) {
        for part in &self.body_parts {
            physics_world.apply_impulse(part.body_id, impulse, position);
        }
    }

    pub fn set_pose(&self, physics_world: &mut PhysicsWorld, pose: &[Mat4]) {
        for (i, part) in self.body_parts.iter().enumerate() {
            if i < pose.len() {
                let transform = pose[i];
                let pos = transform.w_axis.xyz();
                let rot = Quat::from_mat4(&transform);
                physics_world.set_body_transform(part.body_id, pos, rot);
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