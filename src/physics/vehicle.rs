//! Vehicle physics system (stubbed - Jolt Physics disabled)

use crate::physics::world::{PhysicsWorld, PhysicsLayer, BodyID, ShapeRef, Shape};
use glam::{Vec3, Quat, Mat4};
use anyhow::Result;
use tracing::{info, debug};

/// Vehicle configuration
#[derive(Debug, Clone)]
pub struct VehicleConfig {
    // Chassis
    pub chassis_mass: f32,
    pub chassis_half_extents: Vec3,
    pub chassis_com_offset: Vec3,

    // Wheels
    pub wheel_radius: f32,
    pub wheel_width: f32,
    pub wheel_mass: f32,
    pub max_brake_torque: f32,
    pub max_handbrake_torque: f32,

    // Suspension
    pub suspension_min_length: f32,
    pub suspension_max_length: f32,
    pub suspension_spring_rate: f32,
    pub suspension_damper_rate: f32,
    pub suspension_preload: f32,

    // Differential
    pub differential_type: DifferentialType,
    pub front_rear_split: f32,
    pub center_diff_lock: f32,

    // Engine
    pub engine_max_torque: f32,
    pub engine_max_rpm: f32,
    pub engine_idle_rpm: f32,
    pub engine_inertia: f32,

    // Transmission
    pub gear_ratios: Vec<f32>,
    pub final_drive_ratio: f32,
    pub shift_up_rpm: f32,
    pub shift_down_rpm: f32,
    pub clutch_strength: f32,

    // Steering
    pub max_steer_angle: f32,
    pub steer_speed: f32,
    pub ackermann_accuracy: f32,

    // Tire friction
    pub tire_friction: TireFriction,

    // Vehicle dimensions
    pub wheel_base: f32,
    pub track_width: f32,
    pub wheel_positions: [Vec3; 4],
}

impl Default for VehicleConfig {
    fn default() -> Self {
        Self {
            chassis_mass: 1500.0,
            chassis_half_extents: Vec3::new(1.2, 0.5, 2.0),
            chassis_com_offset: Vec3::new(0.0, -0.3, 0.0),

            wheel_radius: 0.35,
            wheel_width: 0.25,
            wheel_mass: 20.0,
            max_brake_torque: 1500.0,
            max_handbrake_torque: 3000.0,

            suspension_min_length: 0.1,
            suspension_max_length: 0.4,
            suspension_spring_rate: 35000.0,
            suspension_damper_rate: 4500.0,
            suspension_preload: 0.05,

            differential_type: DifferentialType::Open,
            front_rear_split: 0.5,
            center_diff_lock: 0.0,

            engine_max_torque: 400.0,
            engine_max_rpm: 6500.0,
            engine_idle_rpm: 800.0,
            engine_inertia: 1.0,

            gear_ratios: vec![3.5, 2.1, 1.4, 1.0, 0.8, 0.65],
            final_drive_ratio: 3.7,
            shift_up_rpm: 5500.0,
            shift_down_rpm: 3000.0,
            clutch_strength: 100.0,

            max_steer_angle: 0.6,
            steer_speed: 3.0,
            ackermann_accuracy: 1.0,

            tire_friction: TireFriction::default(),

            wheel_base: 2.7,
            track_width: 1.6,
            wheel_positions: [
                Vec3::new(-0.8, 0.0, 1.35),
                Vec3::new(0.8, 0.0, 1.35),
                Vec3::new(-0.8, 0.0, -1.35),
                Vec3::new(0.8, 0.0, -1.35),
            ],
        }
    }
}

/// Differential type
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DifferentialType {
    Open,
    LimitedSlip,
    Locked,
    Viscous,
    Torsen,
}

/// Tire friction parameters (simplified Pacejka)
#[derive(Debug, Clone)]
pub struct TireFriction {
    pub longitudinal: PacejkaCoefficients,
    pub lateral: PacejkaCoefficients,
    pub aligning: PacejkaCoefficients,
}

impl Default for TireFriction {
    fn default() -> Self {
        Self {
            longitudinal: PacejkaCoefficients {
                b: 10.0, c: 1.9, d: 1.0, e: 0.97,
            },
            lateral: PacejkaCoefficients {
                b: 12.0, c: 2.3, d: 1.0, e: 0.97,
            },
            aligning: PacejkaCoefficients {
                b: 8.0, c: 1.5, d: 0.1, e: 0.97,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PacejkaCoefficients {
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub e: f32,
}

/// Vehicle input state
#[derive(Debug, Clone, Copy, Default)]
pub struct VehicleInput {
    pub throttle: f32,
    pub brake: f32,
    pub handbrake: f32,
    pub steer: f32,
    pub clutch: f32,
    pub gear_up: bool,
    pub gear_down: bool,
}

/// Vehicle state for rendering/gameplay
#[derive(Debug, Clone)]
pub struct VehicleState {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub wheel_rotations: [f32; 4],
    pub wheel_steer_angles: [f32; 4],
    pub wheel_suspension_lengths: [f32; 4],
    pub wheel_contact_normals: [Vec3; 4],
    pub wheel_contact_points: [Vec3; 4],
    pub wheel_slip_ratios: [f32; 4],
    pub wheel_slip_angles: [f32; 4],
    pub engine_rpm: f32,
    pub current_gear: i32,
    pub speed_kmh: f32,
    pub is_grounded: bool,
    pub num_wheels_grounded: u32,
}

/// Vehicle physics controller (stubbed)
pub struct VehiclePhysics {
    config: VehicleConfig,
    vehicle_id: BodyID,
    engine_rpm: f32,
    current_gear: i32,
    clutch_engaged: bool,
    throttle_input: f32,
    wheel_rotations: [f32; 4],
    wheel_steer_angles: [f32; 4],
    wheel_suspension_lengths: [f32; 4],
    auto_gearbox: bool,
    shift_timer: f32,
}

impl VehiclePhysics {
    /// Create a new vehicle (stubbed)
    pub fn new(
        physics_world: &mut PhysicsWorld,
        config: VehicleConfig,
        position: Vec3,
        rotation: Quat,
    ) -> Result<Self> {
        info!("Creating vehicle at {:?} (stubbed)", position);

        let engine_idle_rpm = config.engine_idle_rpm;
        let chassis_shape = Shape::r#box(config.chassis_half_extents);
        let vehicle_id = physics_world.create_dynamic_body(
            chassis_shape,
            position,
            rotation,
            PhysicsLayer::Vehicle,
            config.chassis_mass,
        );

        Ok(Self {
            config,
            vehicle_id,
            engine_rpm: engine_idle_rpm,
            current_gear: 1,
            clutch_engaged: true,
            throttle_input: 0.0,
            wheel_rotations: [0.0; 4],
            wheel_steer_angles: [0.0; 4],
            wheel_suspension_lengths: [0.0; 4],
            auto_gearbox: true,
            shift_timer: 0.0,
        })
    }

    /// Update vehicle physics (stubbed)
    pub fn update(&mut self, _physics_world: &mut PhysicsWorld, dt: f32, input: VehicleInput) {
        let _ = dt;
        self.throttle_input = input.throttle;

        // Simple engine simulation
        if input.throttle > 0.0 {
            self.engine_rpm = (self.engine_rpm + input.throttle * 1000.0 * dt)
                .min(self.config.engine_max_rpm);
        } else {
            self.engine_rpm = (self.engine_rpm - 500.0 * dt).max(self.config.engine_idle_rpm);
        }

        // Auto shift
        if self.auto_gearbox && self.shift_timer <= 0.0 {
            if self.engine_rpm > self.config.shift_up_rpm && self.current_gear < self.config.gear_ratios.len() as i32 - 1 {
                self.current_gear += 1;
                self.shift_timer = 0.5;
            } else if self.engine_rpm < self.config.shift_down_rpm && self.current_gear > 1 {
                self.current_gear -= 1;
                self.shift_timer = 0.5;
            }
        }
        self.shift_timer -= dt;

        // Wheel rotation from speed
        let wheel_circumference = self.config.wheel_radius * 2.0 * std::f32::consts::PI;
        let gear_ratio = self.config.gear_ratios[self.current_gear as usize] * self.config.final_drive_ratio;
        let wheel_rpm = self.engine_rpm / gear_ratio.max(0.01);
        let rotation_per_sec = wheel_rpm / 60.0;
        for i in 0..4 {
            self.wheel_rotations[i] += rotation_per_sec * wheel_circumference * dt;
        }

        // Steering
        let target_steer = input.steer * self.config.max_steer_angle;
        for i in 0..2 { // Front wheels only
            let diff = target_steer - self.wheel_steer_angles[i];
            let max_change = self.config.steer_speed * dt;
            self.wheel_steer_angles[i] += diff.clamp(-max_change, max_change);
        }
    }

    /// Get vehicle state for rendering
    pub fn get_state(&self, _physics_world: &PhysicsWorld) -> VehicleState {
        VehicleState {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            wheel_rotations: self.wheel_rotations,
            wheel_steer_angles: self.wheel_steer_angles,
            wheel_suspension_lengths: self.wheel_suspension_lengths,
            wheel_contact_normals: [Vec3::Y; 4],
            wheel_contact_points: [Vec3::ZERO; 4],
            wheel_slip_ratios: [0.0; 4],
            wheel_slip_angles: [0.0; 4],
            engine_rpm: self.engine_rpm,
            current_gear: self.current_gear,
            speed_kmh: 0.0,
            is_grounded: true,
            num_wheels_grounded: 4,
        }
    }

    pub fn vehicle_id(&self) -> BodyID {
        self.vehicle_id
    }
}