//! Arcade vehicle physics on top of Rapier3D: one dynamic chassis box driven by
//! four raycast suspension wheels with spring/damper forces and tire friction.

use crate::physics::world::{PhysicsWorld, PhysicsLayer, BodyID, Shape};
use glam::{Vec3, Quat};
use anyhow::Result;
use tracing::info;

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

/// Vehicle physics controller
pub struct VehiclePhysics {
    config: VehicleConfig,
    vehicle_id: BodyID,
    engine_rpm: f32,
    current_gear: i32,
    throttle_input: f32,
    steer_angle: f32,
    wheel_rotations: [f32; 4],
    wheel_steer_angles: [f32; 4],
    wheel_suspension_lengths: [f32; 4],
    wheel_contact_normals: [Vec3; 4],
    wheel_contact_points: [Vec3; 4],
    wheels_grounded: [bool; 4],
    wheel_spin: [f32; 4],
    wheel_slip_ratios: [f32; 4],
    wheel_slip_angles: [f32; 4],
    auto_gearbox: bool,
    shift_timer: f32,
    reverse_timer: f32,
    prev_gear_up: bool,
    prev_gear_down: bool,
}

impl VehiclePhysics {
    /// Create a new vehicle. `position` is the chassis center.
    pub fn new(
        physics_world: &mut PhysicsWorld,
        config: VehicleConfig,
        position: Vec3,
        rotation: Quat,
    ) -> Result<Self> {
        info!("Creating vehicle at {:?}", position);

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
            throttle_input: 0.0,
            steer_angle: 0.0,
            wheel_rotations: [0.0; 4],
            wheel_steer_angles: [0.0; 4],
            wheel_suspension_lengths: [0.0; 4],
            wheel_contact_normals: [Vec3::Y; 4],
            wheel_contact_points: [Vec3::ZERO; 4],
            wheels_grounded: [false; 4],
            wheel_spin: [0.0; 4],
            wheel_slip_ratios: [0.0; 4],
            wheel_slip_angles: [0.0; 4],
            auto_gearbox: true,
            shift_timer: 0.0,
            reverse_timer: 0.0,
            prev_gear_up: false,
            prev_gear_down: false,
        })
    }

    /// Update vehicle physics: raycast wheels, suspension spring/damper forces,
    /// Pacejka tire forces, drive and brake forces, and the engine/gearbox model.
    pub fn update(&mut self, physics_world: &mut PhysicsWorld, dt: f32, input: VehicleInput) {
        self.throttle_input = input.throttle;
        if dt <= 0.0 {
            return;
        }

        let Some((pos, rot)) = physics_world.get_body_transform(self.vehicle_id) else { return };
        let lin = physics_world.get_linear_velocity(self.vehicle_id).unwrap_or(Vec3::ZERO);
        let up = Vec3::Y;
        let forward = (rot * Vec3::Z).normalize_or_zero();
        let right = (rot * Vec3::X).normalize_or_zero();
        let speed_long = lin.dot(forward);
        let max_gear = self.config.gear_ratios.len() as i32;

        // Steering smoothing (front wheels)
        let target_steer = input.steer * self.config.max_steer_angle;
        let max_change = self.config.steer_speed * dt;
        self.steer_angle += (target_steer - self.steer_angle).clamp(-max_change, max_change);
        self.wheel_steer_angles = [self.steer_angle, self.steer_angle, 0.0, 0.0];

        // Manual shifts take over the gearbox; a tap of gear_down at low speed selects reverse.
        let gear_up_edge = input.gear_up && !self.prev_gear_up;
        let gear_down_edge = input.gear_down && !self.prev_gear_down;
        self.prev_gear_up = input.gear_up;
        self.prev_gear_down = input.gear_down;
        if gear_up_edge {
            self.auto_gearbox = false;
            self.current_gear = if self.current_gear < 0 {
                1
            } else {
                (self.current_gear + 1).min(max_gear)
            };
            self.shift_timer = 0.35;
        }
        if gear_down_edge {
            self.auto_gearbox = false;
            self.current_gear = if self.current_gear > 1 {
                self.current_gear - 1
            } else if self.current_gear == 1 && speed_long < 2.0 {
                -1
            } else if self.current_gear < 0 {
                -1
            } else {
                1
            };
            self.shift_timer = 0.35;
        }

        // Automatic reverse: hold the brake near standstill to engage reverse.
        if self.auto_gearbox {
            if self.current_gear >= 1 && input.throttle < 0.1 && input.brake > 0.5 && speed_long < 0.5 {
                self.reverse_timer += dt;
                if self.reverse_timer > 0.35 {
                    self.current_gear = -1;
                    self.reverse_timer = 0.0;
                    self.shift_timer = 0.4;
                }
            } else {
                self.reverse_timer = 0.0;
            }
            if self.current_gear < 0 && input.throttle > 0.1 && speed_long > -0.8 {
                self.current_gear = 1;
                self.shift_timer = 0.3;
            }
        }

        physics_world.reset_forces(self.vehicle_id);

        let gear_index = if self.current_gear < 0 {
            0
        } else {
            (self.current_gear - 1).clamp(0, self.config.gear_ratios.len() as i32 - 1) as usize
        };
        let gear_ratio = self.config.gear_ratios[gear_index];
        let clutch_factor = (1.0 - input.clutch.clamp(0.0, 1.0)).max(0.05);
        let rpm_span = (self.config.engine_max_rpm - self.config.engine_idle_rpm).max(1.0);
        let rpm_norm = ((self.engine_rpm - self.config.engine_idle_rpm) / rpm_span).clamp(0.0, 1.0);
        let torque_peak = 0.55;
        let torque_factor = 1.0 - 0.45 * ((rpm_norm - torque_peak).abs() / torque_peak.max(1.0 - torque_peak)).clamp(0.0, 1.0);
        let engine_force = self.config.engine_max_torque
            * torque_factor
            * gear_ratio
            * self.config.final_drive_ratio
            / self.config.wheel_radius
            * 0.5
            * clutch_factor;
        let mut drive_force_total = if self.current_gear < 0 {
            -input.brake * engine_force
        } else {
            input.throttle * engine_force
        };
        if speed_long.abs() >= 55.0 && drive_force_total * speed_long > 0.0 {
            drive_force_total = 0.0;
        }

        let ray_start_offset = 0.05;
        let max_ray = self.config.suspension_max_length + self.config.wheel_radius;
        let mut grounded_count = 0u32;
        let mut rear_grounded = 0u32;
        let mut rear_load = 0.0f32;
        let mut wheel_long_speeds = [0.0f32; 4];
        let mut wheel_forward_dirs = [forward; 4];

        for i in 0..4 {
            self.wheels_grounded[i] = false;
            self.wheel_suspension_lengths[i] = self.config.suspension_max_length;
            self.wheel_slip_ratios[i] = 0.0;
            self.wheel_slip_angles[i] = 0.0;
            let anchor = pos + rot * self.config.wheel_positions[i];
            let ray_start = anchor + up * ray_start_offset;
            let Some(hit) = physics_world.raycast_excluding(ray_start, Vec3::NEG_Y, max_ray, self.vehicle_id) else {
                self.wheel_spin[i] *= (1.0 - 2.0 * dt).max(0.0);
                continue;
            };

            let contact = hit.position;
            let ray_len = (contact - ray_start).length();
            let spring_len = (ray_len - self.config.wheel_radius)
                .clamp(self.config.suspension_min_length, self.config.suspension_max_length);
            grounded_count += 1;
            self.wheels_grounded[i] = true;
            self.wheel_suspension_lengths[i] = spring_len;
            let normal = if hit.normal.length_squared() > 0.5 { hit.normal.normalize() } else { up };
            self.wheel_contact_normals[i] = normal;
            self.wheel_contact_points[i] = contact;

            // Suspension: spring + damper force along the contact normal.
            let rest = self.config.suspension_max_length;
            let compression = (rest - spring_len).max(0.0);
            let point_vel = physics_world.velocity_at_point(self.vehicle_id, contact);
            let spring_force = (compression * self.config.suspension_spring_rate
                - point_vel.dot(normal) * self.config.suspension_damper_rate)
                .max(0.0);
            physics_world.apply_force(self.vehicle_id, normal * spring_force, contact);
            if i >= 2 {
                rear_load += spring_force;
            }

            // Wheel basis (front wheels steer).
            let steer_rot = Quat::from_rotation_y(self.wheel_steer_angles[i]);
            let wheel_forward = (steer_rot * forward).normalize_or_zero();
            let wheel_right = (steer_rot * right).normalize_or_zero();
            wheel_forward_dirs[i] = wheel_forward;
            let long_speed = point_vel.dot(wheel_forward);
            let lateral_speed = point_vel.dot(wheel_right);
            wheel_long_speeds[i] = long_speed;

            // Lateral tire force from a simplified Pacejka curve.
            let is_rear = i >= 2;
            let grip = if input.handbrake > 0.5 && is_rear { 0.25 } else { 1.0 };
            let slip_angle = (lateral_speed / (long_speed.abs() + 1.0)).clamp(-1.2, 1.2);
            self.wheel_slip_angles[i] = slip_angle;
            let lateral_force = (-pacejka(&self.config.tire_friction.lateral, slip_angle) * spring_force * grip)
                .clamp(-spring_force * 1.2, spring_force * 1.2);
            physics_world.apply_force(self.vehicle_id, wheel_right * lateral_force, contact);

            if is_rear {
                rear_grounded += 1;
            }
        }

        // Rear-wheel drive force, limited by rear tire grip from the Pacejka peak.
        if rear_grounded > 0 && drive_force_total.abs() > 0.0 {
            let traction_limit = self.config.tire_friction.longitudinal.d * rear_load * 0.95;
            let drive_force_total = drive_force_total.clamp(-traction_limit, traction_limit);
            let per_wheel = drive_force_total / rear_grounded as f32;
            for i in 2..4 {
                if self.wheels_grounded[i] {
                    physics_world.apply_force(self.vehicle_id, wheel_forward_dirs[i] * per_wheel, self.wheel_contact_points[i]);
                }
            }
        }

        // Brakes and rolling drag: change the forward speed by a bounded amount.
        if grounded_count > 0 {
            let mut delta_v = 0.0;
            let coasting = input.throttle.abs() < 0.05 && input.brake.abs() < 0.05 && input.handbrake.abs() < 0.05;
            if coasting {
                delta_v -= speed_long * 0.15 * dt;
            }
            let brake_input = if self.current_gear < 0 { input.throttle } else { input.brake };
            let brake_decel = brake_input * self.config.max_brake_torque
                / (self.config.wheel_radius * self.config.chassis_mass)
                * 3.5;
            let handbrake_decel = input.handbrake * self.config.max_handbrake_torque
                / (self.config.wheel_radius * self.config.chassis_mass)
                * 2.0;
            let decel = brake_decel + handbrake_decel;
            if decel > 0.0 {
                let dv = (decel * dt).min(speed_long.abs());
                delta_v -= speed_long.signum() * dv;
            }
            if delta_v != 0.0 {
                let per_wheel_mass = self.config.chassis_mass / grounded_count as f32;
                for i in 0..4 {
                    if self.wheels_grounded[i] {
                        physics_world.apply_impulse(self.vehicle_id, forward * delta_v * per_wheel_mass, self.wheel_contact_points[i]);
                    }
                }
            }
        }

        // Wheel spin and slip ratio from the chassis speed (driven wheels slip under power).
        let brake_active = input.brake > 0.05 || input.handbrake > 0.05 || (self.current_gear < 0 && input.throttle > 0.05);
        for i in 0..4 {
            let long_speed = wheel_long_speeds[i];
            let mut target_spin = if self.wheels_grounded[i] { long_speed / self.config.wheel_radius } else { self.wheel_spin[i] };
            let driven = i >= 2 && drive_force_total.abs() > 0.0;
            if driven && self.wheels_grounded[i] {
                target_spin += drive_force_total.signum() * 2.5;
            }
            if brake_active && self.wheels_grounded[i] {
                target_spin *= if i >= 2 && input.handbrake > 0.05 { 0.15 } else { 0.35 };
            }
            if self.wheels_grounded[i] {
                let surface_speed = self.wheel_spin[i] * self.config.wheel_radius;
                let denom = long_speed.abs().max(2.0);
                self.wheel_slip_ratios[i] = ((surface_speed - long_speed) / denom).clamp(-3.0, 3.0);
            }
            self.wheel_spin[i] += (target_spin - self.wheel_spin[i]) * (6.0 * dt).min(1.0);
            self.wheel_rotations[i] += self.wheel_spin[i] * dt;
        }

        // Engine RPM from wheel speed with converter slip under throttle.
        let wheel_rps = speed_long.abs() / (2.0 * std::f32::consts::PI * self.config.wheel_radius);
        let engine_rps = wheel_rps * gear_ratio * self.config.final_drive_ratio;
        let mut target_rpm = (engine_rps * 60.0).clamp(self.config.engine_idle_rpm, self.config.engine_max_rpm);
        let power_input = input.throttle.max(if self.current_gear < 0 { input.brake } else { 0.0 });
        if power_input > 0.05 {
            let slip_rpm = self.config.engine_idle_rpm + rpm_span * 0.35;
            target_rpm = target_rpm.max(slip_rpm);
        }
        let inertia = 1.0 / self.config.engine_inertia.max(0.1);
        let clutch_rate = (self.config.clutch_strength / 100.0).clamp(0.25, 2.5);
        self.engine_rpm += (target_rpm - self.engine_rpm) * (4.0 * inertia * clutch_rate * dt).min(1.0);

        // Auto shift (forward gears only).
        if self.auto_gearbox {
            self.shift_timer -= dt;
            if self.shift_timer <= 0.0 && self.current_gear >= 1 {
                if self.engine_rpm > self.config.shift_up_rpm && self.current_gear < max_gear && input.throttle > 0.05 {
                    self.current_gear += 1;
                    self.shift_timer = 0.5;
                } else if self.engine_rpm < self.config.shift_down_rpm && self.current_gear > 1 {
                    self.current_gear -= 1;
                    self.shift_timer = 0.5;
                }
            }
        }
    }

    /// Enable or disable the automatic gearbox (manual shifts disable it).
    pub fn set_auto_gearbox(&mut self, enabled: bool) {
        self.auto_gearbox = enabled;
    }

    pub fn auto_gearbox_enabled(&self) -> bool {
        self.auto_gearbox
    }

    /// Get vehicle state for rendering and gameplay
    pub fn get_state(&self, physics_world: &PhysicsWorld) -> VehicleState {
        let (position, rotation) = physics_world.get_body_transform(self.vehicle_id).unwrap_or((Vec3::ZERO, Quat::IDENTITY));
        let linear_velocity = physics_world.get_linear_velocity(self.vehicle_id).unwrap_or(Vec3::ZERO);
        let angular_velocity = physics_world.get_angular_velocity(self.vehicle_id).unwrap_or(Vec3::ZERO);
        let forward = rotation * Vec3::Z;
        let num_wheels_grounded = self.wheels_grounded.iter().filter(|g| **g).count() as u32;
        VehicleState {
            position,
            rotation,
            linear_velocity,
            angular_velocity,
            wheel_rotations: self.wheel_rotations,
            wheel_steer_angles: self.wheel_steer_angles,
            wheel_suspension_lengths: self.wheel_suspension_lengths,
            wheel_contact_normals: self.wheel_contact_normals,
            wheel_contact_points: self.wheel_contact_points,
            wheel_slip_ratios: self.wheel_slip_ratios,
            wheel_slip_angles: self.wheel_slip_angles,
            engine_rpm: self.engine_rpm,
            current_gear: self.current_gear,
            speed_kmh: linear_velocity.dot(forward) * 3.6,
            is_grounded: num_wheels_grounded > 0,
            num_wheels_grounded,
        }
    }

    pub fn vehicle_id(&self) -> BodyID {
        self.vehicle_id
    }
}

/// Simplified Pacejka magic formula: returns a force factor in roughly -1..1.
fn pacejka(coeff: &PacejkaCoefficients, slip: f32) -> f32 {
    let x = coeff.b * slip;
    let inner = x - coeff.e * (x - x.atan());
    coeff.d * (coeff.c * inner.atan()).sin()
}