//! Camera system

use glam::{Mat4, Vec3, Quat};
use std::f32::consts::PI;
use crate::ecs::components::Component;

/// Compute yaw and pitch (radians) for the camera convention
/// `forward = R_y(yaw) * R_x(pitch) * -Z`.
fn yaw_pitch_from_direction(direction: Vec3) -> (f32, f32) {
    let direction = direction.normalize_or_zero();
    let pitch = direction.y.clamp(-1.0, 1.0).asin();
    let yaw = (-direction.x).atan2(-direction.z);
    (yaw, pitch)
}

/// Camera projection type
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectionType {
    Perspective,
    Orthographic,
}

/// Camera component (for rendering)
#[derive(Debug, Clone)]
pub struct Camera {
    /// World position
    pub position: Vec3,
    /// Rotation (yaw, pitch, roll)
    pub rotation: Vec3,
    /// Field of view (radians)
    pub fov: f32,
    /// Aspect ratio
    pub aspect: f32,
    /// Near clipping plane
    pub near: f32,
    /// Far clipping plane
    pub far: f32,
    /// Projection type
    pub projection_type: ProjectionType,
    /// Orthographic size (for orthographic projection)
    pub ortho_size: f32,
}

impl Camera {
    /// Create a new perspective camera
    pub fn new(position: Vec3, target: Vec3, aspect: f32) -> Self {
        let (yaw, pitch) = yaw_pitch_from_direction(target - position);

        Self {
            position,
            rotation: Vec3::new(yaw, pitch, 0.0),
            fov: 75.0_f32.to_radians(),
            aspect,
            near: 0.1,
            far: 10000.0,
            projection_type: ProjectionType::Perspective,
            ortho_size: 10.0,
        }
    }

    /// Create an orthographic camera
    pub fn orthographic(position: Vec3, target: Vec3, aspect: f32, size: f32) -> Self {
        let mut cam = Self::new(position, target, aspect);
        cam.projection_type = ProjectionType::Orthographic;
        cam.ortho_size = size;
        cam
    }

    /// Get the view matrix
    pub fn view_matrix(&self) -> Mat4 {
        let rotation = self.rotation_quat();
        Mat4::look_at_rh(self.position, self.position + rotation * Vec3::NEG_Z, Vec3::Y)
    }

    /// Get the projection matrix
    pub fn projection_matrix(&self) -> Mat4 {
        match self.projection_type {
            ProjectionType::Perspective => {
                Mat4::perspective_rh(self.fov, self.aspect, self.near, self.far)
            }
            ProjectionType::Orthographic => {
                let half_height = self.ortho_size;
                let half_width = half_height * self.aspect;
                Mat4::orthographic_rh(
                    -half_width,
                    half_width,
                    -half_height,
                    half_height,
                    self.near,
                    self.far,
                )
            }
        }
    }

    /// Get the view-projection matrix
    pub fn view_proj_matrix(&self) -> Mat4 {
        self.projection_matrix() * self.view_matrix()
    }

    /// Get rotation as quaternion
    pub fn rotation_quat(&self) -> Quat {
        Quat::from_euler(glam::EulerRot::YXZ, self.rotation.x, self.rotation.y, self.rotation.z)
    }

    /// Get forward direction
    pub fn forward(&self) -> Vec3 {
        self.rotation_quat() * Vec3::NEG_Z
    }

    /// Get right direction
    pub fn right(&self) -> Vec3 {
        self.rotation_quat() * Vec3::X
    }

    /// Get up direction
    pub fn up(&self) -> Vec3 {
        self.rotation_quat() * Vec3::Y
    }

    /// Set aspect ratio
    pub fn set_aspect(&mut self, aspect: f32) {
        self.aspect = aspect.max(0.01);
    }

    /// Set field of view
    pub fn set_fov(&mut self, fov_degrees: f32) {
        self.fov = fov_degrees.to_radians().clamp(1.0_f32.to_radians(), 179.0_f32.to_radians());
    }

    /// Move camera relative to its orientation
    pub fn move_relative(&mut self, offset: Vec3) {
        let rotation = self.rotation_quat();
        self.position += rotation * offset;
    }

    /// Rotate camera (yaw, pitch in radians)
    pub fn rotate(&mut self, yaw: f32, pitch: f32) {
        self.rotation.x += yaw;
        self.rotation.y += pitch;
        // Clamp pitch to prevent gimbal lock
        self.rotation.y = self.rotation.y.clamp(-PI / 2.0 + 0.01, PI / 2.0 - 0.01);
    }

    /// Look at a target
    pub fn look_at(&mut self, target: Vec3) {
        let (yaw, pitch) = yaw_pitch_from_direction(target - self.position);
        self.rotation.x = yaw;
        self.rotation.y = pitch;
    }

    /// Get frustum planes for culling (returns array of [a, b, c, d] for plane equation ax + by + cz + d = 0)
    /// Uses column-major matrix layout (glam's default)
    pub fn frustum_planes(&self) -> [[f32; 4]; 6] {
        let vp = self.view_proj_matrix();
        let m = vp.to_cols_array_2d();

        // Extract planes from column-major view-projection matrix
        // m[col][row] - column-major layout
        // Row 3 is [m[0][3], m[1][3], m[2][3], m[3][3]].
        // Clip space: -w <= x <= w, -w <= y <= w, 0 <= z <= w (wgpu depth 0..1)
        let row3 = [m[0][3], m[1][3], m[2][3], m[3][3]];
        let row0 = [m[0][0], m[1][0], m[2][0], m[3][0]];
        let row1 = [m[0][1], m[1][1], m[2][1], m[3][1]];
        let row2 = [m[0][2], m[1][2], m[2][2], m[3][2]];
        [
            // Left:   row 3 + row 0
            [row3[0] + row0[0], row3[1] + row0[1], row3[2] + row0[2], row3[3] + row0[3]],
            // Right:  row 3 - row 0
            [row3[0] - row0[0], row3[1] - row0[1], row3[2] - row0[2], row3[3] - row0[3]],
            // Bottom: row 3 + row 1
            [row3[0] + row1[0], row3[1] + row1[1], row3[2] + row1[2], row3[3] + row1[3]],
            // Top:    row 3 - row 1
            [row3[0] - row1[0], row3[1] - row1[1], row3[2] - row1[2], row3[3] - row1[3]],
            // Near:   row 2
            row2,
            // Far:    row 3 - row 2
            [row3[0] - row2[0], row3[1] - row2[1], row3[2] - row2[2], row3[3] - row2[3]],
        ]
    }

    /// Check if sphere is in frustum
    pub fn sphere_in_frustum(&self, center: Vec3, radius: f32) -> bool {
        let planes = self.frustum_planes();
        for plane in planes {
            let distance = plane[0] * center.x + plane[1] * center.y + plane[2] * center.z + plane[3];
            if distance < -radius {
                return false;
            }
        }
        true
    }

    /// Check if AABB is in frustum
    pub fn aabb_in_frustum(&self, min: Vec3, max: Vec3) -> bool {
        let planes = self.frustum_planes();
        for plane in planes {
            // Find the most positive corner
            let x = if plane[0] > 0.0 { max.x } else { min.x };
            let y = if plane[1] > 0.0 { max.y } else { min.y };
            let z = if plane[2] > 0.0 { max.z } else { min.z };

            let distance = plane[0] * x + plane[1] * y + plane[2] * z + plane[3];
            if distance < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Camera controller for different modes
pub struct CameraController {
    /// Current mode
    pub mode: CameraMode,
    /// Orbit target
    pub orbit_target: Vec3,
    /// Orbit distance
    pub orbit_distance: f32,
    /// Movement speed
    pub move_speed: f32,
    /// Rotation speed
    pub rotation_speed: f32,
    /// Zoom speed
    pub zoom_speed: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CameraMode {
    /// Free fly camera (FPS style)
    Free,
    /// Orbit around target
    Orbit,
    /// Third person follow
    ThirdPerson,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            mode: CameraMode::Free,
            orbit_target: Vec3::ZERO,
            orbit_distance: 20.0,
            move_speed: 10.0,
            rotation_speed: 0.005,
            zoom_speed: 0.1,
        }
    }
}

impl CameraController {
    /// Update camera based on input
    pub fn update(&mut self, camera: &mut Camera, dt: f32, input: &CameraInput) {
        match self.mode {
            CameraMode::Free => self.update_free(camera, dt, input),
            CameraMode::Orbit => self.update_orbit(camera, dt, input),
            CameraMode::ThirdPerson => self.update_third_person(camera, dt, input),
        }
    }

    fn update_free(&mut self, camera: &mut Camera, dt: f32, input: &CameraInput) {
        let speed = self.move_speed * dt * if input.sprint { 3.0 } else { 1.0 };

        // Movement
        let mut move_dir = Vec3::ZERO;
        if input.forward { move_dir.z -= 1.0; }
        if input.backward { move_dir.z += 1.0; }
        if input.left { move_dir.x -= 1.0; }
        if input.right { move_dir.x += 1.0; }
        if input.up { move_dir.y += 1.0; }
        if input.down { move_dir.y -= 1.0; }

        if move_dir.length_squared() > 0.0 {
            camera.move_relative(move_dir.normalize() * speed);
        }

        // Rotation
        if input.mouse_delta != Vec2::ZERO {
            camera.rotate(
                -input.mouse_delta.x * self.rotation_speed,
                -input.mouse_delta.y * self.rotation_speed,
            );
        }
    }

    fn update_orbit(&mut self, camera: &mut Camera, _dt: f32, input: &CameraInput) {
        // Orbit rotation
        if input.mouse_delta != Vec2::ZERO && input.right_mouse_down {
            camera.rotation.x -= input.mouse_delta.x * self.rotation_speed;
            camera.rotation.y -= input.mouse_delta.y * self.rotation_speed;
            camera.rotation.y = camera.rotation.y.clamp(-PI / 2.0 + 0.01, PI / 2.0 - 0.01);
        }

        // Zoom
        if input.scroll_delta != 0.0 {
            self.orbit_distance = (self.orbit_distance - input.scroll_delta * self.zoom_speed).clamp(1.0, 100.0);
        }

        // Update position
        let rotation = camera.rotation_quat();
        camera.position = self.orbit_target + rotation * Vec3::new(0.0, 0.0, self.orbit_distance);
    }

    fn update_third_person(&mut self, camera: &mut Camera, dt: f32, input: &CameraInput) {
        // Similar to orbit but follows a character
        self.update_orbit(camera, dt, input);
    }
}

/// Input state for camera controller
#[derive(Debug, Default, Clone, Copy)]
pub struct CameraInput {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub up: bool,
    pub down: bool,
    pub sprint: bool,
    pub mouse_delta: Vec2,
    pub scroll_delta: f32,
    pub right_mouse_down: bool,
}

/// 2D vector for mouse/input
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

impl From<winit::dpi::PhysicalPosition<f64>> for Vec2 {
    fn from(pos: winit::dpi::PhysicalPosition<f64>) -> Self {
        Self {
            x: pos.x as f32,
            y: pos.y as f32,
        }
    }
}

impl Component for Camera {}