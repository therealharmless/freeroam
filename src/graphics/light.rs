//! Lighting system

use glam::{Vec3, Vec4, Mat4};

/// Light type
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightType {
    Directional,
    Point,
    Spot,
}

/// Base light properties
#[derive(Debug, Clone)]
pub struct Light {
    pub light_type: LightType,
    pub color: Vec3,
    pub intensity: f32,
    pub range: f32,
    pub enabled: bool,
    pub cast_shadows: bool,
    pub shadow_bias: f32,
    pub shadow_normal_bias: f32,
}

impl Light {
    pub fn new(light_type: LightType, color: Vec3, intensity: f32) -> Self {
        Self {
            light_type,
            color,
            intensity,
            range: 100.0,
            enabled: true,
            cast_shadows: false,
            shadow_bias: 0.005,
            shadow_normal_bias: 0.01,
        }
    }

    /// Get effective color (color * intensity)
    pub fn effective_color(&self) -> Vec3 {
        self.color * self.intensity
    }
}

/// Directional light (sun)
#[derive(Debug, Clone)]
pub struct DirectionalLight {
    pub base: Light,
    pub direction: Vec3,
    pub illuminance: f32, // Lux
    pub angular_diameter: f32, // Radians (for soft shadows)
    pub cascade_splits: [f32; 4], // For cascaded shadow maps
    pub cascade_count: u32,
}

impl DirectionalLight {
    pub fn new(direction: Vec3, color: Vec3, intensity: f32) -> Self {
        Self {
            base: Light::new(LightType::Directional, color, intensity),
            direction: direction.normalize(),
            illuminance: intensity * 10000.0, // Approximate
            angular_diameter: 0.53_f32.to_radians(), // Sun angular size
            cascade_splits: [10.0, 50.0, 200.0, 1000.0],
            cascade_count: 4,
        }
    }

    /// Get view matrix for shadow mapping
    pub fn shadow_view(&self, cascade_index: usize, camera_pos: Vec3, camera_forward: Vec3) -> Mat4 {
        // Calculate cascade center
        let split_near = if cascade_index == 0 { 0.0 } else { self.cascade_splits[cascade_index - 1] };
        let split_far = self.cascade_splits[cascade_index];
        let cascade_center = camera_pos + camera_forward * (split_near + split_far) * 0.5;

        Mat4::look_at_rh(
            cascade_center - self.direction * 100.0,
            cascade_center,
            Vec3::Y,
        )
    }

    /// Get projection matrix for shadow mapping
    pub fn shadow_proj(&self, cascade_index: usize, camera: &crate::graphics::camera::Camera) -> Mat4 {
        // Orthographic projection for directional light shadows
        let split_near = if cascade_index == 0 { 0.0 } else { self.cascade_splits[cascade_index - 1] };
        let split_far = self.cascade_splits[cascade_index];

        // Calculate frustum corners for this cascade
        // Simplified: use fixed size for now
        let size = (split_far - split_near) * 0.5;
        Mat4::orthographic_rh(-size, size, -size, size, 0.1, 500.0)
    }

    /// Get view-projection for cascade
    pub fn shadow_view_proj(&self, cascade_index: usize, camera_pos: Vec3, camera_forward: Vec3, camera: &crate::graphics::camera::Camera) -> Mat4 {
        self.shadow_proj(cascade_index, camera) * self.shadow_view(cascade_index, camera_pos, camera_forward)
    }
}

/// Point light
#[derive(Debug, Clone)]
pub struct PointLight {
    pub base: Light,
    pub position: Vec3,
    pub attenuation_constant: f32,
    pub attenuation_linear: f32,
    pub attenuation_quadratic: f32,
}

impl PointLight {
    pub fn new(position: Vec3, color: Vec3, intensity: f32, range: f32) -> Self {
        // Calculate attenuation for desired range
        let attenuation_quadratic = 1.0 / (range * range);

        Self {
            base: Light::new(LightType::Point, color, intensity),
            position,
            attenuation_constant: 1.0,
            attenuation_linear: 0.045,
            attenuation_quadratic,
        }
    }

    /// Get shadow view matrices (6 faces for cubemap)
    pub fn shadow_views(&self) -> [Mat4; 6] {
        let pos = self.position;
        [
            Mat4::look_at_rh(pos, pos + Vec3::X, Vec3::NEG_Y),  // +X
            Mat4::look_at_rh(pos, pos - Vec3::X, Vec3::NEG_Y),  // -X
            Mat4::look_at_rh(pos, pos + Vec3::Y, Vec3::Z),      // +Y
            Mat4::look_at_rh(pos, pos - Vec3::Y, Vec3::NEG_Z),  // -Y
            Mat4::look_at_rh(pos, pos + Vec3::Z, Vec3::NEG_Y),  // +Z
            Mat4::look_at_rh(pos, pos - Vec3::Z, Vec3::NEG_Y),  // -Z
        ]
    }

    /// Get shadow projection (perspective for point light)
    pub fn shadow_proj(&self) -> Mat4 {
        Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.1, self.base.range)
    }
}

/// Spot light
#[derive(Debug, Clone)]
pub struct SpotLight {
    pub base: Light,
    pub position: Vec3,
    pub direction: Vec3,
    pub inner_angle: f32, // Radians
    pub outer_angle: f32, // Radians
    pub attenuation_constant: f32,
    pub attenuation_linear: f32,
    pub attenuation_quadratic: f32,
}

impl SpotLight {
    pub fn new(position: Vec3, direction: Vec3, color: Vec3, intensity: f32, range: f32, outer_angle: f32) -> Self {
        let attenuation_quadratic = 1.0 / (range * range);

        Self {
            base: Light::new(LightType::Spot, color, intensity),
            position,
            direction: direction.normalize(),
            inner_angle: outer_angle * 0.8,
            outer_angle,
            attenuation_constant: 1.0,
            attenuation_linear: 0.045,
            attenuation_quadratic,
        }
    }

    /// Get shadow view matrix
    pub fn shadow_view(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.position + self.direction, Vec3::Y)
    }

    /// Get shadow projection matrix
    pub fn shadow_proj(&self) -> Mat4 {
        Mat4::perspective_rh(self.outer_angle * 2.0, 1.0, 0.1, self.base.range)
    }
}

/// Light data for GPU (matches shader struct)
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuDirectionalLight {
    pub direction: [f32; 3],
    pub _padding1: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub view_proj: [[f32; 4]; 4],
    pub cascade_splits: [f32; 4],
    pub cascade_count: u32,
    pub _padding2: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPointLight {
    pub position: [f32; 3],
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub attenuation: [f32; 3], // constant, linear, quadratic
    pub _padding: f32,
    pub shadow_view_proj: [[f32; 4]; 4], // For one face, or use cubemap
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSpotLight {
    pub position: [f32; 3],
    pub range: f32,
    pub direction: [f32; 3],
    pub _padding1: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub inner_outer: [f32; 2], // cos(inner), cos(outer)
    pub attenuation: [f32; 2], // linear, quadratic
    pub shadow_view_proj: [[f32; 4]; 4],
}

/// Light manager for scene
pub struct LightManager {
    pub directional: Option<DirectionalLight>,
    pub point_lights: Vec<PointLight>,
    pub spot_lights: Vec<SpotLight>,
    pub max_point_lights: usize,
    pub max_spot_lights: usize,
}

impl LightManager {
    pub fn new(max_point_lights: usize, max_spot_lights: usize) -> Self {
        Self {
            directional: None,
            point_lights: Vec::with_capacity(max_point_lights),
            spot_lights: Vec::with_capacity(max_spot_lights),
            max_point_lights,
            max_spot_lights,
        }
    }

    pub fn set_directional(&mut self, light: DirectionalLight) {
        self.directional = Some(light);
    }

    pub fn add_point_light(&mut self, light: PointLight) -> Option<PointLight> {
        if self.point_lights.len() < self.max_point_lights {
            self.point_lights.push(light);
            None
        } else {
            Some(light) // Return rejected light
        }
    }

    pub fn add_spot_light(&mut self, light: SpotLight) -> Option<SpotLight> {
        if self.spot_lights.len() < self.max_spot_lights {
            self.spot_lights.push(light);
            None
        } else {
            Some(light)
        }
    }

    pub fn clear(&mut self) {
        self.directional = None;
        self.point_lights.clear();
        self.spot_lights.clear();
    }

    /// Get lights within range of position (for clustered/deferred rendering)
    pub fn lights_affecting(&self, position: Vec3, range: f32) -> (Vec<&PointLight>, Vec<&SpotLight>) {
        let point_lights: Vec<_> = self.point_lights
            .iter()
            .filter(|l| l.base.enabled && (l.position - position).length() < l.base.range + range)
            .collect();

        let spot_lights: Vec<_> = self.spot_lights
            .iter()
            .filter(|l| l.base.enabled && (l.position - position).length() < l.base.range + range)
            .collect();

        (point_lights, spot_lights)
    }
}

/// Light uniform data for shaders
pub struct LightUniforms {
    pub directional: Option<GpuDirectionalLight>,
    pub point_lights: Vec<GpuPointLight>,
    pub spot_lights: Vec<GpuSpotLight>,
    pub ambient_color: Vec3,
    pub ambient_intensity: f32,
}

impl LightUniforms {
    pub fn new() -> Self {
        Self {
            directional: None,
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            ambient_color: Vec3::new(0.1, 0.12, 0.15),
            ambient_intensity: 0.3,
        }
    }

    pub fn from_manager(manager: &LightManager, camera: &crate::graphics::camera::Camera) -> Self {
        let mut uniforms = Self::new();

        if let Some(dir) = &manager.directional {
            if dir.base.enabled {
                uniforms.directional = Some(GpuDirectionalLight {
                    direction: dir.direction.into(),
                    _padding1: 0.0,
                    color: dir.base.color.into(),
                    intensity: dir.base.intensity,
                    view_proj: dir.shadow_view_proj(0, camera.position, camera.forward(), camera).to_cols_array_2d(),
                    cascade_splits: dir.cascade_splits,
                    cascade_count: dir.cascade_count,
                    _padding2: [0.0, 0.0, 0.0],
                });
            }
        }

        for point in &manager.point_lights {
            if point.base.enabled {
                uniforms.point_lights.push(GpuPointLight {
                    position: point.position.into(),
                    range: point.base.range,
                    color: point.base.color.into(),
                    intensity: point.base.intensity,
                    attenuation: [point.attenuation_constant, point.attenuation_linear, point.attenuation_quadratic],
                    _padding: 0.0,
                    shadow_view_proj: Mat4::IDENTITY.to_cols_array_2d(), // Simplified
                });
            }
        }

        for spot in &manager.spot_lights {
            if spot.base.enabled {
                uniforms.spot_lights.push(GpuSpotLight {
                    position: spot.position.into(),
                    range: spot.base.range,
                    direction: spot.direction.into(),
                    _padding1: 0.0,
                    color: spot.base.color.into(),
                    intensity: spot.base.intensity,
                    inner_outer: [spot.inner_angle.cos(), spot.outer_angle.cos()],
                    attenuation: [spot.attenuation_linear, spot.attenuation_quadratic],
                    shadow_view_proj: (spot.shadow_proj() * spot.shadow_view()).to_cols_array_2d(),
                });
            }
        }

        uniforms
    }
}