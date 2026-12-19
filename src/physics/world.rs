//! Physics world management using Jolt Physics (disabled - requires CMake)

// use jolt_physics::*;
use glam::{Vec3, Quat};
use anyhow::Result;
use std::collections::HashMap;
use tracing::info;

// Type definitions for physics layers (simplified since Jolt is disabled)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjectLayer(pub u8);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BroadPhaseLayer(pub u8);

impl BroadPhaseLayer {
    pub fn new(layer: u8) -> Self {
        Self(layer)
    }
}

#[derive(Debug, Default, Clone)]
#[allow(dead_code)]
pub struct BroadPhaseLayerInterface {
    num_layers: usize,
}

impl BroadPhaseLayerInterface {
    pub fn new() -> Self {
        Self { num_layers: 5 }
    }
}

#[derive(Debug, Default, Clone)]
pub struct ObjectVsBroadPhaseLayerFilter;

impl ObjectVsBroadPhaseLayerFilter {
    pub fn should_collide(&self, _layer: ObjectLayer, _broad_phase_layer: BroadPhaseLayer) -> bool {
        true
    }
}

#[derive(Debug, Default, Clone)]
pub struct ObjectLayerPairFilter;

impl ObjectLayerPairFilter {
    pub fn should_collide(&self, _layer1: ObjectLayer, _layer2: ObjectLayer) -> bool {
        true
    }
}

// Physics shapes (simplified - Jolt disabled)
#[derive(Debug, Clone, Copy)]
pub struct ShapeRef;

#[derive(Debug, Clone)]
pub struct Shape;

impl Shape {
    pub fn r#box(_half_extents: Vec3) -> ShapeRef { ShapeRef }
    pub fn sphere(_radius: f32) -> ShapeRef { ShapeRef }
    pub fn capsule(_half_height: f32, _radius: f32) -> ShapeRef { ShapeRef }
    pub fn cylinder(_half_height: f32, _radius: f32) -> ShapeRef { ShapeRef }
    pub fn convex_hull(_points: &[Vec3]) -> ShapeRef { ShapeRef }
    pub fn mesh(_vertices: &[Vec3], _indices: &[u32]) -> ShapeRef { ShapeRef }
    pub fn height_field(_heights: &[f32], _width: u32, _height: u32, _scale: Vec3) -> ShapeRef { ShapeRef }
}

// Shape creation helpers
pub mod shapes {
    use super::{ShapeRef, Shape};
    use glam::{Vec3, Quat};

    pub fn box_shape(half_extents: Vec3) -> ShapeRef {
        Shape::r#box(half_extents)
    }

    pub fn sphere_shape(radius: f32) -> ShapeRef {
        Shape::sphere(radius)
    }

    pub fn capsule_shape(half_height: f32, radius: f32) -> ShapeRef {
        Shape::capsule(half_height, radius)
    }

    pub fn cylinder_shape(half_height: f32, radius: f32) -> ShapeRef {
        Shape::cylinder(half_height, radius)
    }

    pub fn convex_hull_shape(points: &[Vec3]) -> ShapeRef {
        Shape::convex_hull(points)
    }

    pub fn mesh_shape(vertices: &[Vec3], indices: &[u32]) -> ShapeRef {
        Shape::mesh(vertices, indices)
    }

    pub fn heightfield_shape(heights: &[f32], width: u32, height: u32, scale: Vec3) -> ShapeRef {
        Shape::height_field(heights, width, height, scale)
    }

    pub fn compound_shape(_shapes: &[(ShapeRef, Vec3, Quat)]) -> ShapeRef {
        ShapeRef
    }
}

/// Physics configuration
#[derive(Debug, Clone)]
pub struct PhysicsConfig {
    pub gravity: Vec3,
    pub max_bodies: usize,
    pub max_body_pairs: usize,
    pub max_contact_constraints: usize,
    pub broad_phase_layer_interface: BroadPhaseLayerInterface,
    pub object_vs_broadphase_layer_filter: ObjectVsBroadPhaseLayerFilter,
    pub object_layer_pair_filter: ObjectLayerPairFilter,
    pub num_threads: usize,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            max_bodies: 65536,
            max_body_pairs: 65536,
            max_contact_constraints: 10240,
            broad_phase_layer_interface: BroadPhaseLayerInterface::default(),
            object_vs_broadphase_layer_filter: ObjectVsBroadPhaseLayerFilter::default(),
            object_layer_pair_filter: ObjectLayerPairFilter::default(),
            num_threads: num_cpus::get(),
        }
    }
}

/// Physics layers for collision filtering
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PhysicsLayer {
    Static = 0,
    Dynamic = 1,
    Vehicle = 2,
    Character = 3,
    Ragdoll = 4,
    Debris = 5,
    Water = 6,
    Trigger = 7,
    MaxLayers = 8,
}

impl PhysicsLayer {
    pub fn to_object_layer(&self) -> ObjectLayer {
        ObjectLayer(*self as u8)
    }

    pub fn to_broad_phase_layer(&self) -> BroadPhaseLayer {
        match self {
            PhysicsLayer::Static => BroadPhaseLayer::new(0),
            PhysicsLayer::Dynamic | PhysicsLayer::Vehicle | PhysicsLayer::Character => BroadPhaseLayer::new(1),
            PhysicsLayer::Ragdoll | PhysicsLayer::Debris => BroadPhaseLayer::new(2),
            PhysicsLayer::Water => BroadPhaseLayer::new(3),
            PhysicsLayer::Trigger => BroadPhaseLayer::new(4),
            PhysicsLayer::MaxLayers => BroadPhaseLayer::new(5),
        }
    }
}


// Type definitions for physics (simplified since Jolt is disabled)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BodyID(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionType {
    Static,
    Dynamic,
    Kinematic,
}

#[derive(Debug, Clone)]
pub struct PhysicsBody {
    pub id: BodyID,
    pub user_id: u64,
    pub layer: PhysicsLayer,
    pub motion_type: MotionType,
}

/// Physics world wrapper (simplified since Jolt is disabled)
#[allow(dead_code)]
pub struct PhysicsWorld {
    config: PhysicsConfig,
    bodies: HashMap<BodyID, PhysicsBody>,
    next_user_id: u64,
}

impl PhysicsWorld {
    pub fn new(config: PhysicsConfig) -> Result<Self> {
        info!("Initializing Physics (simplified - Jolt disabled)");

        Ok(Self {
            config,
            bodies: HashMap::new(),
            next_user_id: 1,
        })
    }

    /// Step the physics simulation (simplified)
    pub fn step(&mut self, delta_time: f32, _collision_steps: u32) {
        // Simplified physics step - no actual simulation
        let _ = delta_time;
    }

    /// Create a static rigid body (terrain, buildings)
    pub fn create_static_body(
        &mut self,
        _shape: ShapeRef,
        _position: Vec3,
        _rotation: Quat,
        layer: PhysicsLayer,
    ) -> BodyID {
        let body_id = BodyID(self.next_user_id);
        self.next_user_id += 1;

        let physics_body = PhysicsBody {
            id: body_id,
            user_id: self.next_user_id,
            layer,
            motion_type: MotionType::Static,
        };
        self.next_user_id += 1;
        self.bodies.insert(body_id, physics_body);

        body_id
    }

    /// Create a dynamic rigid body (simplified)
    pub fn create_dynamic_body(
        &mut self,
        _shape: ShapeRef,
        _position: Vec3,
        _rotation: Quat,
        layer: PhysicsLayer,
        _mass: f32,
    ) -> BodyID {
        let body_id = BodyID(self.next_user_id);
        self.next_user_id += 1;

        let physics_body = PhysicsBody {
            id: body_id,
            user_id: self.next_user_id,
            layer,
            motion_type: MotionType::Dynamic,
        };
        self.next_user_id += 1;
        self.bodies.insert(body_id, physics_body);

        body_id
    }

    /// Create a kinematic body
    pub fn create_kinematic_body(
        &mut self,
        _shape: ShapeRef,
        _position: Vec3,
        _rotation: Quat,
        layer: PhysicsLayer,
    ) -> BodyID {
        let body_id = BodyID(self.next_user_id);
        self.next_user_id += 1;

        let physics_body = PhysicsBody {
            id: body_id,
            user_id: self.next_user_id,
            layer,
            motion_type: MotionType::Kinematic,
        };
        self.next_user_id += 1;
        self.bodies.insert(body_id, physics_body);

        body_id
    }

    /// Remove a body
    pub fn remove_body(&mut self, body_id: BodyID) {
        self.bodies.remove(&body_id);
    }

    /// Get body position and rotation (simplified)
    pub fn get_body_transform(&self, body_id: BodyID) -> Option<(Vec3, Quat)> {
        self.bodies.get(&body_id).map(|_body| {
            // Return a dummy position for now
            (Vec3::ZERO, Quat::IDENTITY)
        })
    }

    /// Set body transform (for kinematic bodies) - simplified
    pub fn set_body_transform(&mut self, _body_id: BodyID, _position: Vec3, _rotation: Quat) {
        // No-op in simplified physics
    }

    /// Apply impulse to body - simplified
    pub fn apply_impulse(&mut self, _body_id: BodyID, _impulse: Vec3, _position: Vec3) {
        // No-op in simplified physics
    }

    /// Apply force to body - simplified
    pub fn apply_force(&mut self, _body_id: BodyID, _force: Vec3, _position: Vec3) {
        // No-op in simplified physics
    }

    /// Set body linear velocity - simplified
    pub fn set_linear_velocity(&mut self, _body_id: BodyID, _velocity: Vec3) {
        // No-op in simplified physics
    }

    /// Set body angular velocity - simplified
    pub fn set_angular_velocity(&mut self, _body_id: BodyID, _velocity: Vec3) {
        // No-op in simplified physics
    }

    /// Get body linear velocity - simplified
    pub fn get_linear_velocity(&self, _body_id: BodyID) -> Option<Vec3> {
        Some(Vec3::ZERO)
    }

    /// Get body angular velocity - simplified
    pub fn get_angular_velocity(&self, _body_id: BodyID) -> Option<Vec3> {
        Some(Vec3::ZERO)
    }

    /// Raycast - simplified
    pub fn raycast(&self, origin: Vec3, direction: Vec3, max_distance: f32, _layer_filter: Option<u64>) -> Option<RaycastResult> {
        // Simplified raycast - returns a dummy result for ground
        if direction.y < 0.0 {
            let fraction = (origin.y / (direction.y * max_distance)).abs().min(1.0);
            Some(RaycastResult {
                body_id: BodyID(0),
                position: origin + direction * fraction * max_distance,
                normal: Vec3::Y,
                fraction,
            })
        } else {
            None
        }
    }

    /// Cast sphere (for character controller) - simplified
    pub fn cast_sphere(&self, _center: Vec3, _radius: f32, _direction: Vec3, _max_distance: f32) -> Option<CastResult> {
        None
    }

    }


/// Raycast result
#[derive(Debug, Clone)]
pub struct RaycastResult {
    pub body_id: BodyID,
    pub position: Vec3,
    pub normal: Vec3,
    pub fraction: f32,
}

/// Shape cast result
#[derive(Debug, Clone)]
pub struct CastResult {
    pub body_id: BodyID,
    pub position: Vec3,
    pub normal: Vec3,
    pub fraction: f32,
}