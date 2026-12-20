//! Physics world backed by Rapier3D.
//!
//! The public API keeps the earlier names (`ShapeRef`, `BodyID`, `PhysicsLayer`, ...)
//! so gameplay, character and vehicle code can use it. Rapier uses its own glam
//! version (0.33), so vectors and rotations are converted at the boundary.

use anyhow::Result;
use glam::{Quat, Vec3};
use rapier3d::control::{CharacterLength, KinematicCharacterController};
use rapier3d::parry::query::ShapeCastOptions;
use rapier3d::parry::utils::Array2;
use rapier3d::pipeline::PhysicsWorld as RapierWorld;
use rapier3d::prelude::*;
use std::collections::HashMap;
use tracing::info;

// Rapier's math aliases (glam 0.33 types from parry)
type RVector = rapier3d::prelude::Vector;
type RRotation = rapier3d::prelude::Rotation;

fn rv(v: Vec3) -> RVector {
    RVector::new(v.x, v.y, v.z)
}

fn gv(v: RVector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn rq(q: Quat) -> RRotation {
    RRotation::from_xyzw(q.x, q.y, q.z, q.w)
}

fn gq(r: &RRotation) -> Quat {
    Quat::from_xyzw(r.x, r.y, r.z, r.w)
}

// Type definitions for physics layers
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
pub struct BroadPhaseLayerInterface {
    #[allow(dead_code)]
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

/// Physics shape handle. Wraps a Rapier shared shape.
#[derive(Debug, Clone)]
pub struct ShapeRef(pub(crate) SharedShape);

/// Shape constructors
pub struct Shape;

impl Shape {
    pub fn r#box(half_extents: Vec3) -> ShapeRef {
        ShapeRef(SharedShape::cuboid(half_extents.x.max(0.001), half_extents.y.max(0.001), half_extents.z.max(0.001)))
    }

    pub fn sphere(radius: f32) -> ShapeRef {
        ShapeRef(SharedShape::ball(radius.max(0.001)))
    }

    pub fn capsule(half_height: f32, radius: f32) -> ShapeRef {
        ShapeRef(SharedShape::capsule_y(half_height.max(0.001), radius.max(0.001)))
    }

    pub fn cylinder(half_height: f32, radius: f32) -> ShapeRef {
        ShapeRef(SharedShape::cylinder(half_height.max(0.001), radius.max(0.001)))
    }

    pub fn convex_hull(points: &[Vec3]) -> ShapeRef {
        let pts: Vec<RVector> = points.iter().map(|p| rv(*p)).collect();
        ShapeRef(SharedShape::convex_hull(&pts).unwrap_or_else(|| SharedShape::ball(0.5)))
    }

    pub fn mesh(vertices: &[Vec3], indices: &[u32]) -> ShapeRef {
        let verts: Vec<RVector> = vertices.iter().map(|v| rv(*v)).collect();
        let tris: Vec<[u32; 3]> = indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        ShapeRef(SharedShape::trimesh(verts, tris).unwrap_or_else(|_| SharedShape::ball(0.5)))
    }

    /// Height field shape.
    /// `heights` is row-major in x: `heights[z * width + x]`.
    /// The field spans `-scale/2 .. scale/2` in x and z around the body position;
    /// height values are multiplied by `scale.y`.
    pub fn height_field(heights: &[f32], width: u32, height: u32, scale: Vec3) -> ShapeRef {
        let rows = height.max(2) as usize; // rows advance along z
        let cols = width.max(2) as usize; // columns advance along x
        // Array2 is column-major: data[i + j * nrows] = heights_zx[(row i = z, col j = x)]
        let mut data = Vec::with_capacity(rows * cols);
        for x in 0..cols {
            for z in 0..rows {
                data.push(*heights.get(z * cols + x).unwrap_or(&0.0));
            }
        }
        let array = Array2::new(rows, cols, data);
        ShapeRef(SharedShape::heightfield(array, rv(scale)))
    }

    pub fn compound(shapes: &[(ShapeRef, Vec3, Quat)]) -> ShapeRef {
        let parts: Vec<(Pose, SharedShape)> = shapes
            .iter()
            .map(|(s, pos, rot)| (Pose::from_parts(rv(*pos), rq(*rot)), s.0.clone()))
            .collect();
        ShapeRef(SharedShape::compound(parts))
    }
}

// Shape creation helpers
pub mod shapes {
    use super::{Shape, ShapeRef};
    use glam::{Quat, Vec3};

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

    pub fn compound_shape(shapes: &[(ShapeRef, Vec3, Quat)]) -> ShapeRef {
        Shape::compound(shapes)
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
    /// Bit for this layer in a layer mask (`1 << layer index`).
    pub const fn bit(self) -> u32 {
        1u32 << (self as u8)
    }

    /// Layer mask helper for raycasts and queries.
    pub const fn mask(self) -> u64 {
        self.bit() as u64
    }

    /// Bit mask of layers that bodies on this layer collide with.
    pub const fn collision_mask(self) -> u32 {
        let static_bit = PhysicsLayer::Static.bit();
        let dynamic_bit = PhysicsLayer::Dynamic.bit();
        let vehicle_bit = PhysicsLayer::Vehicle.bit();
        let character_bit = PhysicsLayer::Character.bit();
        let ragdoll_bit = PhysicsLayer::Ragdoll.bit();
        let debris_bit = PhysicsLayer::Debris.bit();
        let solid_world = static_bit | dynamic_bit | vehicle_bit | character_bit | ragdoll_bit | debris_bit;
        match self {
            PhysicsLayer::Static => dynamic_bit | vehicle_bit | character_bit | ragdoll_bit | debris_bit,
            PhysicsLayer::Dynamic => solid_world,
            PhysicsLayer::Vehicle => solid_world,
            PhysicsLayer::Character => solid_world,
            PhysicsLayer::Ragdoll => static_bit | dynamic_bit | vehicle_bit | character_bit | debris_bit,
            PhysicsLayer::Debris => solid_world,
            // Water and trigger volumes are sensors: they can be found by queries but do not
            // block bodies (the sensor flag disables contact resolution).
            PhysicsLayer::Water | PhysicsLayer::Trigger => solid_world,
            PhysicsLayer::MaxLayers => 0,
        }
    }

    /// Rapier collision groups for a collider on this layer.
    pub fn collision_groups(self) -> InteractionGroups {
        InteractionGroups::new(
            Group::from_bits_truncate(self.bit()),
            Group::from_bits_truncate(self.collision_mask()),
            InteractionTestMode::And,
        )
    }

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

/// Body handle used by the engine. Maps to a Rapier `RigidBodyHandle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BodyID(pub u64);

/// Joint handle used by the engine. Maps to a Rapier `ImpulseJointHandle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JointID(pub u64);

#[derive(Debug, Clone, Copy)]
struct JointRecord {
    handle: ImpulseJointHandle,
    body1: BodyID,
    body2: BodyID,
}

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

/// Result of moving a character body one step.
#[derive(Debug, Clone, Copy)]
pub struct CharacterMoveResult {
    /// Actual displacement after collisions and sliding.
    pub translation: Vec3,
    /// True when the character touches the ground.
    pub grounded: bool,
}

/// Physics world wrapper around Rapier3D.
pub struct PhysicsWorld {
    config: PhysicsConfig,
    world: RapierWorld,
    bodies: HashMap<BodyID, PhysicsBody>,
    handles: HashMap<BodyID, RigidBodyHandle>,
    colliders: HashMap<BodyID, ColliderHandle>,
    reverse: HashMap<RigidBodyHandle, BodyID>,
    joints: HashMap<JointID, JointRecord>,
    next_user_id: u64,
    next_joint_id: u64,
}

impl PhysicsWorld {
    pub fn new(config: PhysicsConfig) -> Result<Self> {
        info!("Initializing physics world (Rapier3D)");

        let mut world = RapierWorld::new();
        world.gravity = rv(config.gravity);
        world.integration_parameters.dt = 1.0 / 60.0;

        Ok(Self {
            config,
            world,
            bodies: HashMap::new(),
            handles: HashMap::new(),
            colliders: HashMap::new(),
            reverse: HashMap::new(),
            joints: HashMap::new(),
            next_user_id: 1,
            next_joint_id: 1,
        })
    }

    /// Access the gravity vector.
    pub fn gravity(&self) -> Vec3 {
        self.config.gravity
    }

    /// Step the physics simulation. `collision_steps` splits one frame into
    /// smaller substeps so fast bodies are less likely to tunnel.
    pub fn step(&mut self, delta_time: f32, collision_steps: u32) {
        let steps = collision_steps.max(1);
        let sub_dt = if delta_time > 0.0 {
            delta_time / steps as f32
        } else {
            self.world.integration_parameters.dt / steps as f32
        };
        self.world.integration_parameters.dt = sub_dt;
        for _ in 0..steps {
            self.world.step();
        }
    }

    /// Insert a rigid body with one collider and return both handles.
    fn insert_body(
        &mut self,
        builder: RigidBodyBuilder,
        shape: ShapeRef,
        mass: Option<f32>,
        layer: PhysicsLayer,
        motion_type: MotionType,
    ) -> BodyID {
        let body: RigidBody = builder.into();
        let body_handle = self.world.bodies.insert(body);

        let is_sensor = matches!(layer, PhysicsLayer::Water | PhysicsLayer::Trigger);
        let mut collider_builder = ColliderBuilder::new(shape.0)
            .collision_groups(layer.collision_groups())
            .sensor(is_sensor);
        if let Some(m) = mass {
            collider_builder = collider_builder.mass(m.max(0.001));
        }
        let collider = collider_builder.build();
        let collider_handle = self.world.colliders.insert_with_parent(collider, body_handle, &mut self.world.bodies);

        let id = BodyID(self.next_user_id);
        self.next_user_id += 1;
        let body_meta = PhysicsBody {
            id,
            user_id: id.0,
            layer,
            motion_type,
        };

        self.bodies.insert(id, body_meta);
        self.handles.insert(id, body_handle);
        self.colliders.insert(id, collider_handle);
        self.reverse.insert(body_handle, id);
        id
    }

    /// Create a static rigid body (terrain, buildings)
    pub fn create_static_body(&mut self, shape: ShapeRef, position: Vec3, rotation: Quat, layer: PhysicsLayer) -> BodyID {
        let builder = RigidBodyBuilder::fixed().pose(Pose::from_parts(rv(position), rq(rotation)));
        self.insert_body(builder, shape, None, layer, MotionType::Static)
    }

    /// Create a dynamic rigid body
    pub fn create_dynamic_body(
        &mut self,
        shape: ShapeRef,
        position: Vec3,
        rotation: Quat,
        layer: PhysicsLayer,
        mass: f32,
    ) -> BodyID {
        let builder = RigidBodyBuilder::dynamic().pose(Pose::from_parts(rv(position), rq(rotation)));
        // Set the collider mass directly so the shape has the requested mass and inertia.
        self.insert_body(builder, shape, Some(mass.max(0.01)), layer, MotionType::Dynamic)
    }

    /// Create a kinematic (position based) body. Used by the character controller.
    pub fn create_kinematic_body(&mut self, shape: ShapeRef, position: Vec3, rotation: Quat, layer: PhysicsLayer) -> BodyID {
        let builder = RigidBodyBuilder::kinematic_position_based().pose(Pose::from_parts(rv(position), rq(rotation)));
        self.insert_body(builder, shape, None, layer, MotionType::Kinematic)
    }

    /// Remove a body (and its collider and any joints attached to it)
    pub fn remove_body(&mut self, body_id: BodyID) {
        let attached: Vec<JointID> = self
            .joints
            .iter()
            .filter(|(_, joint)| joint.body1 == body_id || joint.body2 == body_id)
            .map(|(id, _)| *id)
            .collect();
        for joint_id in attached {
            self.remove_joint(joint_id);
        }
        if let Some(handle) = self.handles.remove(&body_id) {
            self.world.remove_body(handle);
            self.reverse.remove(&handle);
        }
        self.colliders.remove(&body_id);
        self.bodies.remove(&body_id);
    }

    /// Enable or disable a body and its collider (for example while a character is in a car).
    pub fn set_body_enabled(&mut self, body_id: BodyID, enabled: bool) {
        if let Some(handle) = self.handles.get(&body_id) {
            if let Some(body) = self.world.bodies.get_mut(*handle) {
                body.set_enabled(enabled);
            }
        }
        if let Some(collider_handle) = self.colliders.get(&body_id) {
            if let Some(collider) = self.world.colliders.get_mut(*collider_handle) {
                collider.set_enabled(enabled);
            }
        }
    }

    /// Replace the collision shape of an existing body (used for crouching).
    pub fn set_collider_shape(&mut self, body_id: BodyID, shape: &ShapeRef) {
        if let Some(collider_handle) = self.colliders.get(&body_id) {
            if let Some(collider) = self.world.colliders.get_mut(*collider_handle) {
                collider.set_shape(shape.0.clone());
            }
        }
    }

    /// True when `shape` at the given pose overlaps any matching collider.
    pub fn shape_intersects(
        &self,
        shape: &ShapeRef,
        position: Vec3,
        rotation: Quat,
        exclude: Option<BodyID>,
        layer_filter: Option<u64>,
    ) -> bool {
        let mut filter = Self::query_filter(layer_filter);
        if let Some(body_id) = exclude {
            if let Some(collider) = self.colliders.get(&body_id) {
                filter = filter.exclude_collider(*collider);
            }
            if let Some(handle) = self.handles.get(&body_id) {
                filter = filter.exclude_rigid_body(*handle);
            }
        }
        let pose = Pose::from_parts(rv(position), rq(rotation));
        self.world
            .query_pipeline_with_filter(filter)
            .intersect_shape(pose, &*shape.0)
            .next()
            .is_some()
    }

    /// Create a ball-and-socket joint between two bodies.
    pub fn create_spherical_joint(
        &mut self,
        body1: BodyID,
        body2: BodyID,
        local_anchor1: Vec3,
        local_anchor2: Vec3,
    ) -> Option<JointID> {
        let h1 = *self.handles.get(&body1)?;
        let h2 = *self.handles.get(&body2)?;
        let joint = SphericalJointBuilder::new()
            .local_anchor1(rv(local_anchor1))
            .local_anchor2(rv(local_anchor2))
            .contacts_enabled(false)
            .build();
        let handle = self.world.impulse_joints.insert(h1, h2, joint, true);
        let id = JointID(self.next_joint_id);
        self.next_joint_id += 1;
        self.joints.insert(id, JointRecord { handle, body1, body2 });
        Some(id)
    }

    /// Remove a joint. Returns true when the joint existed.
    pub fn remove_joint(&mut self, joint_id: JointID) -> bool {
        let Some(record) = self.joints.remove(&joint_id) else { return false };
        self.world.impulse_joints.remove(record.handle, true).is_some()
    }

    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    /// Remove a body and all joints, returning true if it existed.
    pub fn remove_body_and_joints(&mut self, body_id: BodyID) -> bool {
        let existed = self.bodies.contains_key(&body_id);
        self.remove_body(body_id);
        existed
    }

    fn query_filter(layer_filter: Option<u64>) -> QueryFilter<'static> {
        let mut filter = QueryFilter::default();
        if let Some(mask) = layer_filter {
            filter = filter.groups(InteractionGroups::new(
                Group::ALL,
                Group::from_bits_truncate(mask as u32),
                InteractionTestMode::And,
            ));
        }
        filter
    }

    /// Get body position and rotation
    pub fn get_body_transform(&self, body_id: BodyID) -> Option<(Vec3, Quat)> {
        let handle = self.handles.get(&body_id)?;
        let body = self.world.bodies.get(*handle)?;
        Some((gv(body.translation()), gq(body.rotation())))
    }

    /// Move every body by `delta` in local space (floating-origin rebase).
    /// Rotations, velocities and joint anchors stay unchanged.
    pub fn translate_all(&mut self, delta: Vec3) {
        if delta == Vec3::ZERO {
            return;
        }
        let bodies = &mut self.world.bodies;
        for &handle in self.handles.values() {
            if let Some(body) = bodies.get_mut(handle) {
                let position = gv(body.translation()) + delta;
                let rotation = gq(body.rotation());
                body.set_position(Pose::from_parts(rv(position), rq(rotation)), true);
            }
        }
        self.world.bodies.propagate_modified_body_positions_to_colliders(&mut self.world.colliders);

        // Rapier 0.36 answers queries from the broad-phase BVH, and a body move does not
        // refresh it. Re-insert every collider AABB now so raycasts and character moves
        // directly after a rebase see the new local positions.
        let params = self.world.integration_parameters;
        let broad_phase = &mut self.world.broad_phase;
        for (handle, collider) in self.world.colliders.iter() {
            let aabb = collider.compute_broad_phase_aabb(&params, &self.world.bodies);
            if aabb.mins.is_finite() && aabb.maxs.is_finite() {
                broad_phase.set_aabb(&params, handle, aabb);
            }
        }
    }

    /// Set body transform (for kinematic bodies and teleports)
    pub fn set_body_transform(&mut self, body_id: BodyID, position: Vec3, rotation: Quat) {
        if let Some(handle) = self.handles.get(&body_id) {
            if let Some(body) = self.world.bodies.get_mut(*handle) {
                body.set_position(Pose::from_parts(rv(position), rq(rotation)), true);
            }
        }
    }

    /// Apply an impulse at a world point
    pub fn apply_impulse(&mut self, body_id: BodyID, impulse: Vec3, position: Vec3) {
        if let Some(handle) = self.handles.get(&body_id) {
            if let Some(body) = self.world.bodies.get_mut(*handle) {
                body.apply_impulse_at_point(rv(impulse), rv(position), true);
            }
        }
    }

    /// Apply a force at a world point (stays until `reset_forces`)
    pub fn apply_force(&mut self, body_id: BodyID, force: Vec3, position: Vec3) {
        if let Some(handle) = self.handles.get(&body_id) {
            if let Some(body) = self.world.bodies.get_mut(*handle) {
                body.add_force_at_point(rv(force), rv(position), true);
            }
        }
    }

    /// Clear accumulated forces and torques on a body
    pub fn reset_forces(&mut self, body_id: BodyID) {
        if let Some(handle) = self.handles.get(&body_id) {
            if let Some(body) = self.world.bodies.get_mut(*handle) {
                body.reset_forces(true);
                body.reset_torques(true);
            }
        }
    }

    /// Set body linear velocity
    pub fn set_linear_velocity(&mut self, body_id: BodyID, velocity: Vec3) {
        if let Some(handle) = self.handles.get(&body_id) {
            if let Some(body) = self.world.bodies.get_mut(*handle) {
                body.set_linvel(rv(velocity), true);
            }
        }
    }

    /// Set body angular velocity
    pub fn set_angular_velocity(&mut self, body_id: BodyID, velocity: Vec3) {
        if let Some(handle) = self.handles.get(&body_id) {
            if let Some(body) = self.world.bodies.get_mut(*handle) {
                body.set_angvel(rv(velocity), true);
            }
        }
    }

    /// Get body linear velocity
    pub fn get_linear_velocity(&self, body_id: BodyID) -> Option<Vec3> {
        let handle = self.handles.get(&body_id)?;
        let body = self.world.bodies.get(*handle)?;
        Some(gv(body.linvel()))
    }

    /// Get body angular velocity
    pub fn get_angular_velocity(&self, body_id: BodyID) -> Option<Vec3> {
        let handle = self.handles.get(&body_id)?;
        let body = self.world.bodies.get(*handle)?;
        Some(gv(body.angvel()))
    }

    /// Velocity of the body at a world point (rigid body formula v + w x r)
    pub fn velocity_at_point(&self, body_id: BodyID, point: Vec3) -> Vec3 {
        let Some(handle) = self.handles.get(&body_id) else { return Vec3::ZERO };
        let Some(body) = self.world.bodies.get(*handle) else { return Vec3::ZERO };
        let lin = gv(body.linvel());
        let ang = gv(body.angvel());
        let r = point - gv(body.translation());
        lin + ang.cross(r)
    }

    /// Raycast against colliders. `layer_filter` is a bit mask of `PhysicsLayer::bit`.
    /// Returns the first hit.
    pub fn raycast(&self, origin: Vec3, direction: Vec3, max_distance: f32, layer_filter: Option<u64>) -> Option<RaycastResult> {
        let dir = direction.normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        let ray = Ray::new(rv(origin), rv(dir));
        let filter = Self::query_filter(layer_filter);
        let (collider_handle, hit) = self.world.cast_ray_and_get_normal(&ray, max_distance, true, filter)?;
        let body_id = self
            .world
            .colliders
            .get(collider_handle)
            .and_then(|c| c.parent())
            .and_then(|h| self.reverse.get(&h).copied())
            .unwrap_or(BodyID(0));
        let fraction = (hit.time_of_impact / max_distance).clamp(0.0, 1.0);
        Some(RaycastResult {
            body_id,
            position: origin + dir * hit.time_of_impact,
            normal: gv(hit.normal),
            fraction,
        })
    }

    /// Raycast that ignores one body (for wheels and similar self-checks)
    pub fn raycast_excluding(&self, origin: Vec3, direction: Vec3, max_distance: f32, exclude: BodyID) -> Option<RaycastResult> {
        let dir = direction.normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        let ray = Ray::new(rv(origin), rv(dir));
        let mut filter = QueryFilter::default().exclude_sensors();
        if let Some(h) = self.handles.get(&exclude) {
            filter.exclude_rigid_body = Some(*h);
        }
        let (collider_handle, hit) = self.world.cast_ray_and_get_normal(&ray, max_distance, true, filter)?;
        let body_id = self
            .world
            .colliders
            .get(collider_handle)
            .and_then(|c| c.parent())
            .and_then(|h| self.reverse.get(&h).copied())
            .unwrap_or(BodyID(0));
        let fraction = (hit.time_of_impact / max_distance).clamp(0.0, 1.0);
        Some(RaycastResult {
            body_id,
            position: origin + dir * hit.time_of_impact,
            normal: gv(hit.normal),
            fraction,
        })
    }

    /// Cast a sphere through the world
    pub fn cast_sphere(&self, center: Vec3, radius: f32, direction: Vec3, max_distance: f32) -> Option<CastResult> {
        self.cast_sphere_filtered(center, radius, direction, max_distance, None)
    }

    /// Cast a sphere through the world with an optional layer mask.
    pub fn cast_sphere_filtered(
        &self,
        center: Vec3,
        radius: f32,
        direction: Vec3,
        max_distance: f32,
        layer_filter: Option<u64>,
    ) -> Option<CastResult> {
        let dir = direction.normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        let shape = SharedShape::ball(radius.max(0.001));
        let pose = Pose::from_translation(rv(center));
        let options = ShapeCastOptions::with_max_time_of_impact(max_distance);
        let filter = Self::query_filter(layer_filter);
        let (collider_handle, hit) = self
            .world
            .cast_shape(&pose, rv(dir), &*shape, options, filter)?;
        let body_id = self
            .world
            .colliders
            .get(collider_handle)
            .and_then(|c| c.parent())
            .and_then(|h| self.reverse.get(&h).copied())
            .unwrap_or(BodyID(0));
        let fraction = (hit.time_of_impact / max_distance).clamp(0.0, 1.0);
        Some(CastResult {
            body_id,
            position: center + dir * hit.time_of_impact,
            normal: gv(hit.normal1),
            fraction,
        })
    }

    /// Move a character body with the Rapier kinematic character controller.
    /// The body must be kinematic position based (see `create_kinematic_body`).
    pub fn move_character(
        &mut self,
        body_id: BodyID,
        controller: &KinematicCharacterController,
        shape: &ShapeRef,
        desired_translation: Vec3,
        dt: f32,
    ) -> CharacterMoveResult {
        let Some(&handle) = self.handles.get(&body_id) else {
            return CharacterMoveResult { translation: Vec3::ZERO, grounded: false };
        };
        let Some(body) = self.world.bodies.get(handle) else {
            return CharacterMoveResult { translation: Vec3::ZERO, grounded: false };
        };
        let start_pose = *body.position();
        let collider = self.colliders.get(&body_id).copied();

        // Run the shape-cast movement against solid world colliders except the character itself
        let mut filter = QueryFilter::default()
            .groups(InteractionGroups::new(
                Group::ALL,
                Group::from_bits_truncate(PhysicsLayer::Character.collision_mask()),
                InteractionTestMode::And,
            ))
            .exclude_sensors();
        filter.exclude_collider = collider;
        let movement = {
            let queries = self.world.query_pipeline_with_filter(filter);
            controller.move_shape(
                dt,
                &queries,
                &*shape.0,
                &start_pose,
                rv(desired_translation),
                |_| {},
            )
        };

        let new_translation = start_pose.translation + movement.translation;
        if let Some(body) = self.world.bodies.get_mut(handle) {
            body.set_next_kinematic_translation(new_translation);
        }

        CharacterMoveResult {
            translation: gv(movement.translation),
            grounded: movement.grounded,
        }
    }

    /// Build a height field collider from a grid of heights (row-major: index = z * width + x)
    /// and add it as a static body at the world origin.
    /// `size` is the world size in x and z.
    pub fn add_heightfield(&mut self, heights: &[f32], width: u32, height: u32, size: f32, scale_y: f32) -> BodyID {
        let shape = Shape::height_field(heights, width, height, Vec3::new(size, scale_y, size));
        self.create_static_body(shape, Vec3::ZERO, Quat::IDENTITY, PhysicsLayer::Static)
    }

    /// Number of live bodies
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// True if the body still exists
    pub fn contains_body(&self, body_id: BodyID) -> bool {
        self.bodies.contains_key(&body_id)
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

/// Default character controller settings for a character of the given height.
pub fn default_character_controller(max_slope_angle: f32, step_height: f32) -> KinematicCharacterController {
    KinematicCharacterController {
        offset: CharacterLength::Absolute(0.02),
        slide: true,
        autostep: Some(rapier3d::control::CharacterAutostep {
            max_height: CharacterLength::Absolute(step_height),
            min_width: CharacterLength::Absolute(0.1),
            include_dynamic_bodies: true,
        }),
        max_slope_climb_angle: max_slope_angle,
        // Only slopes too steep to climb should slide. Walkable slopes must hold the character still.
        min_slope_slide_angle: max_slope_angle,
        snap_to_ground: Some(CharacterLength::Absolute(0.3)),
        ..Default::default()
    }
}
