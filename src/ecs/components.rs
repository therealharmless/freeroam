//! ECS Components

use glam::{Vec3, Quat, Mat4};
use std::collections::HashMap;
use slotmap::SlotMap;

/// Component trait
pub trait Component: Send + Sync + 'static {}

slotmap::new_key_type! { pub struct Entity; }

/// Transform component
#[derive(Debug, Clone)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub dirty: bool,
    pub world_matrix: Mat4,
    pub parent: Option<Entity>,
    pub children: Vec<Entity>,
}

impl Transform {
    pub fn new() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            dirty: true,
            world_matrix: Mat4::IDENTITY,
            parent: None,
            children: Vec::new(),
        }
    }

    pub fn from_position(position: Vec3) -> Self {
        let mut t = Self::new();
        t.position = position;
        t
    }

    pub fn world_matrix(&mut self) -> Mat4 {
        if self.dirty {
            self.world_matrix = Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position);
            self.dirty = false;
        }
        self.world_matrix
    }

    pub fn set_position(&mut self, position: Vec3) {
        self.position = position;
        self.dirty = true;
    }

    pub fn set_rotation(&mut self, rotation: Quat) {
        self.rotation = rotation;
        self.dirty = true;
    }

    pub fn set_scale(&mut self, scale: Vec3) {
        self.scale = scale;
        self.dirty = true;
    }

    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for Transform {}

/// Velocity component
#[derive(Debug, Clone, Copy)]
pub struct Velocity {
    pub linear: Vec3,
    pub angular: Vec3,
}

impl Velocity {
    pub fn new() -> Self {
        Self { linear: Vec3::ZERO, angular: Vec3::ZERO }
    }
}

impl Default for Velocity {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for Velocity {}

/// Rigid body component
#[derive(Debug, Clone, Copy)]
pub struct RigidBody {
    pub mass: f32,
    pub inertia: Vec3,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub is_kinematic: bool,
    pub is_static: bool,
    pub physics_body_id: Option<u64>, // Reference to physics engine body
}

impl RigidBody {
    pub fn new(mass: f32) -> Self {
        Self {
            mass,
            inertia: Vec3::ONE,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            is_kinematic: false,
            is_static: false,
            physics_body_id: None,
        }
    }

    pub fn static_body() -> Self {
        let mut body = Self::new(0.0);
        body.is_static = true;
        body
    }

    pub fn kinematic_body() -> Self {
        let mut body = Self::new(0.0);
        body.is_kinematic = true;
        body
    }
}

impl Default for RigidBody {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl Component for RigidBody {}

/// Collider component
#[derive(Debug, Clone)]
pub struct Collider {
    pub shape: ColliderShape,
    pub offset: Vec3,
    pub rotation: Quat,
    pub friction: f32,
    pub restitution: f32,
    pub is_trigger: bool,
    pub collision_layers: u32,
    pub collision_mask: u32,
    pub physics_collider_id: Option<u64>,
}

#[derive(Debug, Clone)]
pub enum ColliderShape {
    Box { half_extents: Vec3 },
    Sphere { radius: f32 },
    Capsule { half_height: f32, radius: f32 },
    Cylinder { half_height: f32, radius: f32 },
    ConvexHull { points: Vec<Vec3> },
    Mesh { vertices: Vec<Vec3>, indices: Vec<u32> },
    HeightField { data: Vec<f32>, size: Vec3 },
}

impl Collider {
    pub fn box_shape(half_extents: Vec3) -> Self {
        Self {
            shape: ColliderShape::Box { half_extents },
            offset: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            friction: 0.5,
            restitution: 0.0,
            is_trigger: false,
            collision_layers: 1,
            collision_mask: !0,
            physics_collider_id: None,
        }
    }

    pub fn sphere(radius: f32) -> Self {
        Self {
            shape: ColliderShape::Sphere { radius },
            offset: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            friction: 0.5,
            restitution: 0.0,
            is_trigger: false,
            collision_layers: 1,
            collision_mask: !0,
            physics_collider_id: None,
        }
    }

    pub fn capsule(half_height: f32, radius: f32) -> Self {
        Self {
            shape: ColliderShape::Capsule { half_height, radius },
            offset: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            friction: 0.5,
            restitution: 0.0,
            is_trigger: false,
            collision_layers: 1,
            collision_mask: !0,
            physics_collider_id: None,
        }
    }
}

impl Component for Collider {}

/// Mesh renderer component
#[derive(Debug, Clone)]
pub struct MeshRenderer {
    pub mesh_path: String,
    pub material_path: String,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
    pub static_batching: bool,
    pub lod_bias: f32,
    pub render_layers: u32,
}

impl MeshRenderer {
    pub fn new(mesh_path: &str, material_path: &str) -> Self {
        Self {
            mesh_path: mesh_path.to_string(),
            material_path: material_path.to_string(),
            cast_shadows: true,
            receive_shadows: true,
            static_batching: false,
            lod_bias: 0.0,
            render_layers: 1,
        }
    }
}

impl Component for MeshRenderer {}

/// Light component
#[derive(Debug, Clone, Copy)]
pub struct Light {
    pub light_type: LightType,
    pub color: Vec3,
    pub intensity: f32,
    pub range: f32,
    pub spot_angle: f32,
    pub cast_shadows: bool,
    pub shadow_bias: f32,
    pub shadow_normal_bias: f32,
    pub volumetric: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightType {
    Directional,
    Point,
    Spot,
    Area,
}

impl Light {
    pub fn directional(direction: Vec3, color: Vec3, intensity: f32) -> Self {
        Self {
            light_type: LightType::Directional,
            color,
            intensity,
            range: 0.0,
            spot_angle: 0.0,
            cast_shadows: true,
            shadow_bias: 0.005,
            shadow_normal_bias: 0.01,
            volumetric: false,
        }
    }

    pub fn point(position: Vec3, color: Vec3, intensity: f32, range: f32) -> Self {
        Self {
            light_type: LightType::Point,
            color,
            intensity,
            range,
            spot_angle: 0.0,
            cast_shadows: true,
            shadow_bias: 0.005,
            shadow_normal_bias: 0.01,
            volumetric: false,
        }
    }

    pub fn spot(position: Vec3, direction: Vec3, color: Vec3, intensity: f32, range: f32, angle: f32) -> Self {
        Self {
            light_type: LightType::Spot,
            color,
            intensity,
            range,
            spot_angle: angle,
            cast_shadows: true,
            shadow_bias: 0.005,
            shadow_normal_bias: 0.01,
            volumetric: false,
        }
    }
}

impl Component for Light {}

/// Camera component (projection settings for ECS)
#[derive(Debug, Clone)]
pub struct CameraComponent {
    pub fov: f32,
    pub near: f32,
    pub far: f32,
    pub aspect: f32,
    pub orthographic: bool,
    pub ortho_size: f32,
    pub render_layers: u32,
    pub hdr: bool,
    pub exposure: f32,
}

impl CameraComponent {
    pub fn perspective(fov: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self {
            fov,
            near,
            far,
            aspect,
            orthographic: false,
            ortho_size: 10.0,
            render_layers: 1,
            hdr: true,
            exposure: 1.0,
        }
    }

    pub fn orthographic(size: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self {
            fov: 0.0,
            near,
            far,
            aspect,
            orthographic: true,
            ortho_size: size,
            render_layers: 1,
            hdr: true,
            exposure: 1.0,
        }
    }
}

impl Component for CameraComponent {}

/// Audio source component
#[derive(Debug, Clone)]
pub struct AudioSource {
    pub clip: String,
    pub volume: f32,
    pub pitch: f32,
    pub looping: bool,
    pub play_on_awake: bool,
    pub playing: bool,
    pub spatial: bool,
    pub min_distance: f32,
    pub max_distance: f32,
    pub doppler_level: f32,
    pub spread: f32,
    pub priority: u8,
}

impl AudioSource {
    pub fn new(clip: &str) -> Self {
        Self {
            clip: clip.to_string(),
            volume: 1.0,
            pitch: 1.0,
            looping: false,
            play_on_awake: false,
            playing: false,
            spatial: true,
            min_distance: 1.0,
            max_distance: 100.0,
            doppler_level: 1.0,
            spread: 0.0,
            priority: 128,
        }
    }
}

impl Component for AudioSource {}

/// Audio listener component
#[derive(Debug, Clone, Copy)]
pub struct AudioListener {
    pub volume: f32,
    pub paused: bool,
}

impl Default for AudioListener {
    fn default() -> Self {
        Self { volume: 1.0, paused: false }
    }
}

impl Component for AudioListener {}

/// Animation component
#[derive(Debug, Clone)]
pub struct Animation {
    pub clips: HashMap<String, AnimationClip>,
    pub current_clip: Option<String>,
    pub playback_speed: f32,
    pub crossfade_time: f32,
    pub auto_play: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub frame_rate: f32,
    pub looped: bool,
    pub events: Vec<AnimationEvent>,
}

#[derive(Debug, Clone)]
pub struct AnimationEvent {
    pub time: f32,
    pub name: String,
    pub data: String,
}

impl Animation {
    pub fn new() -> Self {
        Self {
            clips: HashMap::new(),
            current_clip: None,
            playback_speed: 1.0,
            crossfade_time: 0.2,
            auto_play: None,
        }
    }

    pub fn add_clip(&mut self, clip: AnimationClip) {
        self.clips.insert(clip.name.clone(), clip);
    }

    pub fn play(&mut self, name: &str) {
        if self.clips.contains_key(name) {
            self.current_clip = Some(name.to_string());
        }
    }
}

impl Component for Animation {}

/// Skinned mesh renderer
#[derive(Debug, Clone)]
pub struct SkinnedMeshRenderer {
    pub mesh_path: String,
    pub material_paths: Vec<String>,
    pub bones: Vec<String>,
    pub root_bone: String,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
    pub update_when_offscreen: bool,
}

impl Component for SkinnedMeshRenderer {}

/// Particle system component
#[derive(Debug, Clone)]
pub struct ParticleSystem {
    pub template: String,
    pub playing: bool,
    pub looped: bool,
    pub duration: f32,
    pub simulation_space: ParticleSpace,
    pub max_particles: u32,
    pub emission_rate: f32,
    pub start_lifetime: (f32, f32),
    pub start_speed: (f32, f32),
    pub start_size: (f32, f32),
    pub start_color: (Vec3, Vec3),
    pub gravity_modifier: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParticleSpace {
    Local,
    World,
}

impl Component for ParticleSystem {}

/// Navigation agent component
#[derive(Debug, Clone)]
pub struct NavAgent {
    pub radius: f32,
    pub height: f32,
    pub max_speed: f32,
    pub acceleration: f32,
    pub angular_speed: f32,
    pub stop_distance: f32,
    pub auto_traverse_off_mesh_link: bool,
    pub avoidance_priority: i32,
    pub path: Option<Vec<Vec3>>,
    pub current_waypoint: usize,
}

impl NavAgent {
    pub fn new(radius: f32, height: f32) -> Self {
        Self {
            radius,
            height,
            max_speed: 5.0,
            acceleration: 8.0,
            angular_speed: 120.0,
            stop_distance: 0.5,
            auto_traverse_off_mesh_link: true,
            avoidance_priority: 50,
            path: None,
            current_waypoint: 0,
        }
    }
}

impl Component for NavAgent {}

/// AI behavior component
#[derive(Debug, Clone)]
pub struct AIBehavior {
    pub behavior_tree: String,
    pub blackboard: HashMap<String, String>,
    pub active: bool,
    pub update_interval: f32,
    pub timer: f32,
}

impl AIBehavior {
    pub fn new(behavior_tree: &str) -> Self {
        Self {
            behavior_tree: behavior_tree.to_string(),
            blackboard: HashMap::new(),
            active: true,
            update_interval: 0.1,
            timer: 0.0,
        }
    }
}

impl Component for AIBehavior {}

/// Vehicle component
#[derive(Debug, Clone)]
pub struct Vehicle {
    pub vehicle_type: VehicleType,
    pub config_path: String,
    pub physics_vehicle_id: Option<u64>,
    pub driver: Option<Entity>,
    pub passengers: Vec<Entity>,
    pub max_passengers: u8,
    pub engine_rpm: f32,
    pub current_gear: i32,
    pub fuel: f32,
    pub max_fuel: f32,
    pub health: f32,
    pub max_health: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VehicleType {
    Car,
    Motorcycle,
    Truck,
    Boat,
    Helicopter,
    Plane,
    Bicycle,
}

impl Vehicle {
    pub fn new(vehicle_type: VehicleType) -> Self {
        Self {
            vehicle_type,
            config_path: String::new(),
            physics_vehicle_id: None,
            driver: None,
            passengers: Vec::new(),
            max_passengers: 3,
            engine_rpm: 0.0,
            current_gear: 0,
            fuel: 100.0,
            max_fuel: 100.0,
            health: 1000.0,
            max_health: 1000.0,
        }
    }
}

impl Component for Vehicle {}

/// Health component
#[derive(Debug, Clone, Copy)]
pub struct Health {
    pub current: f32,
    pub max: f32,
    pub invincible: bool,
    pub regeneration_rate: f32,
    pub last_damage_time: f32,
}

impl Health {
    pub fn new(max: f32) -> Self {
        Self {
            current: max,
            max,
            invincible: false,
            regeneration_rate: 0.0,
            last_damage_time: 0.0,
        }
    }

    pub fn damage(&mut self, amount: f32) -> bool {
        if self.invincible {
            return false;
        }
        self.current = (self.current - amount).max(0.0);
        self.current == 0.0
    }

    pub fn heal(&mut self, amount: f32) {
        self.current = (self.current + amount).min(self.max);
    }

    pub fn is_dead(&self) -> bool {
        self.current <= 0.0
    }
}

impl Component for Health {}

/// Inventory component
#[derive(Debug, Clone)]
pub struct Inventory {
    pub items: Vec<InventoryItem>,
    pub capacity: u32,
    pub money: i64,
}

#[derive(Debug, Clone)]
pub struct InventoryItem {
    pub item_id: String,
    pub quantity: u32,
    pub slot: u32,
}

impl Inventory {
    pub fn new(capacity: u32) -> Self {
        Self {
            items: Vec::new(),
            capacity,
            money: 0,
        }
    }

    pub fn add(&mut self, item_id: &str, quantity: u32) -> bool {
        if self.items.len() >= self.capacity as usize {
            return false;
        }
        self.items.push(InventoryItem {
            item_id: item_id.to_string(),
            quantity,
            slot: self.items.len() as u32,
        });
        true
    }

    pub fn remove(&mut self, item_id: &str, quantity: u32) -> bool {
        if let Some(idx) = self.items.iter().position(|i| i.item_id == item_id) {
            if self.items[idx].quantity >= quantity {
                self.items[idx].quantity -= quantity;
                if self.items[idx].quantity == 0 {
                    self.items.remove(idx);
                }
                return true;
            }
        }
        false
    }
}

impl Component for Inventory {}

/// Name component for debugging
#[derive(Debug, Clone)]
pub struct Name {
    pub name: String,
}

impl Name {
    pub fn new(name: &str) -> Self {
        Self { name: name.to_string() }
    }
}

impl Component for Name {}

/// Tag component for grouping
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tag(pub u32);

impl Tag {
    pub const PLAYER: Tag = Tag(1);
    pub const ENEMY: Tag = Tag(2);
    pub const NPC: Tag = Tag(3);
    pub const VEHICLE: Tag = Tag(4);
    pub const PICKUP: Tag = Tag(5);
    pub const TRIGGER: Tag = Tag(6);
    pub const ENVIRONMENT: Tag = Tag(7);
}

impl Component for Tag {}

/// Layer component for rendering/collision
#[derive(Debug, Clone, Copy)]
pub struct Layer(pub u32);

impl Layer {
    pub const DEFAULT: Layer = Layer(0);
    pub const PLAYER: Layer = Layer(1);
    pub const ENEMY: Layer = Layer(2);
    pub const VEHICLE: Layer = Layer(3);
    pub const TERRAIN: Layer = Layer(4);
    pub const WATER: Layer = Layer(5);
    pub const UI: Layer = Layer(31);
}

impl Component for Layer {}

/// Script component for Lua/C# scripting
#[derive(Debug, Clone)]
pub struct Script {
    pub script_path: String,
    pub properties: HashMap<String, String>,
    pub enabled: bool,
}

impl Script {
    pub fn new(path: &str) -> Self {
        Self {
            script_path: path.to_string(),
            properties: HashMap::new(),
            enabled: true,
        }
    }
}

impl Component for Script {}

/// Network identity for multiplayer
#[derive(Debug, Clone, Copy)]
pub struct NetworkIdentity {
    pub network_id: u64,
    pub is_server: bool,
    pub owner: u64, // Player ID who owns this entity
}

impl Component for NetworkIdentity {}