//! ECS Systems

use crate::ecs::components::*;
use crate::physics::world::PhysicsWorld;
use crate::graphics::camera::Camera;
use glam::Mat4;
use std::collections::HashMap;
use slotmap::SlotMap;

/// System trait
pub trait System {
    fn update(&mut self, world: &mut World, resources: &mut Resources, dt: f32);
}

/// World containing entities and components
#[allow(dead_code)]
pub struct World {
    entities: SlotMap<Entity, EntityData>,
    components: HashMap<std::any::TypeId, Box<dyn ComponentStorage>>,
    next_entity_id: u64,
}

#[derive(Debug)]
struct EntityData {
    alive: bool,
    component_types: Vec<std::any::TypeId>,
}

trait ComponentStorage: Send + Sync {
    fn remove(&mut self, entity: Entity);
    #[allow(dead_code)]
    fn clear(&mut self);
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

impl<T: Component> ComponentStorage for SlotMap<Entity, T> {
    fn remove(&mut self, entity: Entity) {
        SlotMap::remove(self, entity);
    }

    fn clear(&mut self) {
        SlotMap::clear(self);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl World {
    pub fn new() -> Self {
        Self {
            entities: SlotMap::with_key(),
            components: HashMap::new(),
            next_entity_id: 1,
        }
    }

    /// Create a new entity
    pub fn spawn(&mut self) -> Entity {
        let entity = self.entities.insert(EntityData {
            alive: true,
            component_types: Vec::new(),
        });
        entity
    }

    /// Destroy an entity
    pub fn despawn(&mut self, entity: Entity) {
        if let Some(data) = self.entities.get_mut(entity) {
            data.alive = false;
            for &ty in &data.component_types {
                if let Some(storage) = self.components.get_mut(&ty) {
                    storage.remove(entity);
                }
            }
            data.component_types.clear();
        }
    }

    /// Check if entity is alive
    pub fn alive(&self, entity: Entity) -> bool {
        self.entities.get(entity).map(|d| d.alive).unwrap_or(false)
    }

    /// Add component to entity
    pub fn add<T: Component>(&mut self, entity: Entity, component: T) -> &mut T {
        let type_id = std::any::TypeId::of::<T>();
        let storage = self.components.entry(type_id).or_insert_with(|| Box::new(SlotMap::<Entity, T>::with_key()));
        let storage = storage.as_any_mut().downcast_mut::<SlotMap<Entity, T>>().unwrap();
        let comp = storage.insert(component);

        if let Some(data) = self.entities.get_mut(entity) {
            data.component_types.push(type_id);
        }

        storage.get_mut(comp).unwrap()
    }

    /// Get component
    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        let type_id = std::any::TypeId::of::<T>();
        self.components.get(&type_id)?
            .as_any().downcast_ref::<SlotMap<Entity, T>>()?
            .get(entity)
    }

    /// Get mutable component
    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        let type_id = std::any::TypeId::of::<T>();
        self.components.get_mut(&type_id)?
            .as_any_mut().downcast_mut::<SlotMap<Entity, T>>()?
            .get_mut(entity)
    }

    /// Remove component
    pub fn remove<T: Component>(&mut self, entity: Entity) -> Option<T> {
        let type_id = std::any::TypeId::of::<T>();
        if let Some(storage) = self.components.get_mut(&type_id) {
            let storage = storage.as_any_mut().downcast_mut::<SlotMap<Entity, T>>()?;
            let comp = storage.remove(entity)?;

            if let Some(data) = self.entities.get_mut(entity) {
                data.component_types.retain(|&t| t != type_id);
            }

            Some(comp)
        } else {
            None
        }
    }

    /// Check if entity has component
    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        self.get::<T>(entity).is_some()
    }

    /// Iterate over all entities with component
    pub fn query<T: Component>(&self) -> impl Iterator<Item = (Entity, &T)> {
        let type_id = std::any::TypeId::of::<T>();
        if let Some(storage) = self.components.get(&type_id) {
            let storage = storage.as_any().downcast_ref::<SlotMap<Entity, T>>().unwrap();
            storage.iter().map(|(e, c)| (e, c)).collect::<Vec<_>>().into_iter()
        } else {
            Vec::new().into_iter()
        }
    }

    /// Iterate over all entities with multiple components
    pub fn query2<T: Component, U: Component>(&self) -> impl Iterator<Item = (Entity, &T, &U)> {
        let type_id_t = std::any::TypeId::of::<T>();
        let type_id_u = std::any::TypeId::of::<U>();

        let storage_t = self.components.get(&type_id_t).and_then(|s| s.as_any().downcast_ref::<SlotMap<Entity, T>>());
        let storage_u = self.components.get(&type_id_u).and_then(|s| s.as_any().downcast_ref::<SlotMap<Entity, U>>());

        if let (Some(storage_t), Some(storage_u)) = (storage_t, storage_u) {
            let mut results = Vec::new();
            for (entity, comp_t) in storage_t.iter() {
                if let Some(comp_u) = storage_u.get(entity) {
                    results.push((entity, comp_t, comp_u));
                }
            }
            results.into_iter()
        } else {
            Vec::new().into_iter()
        }
    }

    /// Get all alive entities
    pub fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        self.entities.iter().filter_map(|(e, d)| if d.alive { Some(e) } else { None })
    }

    /// Iterate over all entities with mutable component
    pub fn query_mut<T: Component>(&mut self) -> Vec<(Entity, &mut T)> {
        let type_id = std::any::TypeId::of::<T>();

        // Get mutable storage first
        if let Some(storage) = self.components.get_mut(&type_id) {
            let storage = storage.as_any_mut().downcast_mut::<SlotMap<Entity, T>>().unwrap();
            let mut results = Vec::new();
            // Use iter_mut to get all mutable references at once
            for (entity, comp) in storage.iter_mut() {
                results.push((entity, comp));
            }
            results
        } else {
            Vec::new()
        }
    }

    /// Iterate over all entities with multiple mutable components
    pub fn query2_mut<T: Component, U: Component>(&mut self) -> Vec<(Entity, &mut T, &mut U)> {
        let type_id_t = std::any::TypeId::of::<T>();
        let type_id_u = std::any::TypeId::of::<U>();

        // Use a single mutable iteration over the HashMap to find both storages
        let mut storage_t = None;
        let mut storage_u = None;

        // Single mutable iteration over the HashMap
        for (type_id, storage) in self.components.iter_mut() {
            if *type_id == type_id_t {
                storage_t = storage.as_any_mut().downcast_mut::<SlotMap<Entity, T>>();
            } else if *type_id == type_id_u {
                storage_u = storage.as_any_mut().downcast_mut::<SlotMap<Entity, U>>();
            }
        }

        if let (Some(storage_t), Some(storage_u)) = (storage_t, storage_u) {
            let mut results = Vec::new();

            // SAFETY: We iterate over storage_t and for each entity, we get the corresponding
            // component from storage_u. Since SlotMap uses unique keys, these are disjoint
            // mutable borrows. The borrow checker doesn't understand this, so we use unsafe.
            for (entity_t, comp_t) in storage_t.iter_mut() {
                // SAFETY: storage_u.get_mut(entity_t) returns a mutable reference to a different
                // element than comp_t (since entity_t is unique in each SlotMap). The borrow
                // checker doesn't understand this, so we use unsafe to assert the disjointness.
                let comp_u = unsafe {
                    let storage_u_ptr = storage_u as *mut SlotMap<Entity, U>;
                    (*storage_u_ptr).get_mut(entity_t)
                };

                if let Some(comp_u) = comp_u {
                    results.push((entity_t, comp_t, comp_u));
                }
            }
            results
        } else {
            Vec::new()
        }
    }
}

/// Resources for systems
pub struct Resources {
    data: HashMap<std::any::TypeId, Box<dyn std::any::Any + Send + Sync>>,
}

impl Resources {
    pub fn new() -> Self {
        Self { data: HashMap::new() }
    }

    pub fn insert<T: Send + Sync + 'static>(&mut self, resource: T) {
        self.data.insert(std::any::TypeId::of::<T>(), Box::new(resource));
    }

    pub fn get<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.data.get(&std::any::TypeId::of::<T>())?.downcast_ref::<T>()
    }

    pub fn get_mut<T: Send + Sync + 'static>(&mut self) -> Option<&mut T> {
        self.data.get_mut(&std::any::TypeId::of::<T>())?.downcast_mut::<T>()
    }

    pub fn remove<T: Send + Sync + 'static>(&mut self) -> Option<T> {
        self.data.remove(&std::any::TypeId::of::<T>())?.downcast::<T>().ok().map(|b| *b)
    }
}

/// Transform system - updates world matrices
pub struct TransformSystem;

impl System for TransformSystem {
    fn update(&mut self, world: &mut World, _resources: &mut Resources, _dt: f32) {
        for (_entity, transform) in world.query_mut::<Transform>() {
            if transform.dirty {
                transform.world_matrix = Mat4::from_scale_rotation_translation(transform.scale, transform.rotation, transform.position);
                transform.dirty = false;
            }
        }
    }
}

/// Physics system - syncs physics with transforms
pub struct PhysicsSystem {
    physics_world: PhysicsWorld,
}

impl PhysicsSystem {
    pub fn new(physics_world: PhysicsWorld) -> Self {
        Self { physics_world }
    }
}

impl System for PhysicsSystem {
    fn update(&mut self, world: &mut World, _resources: &mut Resources, dt: f32) {
        // Step physics
        self.physics_world.step(dt, 4);

        // Sync transforms from physics
        for (_entity, transform, rigid_body) in world.query2_mut::<Transform, RigidBody>() {
            if let Some(body_id) = rigid_body.physics_body_id {
                if let Some((pos, rot)) = self.physics_world.get_body_transform(crate::physics::world::BodyID(body_id)) {
                    transform.position = pos;
                    transform.rotation = rot;
                    transform.dirty = true;
                }
            }
        }
    }
}

/// Render system - prepares render data
pub struct RenderSystem {
    pub camera_entity: Option<Entity>,
}

impl System for RenderSystem {
    fn update(&mut self, world: &mut World, resources: &mut Resources, _dt: f32) {
        // Update camera
        if let Some(cam_entity) = self.camera_entity {
            if let Some(_camera) = world.get::<Camera>(cam_entity) {
                if let Some(_transform) = world.get::<Transform>(cam_entity) {
                    // Update camera in renderer
                    if let Some(_renderer) = resources.get_mut::<crate::graphics::Renderer>() {
                        // Would update renderer camera
                    }
                }
            }
        }

        // Collect renderables
        // In a real implementation, would gather mesh renderers, lights, etc.
    }
}

/// Animation system
pub struct AnimationSystem;

impl System for AnimationSystem {
    fn update(&mut self, world: &mut World, _resources: &mut Resources, _dt: f32) {
        for (_entity, animation) in world.query_mut::<Animation>() {
            if let Some(clip_name) = &animation.current_clip {
                if let Some(_clip) = animation.clips.get(clip_name) {
                    // Update animation time
                    // Would apply to skinned mesh
                }
            }
        }
    }
}

/// AI system
pub struct AISystem;

impl System for AISystem {
    fn update(&mut self, world: &mut World, _resources: &mut Resources, dt: f32) {
        for (_entity, behavior, _transform) in world.query2_mut::<AIBehavior, Transform>() {
            if behavior.active {
                behavior.timer += dt;
                if behavior.timer >= behavior.update_interval {
                    behavior.timer = 0.0;
                    // Run behavior tree
                    // Would update blackboard with transform data
                }
            }
        }
    }
}

/// Audio system
pub struct AudioSystem;

impl System for AudioSystem {
    fn update(&mut self, world: &mut World, _resources: &mut Resources, _dt: f32) {
        // Update audio sources
        for (_entity, audio, _transform) in world.query2_mut::<AudioSource, Transform>() {
            if audio.play_on_awake && !audio.playing {
                audio.play_on_awake = false;
                // Would play audio
            }

            // Update 3D audio position
            if audio.spatial {
                // Would update spatial audio
            }
        }

        // Update listener
        if let Some((_entity, _listener, _transform)) = world.query2::<AudioListener, Transform>().next() {
            // Would update audio listener position
        }
    }
}

/// Input system
pub struct InputSystem {
    pub input_state: InputState,
}

#[derive(Debug, Default)]
pub struct InputState {
    pub keys: HashMap<KeyCode, bool>,
    pub mouse_position: Vec2,
    pub mouse_delta: Vec2,
    pub mouse_buttons: HashMap<MouseButton, bool>,
    pub scroll_delta: f32,
    pub gamepads: HashMap<u32, GamepadState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyCode {
    W, A, S, D, Space, Shift, Ctrl, Alt, Escape, F1, F2, F3, F4, F5, F11,
    // ... more keys
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left, Right, Middle, Forward, Back,
}

#[derive(Debug, Clone)]
pub struct GamepadState {
    pub connected: bool,
    pub left_stick: Vec2,
    pub right_stick: Vec2,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub buttons: HashMap<GamepadButton, bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GamepadButton {
    South, East, West, North,
    LeftShoulder, RightShoulder,
    LeftTrigger, RightTrigger,
    Select, Start,
    LeftThumb, RightThumb,
    DPadUp, DPadDown, DPadLeft, DPadRight,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl InputSystem {
    pub fn new() -> Self {
        Self { input_state: InputState::default() }
    }

    pub fn key_down(&self, key: KeyCode) -> bool {
        *self.input_state.keys.get(&key).unwrap_or(&false)
    }

    pub fn key_pressed(&self, _key: KeyCode) -> bool {
        // Would track previous frame
        false
    }

    pub fn mouse_position(&self) -> Vec2 {
        self.input_state.mouse_position
    }

    pub fn mouse_delta(&self) -> Vec2 {
        self.input_state.mouse_delta
    }
}

impl System for InputSystem {
    fn update(&mut self, _world: &mut World, _resources: &mut Resources, _dt: f32) {
        // Update input state from platform
        // Would poll OS events
    }
}

/// System scheduler for running systems in order
pub struct SystemScheduler {
    systems: Vec<Box<dyn System>>,
}

impl SystemScheduler {
    pub fn new() -> Self {
        Self { systems: Vec::new() }
    }

    pub fn add_system(&mut self, system: Box<dyn System>) {
        self.systems.push(system);
    }

    pub fn run(&mut self, world: &mut World, resources: &mut Resources, dt: f32) {
        for system in &mut self.systems {
            system.update(world, resources, dt);
        }
    }
}