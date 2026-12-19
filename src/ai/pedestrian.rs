//! Pedestrian AI system

use crate::ai::behavior_tree::{BehaviorTree, BehaviorTreeBuilder, Blackboard, NodeStatus};
use crate::ai::navmesh::{NavMesh, NavPath};
use crate::physics::world::PhysicsWorld;
use glam::{Vec3, Quat};
use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use tracing::{debug, info};

/// Pedestrian types
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PedestrianType {
    Civilian,
    GangMember,
    Police,
    Medic,
    Firefighter,
    Tourist,
    Worker,
    Homeless,
    Child,
    Elderly,
}

/// Pedestrian state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PedestrianState {
    Idle,
    Walking,
    Running,
    Fleeing,
    Combat,
    Cowering,
    Dead,
    EnteringVehicle,
    ExitingVehicle,
    UsingPhone,
    Talking,
    Shopping,
    Waiting,
}

/// Pedestrian AI controller
pub struct PedestrianAI {
    pedestrian_type: PedestrianType,
    state: PedestrianState,
    behavior_tree: BehaviorTree,
    blackboard: Blackboard,

    // Navigation
    current_path: Option<NavPath>,
    path_update_timer: f32,
    target_position: Vec3,

    // Movement
    move_speed: f32,
    max_speed: f32,
    acceleration: f32,

    // Perception
    view_distance: f32,
    view_angle: f32,
    hearing_distance: f32,

    // Behavior
    wander_timer: f32,
    wander_target: Vec3,
    home_position: Vec3,
    flee_target: Option<Vec3>,

    // Combat
    threat_target: Option<u64>,
    last_attack_time: f32,
    health: f32,
    max_health: f32,

    // Social
    group_id: Option<u64>,
    conversation_target: Option<u64>,

    // RNG
    rng: ChaCha8Rng,
}

impl PedestrianAI {
    pub fn new(
        pedestrian_type: PedestrianType,
        position: Vec3,
        nav_mesh: &NavMesh,
        seed: u64,
    ) -> Result<Self> {
        let mut rng = <ChaCha8Rng as rand::SeedableRng>::seed_from_u64(seed);

        // Set stats based on type
        let (max_speed, max_health, view_dist) = match pedestrian_type {
            PedestrianType::Civilian => (1.5, 100.0, 30.0),
            PedestrianType::GangMember => (2.0, 150.0, 40.0),
            PedestrianType::Police => (2.5, 200.0, 50.0),
            PedestrianType::Medic => (1.8, 100.0, 35.0),
            PedestrianType::Firefighter => (2.0, 150.0, 35.0),
            PedestrianType::Tourist => (1.2, 100.0, 25.0),
            PedestrianType::Worker => (1.4, 100.0, 30.0),
            PedestrianType::Homeless => (1.0, 80.0, 20.0),
            PedestrianType::Child => (1.0, 50.0, 20.0),
            PedestrianType::Elderly => (0.8, 60.0, 15.0),
        };

        let mut blackboard = Blackboard::new();
        blackboard.set_float("max_speed", max_speed);
        blackboard.set_float("health", max_health);
        blackboard.set_vec3("home_position", position);

        let behavior_tree = Self::create_behavior_tree(pedestrian_type);

        Ok(Self {
            pedestrian_type,
            state: PedestrianState::Idle,
            behavior_tree,
            blackboard,
            current_path: None,
            path_update_timer: 0.0,
            target_position: position,
            move_speed: 0.0,
            max_speed,
            acceleration: 5.0,
            view_distance: view_dist,
            view_angle: 120.0_f32.to_radians(),
            hearing_distance: 20.0,
            wander_timer: 0.0,
            wander_target: position,
            home_position: position,
            flee_target: None,
            threat_target: None,
            last_attack_time: 0.0,
            health: max_health,
            max_health,
            group_id: None,
            conversation_target: None,
            rng,
        })
    }

    fn create_behavior_tree(pedestrian_type: PedestrianType) -> BehaviorTree {
        // Create the tree using direct node construction since the builder expects different types
        let root = match pedestrian_type {
            PedestrianType::Police => {
                let combat = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Combat", vec![
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("Has Threat", |bb| bb.get_entity("threat_target").is_some())),
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("In Range", |bb| bb.get_float("distance_to_threat").unwrap_or(f32::MAX) < 15.0)),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Attack", |bb, dt| {
                        NodeStatus::Running
                    })),
                ]));
                let patrol = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Patrol", vec![
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("Has Patrol Route", |bb| bb.get_vec3("patrol_target").is_some())),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Follow Patrol", |bb, dt| {
                        NodeStatus::Running
                    })),
                ]));
                let idle = Box::new(crate::ai::behavior_tree::ActionNode::new("Idle", |bb, dt| {
                    NodeStatus::Running
                }));
                Box::new(crate::ai::behavior_tree::SelectorNode::with_children("Police Root", vec![combat, patrol, idle]))
            }
            PedestrianType::GangMember => {
                let combat = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Combat", vec![
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("Has Threat", |bb| bb.get_entity("threat_target").is_some())),
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("In Range", |bb| bb.get_float("distance_to_threat").unwrap_or(f32::MAX) < 15.0)),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Attack", |bb, dt| {
                        NodeStatus::Running
                    })),
                ]));
                let territory = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Territory", vec![
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("In Territory", |bb| bb.get_bool("in_territory").unwrap_or(false))),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Guard Territory", |bb, dt| {
                        NodeStatus::Running
                    })),
                ]));
                let idle = Box::new(crate::ai::behavior_tree::ActionNode::new("Idle", |bb, dt| {
                    NodeStatus::Running
                }));
                Box::new(crate::ai::behavior_tree::SelectorNode::with_children("Gang Root", vec![combat, territory, idle]))
            }
            _ => {
                let flee = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Flee", vec![
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("Is Threatened", |bb| bb.get_bool("is_threatened").unwrap_or(false))),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Find Flee Target", |bb, dt| {
                        NodeStatus::Success
                    })),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Flee", |bb, dt| {
                        NodeStatus::Running
                    })),
                ]));
                let cower = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Cower", vec![
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("Cornered", |bb| bb.get_bool("cornered").unwrap_or(false))),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Cower", |bb, dt| {
                        NodeStatus::Running
                    })),
                ]));
                let wander = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Wander", vec![
                    Box::new(crate::ai::behavior_tree::ConditionNode::new("Should Wander", |bb| bb.get_float("wander_timer").unwrap_or(0.0) <= 0.0)),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Pick Wander Target", |bb, dt| {
                        NodeStatus::Success
                    })),
                    Box::new(crate::ai::behavior_tree::ActionNode::new("Walk To Target", |bb, dt| {
                        NodeStatus::Running
                    })),
                ]));
                let idle = Box::new(crate::ai::behavior_tree::ActionNode::new("Idle", |bb, dt| {
                    NodeStatus::Running
                }));
                Box::new(crate::ai::behavior_tree::SelectorNode::with_children("Civilian Root", vec![flee, cower, wander, idle]))
            }
        };

        BehaviorTree::new(root)
    }

    /// Update AI
    pub fn update(
        &mut self,
        dt: f32,
        physics_world: &mut PhysicsWorld,
        nav_mesh: &NavMesh,
        position: Vec3,
        velocity: Vec3,
        nearby_entities: &[(u64, Vec3, PedestrianType)],
    ) -> PedestrianOutput {
        // Update perception
        self.update_perception(position, nearby_entities);

        // Update blackboard
        self.blackboard.set_vec3("position", position);
        self.blackboard.set_vec3("velocity", velocity);
        self.blackboard.set_float("dt", dt);

        // Run behavior tree
        let status = self.behavior_tree.tick(dt);

        // Extract output from blackboard
        let output = self.extract_output(position, velocity, dt);

        // Update timers
        self.path_update_timer -= dt;
        self.wander_timer -= dt;

        // Update path if needed
        if self.path_update_timer <= 0.0 && self.current_path.is_some() {
            self.update_path(nav_mesh, position);
        }

        output
    }

    fn update_perception(&mut self, position: Vec3, nearby_entities: &[(u64, Vec3, PedestrianType)]) {
        let mut closest_threat: Option<(u64, f32)> = None;
        let mut is_threatened = false;
        let mut cornered = false;

        for (id, entity_pos, entity_type) in nearby_entities {
            let dist = (position - *entity_pos).length();

            // Check for threats
            let is_threat = match (self.pedestrian_type, entity_type) {
                (PedestrianType::Civilian, PedestrianType::GangMember) => true,
                (PedestrianType::Civilian, PedestrianType::Police) if self.health < 50.0 => true,
                (PedestrianType::GangMember, PedestrianType::Police) => true,
                (PedestrianType::Police, PedestrianType::GangMember) => true,
                _ => false,
            };

            if is_threat && dist < self.view_distance {
                is_threatened = true;
                if closest_threat.is_none() || dist < closest_threat.unwrap().1 {
                    closest_threat = Some((*id, dist));
                }
            }
        }

        if let Some((id, dist)) = closest_threat {
            self.threat_target = Some(id);
            self.blackboard.set_entity("threat_target", id);
            self.blackboard.set_float("distance_to_threat", dist);
            self.blackboard.set_bool("is_threatened", true);
        } else {
            self.threat_target = None;
            self.blackboard.set_bool("is_threatened", false);
        }

        // Check if cornered (no escape paths)
        // Simplified: cornered if threatened and low health
        cornered = is_threatened && self.health < 30.0;
        self.blackboard.set_bool("cornered", cornered);
    }

    fn update_path(&mut self, nav_mesh: &NavMesh, position: Vec3) {
        if let Some(path) = &mut self.current_path {
            if !path.is_complete() {
                // Recalculate if target moved significantly
                let target = path.current_target().unwrap_or(self.target_position);
                if (target - self.target_position).length() > 5.0 {
                    if let Ok(new_path) = nav_mesh.find_path(position, self.target_position) {
                        self.current_path = Some(NavPath::new(new_path));
                    }
                }
            }
        }
        self.path_update_timer = 1.0; // Update every second
    }

    fn extract_output(&self, position: Vec3, velocity: Vec3, dt: f32) -> PedestrianOutput {
        let mut output = PedestrianOutput {
            move_direction: Vec3::ZERO,
            target_velocity: Vec3::ZERO,
            state: self.state,
            animation: "idle".to_string(),
            look_at: None,
        };

        // Get movement from path
        if let Some(path) = &self.current_path {
            if let Some(target) = path.current_target() {
                let dir = (target - position).normalize_or_zero();
                output.move_direction = dir;
                output.target_velocity = dir * self.max_speed;
            }
        }

        // Get state from blackboard
        if self.blackboard.get_bool("is_threatened").unwrap_or(false) {
            if self.blackboard.get_bool("cornered").unwrap_or(false) {
                output.state = PedestrianState::Cowering;
                output.animation = "cower".to_string();
            } else {
                output.state = PedestrianState::Fleeing;
                output.animation = "run".to_string();
            }
        } else if self.move_speed > 0.1 {
            output.state = PedestrianState::Walking;
            output.animation = "walk".to_string();
        } else {
            output.state = PedestrianState::Idle;
            output.animation = "idle".to_string();
        }

        output
    }

    /// Set wander target
    pub fn set_wander_target(&mut self, target: Vec3) {
        self.wander_target = target;
        self.target_position = target;
        self.wander_timer = self.rng.gen_range(5.0..15.0);
    }

    /// Set home position
    pub fn set_home(&mut self, home: Vec3) {
        self.home_position = home;
        self.blackboard.set_vec3("home_position", home);
    }

    /// Take damage
    pub fn take_damage(&mut self, amount: f32, attacker: Option<u64>) {
        self.health -= amount;
        self.health = self.health.max(0.0);
        self.blackboard.set_float("health", self.health);

        if let Some(attacker_id) = attacker {
            self.threat_target = Some(attacker_id);
            self.blackboard.set_entity("threat_target", attacker_id);
            self.blackboard.set_bool("is_threatened", true);
        }
    }

    /// Get current state
    pub fn state(&self) -> PedestrianState {
        self.state
    }

    /// Get pedestrian type
    pub fn pedestrian_type(&self) -> PedestrianType {
        self.pedestrian_type
    }
}

/// Output from pedestrian AI
#[derive(Debug, Clone)]
pub struct PedestrianOutput {
    pub move_direction: Vec3,
    pub target_velocity: Vec3,
    pub state: PedestrianState,
    pub animation: String,
    pub look_at: Option<Vec3>,
}

/// Pedestrian spawner/manager
pub struct PedestrianManager {
    pedestrians: HashMap<u64, PedestrianAI>,
    spawn_points: Vec<SpawnPoint>,
    population_density: f32,
    max_pedestrians: usize,
    next_id: u64,
}

#[derive(Debug, Clone)]
pub struct SpawnPoint {
    pub position: Vec3,
    pub radius: f32,
    pub pedestrian_types: Vec<PedestrianType>,
    pub time_of_day: (f32, f32), // Active time range
    pub max_count: u32,
}

impl PedestrianManager {
    pub fn new(max_pedestrians: usize) -> Self {
        Self {
            pedestrians: HashMap::new(),
            spawn_points: Vec::new(),
            population_density: 1.0,
            max_pedestrians,
            next_id: 1,
        }
    }

    pub fn add_spawn_point(&mut self, spawn_point: SpawnPoint) {
        self.spawn_points.push(spawn_point);
    }

    pub fn update(
        &mut self,
        dt: f32,
        physics_world: &mut PhysicsWorld,
        nav_mesh: &NavMesh,
        player_position: Vec3,
        time_of_day: f32,
    ) {
        // Update existing pedestrians
        let mut to_remove = Vec::new();

        // Collect nearby data before mutable iteration
        let pedestrian_ids: Vec<_> = self.pedestrians.keys().copied().collect();
        let nearby_data: std::collections::HashMap<_, _> = self.pedestrians
            .iter()
            .map(|(id, p)| (*id, (p.pedestrian_type, Vec3::ZERO)))
            .collect();

        for id in pedestrian_ids {
            let pedestrian = self.pedestrians.get_mut(&id).unwrap();

            // Get physics state (simplified)
            let position = Vec3::ZERO; // Would get from physics
            let velocity = Vec3::ZERO;

            // Find nearby entities from pre-collected data
            let nearby: Vec<_> = nearby_data
                .iter()
                .filter(|(other_id, _)| **other_id != id)
                .map(|(other_id, (p_type, pos))| (*other_id, *pos, *p_type))
                .collect();

            let _output = pedestrian.update(dt, physics_world, nav_mesh, position, velocity, &nearby);

            // Check if should despawn (too far from player)
            if position.distance(player_position) > 200.0 {
                to_remove.push(id);
            }
        }

        for id in to_remove {
            self.pedestrians.remove(&id);
        }

        // Spawn new pedestrians
        self.spawn_pedestrians(nav_mesh, player_position, time_of_day);
    }

    fn spawn_pedestrians(&mut self, nav_mesh: &NavMesh, player_position: Vec3, time_of_day: f32) {
        if self.pedestrians.len() >= self.max_pedestrians {
            return;
        }

        for spawn_point in &self.spawn_points {
            // Check time of day
            if time_of_day < spawn_point.time_of_day.0 || time_of_day > spawn_point.time_of_day.1 {
                continue;
            }

            // Check current count at this spawn
            let current_at_spawn = self.pedestrians.values()
                .filter(|p| (p.home_position - spawn_point.position).length() < spawn_point.radius)
                .count() as u32;

            if current_at_spawn >= spawn_point.max_count {
                continue;
            }

            // Spawn chance
            if rand::random::<f32>() < 0.01 * self.population_density {
                let ped_type = spawn_point.pedestrian_types
                    [rand::random::<usize>() % spawn_point.pedestrian_types.len()];

                let angle = rand::random::<f32>() * std::f32::consts::TAU;
                let dist = rand::random::<f32>() * spawn_point.radius;
                let pos = spawn_point.position + Vec3::new(angle.cos() * dist, 0.0, angle.sin() * dist);

                if (pos - player_position).length() > 30.0 && (pos - player_position).length() < 150.0 {
                    if let Ok(ped) = PedestrianAI::new(ped_type, pos, nav_mesh, self.next_id) {
                        self.pedestrians.insert(self.next_id, ped);
                        self.next_id += 1;
                    }
                }
            }
        }
    }
}