//! Police AI system for wanted level response

use crate::ai::behavior_tree::{BehaviorTree, BehaviorTreeBuilder, Blackboard, NodeStatus};
use crate::ai::navmesh::{NavMesh, NavPath};
use crate::physics::vehicle::{VehiclePhysics, VehicleInput, VehicleState};
use crate::physics::world::PhysicsWorld;
use crate::gameplay::wanted::{WantedLevel, PoliceVehicleType, PoliceWeapon, CrimeType};
use glam::{Vec3, Quat};
use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, VecDeque};
use tracing::{debug, info};

/// Police unit types
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoliceUnitType {
    PatrolOfficer,      // On foot
    Cruiser,            // Standard police car
    Interceptor,        // High-speed pursuit vehicle
    SUV,                // Heavy pursuit vehicle
    Motorcycle,         // Fast, maneuverable
    Helicopter,         // Air support
    SWATVan,            // Tactical team transport
    Tank,               // Military-grade (5 stars)
    Boat,               // Water patrol
}

/// Police unit state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoliceState {
    Patrolling,
    Investigating,
    Responding,
    Pursuing,
    SettingUpRoadblock,
    SettingUpSpikeStrip,
    Searching,
    Arresting,
    CallingBackup,
    ReturningToStation,
    Disabled,
}

/// Police AI controller
pub struct PoliceAI {
    unit_type: PoliceUnitType,
    state: PoliceState,
    behavior_tree: BehaviorTree,
    blackboard: Blackboard,

    // Vehicle reference (if applicable)
    vehicle_id: Option<u64>,

    // Assignment
    assigned_crime: Option<CrimeType>,
    target_position: Vec3,
    target_entity: Option<u64>,

    // Navigation
    current_path: Option<NavPath>,
    path_update_timer: f32,

    // Pursuit
    pursuit_target: Option<u64>,
    pursuit_mode: PursuitMode,
    last_known_target_pos: Vec3,
    last_known_target_time: f32,
    lost_target_timer: f32,

    // Tactics
    roadblock_positions: Vec<Vec3>,
    spike_strip_position: Option<Vec3>,
    flanking_position: Option<Vec3>,

    // Equipment
    weapons: Vec<PoliceWeapon>,
    has_spike_strips: bool,
    has_helicopter_support: bool,

    // Timers
    backup_timer: f32,
    investigate_timer: f32,
    arrest_timer: f32,

    // RNG
    rng: ChaCha8Rng,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PursuitMode {
    Standard,      // Follow at distance
    Aggressive,    // Ram, PIT maneuver
    Containment,   // Box in
    Helicopter,    // Air tracking only
}

impl PoliceAI {
    /// Get current position
    pub fn position(&self) -> Vec3 {
        // In a real implementation, this would come from physics
        // For now, return target_position as a fallback
        self.target_position
    }

    /// Get current velocity
    pub fn velocity(&self) -> Vec3 {
        // In a real implementation, this would come from physics
        Vec3::ZERO
    }

    pub fn new(
        unit_type: PoliceUnitType,
        position: Vec3,
        nav_mesh: &NavMesh,
        wanted_level: WantedLevel,
        seed: u64,
    ) -> Result<Self> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        // Set equipment based on unit type and wanted level
        let (weapons, has_spikes, has_heli) = Self::equipment_for(unit_type, wanted_level);

        let mut blackboard = Blackboard::new();
        blackboard.set_float("wanted_level", wanted_level.value() as f32);
        blackboard.set_int("unit_type", unit_type as i32);
        blackboard.set_vec3("position", position);

        let behavior_tree = Self::create_behavior_tree(unit_type);

        Ok(Self {
            unit_type,
            state: PoliceState::Patrolling,
            behavior_tree,
            blackboard,
            vehicle_id: None,
            assigned_crime: None,
            target_position: position,
            target_entity: None,
            current_path: None,
            path_update_timer: 0.0,
            pursuit_target: None,
            pursuit_mode: PursuitMode::Standard,
            last_known_target_pos: Vec3::ZERO,
            last_known_target_time: 0.0,
            lost_target_timer: 0.0,
            roadblock_positions: Vec::new(),
            spike_strip_position: None,
            flanking_position: None,
            weapons,
            has_spike_strips: has_spikes,
            has_helicopter_support: has_heli,
            backup_timer: 0.0,
            investigate_timer: 0.0,
            arrest_timer: 0.0,
            rng,
        })
    }

    fn equipment_for(unit_type: PoliceUnitType, wanted_level: WantedLevel) -> (Vec<PoliceWeapon>, bool, bool) {
        let weapons = wanted_level.police_weapons();
        let has_spikes = matches!(unit_type, PoliceUnitType::Cruiser | PoliceUnitType::Interceptor | PoliceUnitType::SUV);
        let has_heli = matches!(unit_type, PoliceUnitType::Helicopter) || wanted_level.value() >= 4;

        (weapons, has_spikes, has_heli)
    }

    fn create_behavior_tree(unit_type: PoliceUnitType) -> BehaviorTree {
        // Use direct node construction since the builder API changed
        let root = Box::new(crate::ai::behavior_tree::SelectorNode::with_children("Police Root", vec![
            Self::arrest_branch(),
            Self::pursuit_branch(),
            Self::roadblock_branch(),
            Self::investigate_branch(),
            Self::patrol_branch(),
            Self::return_branch(),
        ]));

        BehaviorTree::new(root)
    }

    fn arrest_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Arrest", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Near Suspect", |bb| bb.get_float("distance_to_suspect").unwrap_or(f32::MAX) < 3.0)),
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Suspect Stopped", |bb| bb.get_float("suspect_speed").unwrap_or(f32::MAX) < 1.0)),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Arrest", |bb, dt| NodeStatus::Running)),
        ]))
    }

    fn pursuit_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        let pit_maneuver = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("PIT Maneuver", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Can PIT", |bb| bb.get_bool("can_pit").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Execute PIT", |bb, dt| NodeStatus::Running)),
        ]));
        let ram = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Ram", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Aggressive Mode", |bb| bb.get_bool("aggressive").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Ram Suspect", |bb, dt| NodeStatus::Running)),
        ]));
        let standard_pursuit = Box::new(crate::ai::behavior_tree::ActionNode::new("Standard Pursuit", |bb, dt| NodeStatus::Running));

        let tactics = Box::new(crate::ai::behavior_tree::SelectorNode::with_children("Pursuit Tactics", vec![pit_maneuver, ram, standard_pursuit]));

        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Pursuit", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Has Pursuit Target", |bb| bb.get_entity("pursuit_target").is_some())),
            tactics,
        ]))
    }

    fn roadblock_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Roadblock", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Should Roadblock", |bb| bb.get_bool("setup_roadblock").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Position Roadblock", |bb, dt| NodeStatus::Running)),
        ]))
    }

    fn investigate_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Investigate", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Has Crime Scene", |bb| bb.get_vec3("crime_position").is_some())),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Investigate", |bb, dt| NodeStatus::Running)),
        ]))
    }

    fn patrol_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Patrol", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Has Patrol Route", |bb| bb.get_vec3("patrol_target").is_some())),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Patrol", |bb, dt| NodeStatus::Running)),
        ]))
    }

    fn return_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Return", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Should Return", |bb| bb.get_bool("return_to_station").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Return to Station", |bb, dt| NodeStatus::Running)),
        ]))
    }

    /// Update police AI
    pub fn update(
        &mut self,
        dt: f32,
        physics_world: &mut PhysicsWorld,
        nav_mesh: &NavMesh,
        position: Vec3,
        velocity: Vec3,
        player_position: Option<Vec3>,
        player_velocity: Option<Vec3>,
        wanted_level: WantedLevel,
        nearby_police: &[(u64, Vec3, PoliceUnitType)],
    ) -> PoliceOutput {
        // Update blackboard
        self.blackboard.set_vec3("position", position);
        self.blackboard.set_vec3("velocity", velocity);
        self.blackboard.set_float("dt", dt);
        self.blackboard.set_float("wanted_level", wanted_level.value() as f32);

        // Update pursuit target
        if let Some(player_pos) = player_position {
            self.last_known_target_pos = player_pos;
            self.last_known_target_time = 0.0;
            self.lost_target_timer = 0.0;
        } else {
            self.lost_target_timer += dt;
        }

        // Run behavior tree
        let status = self.behavior_tree.tick(dt);

        // Extract output
        let output = self.extract_output(position, velocity, dt, wanted_level);

        // Update navigation
        self.update_navigation(dt, nav_mesh, position);

        // Update timers
        self.backup_timer = (self.backup_timer - dt).max(0.0);
        self.investigate_timer = (self.investigate_timer - dt).max(0.0);
        self.arrest_timer = (self.arrest_timer - dt).max(0.0);

        output
    }

    fn update_navigation(&mut self, dt: f32, nav_mesh: &NavMesh, position: Vec3) {
        self.path_update_timer -= dt;

        if self.path_update_timer <= 0.0 && self.current_path.is_some() {
            if let Some(path) = &mut self.current_path {
                if !path.is_complete() {
                    if let Ok(new_path) = nav_mesh.find_path(position, self.target_position) {
                        self.current_path = Some(NavPath::new(new_path));
                    }
                }
            }
            self.path_update_timer = 1.0;
        }
    }

    fn extract_output(
        &self,
        position: Vec3,
        velocity: Vec3,
        dt: f32,
        wanted_level: WantedLevel,
    ) -> PoliceOutput {
        let mut output = PoliceOutput {
            input: VehicleInput::default(),
            state: self.state,
            target_position: self.target_position,
            use_siren: false,
            use_lights: false,
            request_backup: false,
            setup_roadblock: false,
            setup_spike_strip: false,
        };

        match self.state {
            PoliceState::Patrolling => {
                output.input.throttle = 0.3;
            }
            PoliceState::Investigating => {
                output.input.throttle = 0.5;
            }
            PoliceState::Responding => {
                output.input.throttle = 0.8;
                output.use_siren = true;
                output.use_lights = true;
            }
            PoliceState::Pursuing => {
                output.input.throttle = 1.0;
                output.use_siren = true;
                output.use_lights = true;

                // Pursuit mode affects driving
                match self.pursuit_mode {
                    PursuitMode::Aggressive => {
                        output.input.throttle = 1.0;
                        output.input.brake = 0.0;
                    }
                    PursuitMode::Containment => {
                        output.input.throttle = 0.7;
                    }
                    _ => {}
                }
            }
            PoliceState::SettingUpRoadblock => {
                output.input.throttle = 0.0;
                output.input.brake = 1.0;
                output.setup_roadblock = true;
            }
            PoliceState::SettingUpSpikeStrip => {
                output.input.throttle = 0.0;
                output.input.brake = 1.0;
                output.setup_spike_strip = true;
            }
            PoliceState::Searching => {
                output.input.throttle = 0.2;
            }
            PoliceState::ReturningToStation => {
                output.input.throttle = 0.5;
            }
            _ => {}
        }

        // Steering toward target
        let to_target = self.target_position - position;
        if to_target.length() > 1.0 {
            // Simplified steering
            output.input.steer = (to_target.x / to_target.length()).clamp(-1.0, 1.0);
        }

        output
    }

    /// Assign to pursue a target
    pub fn assign_pursuit(&mut self, target_entity: u64, target_position: Vec3, mode: PursuitMode) {
        self.pursuit_target = Some(target_entity);
        self.target_position = target_position;
        self.pursuit_mode = mode;
        self.state = PoliceState::Pursuing;
        self.blackboard.set_entity("pursuit_target", target_entity);
        self.blackboard.set_vec3("pursuit_target_pos", target_position);
        self.blackboard.set_bool("aggressive", matches!(mode, PursuitMode::Aggressive));
    }

    /// Assign to investigate crime
    pub fn assign_investigation(&mut self, crime: CrimeType, position: Vec3) {
        self.assigned_crime = Some(crime);
        self.target_position = position;
        self.state = PoliceState::Investigating;
        self.investigate_timer = 30.0; // Investigate for 30 seconds
        self.blackboard.set_vec3("crime_position", position);
    }

    /// Assign to setup roadblock
    pub fn assign_roadblock(&mut self, position: Vec3) {
        self.target_position = position;
        self.state = PoliceState::SettingUpRoadblock;
        self.blackboard.set_bool("setup_roadblock", true);
        self.roadblock_positions.push(position);
    }

    /// Assign to return to station
    pub fn assign_return(&mut self, station_position: Vec3) {
        self.target_position = station_position;
        self.state = PoliceState::ReturningToStation;
        self.blackboard.set_bool("return_to_station", true);
    }

    /// Set vehicle reference
    pub fn set_vehicle(&mut self, vehicle_id: u64) {
        self.vehicle_id = Some(vehicle_id);
    }

    /// Get current state
    pub fn state(&self) -> PoliceState {
        self.state
    }

    /// Get unit type
    pub fn unit_type(&self) -> PoliceUnitType {
        self.unit_type
    }
}

/// Output from police AI
#[derive(Debug, Clone)]
pub struct PoliceOutput {
    pub input: VehicleInput,
    pub state: PoliceState,
    pub target_position: Vec3,
    pub use_siren: bool,
    pub use_lights: bool,
    pub request_backup: bool,
    pub setup_roadblock: bool,
    pub setup_spike_strip: bool,
}

/// Police dispatcher for coordinating units
pub struct PoliceDispatcher {
    units: HashMap<u64, PoliceAI>,
    stations: Vec<PoliceStation>,
    roadblocks: Vec<Roadblock>,
    spike_strips: Vec<SpikeStrip>,
    next_unit_id: u64,
    backup_requests: VecDeque<BackupRequest>,
}

#[derive(Debug, Clone)]
pub struct PoliceStation {
    pub position: Vec3,
    pub radius: f32,
    pub unit_types: Vec<PoliceUnitType>,
    pub max_units: u32,
    pub current_units: u32,
}

#[derive(Debug, Clone)]
pub struct Roadblock {
    pub position: Vec3,
    pub direction: Vec3,
    pub length: f32,
    pub created_time: f32,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct SpikeStrip {
    pub position: Vec3,
    pub direction: Vec3,
    pub length: f32,
    pub created_time: f32,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct BackupRequest {
    pub position: Vec3,
    pub urgency: f32,
    pub requested_time: f32,
    pub responding_units: Vec<u64>,
}

impl PoliceDispatcher {
    pub fn new() -> Self {
        Self {
            units: HashMap::new(),
            stations: Vec::new(),
            roadblocks: Vec::new(),
            spike_strips: Vec::new(),
            next_unit_id: 1,
            backup_requests: VecDeque::new(),
        }
    }

    pub fn add_station(&mut self, station: PoliceStation) {
        self.stations.push(station);
    }

    pub fn update(
        &mut self,
        dt: f32,
        physics_world: &mut PhysicsWorld,
        nav_mesh: &NavMesh,
        wanted_level: WantedLevel,
        player_position: Option<Vec3>,
        player_velocity: Option<Vec3>,
        crimes: &[(CrimeType, Vec3)],
    ) {
        // Process crimes
        for (crime_type, position) in crimes {
            self.dispatch_to_crime(*crime_type, *position, nav_mesh, wanted_level);
        }

        // Process backup requests
        self.process_backup_requests(dt, physics_world, nav_mesh, wanted_level);

        // Update existing units
        let mut to_remove = Vec::new();

        // Collect unit IDs and nearby data before mutable iteration
        let unit_ids: Vec<_> = self.units.keys().copied().collect();
        let nearby_unit_data: std::collections::HashMap<_, _> = self.units
            .iter()
            .map(|(id, u)| (*id, (u.position(), u.unit_type())))
            .collect();

        for id in unit_ids {
            let unit = self.units.get_mut(&id).unwrap();

            // Get nearby police from pre-collected data
            let nearby: Vec<_> = nearby_unit_data
                .iter()
                .filter(|(other_id, _)| **other_id != id)
                .map(|(other_id, (pos, u_type))| (*other_id, *pos, *u_type))
                .collect();

            let output = unit.update(
                dt,
                physics_world,
                nav_mesh,
                unit.position(),
                unit.velocity(),
                player_position,
                player_velocity,
                wanted_level,
                &nearby,
            );

            // Apply output to vehicle if present
            if let Some(vehicle_id) = unit.vehicle_id {
                // Would apply to vehicle physics
            }

            // Check if unit should despawn
            if unit.state() == PoliceState::ReturningToStation {
                if unit.position().distance(unit.target_position) < 10.0 {
                    to_remove.push(id);
                }
            }
        }

        for id in to_remove {
            self.units.remove(&id);
        }

        // Spawn new units based on wanted level
        self.spawn_units(dt, nav_mesh, wanted_level, player_position.unwrap_or(Vec3::ZERO));
    }

    fn dispatch_to_crime(&mut self, crime: CrimeType, position: Vec3, nav_mesh: &NavMesh, wanted_level: WantedLevel) {
        // Find nearest available unit
        let mut best_unit: Option<u64> = None;
        let mut best_dist = f32::MAX;

        for (id, unit) in &self.units {
            if unit.state() == PoliceState::Patrolling {
                let dist = unit.position().distance(position);
                if dist < best_dist && dist < 500.0 {
                    best_dist = dist;
                    best_unit = Some(*id);
                }
            }
        }

        if let Some(unit_id) = best_unit {
            if let Some(unit) = self.units.get_mut(&unit_id) {
                unit.assign_investigation(crime, position);
            }
        } else {
            // Spawn new unit
            self.spawn_unit_at(position, nav_mesh, wanted_level);
        }
    }

    fn process_backup_requests(
        &mut self,
        dt: f32,
        physics_world: &mut PhysicsWorld,
        nav_mesh: &NavMesh,
        wanted_level: WantedLevel,
    ) {
        let mut completed = Vec::new();

        for (i, request) in self.backup_requests.iter_mut().enumerate() {
            request.urgency += dt * 0.1;

            // Find units to respond
            if request.responding_units.len() < 3 {
                for (id, unit) in &mut self.units {
                    if unit.state() == PoliceState::Patrolling && !request.responding_units.contains(id) {
                        let dist = unit.position().distance(request.position);
                        if dist < 300.0 {
                            unit.assign_pursuit(0, request.position, PursuitMode::Standard);
                            request.responding_units.push(*id);
                            break;
                        }
                    }
                }
            }

            // Check if request fulfilled
            if request.responding_units.len() >= 2 {
                completed.push(i);
            }
        }

        // Remove completed requests
        for &i in completed.iter().rev() {
            self.backup_requests.remove(i);
        }
    }

    fn spawn_units(&mut self, dt: f32, nav_mesh: &NavMesh, wanted_level: WantedLevel, player_position: Vec3) {
        let target_units = match wanted_level.value() {
            1 => 2,
            2 => 4,
            3 => 8,
            4 => 12,
            5 => 20,
            _ => 0,
        };

        let current_units = self.units.len();

        if current_units < target_units {
            // Collect station data first to avoid borrow conflict
            let station_data: Vec<_> = self.stations
                .iter()
                .filter(|s| s.current_units < s.max_units)
                .map(|s| (s.position, s.unit_types.clone(), s.radius, s.max_units))
                .collect();

            for (station_pos, unit_types, radius, _max_units) in station_data {
                if rand::random::<f32>() < 0.05 * dt {
                    let unit_type = unit_types[rand::random::<usize>() % unit_types.len()];

                    let angle = rand::random::<f32>() * std::f32::consts::TAU;
                    let dist = rand::random::<f32>() * radius;
                    let pos = station_pos + Vec3::new(angle.cos() * dist, 0.0, angle.sin() * dist);

                    if pos.distance(player_position) > 100.0 {
                        self.spawn_unit(unit_type, pos, nav_mesh, wanted_level);
                    }
                }
            }
        }
    }

    fn spawn_unit(&mut self, unit_type: PoliceUnitType, position: Vec3, nav_mesh: &NavMesh, wanted_level: WantedLevel) {
        if let Ok(unit) = PoliceAI::new(unit_type, position, nav_mesh, wanted_level, self.next_unit_id) {
            self.units.insert(self.next_unit_id, unit);
            self.next_unit_id += 1;
        }
    }

    fn spawn_unit_at(&mut self, position: Vec3, nav_mesh: &NavMesh, wanted_level: WantedLevel) {
        let unit_type = match wanted_level.value() {
            1 => PoliceUnitType::Cruiser,
            2 => PoliceUnitType::Interceptor,
            3 => PoliceUnitType::SUV,
            4 => PoliceUnitType::SWATVan,
            5 => PoliceUnitType::Tank,
            _ => PoliceUnitType::Cruiser,
        };
        self.spawn_unit(unit_type, position, nav_mesh, wanted_level);
    }

    pub fn request_backup(&mut self, position: Vec3, urgency: f32) {
        self.backup_requests.push_back(BackupRequest {
            position,
            urgency,
            requested_time: 0.0,
            responding_units: Vec::new(),
        });
    }

    pub fn add_roadblock(&mut self, position: Vec3, direction: Vec3, length: f32, time: f32) {
        self.roadblocks.push(Roadblock {
            position,
            direction,
            length,
            created_time: time,
            active: true,
        });
    }

    pub fn add_spike_strip(&mut self, position: Vec3, direction: Vec3, length: f32, time: f32) {
        self.spike_strips.push(SpikeStrip {
            position,
            direction,
            length,
            created_time: time,
            active: true,
        });
    }

    pub fn check_spike_strip(&self, position: Vec3, velocity: Vec3) -> bool {
        for strip in &self.spike_strips {
            if strip.active {
                let to_strip = position - strip.position;
                let along = strip.direction.dot(to_strip);
                let perp = (to_strip - strip.direction * along).length();

                if along >= 0.0 && along <= strip.length && perp < 2.0 {
                    return true; // Hit spike strip
                }
            }
        }
        false
    }
}