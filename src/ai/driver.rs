//! Driver AI system for traffic simulation

use crate::ai::navmesh::{NavMesh, NavPath};
use crate::ai::behavior_tree::{BehaviorTree, BehaviorTreeBuilder, Blackboard, NodeStatus};
use crate::physics::vehicle::{VehiclePhysics, VehicleInput, VehicleConfig, VehicleState};
use crate::physics::world::PhysicsWorld;
use glam::{Vec3, Quat};
use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, HashSet, VecDeque, BinaryHeap};
use tracing::{debug, info};

/// Driver behavior types
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DriverType {
    Civilian,      // Normal law-abiding driver
    Aggressive,    // Speeds, tailgates, cuts off
    Cautious,      // Drives slowly, leaves large gaps
    Taxi,          // Picks up/drops off passengers
    Delivery,      // Follows route with stops
    Emergency,     // Police/ambulance/fire with sirens
    Getaway,       // Fleeing from police
    Lost,          // Driving erratically, looking for way
}

/// Driver state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DriverState {
    Cruising,
    Accelerating,
    Braking,
    Stopping,
    Turning,
    ChangingLane,
    Overtaking,
    WaitingAtLight,
    Yielding,
    Parking,
    Fleeing,
    Pursuing,
    Disabled,
}

/// Lane information
#[derive(Debug, Clone)]
pub struct Lane {
    pub id: u32,
    pub start: Vec3,
    pub end: Vec3,
    pub direction: Vec3,
    pub width: f32,
    pub speed_limit: f32,
    pub lane_type: LaneType,
    pub connections: Vec<LaneConnection>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LaneType {
    Normal,
    TurnLeft,
    TurnRight,
    Highway,
    Merge,
    Exit,
    Parking,
    BusOnly,
}

#[derive(Debug, Clone)]
pub struct LaneConnection {
    pub target_lane: u32,
    pub connection_type: ConnectionType,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConnectionType {
    Straight,
    LeftTurn,
    RightTurn,
    Merge,
    Fork,
}

/// Traffic light state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrafficLightState {
    Green,
    Yellow,
    Red,
}

/// Intersection
#[derive(Debug, Clone)]
pub struct Intersection {
    pub id: u32,
    pub center: Vec3,
    pub radius: f32,
    pub lanes: Vec<u32>, // Lane IDs entering intersection
    pub light_state: TrafficLightState,
    pub light_timer: f32,
    pub light_cycle: [f32; 3], // Green, Yellow, Red durations
}

/// Road network for traffic simulation
pub struct RoadNetwork {
    pub lanes: HashMap<u32, Lane>,
    pub intersections: HashMap<u32, Intersection>,
    pub lane_graph: HashMap<u32, Vec<u32>>, // Adjacency list
    pub spawn_points: Vec<LaneSpawnPoint>,
}

#[derive(Debug, Clone)]
pub struct LaneSpawnPoint {
    pub lane_id: u32,
    pub position: Vec3,
    pub direction: Vec3,
    pub spawn_rate: f32, // Vehicles per second
    pub allowed_types: Vec<DriverType>,
}

impl RoadNetwork {
    pub fn new() -> Self {
        Self {
            lanes: HashMap::new(),
            intersections: HashMap::new(),
            lane_graph: HashMap::new(),
            spawn_points: Vec::new(),
        }
    }

    pub fn add_lane(&mut self, lane: Lane) {
        let connections: Vec<u32> = lane.connections.iter().map(|c| c.target_lane).collect();
        self.lane_graph.insert(lane.id, connections);
        self.lanes.insert(lane.id, lane);
    }

    pub fn add_intersection(&mut self, intersection: Intersection) {
        self.intersections.insert(intersection.id, intersection);
    }

    pub fn find_lane_at(&self, position: Vec3, radius: f32) -> Option<u32> {
        for (id, lane) in &self.lanes {
            let lane_center = (lane.start + lane.end) * 0.5;
            if (position - lane_center).length() < radius {
                return Some(*id);
            }
        }
        None
    }

    pub fn find_path(&self, start_lane: u32, end_lane: u32) -> Option<Vec<u32>> {
        // A* pathfinding on lane graph
        use std::collections::BinaryHeap;
        use std::cmp::Ordering;

        #[derive(Clone, PartialEq)]
        struct Node {
            lane: u32,
            cost: f32,
            heuristic: f32,
            path: Vec<u32>,
        }

        impl Eq for Node {}

        impl Ord for Node {
            fn cmp(&self, other: &Self) -> Ordering {
                (other.cost + other.heuristic).partial_cmp(&(self.cost + self.heuristic)).unwrap()
            }
        }

        impl PartialOrd for Node {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut open = BinaryHeap::new();
        let mut closed = std::collections::HashSet::new();

        let start_lane_data = self.lanes.get(&start_lane)?;
        let end_lane_data = self.lanes.get(&end_lane)?;

        open.push(Node {
            lane: start_lane,
            cost: 0.0,
            heuristic: (start_lane_data.start - end_lane_data.start).length(),
            path: vec![start_lane],
        });

        while let Some(node) = open.pop() {
            if node.lane == end_lane {
                return Some(node.path);
            }

            if closed.contains(&node.lane) {
                continue;
            }
            closed.insert(node.lane);

            if let Some(neighbors) = self.lane_graph.get(&node.lane) {
                for &next_lane in neighbors {
                    if closed.contains(&next_lane) {
                        continue;
                    }

                    let lane_data = self.lanes.get(&next_lane)?;
                    let new_cost = node.cost + (lane_data.start - lane_data.end).length() / lane_data.speed_limit.max(1.0);
                    let heuristic = (lane_data.start - end_lane_data.start).length();

                    let mut new_path = node.path.clone();
                    new_path.push(next_lane);

                    open.push(Node {
                        lane: next_lane,
                        cost: new_cost,
                        heuristic,
                        path: new_path,
                    });
                }
            }
        }

        None
    }
}

/// Driver AI controller
pub struct DriverAI {
    driver_type: DriverType,
    state: DriverState,
    behavior_tree: BehaviorTree,
    blackboard: Blackboard,

    // Vehicle reference
    vehicle_id: Option<u64>,

    // Navigation
    current_lane: Option<u32>,
    target_lane: Option<u32>,
    lane_offset: f32, // -1.0 to 1.0 within lane
    path: VecDeque<u32>,
    path_update_timer: f32,

    // Target
    destination: Vec3,
    current_target: Vec3,

    // Driving parameters
    target_speed: f32,
    current_speed: f32,
    max_speed: f32,
    acceleration: f32,
    braking: f32,
    follow_distance: f32,
    reaction_time: f32,

    // Steering
    steer_input: f32,
    target_steer: f32,

    // Traffic awareness
    lead_vehicle: Option<u64>,
    lead_distance: f32,
    lead_speed: f32,

    // Intersection
    current_intersection: Option<u32>,
    intersection_timer: f32,

    // RNG
    rng: ChaCha8Rng,
}

impl DriverAI {
    pub fn new(
        driver_type: DriverType,
        start_position: Vec3,
        destination: Vec3,
        road_network: &RoadNetwork,
        seed: u64,
    ) -> Result<Self> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        // Set driving parameters based on type
        let (max_speed, follow_dist, reaction, accel, brake) = match driver_type {
            DriverType::Civilian => (30.0, 2.0, 1.0, 3.0, 8.0),
            DriverType::Aggressive => (50.0, 0.5, 0.3, 5.0, 10.0),
            DriverType::Cautious => (20.0, 4.0, 1.5, 2.0, 6.0),
            DriverType::Taxi => (35.0, 1.5, 0.8, 4.0, 9.0),
            DriverType::Delivery => (25.0, 2.5, 1.2, 2.5, 7.0),
            DriverType::Emergency => (60.0, 1.0, 0.2, 6.0, 12.0),
            DriverType::Getaway => (70.0, 0.3, 0.1, 8.0, 15.0),
            DriverType::Lost => (15.0, 3.0, 2.0, 1.5, 5.0),
        };

        let mut blackboard = Blackboard::new();
        blackboard.set_float("max_speed", max_speed);
        blackboard.set_float("target_speed", max_speed * 0.9);
        blackboard.set_vec3("destination", destination);
        blackboard.set_bool("emergency", matches!(driver_type, DriverType::Emergency));

        let behavior_tree = Self::create_behavior_tree(driver_type);

        Ok(Self {
            driver_type,
            state: DriverState::Cruising,
            behavior_tree,
            blackboard,
            vehicle_id: None,
            current_lane: None,
            target_lane: None,
            lane_offset: 0.0,
            path: VecDeque::new(),
            path_update_timer: 0.0,
            destination,
            current_target: destination,
            target_speed: max_speed * 0.9,
            current_speed: 0.0,
            max_speed,
            acceleration: accel,
            braking: brake,
            follow_distance: follow_dist,
            reaction_time: reaction,
            steer_input: 0.0,
            target_steer: 0.0,
            lead_vehicle: None,
            lead_distance: f32::MAX,
            lead_speed: 0.0,
            current_intersection: None,
            intersection_timer: 0.0,
            rng,
        })
    }

    fn create_behavior_tree(driver_type: DriverType) -> BehaviorTree {
        // Use direct node construction since the builder API changed
        let root = Box::new(crate::ai::behavior_tree::SelectorNode::with_children("Driver Root", vec![
            Self::emergency_branch(),
            Self::getaway_branch(),
            Self::intersection_branch(),
            Self::traffic_branch(),
            Self::navigation_branch(),
            Self::cruising_branch(),
        ]));

        BehaviorTree::new(root)
    }

    fn emergency_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Emergency", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Is Emergency", |bb| bb.get_bool("emergency").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Siren On", |bb| bb.get_bool("siren").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Emergency Drive", |bb, dt| NodeStatus::Running)),
        ]))
    }

    fn getaway_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Getaway", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Is Getaway", |bb| bb.get_bool("getaway").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Police Nearby", |bb| bb.get_bool("police_nearby").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Evade Police", |bb, dt| NodeStatus::Running)),
        ]))
    }

    fn intersection_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        let red_light = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Red Light", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Light Red", |bb| bb.get_bool("light_red").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Stop", |bb, dt| NodeStatus::Running)),
        ]));
        let yellow_light = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Yellow Light", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Light Yellow", |bb| bb.get_bool("light_yellow").unwrap_or(false))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Prepare Stop", |bb, dt| NodeStatus::Running)),
        ]));
        let go_through = Box::new(crate::ai::behavior_tree::ActionNode::new("Go Through", |bb, dt| NodeStatus::Running));

        let intersection_logic = Box::new(crate::ai::behavior_tree::SelectorNode::with_children("Intersection Logic", vec![red_light, yellow_light, go_through]));

        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Intersection", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("At Intersection", |bb| bb.get_bool("at_intersection").unwrap_or(false))),
            intersection_logic,
        ]))
    }

    fn traffic_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        let too_close = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Too Close", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Distance Small", |bb| bb.get_float("lead_distance").unwrap_or(f32::MAX) < bb.get_float("follow_distance").unwrap_or(2.0))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Brake", |bb, dt| NodeStatus::Running)),
        ]));
        let match_speed = Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Match Speed", vec![
            Box::new(crate::ai::behavior_tree::ActionNode::new("Follow", |bb, dt| NodeStatus::Running)),
        ]));

        let following = Box::new(crate::ai::behavior_tree::SelectorNode::with_children("Following", vec![too_close, match_speed]));

        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Traffic", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Lead Vehicle", |bb| bb.get_entity("lead_vehicle").is_some())),
            following,
        ]))
    }

    fn navigation_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::SequenceNode::with_children("Navigation", vec![
            Box::new(crate::ai::behavior_tree::ConditionNode::new("Has Path", |bb| !bb.get_bool("path_empty").unwrap_or(true))),
            Box::new(crate::ai::behavior_tree::ActionNode::new("Follow Path", |bb, dt| NodeStatus::Running)),
        ]))
    }

    fn cruising_branch() -> Box<dyn crate::ai::behavior_tree::BehaviorNode> {
        Box::new(crate::ai::behavior_tree::ActionNode::new("Cruise", |bb, dt| NodeStatus::Running))
    }

    /// Update driver AI
    pub fn update(
        &mut self,
        dt: f32,
        physics_world: &mut PhysicsWorld,
        road_network: &RoadNetwork,
        vehicle_state: &VehicleState,
        nearby_vehicles: &[(u64, VehicleState)],
        traffic_lights: &[(u32, TrafficLightState)],
    ) -> DriverOutput {
        // Update perception
        self.update_perception(vehicle_state, nearby_vehicles, traffic_lights, road_network);

        // Update blackboard
        self.blackboard.set_vec3("position", vehicle_state.position);
        self.blackboard.set_vec3("velocity", vehicle_state.linear_velocity);
        self.blackboard.set_float("speed", vehicle_state.speed_kmh / 3.6);
        self.blackboard.set_float("dt", dt);

        // Run behavior tree
        let status = self.behavior_tree.tick(dt);

        // Extract output
        let output = self.extract_output(road_network, vehicle_state, dt);

        // Update navigation
        self.update_navigation(dt, road_network, vehicle_state);

        output
    }

    fn update_perception(
        &mut self,
        vehicle_state: &VehicleState,
        nearby_vehicles: &[(u64, VehicleState)],
        traffic_lights: &[(u32, TrafficLightState)],
        road_network: &RoadNetwork,
    ) {
        // Find lead vehicle
        let forward = vehicle_state.rotation * Vec3::NEG_Z;
        let mut closest_lead: Option<(u64, f32, f32)> = None;

        for (id, other) in nearby_vehicles {
            let to_other = other.position - vehicle_state.position;
            let dist = to_other.length();

            if dist < 0.5 || dist > 100.0 {
                continue;
            }

            // Check if in front and same lane
            let dot = forward.dot(to_other.normalize_or_zero());
            if dot > 0.7 { // Within 45 degrees of forward
                if closest_lead.is_none() || dist < closest_lead.unwrap().1 {
                    closest_lead = Some((*id, dist, other.speed_kmh / 3.6));
                }
            }
        }

        if let Some((id, dist, speed)) = closest_lead {
            self.lead_vehicle = Some(id);
            self.lead_distance = dist;
            self.lead_speed = speed;
            self.blackboard.set_entity("lead_vehicle", id);
            self.blackboard.set_float("lead_distance", dist);
            self.blackboard.set_float("lead_speed", speed);
        } else {
            self.lead_vehicle = None;
            self.lead_distance = f32::MAX;
            self.lead_speed = 0.0;
            self.blackboard.set_bool("lead_vehicle_exists", false);
        }

        // Check intersections
        // Simplified: check if near any intersection
        for (id, intersection) in &road_network.intersections {
            let dist = (vehicle_state.position - intersection.center).length();
            if dist < intersection.radius + 10.0 {
                self.current_intersection = Some(*id);
                self.blackboard.set_bool("at_intersection", true);
                self.blackboard.set_bool("light_red", intersection.light_state == TrafficLightState::Red);
                self.blackboard.set_bool("light_yellow", intersection.light_state == TrafficLightState::Yellow);
                break;
            }
        }

        // Check traffic lights
        for (light_id, state) in traffic_lights {
            // Would check if this light affects current lane
        }
    }

    fn update_navigation(&mut self, dt: f32, road_network: &RoadNetwork, vehicle_state: &VehicleState) {
        self.path_update_timer -= dt;

        if self.path_update_timer <= 0.0 {
            // Find current lane
            if let Some(lane_id) = road_network.find_lane_at(vehicle_state.position, 5.0) {
                self.current_lane = Some(lane_id);

                // If no path, find one to destination
                if self.path.is_empty() {
                    if let Some(dest_lane) = road_network.find_lane_at(self.destination, 10.0) {
                        if let Some(path) = road_network.find_path(lane_id, dest_lane) {
                            self.path = path.into();
                            self.path.pop_front(); // Remove current lane
                        }
                    }
                }

                // Update target lane
                if let Some(&next_lane) = self.path.front() {
                    self.target_lane = Some(next_lane);
                }
            }

            self.path_update_timer = 2.0;
        }
    }

    fn extract_output(&mut self, road_network: &RoadNetwork, vehicle_state: &VehicleState, dt: f32) -> DriverOutput {
        let mut output = DriverOutput {
            input: VehicleInput::default(),
            state: self.state,
            target_lane: self.target_lane,
            lane_offset: self.lane_offset,
        };

        // Determine target speed based on state
        match self.state {
            DriverState::Cruising => output.input.throttle = 0.5,
            DriverState::Accelerating => output.input.throttle = 1.0,
            DriverState::Braking => output.input.brake = 0.8,
            DriverState::Stopping => output.input.brake = 1.0,
            DriverState::Fleeing => output.input.throttle = 1.0,
            DriverState::Pursuing => output.input.throttle = 0.9,
            _ => output.input.throttle = 0.3,
        }

        // Steering towards target lane
        if let Some(target_lane_id) = self.target_lane {
            if let Some(lane) = road_network.lanes.get(&target_lane_id) {
                // Calculate desired offset
                let lane_center = (lane.start + lane.end) * 0.5;
                let to_center = lane_center - vehicle_state.position;
                let lateral = vehicle_state.rotation * Vec3::X;
                let offset = lateral.dot(to_center) / lane.width;
                self.lane_offset = offset.clamp(-1.0, 1.0);
                output.input.steer = -offset * 0.5; // Steer toward center
            }
        }

        // Follow lead vehicle
        if self.lead_vehicle.is_some() {
            let target_gap = self.follow_distance * (vehicle_state.speed_kmh / 3.6).max(5.0);
            if self.lead_distance < target_gap {
                output.input.brake = 0.5 + (target_gap - self.lead_distance) / target_gap * 0.5;
                output.input.throttle = 0.0;
            }
        }

        output
    }

    /// Set vehicle reference
    pub fn set_vehicle(&mut self, vehicle_id: u64) {
        self.vehicle_id = Some(vehicle_id);
    }

    /// Set destination
    pub fn set_destination(&mut self, destination: Vec3) {
        self.destination = destination;
        self.current_target = destination;
        self.path.clear();
        self.path_update_timer = 0.0;
    }

    /// Set driver type
    pub fn set_driver_type(&mut self, driver_type: DriverType) {
        self.driver_type = driver_type;
    }
}

/// Output from driver AI
#[derive(Debug, Clone)]
pub struct DriverOutput {
    pub input: VehicleInput,
    pub state: DriverState,
    pub target_lane: Option<u32>,
    pub lane_offset: f32,
}

/// Traffic manager
pub struct TrafficManager {
    road_network: RoadNetwork,
    vehicles: std::collections::HashMap<u64, (VehiclePhysics, DriverAI)>,
    traffic_lights: std::collections::HashMap<u32, TrafficLightController>,
    next_vehicle_id: u64,
    spawn_timer: f32,
    density: f32,
}

#[derive(Debug, Clone)]
pub struct TrafficLightController {
    pub intersection_id: u32,
    pub state: TrafficLightState,
    pub timer: f32,
    pub cycle: [f32; 3], // Green, Yellow, Red
    pub offset: f32,     // Phase offset for coordination
}

impl TrafficManager {
    pub fn new(road_network: RoadNetwork) -> Self {
        // Create traffic light controllers from intersections
        let mut traffic_lights = HashMap::new();
        for (id, intersection) in &road_network.intersections {
            traffic_lights.insert(*id, TrafficLightController {
                intersection_id: *id,
                state: TrafficLightState::Green,
                timer: 0.0,
                cycle: intersection.light_cycle,
                offset: rand::random::<f32>() * 10.0,
            });
        }

        Self {
            road_network,
            vehicles: HashMap::new(),
            traffic_lights,
            next_vehicle_id: 1,
            spawn_timer: 0.0,
            density: 1.0,
        }
    }

    pub fn update(
        &mut self,
        dt: f32,
        physics_world: &mut PhysicsWorld,
        player_position: Vec3,
    ) {
        // Update traffic lights
        for (_, light) in &mut self.traffic_lights {
            light.timer += dt;
            let cycle_time = light.cycle[0] + light.cycle[1] + light.cycle[2];
            let phase = (light.timer + light.offset) % cycle_time;

            if phase < light.cycle[0] {
                light.state = TrafficLightState::Green;
            } else if phase < light.cycle[0] + light.cycle[1] {
                light.state = TrafficLightState::Yellow;
            } else {
                light.state = TrafficLightState::Red;
            }
        }

        // Update vehicles
        let mut to_remove = Vec::new();

        // Collect vehicle IDs and nearby data before mutable iteration
        let vehicle_ids: Vec<_> = self.vehicles.keys().copied().collect();
        let nearby_vehicle_states: std::collections::HashMap<_, _> = self.vehicles
            .iter()
            .map(|(id, (v, _))| (*id, v.get_state(physics_world)))
            .collect();

        for id in vehicle_ids {
            let (vehicle, driver) = self.vehicles.get_mut(&id).unwrap();
            let vehicle_state = vehicle.get_state(physics_world);

            // Get nearby vehicles from pre-collected data
            let nearby: Vec<_> = nearby_vehicle_states
                .iter()
                .filter(|(other_id, _)| **other_id != id)
                .map(|(other_id, state)| (*other_id, state.clone()))
                .collect();

            // Get traffic light states
            let lights: Vec<_> = self.traffic_lights.iter()
                .map(|(id, c)| (*id, c.state))
                .collect();

            let output = driver.update(dt, physics_world, &self.road_network, &vehicle_state, &nearby, &lights);

            // Apply input to vehicle
            vehicle.update(physics_world, dt, output.input);

            // Check if vehicle should despawn
            if vehicle_state.position.distance(player_position) > 300.0 {
                to_remove.push(id);
            }
        }

        for id in to_remove {
            if let Some((vehicle, _)) = self.vehicles.remove(&id) {
                physics_world.remove_body(vehicle.vehicle_id());
            }
        }

        // Spawn new vehicles
        self.spawn_vehicles(dt, physics_world, player_position);
    }

    fn spawn_vehicles(&mut self, dt: f32, physics_world: &mut PhysicsWorld, player_position: Vec3) {
        self.spawn_timer += dt;

        let spawn_rate = 0.5 * self.density; // Base spawn rate

        if self.spawn_timer > 1.0 / spawn_rate.max(0.1) {
            self.spawn_timer = 0.0;

            // Try each spawn point
            for spawn_point in &self.road_network.spawn_points {
                if rand::random::<f32>() < spawn_point.spawn_rate * dt {
                    let driver_type = spawn_point.allowed_types
                        [rand::random::<usize>() % spawn_point.allowed_types.len()];

                    // Check if spawn point is clear
                    let nearby = self.vehicles.values()
                        .any(|(v, _)| {
                            let state = v.get_state(physics_world);
                            state.position.distance(spawn_point.position) < 10.0
                        });

                    if !nearby && spawn_point.position.distance(player_position) > 50.0 {
                        // Create vehicle
                        let config = VehicleConfig::default();
                        if let Ok(mut vehicle) = VehiclePhysics::new(
                            physics_world,
                            config,
                            spawn_point.position,
                            Quat::from_rotation_y(spawn_point.direction.x.atan2(spawn_point.direction.z)),
                        ) {
                            let mut driver = DriverAI::new(
                                driver_type,
                                spawn_point.position,
                                player_position + Vec3::new(
                                    rand::random::<f32>() * 1000.0 - 500.0,
                                    0.0,
                                    rand::random::<f32>() * 1000.0 - 500.0,
                                ),
                                &self.road_network,
                                self.next_vehicle_id,
                            ).unwrap();

                            driver.set_vehicle(vehicle.vehicle_id().0);
                            self.vehicles.insert(self.next_vehicle_id, (vehicle, driver));
                            self.next_vehicle_id += 1;
                        }
                    }
                }
            }
        }
    }
}