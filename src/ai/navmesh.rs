//! Navigation mesh system (stubbed - recast_navigation not on crates.io)

use glam::Vec3;
use anyhow::Result;
use std::collections::HashMap;
use tracing::info;

/// Navigation mesh configuration
#[derive(Debug, Clone)]
pub struct NavMeshConfig {
    pub cell_size: f32,
    pub cell_height: f32,
    pub agent_height: f32,
    pub agent_radius: f32,
    pub agent_max_climb: f32,
    pub agent_max_slope: f32,
    pub region_min_size: f32,
    pub region_merge_size: f32,
    pub edge_max_len: f32,
    pub edge_max_error: f32,
    pub verts_per_poly: u32,
    pub detail_sample_dist: f32,
    pub detail_sample_max_error: f32,
    pub tile_size: f32,
    pub tile_count: u32,
}

impl Default for NavMeshConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.3,
            cell_height: 0.2,
            agent_height: 2.0,
            agent_radius: 0.5,
            agent_max_climb: 0.9,
            agent_max_slope: 45.0,
            region_min_size: 8.0,
            region_merge_size: 20.0,
            edge_max_len: 12.0,
            edge_max_error: 1.3,
            verts_per_poly: 6,
            detail_sample_dist: 6.0,
            detail_sample_max_error: 1.0,
            tile_size: 128.0,
            tile_count: 256,
        }
    }
}

/// Navigation mesh wrapper (stubbed)
pub struct NavMesh {
    config: NavMeshConfig,
    tiles: HashMap<(i32, i32), NavMeshTile>,
    dirty_tiles: Vec<(i32, i32)>,
}

#[derive(Debug, Clone)]
pub struct NavMeshTile {
    bounds: [Vec3; 2], // min, max
    needs_rebuild: bool,
}

impl NavMesh {
    pub fn new(config: NavMeshConfig) -> Result<Self> {
        info!("Creating navigation mesh (stubbed)");

        Ok(Self {
            config,
            tiles: HashMap::new(),
            dirty_tiles: Vec::new(),
        })
    }

    /// Build navmesh from world geometry (stubbed)
    pub fn build(&mut self, geometry: &NavMeshGeometry) -> Result<()> {
        info!("Building navmesh with {} vertices, {} triangles (stubbed)", geometry.vertices.len(), geometry.indices.len() / 3);
        Ok(())
    }

    /// Add a tile for large world streaming (stubbed)
    pub fn add_tile(&mut self, tile_x: i32, tile_z: i32, _geometry: &NavMeshGeometry) -> Result<()> {
        let bounds = self.tile_bounds(tile_x, tile_z);
        self.tiles.insert((tile_x, tile_z), NavMeshTile {
            bounds,
            needs_rebuild: false,
        });
        Ok(())
    }

    /// Remove a tile (stubbed)
    pub fn remove_tile(&mut self, tile_x: i32, tile_z: i32) -> Result<()> {
        self.tiles.remove(&(tile_x, tile_z));
        Ok(())
    }

    /// Mark tile as dirty (needs rebuild)
    pub fn mark_dirty(&mut self, tile_x: i32, tile_z: i32) {
        if let Some(tile) = self.tiles.get_mut(&(tile_x, tile_z)) {
            tile.needs_rebuild = true;
            self.dirty_tiles.push((tile_x, tile_z));
        }
    }

    /// Rebuild dirty tiles (stubbed)
    pub fn rebuild_dirty(&mut self, _geometry_provider: &dyn Fn(i32, i32) -> Option<NavMeshGeometry>) -> Result<()> {
        self.dirty_tiles.clear();
        Ok(())
    }

    /// Find path between two points (stubbed - returns straight line)
    pub fn find_path(&self, start: Vec3, end: Vec3) -> Result<Vec<Vec3>> {
        // Return a simple straight-line path
        Ok(vec![start, end])
    }

    /// Find nearest point on navmesh (stubbed)
    pub fn nearest_point(&self, point: Vec3) -> Result<Vec3> {
        Ok(point)
    }

    /// Raycast on navmesh (stubbed)
    pub fn raycast(&self, _start: Vec3, end: Vec3) -> Result<Option<Vec3>> {
        Ok(Some(end))
    }

    /// Get random point on navmesh (stubbed)
    pub fn random_point(&self) -> Result<Vec3> {
        Ok(Vec3::ZERO)
    }

    /// Get navmesh bounds
    pub fn bounds(&self) -> [Vec3; 2] {
        let mut min = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut max = Vec3::new(f32::MIN, f32::MIN, f32::MIN);

        for tile in self.tiles.values() {
            min = min.min(tile.bounds[0]);
            max = max.max(tile.bounds[1]);
        }

        if min == Vec3::new(f32::MAX, f32::MAX, f32::MAX) {
            [Vec3::new(-1000.0, -1000.0, -1000.0), Vec3::new(1000.0, 1000.0, 1000.0)]
        } else {
            [min, max]
        }
    }

    fn tile_bounds(&self, tile_x: i32, tile_z: i32) -> [Vec3; 2] {
        let min = Vec3::new(
            tile_x as f32 * self.config.tile_size,
            -1000.0,
            tile_z as f32 * self.config.tile_size,
        );
        let max = Vec3::new(
            (tile_x + 1) as f32 * self.config.tile_size,
            1000.0,
            (tile_z + 1) as f32 * self.config.tile_size,
        );
        [min, max]
    }
}

/// Geometry for navmesh building
#[derive(Debug, Clone)]
pub struct NavMeshGeometry {
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub areas: Vec<u8>,
}

impl NavMeshGeometry {
    pub fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            areas: Vec::new(),
        }
    }

    pub fn add_triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, area: u8) {
        let base = self.vertices.len() as u32;
        self.vertices.push(a);
        self.vertices.push(b);
        self.vertices.push(c);
        self.indices.push(base);
        self.indices.push(base + 1);
        self.indices.push(base + 2);
        self.areas.push(area);
        self.areas.push(area);
        self.areas.push(area);
    }
}

/// Navigation path with waypoints
#[derive(Debug, Clone)]
pub struct NavPath {
    pub waypoints: Vec<Vec3>,
    pub current_waypoint: usize,
    pub total_length: f32,
}

impl NavPath {
    pub fn new(waypoints: Vec<Vec3>) -> Self {
        let mut total_length = 0.0;
        for i in 1..waypoints.len() {
            total_length += (waypoints[i] - waypoints[i - 1]).length();
        }

        Self {
            waypoints,
            current_waypoint: 0,
            total_length,
        }
    }

    pub fn current_target(&self) -> Option<Vec3> {
        self.waypoints.get(self.current_waypoint).copied()
    }

    pub fn advance(&mut self, position: Vec3, arrive_distance: f32) -> bool {
        while self.current_waypoint < self.waypoints.len() {
            let target = self.waypoints[self.current_waypoint];
            if (position - target).length() < arrive_distance {
                self.current_waypoint += 1;
            } else {
                break;
            }
        }

        self.current_waypoint >= self.waypoints.len()
    }

    pub fn is_complete(&self) -> bool {
        self.current_waypoint >= self.waypoints.len()
    }

    pub fn remaining_distance(&self, position: Vec3) -> f32 {
        if self.is_complete() {
            return 0.0;
        }

        let mut dist = (position - self.waypoints[self.current_waypoint]).length();
        for i in self.current_waypoint + 1..self.waypoints.len() {
            dist += (self.waypoints[i] - self.waypoints[i - 1]).length();
        }
        dist
    }
}

/// Crowd simulation for multiple agents (stubbed)
pub struct CrowdSimulation {
    agents: HashMap<u64, CrowdAgent>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CrowdAgent {
    position: Vec3,
    velocity: Vec3,
    radius: f32,
    height: f32,
}

impl CrowdSimulation {
    pub fn new(_nav_mesh: &NavMesh, _max_agents: u32) -> Result<Self> {
        Ok(Self {
            agents: HashMap::new(),
        })
    }

    pub fn add_agent(&mut self, id: u64, position: Vec3, radius: f32, height: f32) -> Result<()> {
        self.agents.insert(id, CrowdAgent {
            position,
            velocity: Vec3::ZERO,
            radius,
            height,
        });
        Ok(())
    }

    pub fn remove_agent(&mut self, id: u64) {
        self.agents.remove(&id);
    }

    pub fn set_agent_target(&mut self, id: u64, target: Vec3) -> Result<()> {
        if let Some(agent) = self.agents.get_mut(&id) {
            // Simple steering toward target
            let dir = (target - agent.position).normalize_or_zero();
            agent.velocity = dir * 5.0;
        }
        Ok(())
    }

    pub fn update(&mut self, dt: f32) {
        for agent in self.agents.values_mut() {
            agent.position += agent.velocity * dt;
        }
    }

    pub fn get_agent_position(&self, id: u64) -> Option<Vec3> {
        self.agents.get(&id).map(|a| a.position)
    }

    pub fn get_agent_velocity(&self, id: u64) -> Option<Vec3> {
        self.agents.get(&id).map(|a| a.velocity)
    }

    pub fn get_agent_state(&self, id: u64) -> Option<CrowdAgentState> {
        self.agents.get(&id).map(|a| CrowdAgentState {
            position: a.position,
            velocity: a.velocity,
        })
    }
}

#[derive(Debug, Clone)]
pub struct CrowdAgentState {
    pub position: Vec3,
    pub velocity: Vec3,
}