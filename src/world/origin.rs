//! Floating world origin for large-world precision.
//!
//! The absolute world stays fixed (map chunks, region layout, heightmap sampling),
//! while physics and rendering use local coordinates: `local = absolute - origin`.
//! When the camera moves more than `rebase_distance` from the origin, the origin
//! snaps to a 256 m grid near the camera. Callers then move all local positions by
//! `-shift` (the returned origin change). The grid keeps terrain texture phases
//! continuous, because terrain UV scales divide 256 m into whole tiles.

use glam::{DVec3, Vec3};

/// Rebase grid size in meters. Matches the map chunk and terrain tile size.
pub const ORIGIN_SNAP: f64 = 256.0;

/// Default distance from the local origin before a rebase.
pub const DEFAULT_REBASE_DISTANCE: f32 = 1024.0;

/// Tracks the absolute position that maps to local coordinates (0, 0, 0).
#[derive(Debug, Clone)]
pub struct FloatingOrigin {
    origin: DVec3,
    rebase_distance: f32,
    rebases: u64,
}

impl Default for FloatingOrigin {
    fn default() -> Self {
        Self::new()
    }
}

impl FloatingOrigin {
    pub fn new() -> Self {
        Self::with_rebase_distance(DEFAULT_REBASE_DISTANCE)
    }

    pub fn with_rebase_distance(distance: f32) -> Self {
        Self {
            origin: DVec3::ZERO,
            rebase_distance: distance.max(1.0),
            rebases: 0,
        }
    }

    /// Absolute position of the local world origin. Y stays 0.
    pub fn origin(&self) -> DVec3 {
        self.origin
    }

    /// Origin as an f32 offset for shaders and local-space math.
    pub fn offset(&self) -> Vec3 {
        Vec3::new(self.origin.x as f32, 0.0, self.origin.z as f32)
    }

    pub fn rebase_distance(&self) -> f32 {
        self.rebase_distance
    }

    /// Number of distance-triggered rebases since startup.
    pub fn rebase_count(&self) -> u64 {
        self.rebases
    }

    /// Absolute position for a local point.
    pub fn absolute(&self, local: Vec3) -> DVec3 {
        self.origin + local.as_dvec3()
    }

    /// Absolute position as f32 for consumers that still take world coordinates (WorldMap).
    pub fn absolute_vec3(&self, local: Vec3) -> Vec3 {
        self.absolute(local).as_vec3()
    }

    /// Local position for an absolute point.
    pub fn to_local(&self, absolute: Vec3) -> Vec3 {
        (absolute.as_dvec3() - self.origin).as_vec3()
    }

    /// Local position for a high-precision absolute point.
    pub fn to_local_dvec(&self, absolute: DVec3) -> Vec3 {
        (absolute - self.origin).as_vec3()
    }

    fn snapped(absolute: DVec3) -> DVec3 {
        DVec3::new(
            (absolute.x / ORIGIN_SNAP).round() * ORIGIN_SNAP,
            0.0,
            (absolute.z / ORIGIN_SNAP).round() * ORIGIN_SNAP,
        )
    }

    /// Snap the origin to the grid near an absolute point, for example the spawn point.
    /// Returns the origin shift (new origin minus old origin).
    pub fn snap_to(&mut self, absolute: DVec3) -> Vec3 {
        let new_origin = Self::snapped(absolute);
        let shift = (new_origin - self.origin).as_vec3();
        self.origin = new_origin;
        shift
    }

    /// Rebase when the absolute focus is farther than the rebase distance from the
    /// origin. Returns the origin shift `new_origin - old_origin` when a rebase happens.
    /// Local positions must move by `-shift` after this call.
    pub fn maybe_rebase(&mut self, absolute_focus: DVec3) -> Option<Vec3> {
        let dx = absolute_focus.x - self.origin.x;
        let dz = absolute_focus.z - self.origin.z;
        let limit = self.rebase_distance as f64;
        if dx * dx + dz * dz <= limit * limit {
            return None;
        }
        let new_origin = Self::snapped(absolute_focus);
        if new_origin == self.origin {
            return None;
        }
        let shift = (new_origin - self.origin).as_vec3();
        self.origin = new_origin;
        self.rebases += 1;
        Some(shift)
    }
}
