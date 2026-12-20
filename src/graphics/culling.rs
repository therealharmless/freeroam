//! Frustum culling, distance culling and LOD selection helpers.
//!
//! These helpers work in the renderer's local (floating-origin) space. Bounds are
//! plain AABBs so they are easy to test without a GPU device.

use glam::{Mat4, Vec3};

/// Model batches without an explicit draw distance stay visible this far (meters).
pub const DEFAULT_MODEL_DRAW_DISTANCE: f32 = 3000.0;
/// Streamed chunk objects switch to their far mesh LOD after this distance (meters).
pub const CHUNK_OBJECT_LOD_DISTANCE: f32 = 320.0;
/// Streamed chunk objects are culled beyond this distance (meters).
pub const CHUNK_OBJECT_DRAW_DISTANCE: f32 = 1200.0;

/// Axis-aligned bounding box in local render space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn from_points(points: impl IntoIterator<Item = Vec3>) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for point in points {
            min = min.min(point);
            max = max.max(point);
        }
        if !min.is_finite() || !max.is_finite() {
            return Self::new(Vec3::ZERO, Vec3::ZERO);
        }
        Self { min, max }
    }

    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn half_extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    pub fn translated(&self, translation: Vec3) -> Self {
        Self {
            min: self.min + translation,
            max: self.max + translation,
        }
    }

    /// Transform all eight corners by `matrix` and return their axis-aligned bounds.
    pub fn transformed(&self, matrix: &Mat4) -> Self {
        let mut points = [Vec3::ZERO; 8];
        let mut index = 0;
        for x in [self.min.x, self.max.x] {
            for y in [self.min.y, self.max.y] {
                for z in [self.min.z, self.max.z] {
                    points[index] = matrix.transform_point3(Vec3::new(x, y, z));
                    index += 1;
                }
            }
        }
        Self::from_points(points)
    }

    /// Shortest distance from `point` to this box. Zero when the point is inside.
    pub fn distance_to_point(&self, point: Vec3) -> f32 {
        let closest = point.clamp(self.min, self.max);
        (point - closest).length()
    }

    /// True when the box is not fully outside any frustum plane.
    /// `planes` use the equation `a*x + b*y + c*z + d = 0` with inward normals.
    pub fn in_frustum(&self, planes: &[[f32; 4]; 6]) -> bool {
        for plane in planes {
            let x = if plane[0] >= 0.0 { self.max.x } else { self.min.x };
            let y = if plane[1] >= 0.0 { self.max.y } else { self.min.y };
            let z = if plane[2] >= 0.0 { self.max.z } else { self.min.z };
            let distance = plane[0] * x + plane[1] * y + plane[2] * z + plane[3];
            if distance < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Extract the six inward-facing frustum planes from a view-projection matrix
/// (WebGPU clip depth 0..1, glam column-major matrix layout).
pub fn frustum_planes_from_view_proj(vp: Mat4) -> [[f32; 4]; 6] {
    let m = vp.to_cols_array_2d();

    // Row 3 is [m[0][3], m[1][3], m[2][3], m[3][3]].
    let row3 = [m[0][3], m[1][3], m[2][3], m[3][3]];
    let row0 = [m[0][0], m[1][0], m[2][0], m[3][0]];
    let row1 = [m[0][1], m[1][1], m[2][1], m[3][1]];
    let row2 = [m[0][2], m[1][2], m[2][2], m[3][2]];
    [
        // Left:   row 3 + row 0
        [row3[0] + row0[0], row3[1] + row0[1], row3[2] + row0[2], row3[3] + row0[3]],
        // Right:  row 3 - row 0
        [row3[0] - row0[0], row3[1] - row0[1], row3[2] - row0[2], row3[3] - row0[3]],
        // Bottom: row 3 + row 1
        [row3[0] + row1[0], row3[1] + row1[1], row3[2] + row1[2], row3[3] + row1[3]],
        // Top:    row 3 - row 1
        [row3[0] - row1[0], row3[1] - row1[1], row3[2] - row1[2], row3[3] - row1[3]],
        // Near:   row 2
        row2,
        // Far:    row 3 - row 2
        [row3[0] - row2[0], row3[1] - row2[1], row3[2] - row2[2], row3[3] - row2[3]],
    ]
}

/// Select a LOD index from thresholds: 0 below the first distance, then 1, 2, ...
/// With N thresholds there are N + 1 LOD levels (indices 0..=N).
pub fn select_lod(distance: f32, lod_distances: &[f32]) -> usize {
    let mut lod = 0usize;
    for &threshold in lod_distances {
        if distance > threshold {
            lod += 1;
        } else {
            break;
        }
    }
    lod.min(lod_distances.len())
}

/// Why a model batch was skipped this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCullReason {
    Frustum,
    Distance,
}

/// Result of testing a model batch against the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelVisibility {
    Culled(ModelCullReason),
    Visible { lod: usize, distance: f32 },
}

/// Test a model batch against the camera frustum and draw distance, then select its LOD.
pub fn model_visibility(
    bounds: &Aabb,
    planes: &[[f32; 4]; 6],
    camera_pos: Vec3,
    draw_distance: f32,
    lod_distances: &[f32],
) -> ModelVisibility {
    if !bounds.in_frustum(planes) {
        return ModelVisibility::Culled(ModelCullReason::Frustum);
    }
    let distance = bounds.distance_to_point(camera_pos);
    if distance > draw_distance {
        return ModelVisibility::Culled(ModelCullReason::Distance);
    }
    ModelVisibility::Visible {
        lod: select_lod(distance, lod_distances),
        distance,
    }
}
