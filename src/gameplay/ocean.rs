//! Ocean markers: floating buoys near the coast that give swimmers a goal.

use glam::Vec3;

/// Fixed buoy sites in absolute world XZ near the bay west of the spawn point.
/// Each site is deep enough to swim around on the bundled real elevation map.
pub const BUOY_SITES: [(f32, f32); 3] = [
    (-2120.0, 1100.0),
    (-2260.0, 1050.0),
    (-2400.0, 1000.0),
];

/// Minimum water depth at a buoy site, in meters (deep enough to swim around it).
pub const BUOY_MIN_DEPTH: f32 = 3.0;

/// A placed buoy: absolute XZ and the water level at that point.
pub type Buoy = (f32, f32, f32);

/// Keep the buoy sites that float in water at least `min_depth` deep.
/// `sample(x, z)` returns `(water_level, ground_height)` at absolute XZ.
pub fn place_buoys<F>(sites: &[(f32, f32)], min_depth: f32, sample: F) -> Vec<Buoy>
where
    F: Fn(f32, f32) -> (f32, f32),
{
    sites
        .iter()
        .filter_map(|&(x, z)| {
            let (level, ground) = sample(x, z);
            if level - ground >= min_depth {
                Some((x, z, level))
            } else {
                None
            }
        })
        .collect()
}

/// Horizontal distance from an absolute position to the nearest placed buoy.
pub fn nearest_buoy_distance(position: Vec3, buoys: &[Buoy]) -> Option<f32> {
    buoys
        .iter()
        .map(|&(x, z, _)| ((position.x - x).powi(2) + (position.z - z).powi(2)).sqrt())
        .fold(None, |best: Option<f32>, d| Some(best.map_or(d, |b| b.min(d))))
}
