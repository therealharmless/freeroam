//! Simple Perlin noise implementation to avoid ambiguous imports from noise crate

use std::hash::{Hash, Hasher};
use std::collections::hash_map::DefaultHasher;

/// Simple Perlin noise generator
#[derive(Debug, Clone)]
pub struct Perlin {
    permutation: [usize; 512],
    seed: u32,
}

impl Perlin {
    /// Create a new Perlin noise generator with the given seed
    pub fn new(seed: u32) -> Self {
        let mut permutation = [0usize; 512];
        let mut p: Vec<usize> = (0..256).collect();

        // Use a simple deterministic shuffle based on seed
        let mut hasher = DefaultHasher::new();
        seed.hash(&mut hasher);
        let mut rng_state = hasher.finish();

        for i in (1..256).rev() {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            let j = (rng_state % (i + 1) as u64) as usize;
            p.swap(i, j);
        }

        for i in 0..256 {
            permutation[i] = p[i];
            permutation[i + 256] = p[i];
        }

        Self { permutation, seed }
    }

    /// Sample 2D Perlin noise
    pub fn get(&self, point: [f64; 2]) -> f64 {
        let x = point[0];
        let y = point[1];

        // Find unit grid cell containing point
        let xi = x.floor() as isize & 255;
        let yi = y.floor() as isize & 255;

        // Find relative x, y of point in grid cell
        let xf = x - x.floor();
        let yf = y - y.floor();

        // Compute fade curves for x, y
        let u = Self::fade(xf);
        let v = Self::fade(yf);

        // Hash coordinates of the 4 square corners
        let aa = self.permutation[self.permutation[xi as usize] + yi as usize];
        let ab = self.permutation[self.permutation[xi as usize] + (yi + 1) as usize];
        let ba = self.permutation[self.permutation[(xi + 1) as usize] + yi as usize];
        let bb = self.permutation[self.permutation[(xi + 1) as usize] + (yi + 1) as usize];

        // Add blended results from 4 corners of square
        let x1 = Self::lerp(Self::grad2d(aa, xf, yf), Self::grad2d(ba, xf - 1.0, yf), u);
        let x2 = Self::lerp(Self::grad2d(ab, xf, yf - 1.0), Self::grad2d(bb, xf - 1.0, yf - 1.0), u);

        Self::lerp(x1, x2, v)
    }

    /// Sample 3D Perlin noise
    pub fn get_3d(&self, point: [f64; 3]) -> f64 {
        let x = point[0];
        let y = point[1];
        let z = point[2];

        let xi = x.floor() as isize & 255;
        let yi = y.floor() as isize & 255;
        let zi = z.floor() as isize & 255;

        let xf = x - x.floor();
        let yf = y - y.floor();
        let zf = z - z.floor();

        let u = Self::fade(xf);
        let v = Self::fade(yf);
        let w = Self::fade(zf);

        let aaa = self.permutation[self.permutation[self.permutation[xi as usize] + yi as usize] + zi as usize];
        let aba = self.permutation[self.permutation[self.permutation[xi as usize] + (yi + 1) as usize] + zi as usize];
        let aab = self.permutation[self.permutation[self.permutation[xi as usize] + yi as usize] + (zi + 1) as usize];
        let abb = self.permutation[self.permutation[self.permutation[xi as usize] + (yi + 1) as usize] + (zi + 1) as usize];
        let baa = self.permutation[self.permutation[self.permutation[(xi + 1) as usize] + yi as usize] + zi as usize];
        let bba = self.permutation[self.permutation[self.permutation[(xi + 1) as usize] + (yi + 1) as usize] + zi as usize];
        let bab = self.permutation[self.permutation[self.permutation[(xi + 1) as usize] + yi as usize] + (zi + 1) as usize];
        let bbb = self.permutation[self.permutation[self.permutation[(xi + 1) as usize] + (yi + 1) as usize] + (zi + 1) as usize];

        let x1 = Self::lerp(Self::grad3d(aaa, xf, yf, zf), Self::grad3d(baa, xf - 1.0, yf, zf), u);
        let x2 = Self::lerp(Self::grad3d(aba, xf, yf - 1.0, zf), Self::grad3d(bba, xf - 1.0, yf - 1.0, zf), u);
        let x3 = Self::lerp(Self::grad3d(aab, xf, yf, zf - 1.0), Self::grad3d(bab, xf - 1.0, yf, zf - 1.0), u);
        let x4 = Self::lerp(Self::grad3d(abb, xf, yf - 1.0, zf - 1.0), Self::grad3d(bbb, xf - 1.0, yf - 1.0, zf - 1.0), u);

        let y1 = Self::lerp(x1, x2, v);
        let y2 = Self::lerp(x3, x4, v);

        Self::lerp(y1, y2, w)
    }

    fn fade(t: f64) -> f64 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    fn lerp(a: f64, b: f64, t: f64) -> f64 {
        a + t * (b - a)
    }

    fn grad2d(hash: usize, x: f64, y: f64) -> f64 {
        let h = hash & 15;
        let u = if h < 8 { x } else { y };
        let v = if h < 4 { y } else if h == 12 || h == 14 { x } else { 0.0 };
        ((h & 1) == 0) as i32 as f64 * u + ((h & 2) == 0) as i32 as f64 * v
    }

    fn grad3d(hash: usize, x: f64, y: f64, z: f64) -> f64 {
        let h = hash & 15;
        let u = if h < 8 { x } else { y };
        let v = if h < 4 { y } else if h == 12 || h == 14 { x } else { z };
        ((h & 1) == 0) as i32 as f64 * u + ((h & 2) == 0) as i32 as f64 * v
    }

    /// Set the seed for the noise generator
    pub fn set_seed(self, seed: u32) -> Self {
        Self::new(seed)
    }

    /// Get the current seed
    pub fn seed(&self) -> u32 {
        self.seed
    }
}