//! Real elevation heightmap source.
//!
//! A real elevation source is a sidecar JSON file plus a PNG heightmap in the
//! same folder. Supported PNG encodings:
//!
//! - `terrarium`: Mapzen/AWS Terrain Tiles RGB encoding,
//!   `height_m = R * 256 + G + B / 256 - 32768`.
//! - `gray16`: 16-bit grayscale, linearly mapped from `min_height..max_height` meters.
//!
//! World X/Z map to the PNG with `origin` at the top-left corner of the image
//! (north-west) and `size_m` covering the full raster. Bilinear samples clamp
//! at the raster edges.
//!
//! `RealElevation::sample` returns decoded source heights. `sample_seabed`
//! fills ocean-floor cells clamped near sea level with a synthetic depth ramp
//! so flat open ocean sits below the water surface; terrain, physics and map
//! sampling use the filled heights.

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// Depth slope for synthetic seabed under real-elevation cells clamped to sea level:
/// meters of depth per meter of horizontal distance from dry land.
const SYNTHETIC_SEABED_SLOPE: f32 = 0.02;
/// Deepest synthetic seabed below sea level, in meters.
const SYNTHETIC_SEABED_MAX_DEPTH: f32 = 20.0;
/// Lower tolerance for a source cell clamped to sea level.
const SEA_LEVEL_CLAMP_EPSILON: f32 = 1e-4;
/// Cells up to this height above sea level count as missing ocean bathymetry
/// (clamped floor plus tiny positive noise), not dry shore.
const SYNTHETIC_SHORE_EPSILON: f32 = 0.05;

/// Default real elevation metadata file, relative to the project directory.
pub const DEFAULT_ELEVATION_CONFIG: &str = "assets/elevation/los_angeles_region.json";

/// How the PNG pixel values encode height in meters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ElevationEncoding {
    /// RGB terrain tile encoding: `height = R * 256 + G + B / 256 - 32768`.
    Terrarium,
    /// 16-bit grayscale mapped to the configured `min_height..max_height` range.
    Gray16,
}

fn default_encoding() -> ElevationEncoding {
    ElevationEncoding::Terrarium
}

#[derive(Debug, Clone, Deserialize)]
struct ElevationConfig {
    name: String,
    image: String,
    #[serde(default = "default_encoding")]
    encoding: ElevationEncoding,
    /// World X/Z of the top-left (north-west) raster corner in meters.
    origin: [f64; 2],
    /// World size of the full raster in meters: [X size, Z size].
    size_m: [f64; 2],
    /// Water plane height in meters. Sea level is `0.0` for real elevation data.
    #[serde(default)]
    sea_level: f64,
    /// Required for `gray16`: height in meters at pixel value 0.
    min_height: Option<f64>,
    /// Required for `gray16`: height in meters at pixel value 65535.
    max_height: Option<f64>,
    attribution: Option<String>,
}

/// A loaded real elevation raster. Clones share the sample buffer.
#[derive(Debug, Clone)]
pub struct RealElevation {
    name: String,
    encoding: ElevationEncoding,
    width: u32,
    height: u32,
    origin: [f32; 2],
    size_m: [f32; 2],
    sea_level: f32,
    min_height: f32,
    max_height: f32,
    attribution: Option<String>,
    /// Source heights as decoded from the raster.
    samples: Arc<Vec<f32>>,
    /// Terrain heights with synthetic seabed depth under sea-level ocean cells.
    seabed_samples: Arc<Vec<f32>>,
}

impl RealElevation {
    /// Load an elevation source from a JSON metadata file and its PNG image.
    pub fn load(config_path: &Path) -> Result<Self> {
        let config_text = fs::read_to_string(config_path)
            .with_context(|| format!("failed to read elevation metadata {}", config_path.display()))?;
        let config: ElevationConfig = serde_json::from_str(&config_text)
            .with_context(|| format!("failed to parse elevation metadata {}", config_path.display()))?;

        if config.name.trim().is_empty() {
            bail!("elevation metadata has an empty name");
        }
        if !(config.origin[0].is_finite() && config.origin[1].is_finite()) {
            bail!("elevation metadata origin must be finite");
        }
        if !(config.size_m[0].is_finite()
            && config.size_m[1].is_finite()
            && config.size_m[0] > 0.0
            && config.size_m[1] > 0.0)
        {
            bail!("elevation metadata size_m must be positive and finite");
        }
        if !config.sea_level.is_finite() {
            bail!("elevation metadata sea_level must be finite");
        }

        let parent = config_path.parent().unwrap_or_else(|| Path::new("."));
        let image_path = parent.join(&config.image);
        let bytes = fs::read(&image_path)
            .with_context(|| format!("failed to read elevation image {}", image_path.display()))?;
        let image = image::load_from_memory(&bytes)
            .with_context(|| format!("failed to decode elevation image {}", image_path.display()))?;

        let (width, height) = (image.width(), image.height());
        if width < 2 || height < 2 {
            bail!("elevation image {} is too small: {}x{}", image_path.display(), width, height);
        }

        let samples: Vec<f32> = match config.encoding {
            ElevationEncoding::Terrarium => {
                let rgb = image.to_rgb8();
                rgb.pixels()
                    .map(|p| p[0] as f32 * 256.0 + p[1] as f32 + p[2] as f32 / 256.0 - 32768.0)
                    .collect()
            }
            ElevationEncoding::Gray16 => {
                let gray = image.to_luma16();
                let min = config
                    .min_height
                    .ok_or_else(|| anyhow!("gray16 elevation metadata needs min_height"))?;
                let max = config
                    .max_height
                    .ok_or_else(|| anyhow!("gray16 elevation metadata needs max_height"))?;
                if !(min.is_finite() && max.is_finite() && max > min) {
                    bail!("gray16 elevation metadata needs finite min_height < max_height");
                }
                let range = (max - min) as f32;
                gray.as_raw()
                    .iter()
                    .map(|&v| min as f32 + (v as f32 / 65535.0) * range)
                    .collect()
            }
        };

        Self::from_validated(
            config.name,
            config.encoding,
            width,
            height,
            samples,
            [config.origin[0] as f32, config.origin[1] as f32],
            [config.size_m[0] as f32, config.size_m[1] as f32],
            config.sea_level as f32,
            config.attribution,
        )
    }

    /// Build an elevation source from an in-memory grid of heights in meters.
    /// Row-major in X: `samples[z * width + x]`.
    pub fn from_samples(
        name: impl Into<String>,
        width: u32,
        height: u32,
        samples: Vec<f32>,
        origin: [f32; 2],
        size_m: [f32; 2],
        sea_level: f32,
    ) -> Result<Self> {
        Self::from_validated(
            name.into(),
            ElevationEncoding::Terrarium,
            width,
            height,
            samples,
            origin,
            size_m,
            sea_level,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_validated(
        name: String,
        encoding: ElevationEncoding,
        width: u32,
        height: u32,
        samples: Vec<f32>,
        origin: [f32; 2],
        size_m: [f32; 2],
        sea_level: f32,
        attribution: Option<String>,
    ) -> Result<Self> {
        if width < 2 || height < 2 {
            bail!("elevation grid must be at least 2x2, got {}x{}", width, height);
        }
        if samples.len() != (width as usize) * (height as usize) {
            bail!(
                "elevation grid has {} samples, expected {} for {}x{}",
                samples.len(),
                width as usize * height as usize,
                width,
                height
            );
        }
        if !samples.iter().all(|v| v.is_finite()) {
            bail!("elevation grid contains a non-finite height");
        }
        if !(origin[0].is_finite() && origin[1].is_finite()) {
            bail!("elevation origin must be finite");
        }
        if !(size_m[0].is_finite() && size_m[1].is_finite() && size_m[0] > 0.0 && size_m[1] > 0.0) {
            bail!("elevation size_m must be positive and finite");
        }
        if !sea_level.is_finite() {
            bail!("elevation sea_level must be finite");
        }
        let min_height = samples.iter().copied().fold(f32::INFINITY, f32::min);
        let max_height = samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let seabed_samples = synthetic_seabed_samples(&samples, width, height, sea_level, size_m);
        Ok(Self {
            name,
            encoding,
            width,
            height,
            origin,
            size_m,
            sea_level,
            min_height,
            max_height,
            attribution,
            samples: Arc::new(samples),
            seabed_samples: Arc::new(seabed_samples),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn encoding(&self) -> ElevationEncoding {
        self.encoding
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// World X/Z of the top-left (north-west) raster corner in meters.
    pub fn origin(&self) -> [f32; 2] {
        self.origin
    }

    /// World size of the raster in meters: [X size, Z size].
    pub fn size_m(&self) -> [f32; 2] {
        self.size_m
    }

    /// Water plane height in meters.
    pub fn sea_level(&self) -> f32 {
        self.sea_level
    }

    pub fn min_height(&self) -> f32 {
        self.min_height
    }

    pub fn max_height(&self) -> f32 {
        self.max_height
    }

    pub fn attribution(&self) -> Option<&str> {
        self.attribution.as_deref()
    }

    /// Bilinear source height sample in meters at world (x, z). Clamps at raster edges.
    pub fn sample(&self, x: f32, z: f32) -> f32 {
        self.sample_grid(&self.samples, x, z)
    }

    /// Bilinear terrain height with synthetic seabed fill. Real-elevation ocean
    /// floor cells often clamp to sea level (0 m); the fill gives them a shallow
    /// shore ramp and a deep open-ocean floor so flat sea-level ocean sits below
    /// the water surface. Real negative shelves keep their source depth.
    pub fn sample_seabed(&self, x: f32, z: f32) -> f32 {
        self.sample_grid(&self.seabed_samples, x, z)
    }

    fn sample_grid(&self, samples: &[f32], x: f32, z: f32) -> f32 {
        let u = ((x - self.origin[0]) / self.size_m[0]).clamp(0.0, 1.0) * (self.width - 1) as f32;
        let v = ((z - self.origin[1]) / self.size_m[1]).clamp(0.0, 1.0) * (self.height - 1) as f32;
        let x0 = (u.floor() as u32).min(self.width - 2);
        let z0 = (v.floor() as u32).min(self.height - 2);
        let fx = (u - x0 as f32).clamp(0.0, 1.0);
        let fz = (v - z0 as f32).clamp(0.0, 1.0);
        let index = |ix: u32, iz: u32| (iz * self.width + ix) as usize;
        let ha = samples[index(x0, z0)];
        let hb = samples[index(x0 + 1, z0)];
        let hc = samples[index(x0, z0 + 1)];
        let hd = samples[index(x0 + 1, z0 + 1)];
        ha * (1.0 - fx) * (1.0 - fz)
            + hb * fx * (1.0 - fz)
            + hc * (1.0 - fx) * fz
            + hd * fx * fz
    }
}

/// Replace ocean-floor cells at sea level (including tiny positive noise) with a
/// synthetic depth ramp measured from the nearest dry land cell. Real cells
/// below sea level and dry land stay untouched.
fn synthetic_seabed_samples(
    samples: &[f32],
    width: u32,
    height: u32,
    sea_level: f32,
    size_m: [f32; 2],
) -> Vec<f32> {
    let mut filled = samples.to_vec();
    let needs_seabed = |value: f32| {
        value >= sea_level - SEA_LEVEL_CLAMP_EPSILON && value <= sea_level + SYNTHETIC_SHORE_EPSILON
    };
    if !samples.iter().any(|&value| needs_seabed(value)) {
        return filled;
    }

    let w = width as usize;
    let h = height as usize;
    let mut distance = vec![u32::MAX; w * h];
    let mut queue = VecDeque::new();
    for z in 0..h {
        for x in 0..w {
            let index = z * w + x;
            if samples[index] > sea_level + SYNTHETIC_SHORE_EPSILON {
                distance[index] = 0;
                queue.push_back((x, z));
            }
        }
    }

    let cell_m = ((size_m[0] / (width - 1) as f32) + (size_m[1] / (height - 1) as f32)) * 0.5;
    let depth_per_cell = cell_m * SYNTHETIC_SEABED_SLOPE;
    let max_depth = SYNTHETIC_SEABED_MAX_DEPTH;

    if queue.is_empty() {
        for (index, &value) in samples.iter().enumerate() {
            if needs_seabed(value) {
                filled[index] = sea_level - max_depth;
            }
        }
        return filled;
    }

    while let Some((x, z)) = queue.pop_front() {
        let next = distance[z * w + x] + 1;
        let mut relax = |nx: usize, nz: usize| {
            let index = nz * w + nx;
            if distance[index] > next {
                distance[index] = next;
                queue.push_back((nx, nz));
            }
        };
        if x > 0 {
            relax(x - 1, z);
        }
        if x + 1 < w {
            relax(x + 1, z);
        }
        if z > 0 {
            relax(x, z - 1);
        }
        if z + 1 < h {
            relax(x, z + 1);
        }
    }

    for (index, &value) in samples.iter().enumerate() {
        if needs_seabed(value) {
            let depth = (distance[index] as f32 * depth_per_cell).min(max_depth);
            filled[index] = sea_level - depth;
        }
    }
    filled
}
