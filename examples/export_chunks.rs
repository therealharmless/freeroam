//! Writes chunk files in the stable `FRCH` format for the current region.
//!
//! Run with:
//!   cargo run --example export_chunks -- [output_dir] [radius] [focus_x focus_z]
//!
//! Defaults: output `assets/chunks`, radius 2 (5 x 5 chunks around spawn), focus (26, 113).
//! The terrain and object records use the same generator as the game, so the output
//! can be loaded by `FileChunkProvider` and `WorldMap::with_chunk_provider`.
//! The Los Angeles data converter writes the same format from its own source data.

use anyhow::{Context, Result};
use freeroam::graphics::terrain::HeightmapSampler;
use freeroam::world::chunk_format::{ChunkData, ChunkProvider, FileChunkProvider};
use freeroam::world::elevation::{RealElevation, DEFAULT_ELEVATION_CONFIG};
use freeroam::world::map::WorldMap;
use freeroam::world::objects::collect_chunk_object_records;
use freeroam::world::streaming::ChunkCoord;
use glam::Vec3;
use std::path::{Path, PathBuf};

const CHUNK_SIZE: f32 = 256.0;
const RESOLUTION: u32 = 65;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let output_dir = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("assets/chunks"));
    let radius: i32 = match args.get(1) {
        Some(value) => value.parse().context("radius must be an integer")?,
        None => 2,
    };
    let focus = if args.len() >= 4 {
        Vec3::new(
            args[2].parse().context("focus_x must be a number")?,
            0.0,
            args[3].parse().context("focus_z must be a number")?,
        )
    } else {
        Vec3::new(26.0, 0.0, 113.0)
    };

    let sampler = match RealElevation::load(Path::new(DEFAULT_ELEVATION_CONFIG)) {
        Ok(real) => {
            println!("Terrain: real elevation ({})", DEFAULT_ELEVATION_CONFIG);
            HeightmapSampler::from_real(real)
        }
        Err(error) => {
            println!("Terrain: procedural fallback ({} could not load: {})", DEFAULT_ELEVATION_CONFIG, error);
            HeightmapSampler::new(CHUNK_SIZE, 250.0)
        }
    };
    let water_level = sampler.sea_level();
    let map = WorldMap::from_sampler(CHUNK_SIZE, RESOLUTION, radius, sampler.clone());
    let layout = map.layout();
    let center = ChunkCoord::from_position(focus, CHUNK_SIZE);
    let provider = FileChunkProvider::new(&output_dir);
    let height_at = |x: f32, z: f32| sampler.mesh_height(x, z, CHUNK_SIZE, RESOLUTION);

    let mut files = 0usize;
    let mut bytes_total = 0u64;
    let mut roads = 0usize;
    let mut buildings = 0usize;
    let mut colliders = 0usize;
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            let coord = ChunkCoord::new(center.x + dx, center.z + dz);
            let heights = sample_heights(&sampler, coord);
            let objects = collect_chunk_object_records(
                coord,
                CHUNK_SIZE,
                layout,
                water_level,
                height_at,
            );
            roads += objects.roads.len();
            buildings += objects.buildings.len();
            colliders += objects.colliders.len();
            let data = ChunkData::new(coord, CHUNK_SIZE, RESOLUTION, water_level, heights, objects);
            let bytes = data.to_bytes()?;
            provider.save_chunk(&data)?;
            bytes_total += bytes.len() as u64;
            files += 1;
        }
    }

    println!(
        "Wrote {} chunk file(s) ({} bytes) to {}: {} road segment(s), {} building(s), {} collider(s)",
        files,
        bytes_total,
        output_dir.display(),
        roads,
        buildings,
        colliders
    );
    Ok(())
}

fn sample_heights(sampler: &HeightmapSampler, coord: ChunkCoord) -> Vec<f32> {
    let mut heights = Vec::with_capacity((RESOLUTION * RESOLUTION) as usize);
    let x0 = coord.x as f32 * CHUNK_SIZE;
    let z0 = coord.z as f32 * CHUNK_SIZE;
    for iz in 0..RESOLUTION {
        for ix in 0..RESOLUTION {
            let wx = x0 + ix as f32 / (RESOLUTION - 1) as f32 * CHUNK_SIZE;
            let wz = z0 + iz as f32 / (RESOLUTION - 1) as f32 * CHUNK_SIZE;
            heights.push(sampler.sample(wx, wz));
        }
    }
    heights
}
