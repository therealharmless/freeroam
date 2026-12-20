//! Stable chunk data format and file-backed chunk provider.
//!
//! A chunk file holds one map chunk: terrain heights, water data, roads, buildings,
//! signs, props and static box colliders. Files use little-endian binary encoding so
//! external converters (for example the Los Angeles data converter) can write them
//! without the game.
//!
//! # File layout (version 1)
//!
//! All integers and floats are little endian.
//!
//! Header (44 bytes):
//! - magic: `FRCH` (4 bytes)
//! - version: `u32` (1)
//! - chunk x, chunk z: `i32`
//! - chunk size in meters: `f32`
//! - terrain resolution (vertices per edge): `u32`
//! - flags: `u32` (must be 0)
//! - section count: `u32`
//! - body length in bytes: `u32`
//! - checksum: `u64`, FNV-1a over the body (section table and payloads)
//!
//! Body:
//! - section table: for each section, a 4-byte ASCII tag and a `u32` payload length
//! - section payloads in table order
//!
//! Sections:
//! - `TERR`: `resolution * resolution` heights (`f32`, row-major: `z * resolution + x`),
//!   then minimum height and maximum height (`f32`)
//! - `WATR`: water level (`f32`), water fraction (`f32`), has-water flag (`u8`, 0 or 1)
//! - `ROAD`: count (`u32`), then per road: texture path (length-prefixed UTF-8),
//!   width, start x/z, end x/z, V at start, V at end (`f32`)
//! - `BLDG`: count (`u32`), then per building: center x/z, half extents x/z,
//!   base Y, height, yaw (`f32`), wall palette index (`u8`), detail seed (`u32`)
//! - `SIGN`: count (`u32`), then per sign: position x / base Y / z, facing yaw,
//!   width, height (`f32`), texture path (length-prefixed UTF-8)
//! - `PROP`: count (`u32`), then per prop: kind (`u8`), center x/y/z,
//!   half extents x/y/z, yaw (`f32`)
//! - `COLL`: count (`u32`), then per collider: center x/y/z, half extents x/y/z,
//!   yaw (`f32`)
//!
//! `TERR` and `WATR` are required. Readers skip unknown sections with other tags.
//! Coordinates, UVs and other object data are in absolute world space.

use crate::world::objects::ChunkCollider;
use crate::world::streaming::ChunkCoord;
use anyhow::{bail, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// Magic bytes at the start of every chunk file.
pub const CHUNK_FILE_MAGIC: [u8; 4] = *b"FRCH";
/// Current chunk file format version.
pub const CHUNK_FILE_VERSION: u32 = 1;
/// File extension for chunk files (without the dot).
pub const CHUNK_FILE_EXTENSION: &str = "frchunk";

const HEADER_LEN: usize = 44;
const SECTION_TERR: [u8; 4] = *b"TERR";
const SECTION_WATR: [u8; 4] = *b"WATR";
const SECTION_ROAD: [u8; 4] = *b"ROAD";
const SECTION_BLDG: [u8; 4] = *b"BLDG";
const SECTION_SIGN: [u8; 4] = *b"SIGN";
const SECTION_PROP: [u8; 4] = *b"PROP";
const SECTION_COLL: [u8; 4] = *b"COLL";
const MAX_RESOLUTION: u32 = 1025;
const MAX_SECTIONS: u32 = 32;
const MAX_RECORDS: u32 = 1_000_000;
const MAX_TEXTURE_PATH_LEN: u32 = 4096;

/// One road ribbon segment, clipped to the chunk in which it starts.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkRoad {
    /// Texture path under `assets/`.
    pub surface_texture: String,
    pub width: f32,
    /// Clipped centerline start `[x, z]` in absolute world coordinates.
    pub start: [f32; 2],
    /// Clipped centerline end `[x, z]` in absolute world coordinates.
    pub end: [f32; 2],
    /// Texture V coordinate at the start and end of the clipped segment.
    pub v_start: f32,
    pub v_end: f32,
}

/// One building footprint with height and wall palette index.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkBuilding {
    /// Footprint center `[x, z]` in absolute world coordinates.
    pub center: [f32; 2],
    /// Half size `[x, z]` of the footprint.
    pub half_extents: [f32; 2],
    /// Lowest wall height (meters above sea level).
    pub base_y: f32,
    pub height: f32,
    /// Yaw around Y in radians.
    pub yaw: f32,
    /// Wall palette index (0..4).
    pub wall: u8,
    /// Deterministic detail seed (used for crates and other details).
    pub detail_seed: u32,
}

/// One highway sign whose base is in this chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkSign {
    /// `[x, base_y, z]` in absolute world coordinates.
    pub position: [f32; 3],
    /// Yaw around Y in radians.
    pub facing_yaw: f32,
    pub width_m: f32,
    pub height_m: f32,
    /// Texture path under `assets/`.
    pub texture: String,
}

/// Material of one chunk prop box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkPropKind {
    Crate,
    Barrier,
    LampPost,
    /// Arm of a lamp; drawn with the lamp post material.
    LampArm,
    /// Light box of a lamp; each lamp has one glow box and counts as one prop.
    LampGlow,
}

impl ChunkPropKind {
    fn as_u8(self) -> u8 {
        match self {
            ChunkPropKind::Crate => 0,
            ChunkPropKind::Barrier => 1,
            ChunkPropKind::LampPost => 2,
            ChunkPropKind::LampArm => 3,
            ChunkPropKind::LampGlow => 4,
        }
    }

    fn from_u8(value: u8) -> Result<Self> {
        match value {
            0 => Ok(ChunkPropKind::Crate),
            1 => Ok(ChunkPropKind::Barrier),
            2 => Ok(ChunkPropKind::LampPost),
            3 => Ok(ChunkPropKind::LampArm),
            4 => Ok(ChunkPropKind::LampGlow),
            other => bail!("unknown chunk prop kind {}", other),
        }
    }

    /// True when this record completes one logical prop (a crate, a barrier or a lamp).
    pub fn counts_as_prop(self) -> bool {
        matches!(self, ChunkPropKind::Crate | ChunkPropKind::Barrier | ChunkPropKind::LampGlow)
    }
}

/// One prop box in absolute world coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkProp {
    pub kind: ChunkPropKind,
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub yaw: f32,
}

/// Object records for one chunk: roads, buildings, signs, props and colliders.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChunkObjectRecords {
    pub roads: Vec<ChunkRoad>,
    pub buildings: Vec<ChunkBuilding>,
    pub signs: Vec<ChunkSign>,
    pub props: Vec<ChunkProp>,
    pub colliders: Vec<ChunkCollider>,
}

/// Complete data for one chunk: terrain, water and object records.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkData {
    pub coord: ChunkCoord,
    /// World size of the chunk in x and z (meters).
    pub chunk_size: f32,
    /// Vertices per edge of the terrain height grid.
    pub resolution: u32,
    /// Water plane height in meters.
    pub water_level: f32,
    /// Heights in meters, row-major in x: index = z * resolution + x.
    pub heights: Vec<f32>,
    pub min_height: f32,
    pub max_height: f32,
    /// Fraction of height samples at or below the water level (0..1).
    pub water_fraction: f32,
    /// True when any height sample is at or below the water level.
    pub has_water: bool,
    pub objects: ChunkObjectRecords,
}

impl ChunkData {
    /// Create chunk data and compute the terrain summary fields from `heights`.
    pub fn new(
        coord: ChunkCoord,
        chunk_size: f32,
        resolution: u32,
        water_level: f32,
        heights: Vec<f32>,
        objects: ChunkObjectRecords,
    ) -> Self {
        let mut data = Self {
            coord,
            chunk_size,
            resolution,
            water_level,
            heights,
            min_height: 0.0,
            max_height: 0.0,
            water_fraction: 0.0,
            has_water: false,
            objects,
        };
        data.recompute_terrain_stats();
        data
    }

    fn recompute_terrain_stats(&mut self) {
        let mut min_height = f32::INFINITY;
        let mut max_height = f32::NEG_INFINITY;
        let mut below_water = 0usize;
        for &height in &self.heights {
            min_height = min_height.min(height);
            max_height = max_height.max(height);
            if height <= self.water_level {
                below_water += 1;
            }
        }
        if self.heights.is_empty() {
            self.min_height = 0.0;
            self.max_height = 0.0;
            self.water_fraction = 0.0;
            self.has_water = false;
        } else {
            self.min_height = min_height;
            self.max_height = max_height;
            self.water_fraction = below_water as f32 / self.heights.len() as f32;
            self.has_water = below_water > 0;
        }
    }

    /// Check sizes, values and summary fields before encoding or after decoding.
    pub fn validate(&self) -> Result<()> {
        if self.resolution < 2 || self.resolution > MAX_RESOLUTION {
            bail!(
                "chunk resolution {} is outside the supported range 2..={}",
                self.resolution,
                MAX_RESOLUTION
            );
        }
        if !self.chunk_size.is_finite() || self.chunk_size <= 0.0 {
            bail!("chunk size {} must be a positive finite number", self.chunk_size);
        }
        if !self.water_level.is_finite() {
            bail!("water level {} must be finite", self.water_level);
        }
        let expected_len = (self.resolution as usize)
            .checked_mul(self.resolution as usize)
            .context("chunk resolution overflows the height count")?;
        if self.heights.len() != expected_len {
            bail!(
                "chunk has {} height samples, expected {} for resolution {}",
                self.heights.len(),
                expected_len,
                self.resolution
            );
        }
        for (index, &height) in self.heights.iter().enumerate() {
            if !height.is_finite() {
                bail!("height sample {} is not finite", index);
            }
        }
        self.validate_terrain_summary()?;
        self.validate_objects()
    }

    fn validate_terrain_summary(&self) -> Result<()> {
        let mut min_height = f32::INFINITY;
        let mut max_height = f32::NEG_INFINITY;
        let mut below_water = 0usize;
        for &height in &self.heights {
            min_height = min_height.min(height);
            max_height = max_height.max(height);
            if height <= self.water_level {
                below_water += 1;
            }
        }
        let water_fraction = below_water as f32 / self.heights.len() as f32;
        if (self.min_height - min_height).abs() > 1e-3 || (self.max_height - max_height).abs() > 1e-3 {
            bail!(
                "terrain height range [{}, {}] does not match heights [{}, {}]",
                self.min_height,
                self.max_height,
                min_height,
                max_height
            );
        }
        if self.has_water != (below_water > 0) {
            bail!("has_water flag does not match the height samples");
        }
        if (self.water_fraction - water_fraction).abs() > 1e-4 {
            bail!(
                "water fraction {} does not match the height samples ({})",
                self.water_fraction,
                water_fraction
            );
        }
        Ok(())
    }

    fn validate_objects(&self) -> Result<()> {
        let objects = &self.objects;
        check_record_count(objects.roads.len(), "road")?;
        check_record_count(objects.buildings.len(), "building")?;
        check_record_count(objects.signs.len(), "sign")?;
        check_record_count(objects.props.len(), "prop")?;
        check_record_count(objects.colliders.len(), "collider")?;

        for (index, road) in objects.roads.iter().enumerate() {
            let label = format!("road {}", index);
            check_finite_slice(&road.start, &label)?;
            check_finite_slice(&road.end, &label)?;
            check_positive(road.width, &format!("{} width", label))?;
            check_finite(road.v_start, &format!("{} v_start", label))?;
            check_finite(road.v_end, &format!("{} v_end", label))?;
            check_texture_path(&road.surface_texture, &label)?;
        }
        for (index, building) in objects.buildings.iter().enumerate() {
            let label = format!("building {}", index);
            check_finite_slice(&building.center, &label)?;
            check_finite_slice(&building.half_extents, &label)?;
            check_finite(building.base_y, &format!("{} base_y", label))?;
            check_positive(building.height, &format!("{} height", label))?;
            check_finite(building.yaw, &format!("{} yaw", label))?;
            if building.wall >= 4 {
                bail!(
                    "{} wall palette index {} is outside 0..4",
                    label,
                    building.wall
                );
            }
            for (axis, &extent) in building.half_extents.iter().enumerate() {
                check_positive(extent, &format!("{} half extent {}", label, axis))?;
            }
        }
        for (index, sign) in objects.signs.iter().enumerate() {
            let label = format!("sign {}", index);
            check_finite_slice(&sign.position, &label)?;
            check_finite(sign.facing_yaw, &format!("{} facing yaw", label))?;
            check_positive(sign.width_m, &format!("{} width", label))?;
            check_positive(sign.height_m, &format!("{} height", label))?;
            check_texture_path(&sign.texture, &label)?;
        }
        for (index, prop) in objects.props.iter().enumerate() {
            let label = format!("prop {}", index);
            check_finite_slice(&prop.center, &label)?;
            check_finite_slice(&prop.half_extents, &label)?;
            check_finite(prop.yaw, &format!("{} yaw", label))?;
            for (axis, &extent) in prop.half_extents.iter().enumerate() {
                check_positive(extent, &format!("{} half extent {}", label, axis))?;
            }
        }
        for (index, collider) in objects.colliders.iter().enumerate() {
            let label = format!("collider {}", index);
            let center = collider.center.to_array();
            let half = collider.half_extents.to_array();
            check_finite_slice(&center, &label)?;
            check_finite_slice(&half, &label)?;
            check_finite(collider.yaw, &format!("{} yaw", label))?;
            for (axis, &extent) in half.iter().enumerate() {
                check_positive(extent, &format!("{} half extent {}", label, axis))?;
            }
        }
        Ok(())
    }

    /// Encode this chunk into the stable binary format.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let resolution = self.resolution;
        let sections = vec![
            (SECTION_TERR, encode_terrain(self)?),
            (SECTION_WATR, encode_water(self)?),
            (SECTION_ROAD, encode_roads(&self.objects.roads)?),
            (SECTION_BLDG, encode_buildings(&self.objects.buildings)?),
            (SECTION_SIGN, encode_signs(&self.objects.signs)?),
            (SECTION_PROP, encode_props(&self.objects.props)?),
            (SECTION_COLL, encode_colliders(&self.objects.colliders)?),
        ];

        let mut body = Vec::new();
        for (tag, payload) in &sections {
            body.extend_from_slice(tag);
            let len = u32::try_from(payload.len()).context("chunk section is too large")?;
            body.write_u32::<LittleEndian>(len)?;
        }
        for (_, payload) in &sections {
            body.extend_from_slice(payload);
        }
        let body_len = u32::try_from(body.len()).context("chunk file is too large")?;
        let checksum = checksum_bytes(&body);

        let mut out = Vec::with_capacity(HEADER_LEN + body.len());
        out.extend_from_slice(&CHUNK_FILE_MAGIC);
        out.write_u32::<LittleEndian>(CHUNK_FILE_VERSION)?;
        out.write_i32::<LittleEndian>(self.coord.x)?;
        out.write_i32::<LittleEndian>(self.coord.z)?;
        out.write_f32::<LittleEndian>(self.chunk_size)?;
        out.write_u32::<LittleEndian>(resolution)?;
        out.write_u32::<LittleEndian>(0)?; // flags
        out.write_u32::<LittleEndian>(sections.len() as u32)?;
        out.write_u32::<LittleEndian>(body_len)?;
        out.write_u64::<LittleEndian>(checksum)?;
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Decode chunk data from the stable binary format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_LEN {
            bail!("chunk file is truncated ({} bytes, expected at least {} for the header)", bytes.len(), HEADER_LEN);
        }
        let mut cursor = Cursor::new(&bytes[..HEADER_LEN]);
        let mut magic = [0u8; 4];
        std::io::Read::read_exact(&mut cursor, &mut magic)?;
        if magic != CHUNK_FILE_MAGIC {
            bail!("bad chunk file magic {:?} (expected {:?})", magic, CHUNK_FILE_MAGIC);
        }
        let version = cursor.read_u32::<LittleEndian>()?;
        if version != CHUNK_FILE_VERSION {
            bail!(
                "unsupported chunk file version {} (expected {})",
                version,
                CHUNK_FILE_VERSION
            );
        }
        let coord = ChunkCoord::new(cursor.read_i32::<LittleEndian>()?, cursor.read_i32::<LittleEndian>()?);
        let chunk_size = cursor.read_f32::<LittleEndian>()?;
        let resolution = cursor.read_u32::<LittleEndian>()?;
        let flags = cursor.read_u32::<LittleEndian>()?;
        if flags != 0 {
            bail!("unsupported chunk file flags {}", flags);
        }
        let section_count = cursor.read_u32::<LittleEndian>()?;
        let body_len = cursor.read_u32::<LittleEndian>()?;
        let expected_checksum = cursor.read_u64::<LittleEndian>()?;

        if section_count == 0 || section_count > MAX_SECTIONS {
            bail!("invalid chunk section count {} (supported 1..={})", section_count, MAX_SECTIONS);
        }
        if resolution < 2 || resolution > MAX_RESOLUTION {
            bail!(
                "chunk resolution {} is outside the supported range 2..={}",
                resolution,
                MAX_RESOLUTION
            );
        }
        let body = &bytes[HEADER_LEN..];
        if body.len() != body_len as usize {
            bail!(
                "chunk file length mismatch: header says {} body bytes, found {}",
                body_len,
                body.len()
            );
        }
        let actual_checksum = checksum_bytes(body);
        if actual_checksum != expected_checksum {
            bail!(
                "chunk file checksum mismatch: expected {:016x}, found {:016x}",
                expected_checksum,
                actual_checksum
            );
        }

        // Read the section table.
        let mut offset = 0usize;
        let mut table: Vec<([u8; 4], usize)> = Vec::with_capacity(section_count as usize);
        let mut seen: Vec<[u8; 4]> = Vec::with_capacity(section_count as usize);
        for _ in 0..section_count {
            if body.len().saturating_sub(offset) < 8 {
                bail!("chunk section table is truncated");
            }
            let tag = [body[offset], body[offset + 1], body[offset + 2], body[offset + 3]];
            offset += 4;
            let mut len_cursor = Cursor::new(&body[offset..offset + 4]);
            let len = len_cursor.read_u32::<LittleEndian>()? as usize;
            offset += 4;
            if seen.contains(&tag) {
                bail!("duplicate chunk section {:?}", String::from_utf8_lossy(&tag));
            }
            seen.push(tag);
            table.push((tag, len));
        }

        let mut sections: HashMap<[u8; 4], &[u8]> = HashMap::new();
        for (tag, len) in table {
            let end = offset
                .checked_add(len)
                .context("chunk section length overflows")?;
            if end > body.len() {
                bail!(
                    "chunk section {} is truncated (needs {} bytes, {} remain)",
                    String::from_utf8_lossy(&tag),
                    len,
                    body.len().saturating_sub(offset)
                );
            }
            sections.insert(tag, &body[offset..end]);
            offset = end;
        }
        if offset != body.len() {
            bail!("chunk file has {} trailing bytes after the sections", body.len() - offset);
        }

        let terrain_payload = sections
            .get(&SECTION_TERR)
            .context("chunk file is missing the TERR terrain section")?;
        let water_payload = sections
            .get(&SECTION_WATR)
            .context("chunk file is missing the WATR water section")?;
        let (heights, min_height, max_height) = decode_terrain(terrain_payload, resolution)?;
        let (water_level, water_fraction, has_water) = decode_water(water_payload)?;
        let mut data = Self::new(
            coord,
            chunk_size,
            resolution,
            water_level,
            heights,
            ChunkObjectRecords::default(),
        );
        data.min_height = min_height;
        data.max_height = max_height;
        data.water_fraction = water_fraction;
        data.has_water = has_water;

        let mut objects = ChunkObjectRecords::default();
        if let Some(payload) = sections.get(&SECTION_ROAD) {
            objects.roads = decode_roads(payload)?;
        }
        if let Some(payload) = sections.get(&SECTION_BLDG) {
            objects.buildings = decode_buildings(payload)?;
        }
        if let Some(payload) = sections.get(&SECTION_SIGN) {
            objects.signs = decode_signs(payload)?;
        }
        if let Some(payload) = sections.get(&SECTION_PROP) {
            objects.props = decode_props(payload)?;
        }
        if let Some(payload) = sections.get(&SECTION_COLL) {
            objects.colliders = decode_colliders(payload)?;
        }
        data.objects = objects;
        data.validate()?;
        Ok(data)
    }

    /// Read and decode one chunk file.
    pub fn read_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).with_context(|| format!("failed to read chunk file {}", path.display()))?;
        Self::from_bytes(&bytes).with_context(|| format!("failed to decode chunk file {}", path.display()))
    }

    /// Encode and write one chunk file. Parent folders are created when needed.
    pub fn write_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create chunk folder {}", parent.display())
                })?;
            }
        }
        let bytes = self.to_bytes()?;
        fs::write(path, bytes).with_context(|| format!("failed to write chunk file {}", path.display()))
    }
}

/// Source of chunk data, usually files on disk.
pub trait ChunkProvider: Send + Sync {
    fn load_chunk(&self, coord: ChunkCoord) -> Result<ChunkData>;
    fn save_chunk(&self, chunk: &ChunkData) -> Result<()>;
    fn chunk_exists(&self, coord: ChunkCoord) -> bool;
}

/// File-backed chunk provider. Chunk (x, z) is stored as `chunk_{x}_{z}.frchunk`
/// under `base_path`.
#[derive(Debug, Clone)]
pub struct FileChunkProvider {
    base_path: PathBuf,
}

impl FileChunkProvider {
    pub fn new(base_path: impl Into<PathBuf>) -> Self {
        Self { base_path: base_path.into() }
    }

    pub fn base_path(&self) -> &Path {
        &self.base_path
    }

    /// Path of the chunk file for a coordinate.
    pub fn chunk_path(&self, coord: ChunkCoord) -> PathBuf {
        self.base_path.join(format!(
            "chunk_{}_{}.{}",
            coord.x, coord.z, CHUNK_FILE_EXTENSION
        ))
    }
}

impl ChunkProvider for FileChunkProvider {
    fn load_chunk(&self, coord: ChunkCoord) -> Result<ChunkData> {
        let path = self.chunk_path(coord);
        let data = ChunkData::read_file(&path)?;
        if data.coord != coord {
            bail!(
                "chunk file {} holds chunk ({}, {}), expected ({}, {})",
                path.display(),
                data.coord.x,
                data.coord.z,
                coord.x,
                coord.z
            );
        }
        Ok(data)
    }

    fn save_chunk(&self, chunk: &ChunkData) -> Result<()> {
        let path = self.chunk_path(chunk.coord);
        chunk.write_file(&path)
    }

    fn chunk_exists(&self, coord: ChunkCoord) -> bool {
        self.chunk_path(coord).is_file()
    }
}

fn encode_terrain(chunk: &ChunkData) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(chunk.heights.len() * 4 + 8);
    for &height in &chunk.heights {
        out.write_f32::<LittleEndian>(height)?;
    }
    out.write_f32::<LittleEndian>(chunk.min_height)?;
    out.write_f32::<LittleEndian>(chunk.max_height)?;
    Ok(out)
}

fn encode_water(chunk: &ChunkData) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(9);
    out.write_f32::<LittleEndian>(chunk.water_level)?;
    out.write_f32::<LittleEndian>(chunk.water_fraction)?;
    out.write_u8(u8::from(chunk.has_water))?;
    Ok(out)
}

fn encode_roads(roads: &[ChunkRoad]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.write_u32::<LittleEndian>(roads.len() as u32)?;
    for road in roads {
        write_string(&mut out, &road.surface_texture)?;
        out.write_f32::<LittleEndian>(road.width)?;
        out.write_f32::<LittleEndian>(road.start[0])?;
        out.write_f32::<LittleEndian>(road.start[1])?;
        out.write_f32::<LittleEndian>(road.end[0])?;
        out.write_f32::<LittleEndian>(road.end[1])?;
        out.write_f32::<LittleEndian>(road.v_start)?;
        out.write_f32::<LittleEndian>(road.v_end)?;
    }
    Ok(out)
}

fn encode_buildings(buildings: &[ChunkBuilding]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.write_u32::<LittleEndian>(buildings.len() as u32)?;
    for building in buildings {
        out.write_f32::<LittleEndian>(building.center[0])?;
        out.write_f32::<LittleEndian>(building.center[1])?;
        out.write_f32::<LittleEndian>(building.half_extents[0])?;
        out.write_f32::<LittleEndian>(building.half_extents[1])?;
        out.write_f32::<LittleEndian>(building.base_y)?;
        out.write_f32::<LittleEndian>(building.height)?;
        out.write_f32::<LittleEndian>(building.yaw)?;
        out.write_u8(building.wall)?;
        out.write_u32::<LittleEndian>(building.detail_seed)?;
    }
    Ok(out)
}

fn encode_signs(signs: &[ChunkSign]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.write_u32::<LittleEndian>(signs.len() as u32)?;
    for sign in signs {
        out.write_f32::<LittleEndian>(sign.position[0])?;
        out.write_f32::<LittleEndian>(sign.position[1])?;
        out.write_f32::<LittleEndian>(sign.position[2])?;
        out.write_f32::<LittleEndian>(sign.facing_yaw)?;
        out.write_f32::<LittleEndian>(sign.width_m)?;
        out.write_f32::<LittleEndian>(sign.height_m)?;
        write_string(&mut out, &sign.texture)?;
    }
    Ok(out)
}

fn encode_props(props: &[ChunkProp]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.write_u32::<LittleEndian>(props.len() as u32)?;
    for prop in props {
        out.write_u8(prop.kind.as_u8())?;
        for &v in &prop.center {
            out.write_f32::<LittleEndian>(v)?;
        }
        for &v in &prop.half_extents {
            out.write_f32::<LittleEndian>(v)?;
        }
        out.write_f32::<LittleEndian>(prop.yaw)?;
    }
    Ok(out)
}

fn encode_colliders(colliders: &[ChunkCollider]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.write_u32::<LittleEndian>(colliders.len() as u32)?;
    for collider in colliders {
        for &v in &collider.center.to_array() {
            out.write_f32::<LittleEndian>(v)?;
        }
        for &v in &collider.half_extents.to_array() {
            out.write_f32::<LittleEndian>(v)?;
        }
        out.write_f32::<LittleEndian>(collider.yaw)?;
    }
    Ok(out)
}

fn decode_terrain(payload: &[u8], resolution: u32) -> Result<(Vec<f32>, f32, f32)> {
    let count = (resolution as usize) * (resolution as usize);
    let expected_len = count * 4 + 8;
    if payload.len() != expected_len {
        bail!(
            "TERR section has {} bytes, expected {} for resolution {}",
            payload.len(),
            expected_len,
            resolution
        );
    }
    let mut cursor = Cursor::new(payload);
    let mut heights = Vec::with_capacity(count);
    for _ in 0..count {
        heights.push(cursor.read_f32::<LittleEndian>()?);
    }
    let min_height = cursor.read_f32::<LittleEndian>()?;
    let max_height = cursor.read_f32::<LittleEndian>()?;
    ensure_finished(&cursor, payload, "TERR")?;
    Ok((heights, min_height, max_height))
}

fn decode_water(payload: &[u8]) -> Result<(f32, f32, bool)> {
    if payload.len() != 9 {
        bail!("WATR section has {} bytes, expected 9", payload.len());
    }
    let mut cursor = Cursor::new(payload);
    let water_level = cursor.read_f32::<LittleEndian>()?;
    let water_fraction = cursor.read_f32::<LittleEndian>()?;
    let has_water = match cursor.read_u8()? {
        0 => false,
        1 => true,
        other => bail!("invalid WATR has-water flag {}", other),
    };
    ensure_finished(&cursor, payload, "WATR")?;
    Ok((water_level, water_fraction, has_water))
}

fn decode_roads(payload: &[u8]) -> Result<Vec<ChunkRoad>> {
    let mut cursor = Cursor::new(payload);
    let count = read_record_count(&mut cursor, "ROAD")?;
    let mut roads = Vec::with_capacity(count);
    for _ in 0..count {
        let surface_texture = read_string(&mut cursor, payload, "ROAD")?;
        let width = cursor.read_f32::<LittleEndian>()?;
        let start = [cursor.read_f32::<LittleEndian>()?, cursor.read_f32::<LittleEndian>()?];
        let end = [cursor.read_f32::<LittleEndian>()?, cursor.read_f32::<LittleEndian>()?];
        let v_start = cursor.read_f32::<LittleEndian>()?;
        let v_end = cursor.read_f32::<LittleEndian>()?;
        roads.push(ChunkRoad { surface_texture, width, start, end, v_start, v_end });
    }
    ensure_finished(&cursor, payload, "ROAD")?;
    Ok(roads)
}

fn decode_buildings(payload: &[u8]) -> Result<Vec<ChunkBuilding>> {
    let mut cursor = Cursor::new(payload);
    let count = read_record_count(&mut cursor, "BLDG")?;
    let mut buildings = Vec::with_capacity(count);
    for _ in 0..count {
        let center = [cursor.read_f32::<LittleEndian>()?, cursor.read_f32::<LittleEndian>()?];
        let half_extents = [cursor.read_f32::<LittleEndian>()?, cursor.read_f32::<LittleEndian>()?];
        let base_y = cursor.read_f32::<LittleEndian>()?;
        let height = cursor.read_f32::<LittleEndian>()?;
        let yaw = cursor.read_f32::<LittleEndian>()?;
        let wall = cursor.read_u8()?;
        let detail_seed = cursor.read_u32::<LittleEndian>()?;
        buildings.push(ChunkBuilding { center, half_extents, base_y, height, yaw, wall, detail_seed });
    }
    ensure_finished(&cursor, payload, "BLDG")?;
    Ok(buildings)
}

fn decode_signs(payload: &[u8]) -> Result<Vec<ChunkSign>> {
    let mut cursor = Cursor::new(payload);
    let count = read_record_count(&mut cursor, "SIGN")?;
    let mut signs = Vec::with_capacity(count);
    for _ in 0..count {
        let position = [
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
        ];
        let facing_yaw = cursor.read_f32::<LittleEndian>()?;
        let width_m = cursor.read_f32::<LittleEndian>()?;
        let height_m = cursor.read_f32::<LittleEndian>()?;
        let texture = read_string(&mut cursor, payload, "SIGN")?;
        signs.push(ChunkSign { position, facing_yaw, width_m, height_m, texture });
    }
    ensure_finished(&cursor, payload, "SIGN")?;
    Ok(signs)
}

fn decode_props(payload: &[u8]) -> Result<Vec<ChunkProp>> {
    let mut cursor = Cursor::new(payload);
    let count = read_record_count(&mut cursor, "PROP")?;
    let mut props = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = ChunkPropKind::from_u8(cursor.read_u8()?)?;
        let center = [
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
        ];
        let half_extents = [
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
        ];
        let yaw = cursor.read_f32::<LittleEndian>()?;
        props.push(ChunkProp { kind, center, half_extents, yaw });
    }
    ensure_finished(&cursor, payload, "PROP")?;
    Ok(props)
}

fn decode_colliders(payload: &[u8]) -> Result<Vec<ChunkCollider>> {
    let mut cursor = Cursor::new(payload);
    let count = read_record_count(&mut cursor, "COLL")?;
    let mut colliders = Vec::with_capacity(count);
    for _ in 0..count {
        let center = glam::Vec3::new(
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
        );
        let half_extents = glam::Vec3::new(
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
            cursor.read_f32::<LittleEndian>()?,
        );
        let yaw = cursor.read_f32::<LittleEndian>()?;
        colliders.push(ChunkCollider { center, half_extents, yaw });
    }
    ensure_finished(&cursor, payload, "COLL")?;
    Ok(colliders)
}

fn write_string(out: &mut Vec<u8>, value: &str) -> Result<()> {
    let len = u32::try_from(value.len()).context("texture path is too long")?;
    if len > MAX_TEXTURE_PATH_LEN {
        bail!("texture path is {} bytes, maximum is {}", len, MAX_TEXTURE_PATH_LEN);
    }
    out.write_u32::<LittleEndian>(len)?;
    out.extend_from_slice(value.as_bytes());
    Ok(())
}

fn read_string(cursor: &mut Cursor<&[u8]>, payload: &[u8], section: &str) -> Result<String> {
    let len = cursor.read_u32::<LittleEndian>()?;
    if len > MAX_TEXTURE_PATH_LEN {
        bail!(
            "{} section texture path is {} bytes, maximum is {}",
            section,
            len,
            MAX_TEXTURE_PATH_LEN
        );
    }
    let start = cursor.position() as usize;
    let end = start.checked_add(len as usize).context("texture path length overflows")?;
    if end > payload.len() {
        bail!("{} section texture path is truncated", section);
    }
    cursor.set_position(end as u64);
    let text = std::str::from_utf8(&payload[start..end])
        .with_context(|| format!("{} section texture path is not valid UTF-8", section))?;
    Ok(text.to_string())
}

fn read_record_count(cursor: &mut Cursor<&[u8]>, section: &str) -> Result<usize> {
    let count = cursor.read_u32::<LittleEndian>()?;
    if count > MAX_RECORDS {
        bail!("{} section has too many records: {} (maximum {})", section, count, MAX_RECORDS);
    }
    Ok(count as usize)
}

fn ensure_finished(cursor: &Cursor<&[u8]>, payload: &[u8], section: &str) -> Result<()> {
    let pos = cursor.position() as usize;
    if pos != payload.len() {
        bail!("{} section has {} trailing bytes", section, payload.len().saturating_sub(pos));
    }
    Ok(())
}

fn checksum_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn check_record_count(count: usize, label: &str) -> Result<()> {
    if count > MAX_RECORDS as usize {
        bail!("too many {} records: {} (maximum {})", label, count, MAX_RECORDS);
    }
    Ok(())
}

fn check_finite(value: f32, label: &str) -> Result<()> {
    if !value.is_finite() {
        bail!("{} must be finite, got {}", label, value);
    }
    Ok(())
}

fn check_finite_slice<const N: usize>(values: &[f32; N], label: &str) -> Result<()> {
    for (index, &value) in values.iter().enumerate() {
        check_finite(value, &format!("{} value {}", label, index))?;
    }
    Ok(())
}

fn check_positive(value: f32, label: &str) -> Result<()> {
    check_finite(value, label)?;
    if value <= 0.0 {
        bail!("{} must be positive, got {}", label, value);
    }
    Ok(())
}

fn check_texture_path(path: &str, label: &str) -> Result<()> {
    if path.is_empty() {
        bail!("{} has an empty texture path", label);
    }
    if path.len() > MAX_TEXTURE_PATH_LEN as usize {
        bail!("{} texture path is too long", label);
    }
    Ok(())
}
