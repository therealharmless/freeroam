//! World systems

pub mod streaming;
pub mod chunk_format;
pub mod chunk;
pub mod map;
pub mod map_layout;
pub mod objects;
pub mod object_stream;
pub mod origin;
pub mod elevation;
pub mod lod;
pub mod vegetation;
pub mod weather;

pub use streaming::WorldStreamer;
pub use chunk_format::{
    ChunkBuilding, ChunkData, ChunkObjectRecords, ChunkProp, ChunkPropKind, ChunkProvider,
    ChunkRoad, ChunkSign, FileChunkProvider,
};
pub use chunk::WorldChunk;
pub use map::{WorldMap, MapChunk};
pub use map_layout::{default_region_layout, HighwaySign, HighwaySignKind, Junction, RegionLayout, Road, RoadClass};
pub use objects::{
    build_chunk_objects, build_chunk_objects_from_records, collect_chunk_object_records,
    ChunkCollider, ChunkMaterial, ChunkMesh, ChunkObjects, ObjectCounts,
};
pub use object_stream::ChunkObjectStreamer;
pub use origin::FloatingOrigin;
pub use elevation::RealElevation;
pub use lod::LODSystem;
pub use vegetation::VegetationSystem;
pub use weather::WeatherSystem;