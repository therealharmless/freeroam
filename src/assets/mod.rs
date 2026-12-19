//! Asset management system

pub mod gltf;
pub mod texture;
pub mod manager;

pub use manager::AssetManager;
pub use gltf::GltfLoader;