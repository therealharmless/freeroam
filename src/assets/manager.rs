//! Asset manager for loading and caching game assets

use crate::graphics::Renderer;
use crate::graphics::pipeline::Vertex;
use wgpu::*;
use anyhow::Result;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{info, debug};

/// Asset handle for type-safe asset references
pub struct Handle<T> {
    id: usize,
    _phantom: std::marker::PhantomData<T>,
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        Self { id: self.id, _phantom: std::marker::PhantomData }
    }
}

impl<T> Copy for Handle<T> {}

impl<T> std::fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handle").field("id", &self.id).finish()
    }
}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<T> Eq for Handle<T> {}

impl<T> std::hash::Hash for Handle<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

/// Asset trait - dyn compatible
pub trait Asset: Send + Sync + 'static {
    fn type_name(&self) -> &'static str;
}

/// Asset loader trait - returns type-erased asset
pub trait AssetLoader: Send + Sync {
    fn load(&self, bytes: &[u8], device: &Device, queue: &Queue) -> Result<Box<dyn AnyAsset>>;
    fn extensions(&self) -> &[&str];
}

/// Type-erased asset interface for storage
pub trait AnyAsset: Send + Sync {
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Type-erased asset for storage
pub type ErasedAsset = Box<dyn AnyAsset>;

/// Asset manager
pub struct AssetManager {
    device: Arc<Device>,
    queue: Arc<Queue>,
    loaders: HashMap<String, Arc<dyn AssetLoader>>,
    assets: HashMap<usize, ErasedAsset>,
    paths: HashMap<usize, PathBuf>,
    next_id: usize,
    asset_dir: PathBuf,
}

impl AssetManager {
    pub fn new(renderer: &Renderer) -> Result<Self> {
        let mut manager = Self {
            device: renderer.device_arc(),
            queue: renderer.queue_arc(),
            loaders: HashMap::new(),
            assets: HashMap::new(),
            paths: HashMap::new(),
            next_id: 1,
            asset_dir: PathBuf::from("assets"),
        };

        // Register default loaders
        manager.register_loader(Box::new(crate::assets::gltf::GltfLoader::new(
            manager.device.clone(),
            manager.queue.clone(),
        )?));

        manager.register_loader(Box::new(crate::assets::texture::TextureLoader::new(
            manager.device.clone(),
            manager.queue.clone(),
        )?));

        info!("Asset manager initialized");
        Ok(manager)
    }

    /// Register an asset loader
    pub fn register_loader(&mut self, loader: Box<dyn AssetLoader>) {
        let loader: Arc<dyn AssetLoader> = Arc::from(loader);
        let extensions: Vec<_> = loader.extensions().iter().map(|e| e.to_lowercase()).collect();
        for ext in extensions {
            self.loaders.insert(ext, loader.clone());
        }
    }

    /// Load an asset from file
    pub fn load<T: Asset>(&mut self, path: &Path) -> Result<Handle<T>> {
        let full_path = self.asset_dir.join(path);

        if !full_path.exists() {
            return Err(anyhow::anyhow!("Asset not found: {:?}", full_path));
        }

        let extension = full_path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        let loader = self.loaders.get(&extension)
            .ok_or_else(|| anyhow::anyhow!("No loader for extension: {}", extension))?;

        let bytes = std::fs::read(&full_path)?;
        let asset = loader.load(&bytes, &self.device, &self.queue)?;

        let id = self.next_id;
        self.next_id += 1;

        self.assets.insert(id, asset);
        self.paths.insert(id, full_path);

        debug!("Loaded asset: {:?} (id: {})", path, id);

        Ok(Handle { id, _phantom: std::marker::PhantomData })
    }

    /// Load a glTF model from file, including its textures (stored in this manager).
    pub fn load_gltf(&mut self, path: &Path) -> Result<Handle<ModelAsset>> {
        let full_path = self.asset_dir.join(path);
        if !full_path.exists() {
            return Err(anyhow::anyhow!("Asset not found: {:?}", full_path));
        }

        let loader = crate::assets::gltf::GltfLoader::new(self.device.clone(), self.queue.clone())?;
        let model = loader.load_gltf(&full_path, self)?;

        let id = self.next_id;
        self.next_id += 1;
        self.assets.insert(id, Box::new(model));
        self.paths.insert(id, full_path);

        debug!("Loaded glTF model: {:?} (id: {})", path, id);
        Ok(Handle { id, _phantom: std::marker::PhantomData })
    }

    /// Load a texture asset directly from memory
    pub fn load_texture(&mut self, texture: TextureAsset) -> Result<Handle<TextureAsset>> {
        let id = self.next_id;
        self.next_id += 1;

        self.assets.insert(id, Box::new(texture));
        self.paths.insert(id, PathBuf::from(format!("memory:texture_{}", id)));

        debug!("Loaded texture from memory (id: {})", id);

        Ok(Handle { id, _phantom: std::marker::PhantomData })
    }

    /// Get an asset by handle
    pub fn get<T: Asset>(&self, handle: Handle<T>) -> Option<&T> {
        self.assets.get(&handle.id)?.as_any().downcast_ref::<T>()
    }

    /// Get mutable asset
    pub fn get_mut<T: Asset>(&mut self, handle: Handle<T>) -> Option<&mut T> {
        self.assets.get_mut(&handle.id)?.as_any_mut().downcast_mut::<T>()
    }

    /// Check if asset exists
    pub fn contains<T: Asset>(&self, handle: Handle<T>) -> bool {
        self.assets.contains_key(&handle.id)
    }

    /// Remove asset
    pub fn remove<T: Asset>(&mut self, handle: Handle<T>) -> Option<Box<dyn AnyAsset>> {
        self.paths.remove(&handle.id);
        self.assets.remove(&handle.id)
    }

    /// Reload asset from disk
    pub fn reload<T: Asset>(&mut self, handle: Handle<T>) -> Result<()> {
        let path = self.paths.get(&handle.id).cloned()
            .ok_or_else(|| anyhow::anyhow!("Asset path not found"))?;

        let extension = path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        let loader = self.loaders.get(&extension)
            .ok_or_else(|| anyhow::anyhow!("No loader for extension: {}", extension))?;

        let bytes = std::fs::read(&path)?;
        let asset = loader.load(&bytes, &self.device, &self.queue)?;

        self.assets.insert(handle.id, asset);
        debug!("Reloaded asset: {:?}", path);

        Ok(())
    }

    /// Set asset directory
    pub fn set_asset_dir(&mut self, dir: PathBuf) {
        self.asset_dir = dir;
    }

    /// Get asset directory
    pub fn asset_dir(&self) -> &Path {
        &self.asset_dir
    }

    /// Get device reference
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Get queue reference
    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Get all loaded asset paths
    pub fn loaded_assets(&self) -> Vec<&Path> {
        self.paths.values().map(|p| p.as_path()).collect()
    }

    /// Clear all assets
    pub fn clear(&mut self) {
        self.assets.clear();
        self.paths.clear();
    }
}

/// Texture asset
#[derive(Debug)]
pub struct TextureAsset {
    pub texture: Texture,
    pub view: TextureView,
    pub sampler: Sampler,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub mip_levels: u32,
}

impl Asset for TextureAsset {
    fn type_name(&self) -> &'static str {
        "TextureAsset"
    }
}

impl AnyAsset for TextureAsset {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Model asset (mesh data)
#[derive(Debug)]
pub struct ModelAsset {
    pub meshes: Vec<MeshData>,
    pub materials: Vec<MaterialData>,
    pub nodes: Vec<NodeData>,
    pub animations: Vec<AnimationData>,
}

impl Asset for ModelAsset {
    fn type_name(&self) -> &'static str {
        "ModelAsset"
    }
}

impl AnyAsset for ModelAsset {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Mesh data in the engine vertex format. The renderer uploads it to the GPU.
#[derive(Debug, Clone)]
pub struct MeshData {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material_index: Option<usize>,
    pub bounds: (glam::Vec3, glam::Vec3), // min, max
}

/// Material data
#[derive(Debug, Clone)]
pub struct MaterialData {
    pub name: String,
    pub albedo_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub emissive_factor: [f32; 3],
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,

    // Texture handles
    pub albedo_texture: Option<Handle<TextureAsset>>,
    pub normal_texture: Option<Handle<TextureAsset>>,
    pub metallic_roughness_texture: Option<Handle<TextureAsset>>,
    pub occlusion_texture: Option<Handle<TextureAsset>>,
    pub emissive_texture: Option<Handle<TextureAsset>>,
}

/// Alpha mode
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

/// Node data
#[derive(Debug)]
pub struct NodeData {
    pub name: String,
    pub mesh_index: Option<usize>,
    pub children: Vec<usize>,
    pub transform: glam::Mat4,
    pub translation: glam::Vec3,
    pub rotation: glam::Quat,
    pub scale: glam::Vec3,
}

/// Animation data
#[derive(Debug)]
pub struct AnimationData {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<AnimationChannel>,
}

/// Animation channel
#[derive(Debug)]
pub struct AnimationChannel {
    pub node_index: usize,
    pub translations: Vec<(f32, glam::Vec3)>, // (time, value)
    pub rotations: Vec<(f32, glam::Quat)>,
    pub scales: Vec<(f32, glam::Vec3)>,
}

/// Shader asset
#[derive(Debug)]
pub struct ShaderAsset {
    pub module: ShaderModule,
    pub entry_points: Vec<String>,
}

impl Asset for ShaderAsset {
    fn type_name(&self) -> &'static str {
        "ShaderAsset"
    }
}

impl AnyAsset for ShaderAsset {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Audio asset
#[derive(Debug)]
pub struct AudioAsset {
    pub data: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

impl Asset for AudioAsset {
    fn type_name(&self) -> &'static str {
        "AudioAsset"
    }
}

impl AnyAsset for AudioAsset {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

