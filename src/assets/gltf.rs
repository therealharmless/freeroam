//! glTF 2.0 loader

use crate::assets::manager::{AssetLoader, AnyAsset, AssetManager, ModelAsset, MeshData, MaterialData, NodeData, AnimationData, AnimationChannel, TextureAsset, AlphaMode, Handle};
use crate::assets::texture::TextureLoader;
use crate::graphics::pipeline::Vertex;
use wgpu::{Device, Queue};
use anyhow::Result;
use std::collections::HashMap;
use std::sync::Arc;
use std::path::Path;
use gltf::{Document, Primitive};
use tracing::info;

/// Texture handles for a glTF document, split by color space.
/// Base color and emissive textures are sRGB; normal, metallic-roughness and occlusion textures are linear.
#[derive(Default)]
struct GltfTextureHandles {
    srgb: Vec<Option<Handle<TextureAsset>>>,
    linear: Vec<Option<Handle<TextureAsset>>>,
}

impl GltfTextureHandles {
    fn empty(texture_count: usize) -> Self {
        Self {
            srgb: vec![None; texture_count],
            linear: vec![None; texture_count],
        }
    }

    fn srgb(&self, index: usize) -> Option<Handle<TextureAsset>> {
        self.srgb.get(index).copied().flatten()
    }

    fn linear(&self, index: usize) -> Option<Handle<TextureAsset>> {
        self.linear.get(index).copied().flatten()
    }
}

fn u16_le_to_u8(bytes: &[u8]) -> u8 {
    let v = u16::from_le_bytes([bytes[0], bytes[1]]);
    (v >> 8) as u8
}

fn f32_le_to_u8(bytes: &[u8]) -> u8 {
    let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Convert decoded glTF image pixels to RGBA8.
fn gltf_image_to_rgba8(image: &gltf::image::Data) -> Result<Vec<u8>> {
    use gltf::image::Format;
    let pixel_count = (image.width as usize) * (image.height as usize);
    let pixels = &image.pixels;
    let mut out = Vec::with_capacity(pixel_count * 4);

    match image.format {
        Format::R8 => {
            for &r in pixels {
                out.extend_from_slice(&[r, r, r, 255]);
            }
        }
        Format::R8G8 => {
            for p in pixels.chunks_exact(2) {
                out.extend_from_slice(&[p[0], p[1], 0, 255]);
            }
        }
        Format::R8G8B8 => {
            for p in pixels.chunks_exact(3) {
                out.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
        }
        Format::R8G8B8A8 => out.extend_from_slice(pixels),
        Format::R16 => {
            for p in pixels.chunks_exact(2) {
                let r = u16_le_to_u8(p);
                out.extend_from_slice(&[r, r, r, 255]);
            }
        }
        Format::R16G16 => {
            for p in pixels.chunks_exact(4) {
                out.extend_from_slice(&[u16_le_to_u8(&p[0..2]), u16_le_to_u8(&p[2..4]), 0, 255]);
            }
        }
        Format::R16G16B16 => {
            for p in pixels.chunks_exact(6) {
                out.extend_from_slice(&[u16_le_to_u8(&p[0..2]), u16_le_to_u8(&p[2..4]), u16_le_to_u8(&p[4..6]), 255]);
            }
        }
        Format::R16G16B16A16 => {
            for p in pixels.chunks_exact(8) {
                out.extend_from_slice(&[
                    u16_le_to_u8(&p[0..2]),
                    u16_le_to_u8(&p[2..4]),
                    u16_le_to_u8(&p[4..6]),
                    u16_le_to_u8(&p[6..8]),
                ]);
            }
        }
        Format::R32G32B32FLOAT => {
            for p in pixels.chunks_exact(12) {
                out.extend_from_slice(&[
                    f32_le_to_u8(&p[0..4]),
                    f32_le_to_u8(&p[4..8]),
                    f32_le_to_u8(&p[8..12]),
                    255,
                ]);
            }
        }
        Format::R32G32B32A32FLOAT => {
            for p in pixels.chunks_exact(16) {
                out.extend_from_slice(&[
                    f32_le_to_u8(&p[0..4]),
                    f32_le_to_u8(&p[4..8]),
                    f32_le_to_u8(&p[8..12]),
                    f32_le_to_u8(&p[12..16]),
                ]);
            }
        }
    }

    if out.len() != pixel_count * 4 {
        return Err(anyhow::anyhow!("glTF image pixel count does not match its size"));
    }
    Ok(out)
}

/// glTF loader
#[allow(dead_code)]
pub struct GltfLoader {
    device: Arc<Device>,
    queue: Arc<Queue>,
    texture_loader: TextureLoader,
}

impl GltfLoader {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Result<Self> {
        let texture_loader = TextureLoader::new(device.clone(), queue.clone())?;
        Ok(Self { device, queue, texture_loader })
    }

    /// Load a glTF model from file. Textures are stored in `asset_manager`.
    pub fn load_gltf(&self, path: &Path, asset_manager: &mut AssetManager) -> Result<ModelAsset> {
        info!("Loading glTF: {:?}", path);
        let (doc, buffers, images) = gltf::import(path)?;
        let texture_handles = self.load_textures(&doc, &images, asset_manager)?;
        Self::build_model(&doc, &buffers, &texture_handles)
    }

    /// Convert a glTF document into engine data. Meshes become engine `Vertex` lists.
    fn build_model(
        doc: &Document,
        buffers: &[gltf::buffer::Data],
        texture_handles: &GltfTextureHandles,
    ) -> Result<ModelAsset> {
        let mut meshes = Vec::new();
        let mut materials = Vec::new();
        let mut nodes = Vec::new();
        let mut animations = Vec::new();

        for mesh in doc.meshes() {
            let name = mesh.name().unwrap_or("").to_string();
            for primitive in mesh.primitives() {
                meshes.push(Self::load_primitive(&primitive, buffers, &name)?);
            }
        }
        for material in doc.materials() {
            materials.push(Self::load_material(&material, texture_handles)?);
        }
        for node in doc.nodes() {
            nodes.push(Self::load_node(&node)?);
        }
        for animation in doc.animations() {
            animations.push(Self::load_animation(&animation, buffers)?);
        }

        Ok(ModelAsset { meshes, materials, nodes, animations })
    }

    /// Load the textures used by glTF materials. Each texture is loaded in the color space
    /// of its slot: base color and emissive are sRGB, normal / metallic-roughness / occlusion are linear.
    fn load_textures(
        &self,
        doc: &Document,
        images: &[gltf::image::Data],
        asset_manager: &mut AssetManager,
    ) -> Result<GltfTextureHandles> {
        let mut handles = GltfTextureHandles::empty(doc.textures().len());
        let mut cache: HashMap<(usize, bool), Handle<TextureAsset>> = HashMap::new();

        for material in doc.materials() {
            let pbr = material.pbr_metallic_roughness();

            // Color textures: sRGB
            if let Some(info) = pbr.base_color_texture() {
                let index = info.texture().index();
                handles.srgb[index] = Some(self.load_texture_slot(info.texture(), images, true, &mut cache, asset_manager)?);
            }
            if let Some(info) = material.emissive_texture() {
                let index = info.texture().index();
                handles.srgb[index] = Some(self.load_texture_slot(info.texture(), images, true, &mut cache, asset_manager)?);
            }

            // Data textures: linear
            if let Some(info) = material.normal_texture() {
                let index = info.texture().index();
                handles.linear[index] = Some(self.load_texture_slot(info.texture(), images, false, &mut cache, asset_manager)?);
            }
            if let Some(info) = pbr.metallic_roughness_texture() {
                let index = info.texture().index();
                handles.linear[index] = Some(self.load_texture_slot(info.texture(), images, false, &mut cache, asset_manager)?);
            }
            if let Some(info) = material.occlusion_texture() {
                let index = info.texture().index();
                handles.linear[index] = Some(self.load_texture_slot(info.texture(), images, false, &mut cache, asset_manager)?);
            }
        }

        Ok(handles)
    }

    fn load_texture_slot(
        &self,
        texture: gltf::Texture,
        images: &[gltf::image::Data],
        is_srgb: bool,
        cache: &mut HashMap<(usize, bool), Handle<TextureAsset>>,
        asset_manager: &mut AssetManager,
    ) -> Result<Handle<TextureAsset>> {
        let image_index = texture.source().index();
        let key = (image_index, is_srgb);
        if let Some(&handle) = cache.get(&key) {
            return Ok(handle);
        }

        let image = images
            .get(image_index)
            .ok_or_else(|| anyhow::anyhow!("glTF texture references missing image {}", image_index))?;
        let rgba = gltf_image_to_rgba8(image)?;
        let label = format!("gltf_texture_{}_{}", image_index, if is_srgb { "srgb" } else { "linear" });
        let texture_asset = self.texture_loader.load_rgba8(&rgba, image.width, image.height, &label, is_srgb)?;
        let handle = asset_manager.load_texture(texture_asset)?;
        cache.insert(key, handle);
        Ok(handle)
    }

    fn load_primitive(
        primitive: &Primitive,
        buffers: &[gltf::buffer::Data],
        name: &str,
    ) -> Result<MeshData> {
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

        // Positions are required
        let positions: Vec<[f32; 3]> = reader
            .read_positions()
            .ok_or_else(|| anyhow::anyhow!("Primitive missing positions"))?
            .collect();
        let vertex_count = positions.len();

        let normals: Vec<[f32; 3]> = reader
            .read_normals()
            .map(|n| n.collect())
            .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; vertex_count]);
        let tangents: Vec<[f32; 4]> = reader
            .read_tangents()
            .map(|t| t.collect())
            .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 1.0]; vertex_count]);
        let uvs: Vec<[f32; 2]> = reader
            .read_tex_coords(0)
            .map(|uv| uv.into_f32().collect())
            .unwrap_or_else(|| vec![[0.0, 0.0]; vertex_count]);
        let uvs2: Vec<[f32; 2]> = reader
            .read_tex_coords(1)
            .map(|uv| uv.into_f32().collect())
            .unwrap_or_else(|| vec![[0.0, 0.0]; vertex_count]);

        // Engine vertex format, interleaved as Vertex
        let mut vertices = Vec::with_capacity(vertex_count);
        for i in 0..vertex_count {
            vertices.push(Vertex {
                position: positions[i],
                normal: normals[i],
                tangent: tangents[i],
                uv: uvs[i],
                uv2: uvs2[i],
            });
        }

        // Unindexed primitives draw vertices in order
        let indices: Vec<u32> = reader
            .read_indices()
            .map(|i| i.into_u32().collect())
            .unwrap_or_else(|| (0..vertex_count as u32).collect());

        let mut min = glam::Vec3::splat(f32::MAX);
        let mut max = glam::Vec3::splat(f32::MIN);
        for pos in &positions {
            let p = glam::Vec3::from(*pos);
            min = min.min(p);
            max = max.max(p);
        }

        Ok(MeshData {
            name: name.to_string(),
            vertices,
            indices,
            material_index: primitive.material().index(),
            bounds: (min, max),
        })
    }

    fn load_material(
        material: &gltf::Material,
        texture_handles: &GltfTextureHandles,
    ) -> Result<MaterialData> {
        let pbr = material.pbr_metallic_roughness();

        // Color textures (sRGB)
        let albedo_texture = pbr.base_color_texture().and_then(|info| texture_handles.srgb(info.texture().index()));
        let emissive_texture = material.emissive_texture().and_then(|info| texture_handles.srgb(info.texture().index()));

        // Data textures (linear)
        let normal_texture = material.normal_texture().and_then(|info| texture_handles.linear(info.texture().index()));
        let metallic_roughness_texture = pbr.metallic_roughness_texture().and_then(|info| texture_handles.linear(info.texture().index()));
        let occlusion_texture = material.occlusion_texture().and_then(|info| texture_handles.linear(info.texture().index()));

        // Alpha mode
        let alpha_mode = match material.alpha_mode() {
            gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => AlphaMode::Mask,
            gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        };

        Ok(MaterialData {
            name: material.name().unwrap_or("").to_string(),
            albedo_factor: pbr.base_color_factor(),
            metallic_factor: pbr.metallic_factor(),
            roughness_factor: pbr.roughness_factor(),
            normal_scale: material.normal_texture().map(|n| n.scale()).unwrap_or(1.0),
            occlusion_strength: material.occlusion_texture().map(|o| o.strength()).unwrap_or(1.0),
            emissive_factor: material.emissive_factor(),
            alpha_mode,
            alpha_cutoff: material.alpha_cutoff().unwrap_or(0.5),
            double_sided: material.double_sided(),
            albedo_texture,
            normal_texture,
            metallic_roughness_texture,
            occlusion_texture,
            emissive_texture,
        })
    }

    fn load_node(node: &gltf::Node) -> Result<NodeData> {
        let (translation, rotation, scale) = node.transform().decomposed();

        let children = node.children().map(|c| c.index()).collect();

        let mesh_index = node.mesh().map(|m| m.index());

        Ok(NodeData {
            name: node.name().unwrap_or("").to_string(),
            mesh_index,
            children,
            transform: glam::Mat4::from_scale_rotation_translation(
                glam::Vec3::from(scale),
                glam::Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]),
                glam::Vec3::from(translation),
            ),
            translation: glam::Vec3::from(translation),
            rotation: glam::Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]),
            scale: glam::Vec3::from(scale),
        })
    }

    fn load_animation(
        animation: &gltf::Animation,
        buffers: &[gltf::buffer::Data],
    ) -> Result<AnimationData> {
        let mut channels = Vec::new();

        for channel in animation.channels() {
            let target = channel.target();
            let node_index = target.node().index();

            let reader = channel.reader(|buffer| Some(&buffers[buffer.index()]));

            // Read inputs (times)
            let times: Vec<f32> = reader.read_inputs()
                .map(|t| t.collect())
                .unwrap_or_default();

            // Read outputs based on property
            let translations = if let Some(outputs) = reader.read_outputs() {
                match outputs {
                    gltf::animation::util::ReadOutputs::Translations(iter) => {
                        iter.zip(times.iter().cloned())
                            .map(|(v, time)| (time, glam::Vec3::from(v))).collect()
                    }
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };

            let rotations = if let Some(outputs) = reader.read_outputs() {
                match outputs {
                    gltf::animation::util::ReadOutputs::Rotations(rot) => {
                        // Convert to f32 rotations
                        match rot {
                            gltf::animation::util::Rotations::F32(iter) => {
                                iter.zip(times.iter().cloned())
                                    .map(|(v, time)| (time, glam::Quat::from_xyzw(v[0], v[1], v[2], v[3]))).collect()
                            }
                            gltf::animation::util::Rotations::I8(iter) => {
                                iter.zip(times.iter().cloned())
                                    .map(|(v, time)| (time, glam::Quat::from_xyzw(v[0] as f32 / 127.0, v[1] as f32 / 127.0, v[2] as f32 / 127.0, v[3] as f32 / 127.0))).collect()
                            }
                            gltf::animation::util::Rotations::U8(iter) => {
                                iter.zip(times.iter().cloned())
                                    .map(|(v, time)| (time, glam::Quat::from_xyzw(v[0] as f32 / 255.0, v[1] as f32 / 255.0, v[2] as f32 / 255.0, v[3] as f32 / 255.0))).collect()
                            }
                            gltf::animation::util::Rotations::I16(iter) => {
                                iter.zip(times.iter().cloned())
                                    .map(|(v, time)| (time, glam::Quat::from_xyzw(v[0] as f32 / 32767.0, v[1] as f32 / 32767.0, v[2] as f32 / 32767.0, v[3] as f32 / 32767.0))).collect()
                            }
                            gltf::animation::util::Rotations::U16(iter) => {
                                iter.zip(times.iter().cloned())
                                    .map(|(v, time)| (time, glam::Quat::from_xyzw(v[0] as f32 / 65535.0, v[1] as f32 / 65535.0, v[2] as f32 / 65535.0, v[3] as f32 / 65535.0))).collect()
                            }
                        }
                    }
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };

            let scales = if let Some(outputs) = reader.read_outputs() {
                match outputs {
                    gltf::animation::util::ReadOutputs::Scales(iter) => {
                        iter.zip(times.iter().cloned())
                            .map(|(v, time)| (time, glam::Vec3::from(v))).collect()
                    }
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };

            channels.push(AnimationChannel {
                node_index,
                translations,
                rotations,
                scales,
            });
        }

        // Find duration
        let mut duration = 0.0f32;
        for channel in &channels {
            for (time, _) in &channel.translations {
                duration = duration.max(*time);
            }
            for (time, _) in &channel.rotations {
                duration = duration.max(*time);
            }
            for (time, _) in &channel.scales {
                duration = duration.max(*time);
            }
        }

        Ok(AnimationData {
            name: animation.name().unwrap_or("").to_string(),
            duration,
            channels,
        })
    }
}

impl AssetLoader for GltfLoader {
    fn load(&self, bytes: &[u8], _device: &Device, _queue: &Queue) -> Result<Box<dyn AnyAsset>> {
        let model = parse_gltf_bytes(bytes)?;
        Ok(Box::new(model))
    }

    fn extensions(&self) -> &[&str] {
        &["gltf", "glb"]
    }
}

/// Parse a glTF or GLB model from memory into engine data. Texture handles stay empty
/// because there is no asset manager here; use `GltfLoader::load_gltf` to load textures.
pub fn parse_gltf_bytes(bytes: &[u8]) -> Result<ModelAsset> {
    let (doc, buffers, _images) = gltf::import_slice(bytes)?;
    let texture_handles = GltfTextureHandles::empty(doc.textures().len());
    GltfLoader::build_model(&doc, &buffers, &texture_handles)
}

/// Load glTF with embedded resources
pub fn load_gltf_from_bytes(
    _device: &Device,
    _queue: &Queue,
    bytes: &[u8],
) -> Result<ModelAsset> {
    parse_gltf_bytes(bytes)
}

/// Animation player for runtime animation
#[allow(dead_code)]
pub struct AnimationPlayer {
    current_animation: Option<usize>,
    current_time: f32,
    playback_speed: f32,
    loop_animation: bool,
    weights: Vec<f32>, // For blending
}

impl AnimationPlayer {
    pub fn new() -> Self {
        Self {
            current_animation: None,
            current_time: 0.0,
            playback_speed: 1.0,
            loop_animation: true,
            weights: Vec::new(),
        }
    }

    pub fn play(&mut self, animation_index: usize, loop_animation: bool) {
        self.current_animation = Some(animation_index);
        self.current_time = 0.0;
        self.loop_animation = loop_animation;
    }

    pub fn stop(&mut self) {
        self.current_animation = None;
    }

    pub fn update(&mut self, dt: f32, animations: &[AnimationData]) -> Vec<AnimationPose> {
        let mut poses = Vec::new();

        if let Some(anim_idx) = self.current_animation {
            if anim_idx < animations.len() {
                let animation = &animations[anim_idx];
                self.current_time += dt * self.playback_speed;

                if self.current_time >= animation.duration {
                    if self.loop_animation {
                        self.current_time = self.current_time % animation.duration;
                    } else {
                        self.current_time = animation.duration;
                        self.current_animation = None;
                    }
                }

                // Sample animation channels
                for channel in &animation.channels {
                    let translation = sample_channel(&channel.translations, self.current_time);
                    let rotation = sample_channel(&channel.rotations, self.current_time);
                    let scale = sample_channel(&channel.scales, self.current_time);

                    poses.push(AnimationPose {
                        node_index: channel.node_index,
                        translation,
                        rotation,
                        scale,
                    });
                }
            }
        }

        poses
    }
}

#[derive(Debug, Clone)]
pub struct AnimationPose {
    pub node_index: usize,
    pub translation: glam::Vec3,
    pub rotation: glam::Quat,
    pub scale: glam::Vec3,
}

fn sample_channel<T: Copy>(channel: &[(f32, T)], time: f32) -> T {
    if channel.is_empty() {
        // Return default based on type
        // This is a simplification
        panic!("Empty channel");
    }

    if channel.len() == 1 {
        return channel[0].1;
    }

    // Find keyframes
    for i in 0..channel.len() - 1 {
        let (t1, v1) = channel[i];
        let (t2, _v2) = channel[i + 1];

        if time >= t1 && time <= t2 {
            let _t = (time - t1) / (t2 - t1);
            // Would need proper interpolation for each type
            return v1; // Simplified
        }
    }

    channel.last().unwrap().1
}