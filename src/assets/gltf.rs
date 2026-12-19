//! glTF 2.0 loader

use crate::assets::manager::{Asset, AssetLoader, AnyAsset, AssetManager, ModelAsset, MeshData, MaterialData, NodeData, AnimationData, AnimationChannel, TextureAsset, AlphaMode, Handle};
use crate::assets::texture::TextureLoader;
use crate::graphics::Renderer;
use wgpu::*;
use wgpu::util::DeviceExt;
use anyhow::Result;
use std::sync::Arc;
use std::path::Path;
use gltf::{Document, Gltf, Mesh, Primitive, Semantic, Accessor, buffer::View as BufferView, image::Format};
use tracing::{info, debug, warn};

/// glTF loader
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

    /// Load a glTF model from file
    pub fn load_gltf(&self, path: &Path, asset_manager: &mut AssetManager) -> Result<ModelAsset> {
        info!("Loading glTF: {:?}", path);

        let (doc, buffers, images) = gltf::import(path)?;

        let mut meshes = Vec::new();
        let mut materials = Vec::new();
        let mut nodes = Vec::new();
        let mut animations = Vec::new();

        // Load textures first and store in asset manager
        let texture_handles = self.load_textures(&doc, &images, path, asset_manager)?;

        // Load meshes
        for mesh in doc.meshes() {
            for primitive in mesh.primitives() {
                let mesh_data = self.load_primitive(&primitive, &buffers, &texture_handles, &doc)?;
                meshes.push(mesh_data);
            }
        }

        // Load materials
        for material in doc.materials() {
            let mat_data = self.load_material(&material, &texture_handles)?;
            materials.push(mat_data);
        }

        // Load nodes
        for node in doc.nodes() {
            let node_data = self.load_node(&node, &doc, &buffers)?;
            nodes.push(node_data);
        }

        // Load animations
        for animation in doc.animations() {
            let anim_data = self.load_animation(&animation, &doc, &buffers)?;
            animations.push(anim_data);
        }

        Ok(ModelAsset {
            meshes,
            materials,
            nodes,
            animations,
        })
    }

    fn load_textures(&self, doc: &Document, images: &[gltf::image::Data], base_path: &Path, asset_manager: &mut AssetManager) -> Result<Vec<Option<Handle<TextureAsset>>>> {
        let mut texture_handles = Vec::with_capacity(doc.textures().len());

        for texture in doc.textures() {
            let source = texture.source();
            let image = &images[source.index()];

            // Determine if sRGB
            let is_srgb = true; // Default for base color

            let texture_asset = self.texture_loader.load_from_bytes(
                &image.pixels,
                &format!("gltf_texture_{}", source.index()),
                is_srgb,
            )?;

            // Store texture in asset manager and get handle
            let handle = asset_manager.load_texture(texture_asset)?;
            texture_handles.push(Some(handle));
        }

        Ok(texture_handles)
    }

    fn load_primitive(
        &self,
        primitive: &Primitive,
        buffers: &[gltf::buffer::Data],
        texture_handles: &[Option<Handle<TextureAsset>>],
        doc: &Document,
    ) -> Result<MeshData> {
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

        // Read positions (required)
        let positions: Vec<[f32; 3]> = reader.read_positions()
            .ok_or_else(|| anyhow::anyhow!("Primitive missing positions"))?
            .collect();

        // Read normals
        let normals: Vec<[f32; 3]> = reader.read_normals()
            .map(|n| n.collect())
            .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);

        // Read tangents
        let tangents: Vec<[f32; 4]> = reader.read_tangents()
            .map(|t| t.collect())
            .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 1.0]; positions.len()]);

        // Read UVs (TEXCOORD_0)
        let uvs: Vec<[f32; 2]> = reader.read_tex_coords(0)
            .map(|uv| uv.into_f32().collect())
            .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

        // Read UVs (TEXCOORD_1)
        let uvs2: Vec<[f32; 2]> = reader.read_tex_coords(1)
            .map(|uv| uv.into_f32().collect())
            .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

        // Read colors (COLOR_0)
        let colors: Vec<[f32; 4]> = reader.read_colors(0)
            .map(|c| c.into_rgba_f32().collect())
            .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]);

        // Read joints and weights for skinning
        let joints: Vec<[u16; 4]> = reader.read_joints(0)
            .map(|j| j.into_u16().collect())
            .unwrap_or_else(|| vec![[0, 0, 0, 0]; positions.len()]);

        let weights: Vec<[f32; 4]> = reader.read_weights(0)
            .map(|w| w.into_f32().collect())
            .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; positions.len()]);

        // Read indices
        let indices: Option<Vec<u32>> = reader.read_indices().map(|i| i.into_u32().collect());

        let vertex_count = positions.len() as u32;
        let index_count = indices.as_ref().map(|i| i.len() as u32).unwrap_or(vertex_count);

        // Calculate bounds
        let mut min = glam::Vec3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut max = glam::Vec3::new(f32::MIN, f32::MIN, f32::MIN);
        for pos in &positions {
            let p = glam::Vec3::from(*pos);
            min = min.min(p);
            max = max.max(p);
        }

        // Create vertex buffer
        let mut vertex_data = Vec::with_capacity(positions.len() * 64); // Approximate

        for i in 0..positions.len() {
            // Position
            vertex_data.extend_from_slice(bytemuck::bytes_of(&positions[i]));
            // Normal
            vertex_data.extend_from_slice(bytemuck::bytes_of(&normals[i]));
            // Tangent
            vertex_data.extend_from_slice(bytemuck::bytes_of(&tangents[i]));
            // UV
            vertex_data.extend_from_slice(bytemuck::bytes_of(&uvs[i]));
            // UV2
            vertex_data.extend_from_slice(bytemuck::bytes_of(&uvs2[i]));
            // Color (packed into layer_weights for now)
            vertex_data.extend_from_slice(bytemuck::bytes_of(&colors[i]));
        }

        let vertex_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("GLTF Vertex Buffer"),
            contents: &vertex_data,
            usage: BufferUsages::VERTEX,
        });

        let index_buffer = if let Some(indices) = indices {
            Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("GLTF Index Buffer"),
                contents: bytemuck::cast_slice(&indices),
                usage: BufferUsages::INDEX,
            }))
        } else {
            None
        };

        Ok(MeshData {
            name: "".to_string(),
            vertex_buffer,
            index_buffer,
            index_count,
            vertex_count,
            material_index: primitive.material().index(),
            bounds: (min, max),
        })
    }

    fn load_material(
        &self,
        material: &gltf::Material,
        texture_handles: &[Option<Handle<TextureAsset>>],
    ) -> Result<MaterialData> {
        let pbr = material.pbr_metallic_roughness();

        // Base color texture
        let albedo_texture = pbr.base_color_texture().and_then(|info| {
            let idx = info.texture().index();
            texture_handles.get(idx).cloned().flatten()
        });

        // Normal texture
        let normal_texture = material.normal_texture().and_then(|info| {
            let idx = info.texture().index();
            texture_handles.get(idx).cloned().flatten()
        });

        // Metallic-roughness texture
        let metallic_roughness_texture = pbr.metallic_roughness_texture().and_then(|info| {
            let idx = info.texture().index();
            texture_handles.get(idx).cloned().flatten()
        });

        // Occlusion texture
        let occlusion_texture = material.occlusion_texture().and_then(|info| {
            let idx = info.texture().index();
            texture_handles.get(idx).cloned().flatten()
        });

        // Emissive texture
        let emissive_texture = material.emissive_texture().and_then(|info| {
            let idx = info.texture().index();
            texture_handles.get(idx).cloned().flatten()
        });

        // Alpha mode
        let alpha_mode = match material.alpha_mode() {
            gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => AlphaMode::Mask,
            gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        };

        Ok(MaterialData {
            name: "".to_string(),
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

    fn load_node(
        &self,
        node: &gltf::Node,
        doc: &Document,
        buffers: &[gltf::buffer::Data],
    ) -> Result<NodeData> {
        let (translation, rotation, scale) = node.transform().decomposed();

        let children = node.children().map(|c| c.index()).collect();

        let mesh_index = node.mesh().map(|m| m.index());

        Ok(NodeData {
            name: "".to_string(),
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
        &self,
        animation: &gltf::Animation,
        doc: &Document,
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
            name: "".to_string(),
            duration,
            channels,
        })
    }
}

impl AssetLoader for GltfLoader {
    fn load(&self, bytes: &[u8], device: &Device, queue: &Queue) -> Result<Box<dyn AnyAsset>> {
        // For loading from bytes, we'd need to write to temp file or use gltf::Gltf::from_slice
        // This is a simplified version - in practice would handle embedded buffers
        Err(anyhow::anyhow!("GLTF loading from bytes not implemented, use load_gltf(path)"))
    }

    fn extensions(&self) -> &[&str] {
        &["gltf", "glb"]
    }
}

/// Load glTF with embedded resources
pub fn load_gltf_from_bytes(
    device: &Device,
    queue: &Queue,
    bytes: &[u8],
) -> Result<ModelAsset> {
    let gltf = gltf::Gltf::from_slice(bytes)?;
    // Would need to handle embedded buffers/images
    Err(anyhow::anyhow!("Not fully implemented"))
}

/// Animation player for runtime animation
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
        let (t2, v2) = channel[i + 1];

        if time >= t1 && time <= t2 {
            let t = (time - t1) / (t2 - t1);
            // Would need proper interpolation for each type
            return v1; // Simplified
        }
    }

    channel.last().unwrap().1
}