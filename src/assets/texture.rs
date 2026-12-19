//! Texture loading

use crate::assets::manager::{Asset, AssetLoader, AnyAsset, TextureAsset};
use wgpu::*;
use anyhow::Result;
use std::sync::Arc;
use image::{ImageReader, GenericImageView};
use std::io::Cursor;

/// Texture loader supporting multiple formats
pub struct TextureLoader {
    device: Arc<Device>,
    queue: Arc<Queue>,
}

impl TextureLoader {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Result<Self> {
        Ok(Self { device, queue })
    }

    /// Load texture from bytes
    pub fn load_from_bytes(&self, bytes: &[u8], label: &str, is_srgb: bool) -> Result<TextureAsset> {
        let img = ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()?
            .decode()?;

        let dimensions = img.dimensions();
        let rgba = img.to_rgba8();

        let format = if is_srgb {
            TextureFormat::Rgba8UnormSrgb
        } else {
            TextureFormat::Rgba8Unorm
        };

        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: dimensions.0,
                height: dimensions.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        self.queue.write_texture(
            ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &rgba,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * dimensions.0),
                rows_per_image: Some(dimensions.1),
            },
            Extent3d {
                width: dimensions.0,
                height: dimensions.1,
                depth_or_array_layers: 1,
            },
        );

        let view = texture.create_view(&TextureViewDescriptor::default());

        let sampler = self.device.create_sampler(&SamplerDescriptor {
            label: Some(&format!("{} Sampler", label)),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        Ok(TextureAsset {
            texture,
            view,
            sampler,
            width: dimensions.0,
            height: dimensions.1,
            format,
            mip_levels: 1,
        })
    }

    /// Create texture from raw data
    pub fn create_texture(
        &self,
        width: u32,
        height: u32,
        format: TextureFormat,
        data: &[u8],
        label: &str,
    ) -> Result<TextureAsset> {
        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.queue.write_texture(
            ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            data,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(format.block_copy_size(None).unwrap() * width),
                rows_per_image: Some(height),
            },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );

        let view = texture.create_view(&TextureViewDescriptor::default());

        let sampler = self.device.create_sampler(&SamplerDescriptor {
            label: Some(&format!("{} Sampler", label)),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        Ok(TextureAsset {
            texture,
            view,
            sampler,
            width,
            height,
            format,
            mip_levels: 1,
        })
    }

    /// Create empty texture
    pub fn create_empty_texture(
        &self,
        width: u32,
        height: u32,
        format: TextureFormat,
        usage: TextureUsages,
        label: &str,
    ) -> Result<TextureAsset> {
        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });

        let view = texture.create_view(&TextureViewDescriptor::default());

        let sampler = self.device.create_sampler(&SamplerDescriptor {
            label: Some(&format!("{} Sampler", label)),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        Ok(TextureAsset {
            texture,
            view,
            sampler,
            width,
            height,
            format,
            mip_levels: 1,
        })
    }

    /// Create cubemap texture
    pub fn create_cubemap(
        &self,
        size: u32,
        format: TextureFormat,
        faces: &[&[u8]; 6],
        label: &str,
    ) -> Result<TextureAsset> {
        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width: size, height: size, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });

        for (i, face_data) in faces.iter().enumerate() {
            self.queue.write_texture(
                ImageCopyTexture {
                    texture: &texture,
                    mip_level: 0,
                    origin: Origin3d { x: 0, y: 0, z: i as u32 },
                    aspect: TextureAspect::All,
                },
                face_data,
                ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(format.block_copy_size(None).unwrap() * size),
                    rows_per_image: Some(size),
                },
                Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            );
        }

        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            ..Default::default()
        });

        let sampler = self.device.create_sampler(&SamplerDescriptor {
            label: Some(&format!("{} Sampler", label)),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        Ok(TextureAsset {
            texture,
            view,
            sampler,
            width: size,
            height: size,
            format,
            mip_levels: 1,
        })
    }
}

impl AssetLoader for TextureLoader {
    fn load(&self, bytes: &[u8], _device: &Device, _queue: &Queue) -> Result<Box<dyn AnyAsset>> {
        // Determine if sRGB from file extension or content
        let is_srgb = true; // Default to sRGB for color textures
        let asset = self.load_from_bytes(bytes, "Texture", is_srgb)?;
        Ok(Box::new(asset))
    }

    fn extensions(&self) -> &[&str] {
        &["png", "jpg", "jpeg", "bmp", "tga", "hdr", "exr", "dds", "ktx", "webp", "gif", "ico", "qoi"]
    }
}

/// Procedural texture generation
pub struct ProceduralTextures {
    device: Arc<Device>,
    queue: Arc<Queue>,
}

impl ProceduralTextures {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Self {
        Self { device, queue }
    }

    /// Generate Perlin noise texture
    pub fn perlin_noise(&self, size: u32, octaves: u32, persistence: f32, scale: f32, label: &str) -> Result<TextureAsset> {
        let mut data = vec![0u8; (size * size * 4) as usize];

        // Simple noise generation (would use proper Perlin noise library)
        for y in 0..size {
            for x in 0..size {
                let mut value = 0.0f32;
                let mut amplitude = 1.0;
                let mut frequency = scale;

                for _ in 0..octaves {
                    let sample_x = x as f32 * frequency / size as f32;
                    let sample_y = y as f32 * frequency / size as f32;

                    // Simple hash-based noise
                    let n = self.noise_2d(sample_x, sample_y);
                    value += n * amplitude;

                    amplitude *= persistence;
                    frequency *= 2.0;
                }

                value = (value * 0.5 + 0.5).clamp(0.0, 1.0);
                let byte = (value * 255.0) as u8;

                let idx = ((y * size + x) * 4) as usize;
                data[idx] = byte;
                data[idx + 1] = byte;
                data[idx + 2] = byte;
                data[idx + 3] = 255;
            }
        }

        self.create_texture(size, size, TextureFormat::Rgba8Unorm, &data, label)
    }

    /// Generate normal map from heightmap
    pub fn normal_from_height(&self, height_data: &[u8], width: u32, height: u32, strength: f32, label: &str) -> Result<TextureAsset> {
        let mut normal_data = vec![0u8; (width * height * 4) as usize];

        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;

                // Sample neighbors
                let h_center = height_data[idx] as f32 / 255.0;
                let h_left = if x > 0 { height_data[idx - 1] as f32 / 255.0 } else { h_center };
                let h_right = if x < width - 1 { height_data[idx + 1] as f32 / 255.0 } else { h_center };
                let h_up = if y > 0 { height_data[idx - width as usize] as f32 / 255.0 } else { h_center };
                let h_down = if y < height - 1 { height_data[idx + width as usize] as f32 / 255.0 } else { h_center };

                // Calculate normal
                let dx = (h_left - h_right) * strength;
                let dy = (h_up - h_down) * strength;

                let normal = glam::Vec3::new(dx, 1.0, dy).normalize();

                normal_data[idx * 4] = ((normal.x * 0.5 + 0.5) * 255.0) as u8;
                normal_data[idx * 4 + 1] = ((normal.y * 0.5 + 0.5) * 255.0) as u8;
                normal_data[idx * 4 + 2] = ((normal.z * 0.5 + 0.5) * 255.0) as u8;
                normal_data[idx * 4 + 3] = 255;
            }
        }

        self.create_texture(width, height, TextureFormat::Rgba8Unorm, &normal_data, label)
    }

    /// Generate blue noise texture
    pub fn blue_noise(&self, size: u32, label: &str) -> Result<TextureAsset> {
        // Would implement proper blue noise generation (void-and-cluster algorithm)
        // For now, return white noise
        let mut data = vec![0u8; (size * size * 4) as usize];

        use rand::{Rng, SeedableRng, rngs::OsRng};
        use rand_chacha::ChaCha8Rng;
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        for i in 0..data.len() {
            data[i] = rng.gen();
        }

        self.create_texture(size, size, TextureFormat::Rgba8Unorm, &data, label)
    }

    /// Generate BRDF LUT for PBR
    pub fn brdf_lut(&self, size: u32, label: &str) -> Result<TextureAsset> {
        let mut data = vec![0u8; (size * size * 4) as usize];

        for y in 0..size {
            for x in 0..size {
                let n_dot_v = x as f32 / (size - 1) as f32;
                let roughness = y as f32 / (size - 1) as f32;

                // BRDF integration (simplified)
                let mut result = [0.0f32, 0.0f32];

                // This would be the actual split-sum approximation
                // For now, placeholder
                result[0] = n_dot_v * (1.0 - roughness);
                result[1] = roughness * (1.0 - n_dot_v);

                let idx = ((y * size + x) * 4) as usize;
                data[idx] = (result[0] * 255.0) as u8;
                data[idx + 1] = (result[1] * 255.0) as u8;
                data[idx + 2] = 0;
                data[idx + 3] = 255;
            }
        }

        self.create_texture(size, size, TextureFormat::Rgba8Unorm, &data, label)
    }

    fn noise_2d(&self, x: f32, y: f32) -> f32 {
        // Simple hash-based noise
        let n = (x * 12.9898 + y * 78.233).sin() * 43758.5453;
        n.fract() * 2.0 - 1.0
    }

    fn create_texture(&self, width: u32, height: u32, format: TextureFormat, data: &[u8], label: &str) -> Result<TextureAsset> {
        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.queue.write_texture(
            ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            data,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(format.block_copy_size(None).unwrap() * width),
                rows_per_image: Some(height),
            },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );

        let view = texture.create_view(&TextureViewDescriptor::default());

        let sampler = self.device.create_sampler(&SamplerDescriptor {
            label: Some(&format!("{} Sampler", label)),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        Ok(TextureAsset {
            texture,
            view,
            sampler,
            width,
            height,
            format,
            mip_levels: 1,
        })
    }
}