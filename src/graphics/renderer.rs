//! Main renderer implementation

use crate::engine::config::GraphicsConfig;
use crate::graphics::{
    camera::Camera,
    pipeline::{PipelineManager, Vertex},
    light::DirectionalLight,
};
use wgpu::*;
use winit::window::Window;
use anyhow::Result;
use std::sync::Arc;
use tracing::{info, debug};

/// Maximum frames in flight (double/triple buffering)
const MAX_FRAMES_IN_FLIGHT: u32 = 2;

/// World height of the water plane. Lower valleys fill with water; the test hill
/// (cubes at about y = 52 to 55, camera at y = 75) stays dry.
pub const WATER_LEVEL: f32 = 45.0;

/// Main renderer struct
pub struct Renderer {
    // Core wgpu objects
    pub instance: Instance,
    pub surface: Surface<'static>,
    pub adapter: Adapter,
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,

    // Window reference (needed for debug overlay)
    pub window: Arc<Window>,

    // Swapchain
    pub surface_config: SurfaceConfiguration,
    pub surface_format: TextureFormat,

    // Frame management (simplified)
    pub frames_in_flight: u32,
    pub current_frame: u32,

    // Render targets
    pub depth_texture: Texture,
    pub depth_view: TextureView,

    // HDR scene targets: optional multisampled target resolved into hdr_texture,
    // then the post-processing chain (FXAA, bloom, tonemap)
    hdr_texture: Texture,
    hdr_view: TextureView,
    hdr_msaa: Option<(Texture, TextureView)>,
    msaa_samples: u32,
    fxaa_texture: Texture,
    fxaa_view: TextureView,
    bloom_a_texture: Texture,
    bloom_a_view: TextureView,
    bloom_b_texture: Texture,
    bloom_b_view: TextureView,
    fxaa_bind_group: BindGroup,
    bloom_extract_bind_group: BindGroup,
    bloom_blur_h_bind_group: BindGroup,
    bloom_blur_v_bind_group: BindGroup,
    post_bind_group: BindGroup,
    post_linear_sampler: Sampler,

    // Pipeline manager
    pub pipeline_manager: PipelineManager,

    // Camera
    pub camera: Camera,
    pub camera_uniform: CameraUniform,
    pub camera_buffer: Buffer,
    pub inv_view_proj_buffer: Buffer,
    pub camera_bind_group: BindGroup,

    // Lighting
    pub directional_light: DirectionalLight,
    pub light_uniform: LightUniform,
    pub light_buffer: Buffer,
    pub light_bind_group: BindGroup,

    // Global uniforms
    pub global_uniform: GlobalUniform,
    pub global_buffer: Buffer,
    pub global_bind_group: BindGroup,

    // Shadow
    shadow_bind_group: BindGroup,
    object_shadow_pipeline: RenderPipeline,

    // Test scene objects
    test_cube_vertex_buffer: Buffer,
    test_cube_index_buffer: Buffer,
    test_cube_index_count: u32,
    test_material_bind_group: BindGroup,
    test_shadow_bind_group: BindGroup,
    _test_model_buffer: Buffer,

    // Colored cubes for test scene
    colored_cubes: Vec<ColoredCube>,
    // Orange box that marks the player position
    player_marker: Option<PlayerMarker>,
    // Blue box that marks the player's car
    vehicle_marker: Option<PlayerMarker>,

    // Terrain
    terrain: Option<crate::graphics::terrain::TerrainRenderer>,

    // Water plane (drawn in the transparent pass)
    water: crate::graphics::water::WaterRenderer,

    // Debug
    pub wireframe: bool,
    pub show_bounds: bool,

    // Performance tracking
    pub frame_start: std::time::Instant,
    pub frame_times: Vec<f32>,
}

/// Simple colored cube for test scene
#[derive(Debug)]
#[allow(dead_code)]
struct ColoredCube {
    position: glam::Vec3,
    color: [f32; 3],
    vertex_buffer: Arc<Buffer>,
    index_buffer: Arc<Buffer>,
    index_count: u32,
    material_bind_group: BindGroup,
    shadow_bind_group: BindGroup,
    _model_buffer: Buffer,
}

/// Movable box that marks the player position
#[derive(Debug)]
struct PlayerMarker {
    vertex_buffer: Arc<Buffer>,
    index_buffer: Arc<Buffer>,
    index_count: u32,
    material_bind_group: BindGroup,
    shadow_bind_group: BindGroup,
    model_buffer: Buffer,
}

/// Camera uniform buffer
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    position: [f32; 3],
    _padding: f32,
}

/// Light uniform buffer
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightUniform {
    direction: [f32; 3],
    _padding1: f32,
    color: [f32; 3],
    intensity: f32,
    view_proj: [[f32; 4]; 4], // For shadow mapping
}

/// Global uniform buffer (time, resolution, etc.)
/// Layout matches the WGSL GlobalUniform (48 bytes, vec3 aligned to 16).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GlobalUniform {
    time: f32,
    delta_time: f32,
    resolution: [f32; 2],
    _padding: [f32; 2],
    frame_index: u32,
    _pad_scalar: f32,
    _padding2: [f32; 3],
    _pad_end: f32,
}


impl Renderer {
    /// Create a new renderer
    pub async fn new(window: Arc<Window>, config: &GraphicsConfig) -> Result<Self> {
        info!("Initializing renderer");

        // Disable problematic Vulkan layers (EOS overlay from Epic Games)
        unsafe {
            std::env::set_var("VK_LAYER_PATH", "");
        }

        // Create instance
        let instance = Instance::new(InstanceDescriptor {
            backends: match config.backend {
                crate::engine::config::GraphicsBackend::Auto => Backends::PRIMARY,
                crate::engine::config::GraphicsBackend::Vulkan => Backends::VULKAN,
                crate::engine::config::GraphicsBackend::Dx12 => Backends::DX12,
                crate::engine::config::GraphicsBackend::Metal => Backends::METAL,
                crate::engine::config::GraphicsBackend::Gl => Backends::GL,
                crate::engine::config::GraphicsBackend::WebGpu => Backends::BROWSER_WEBGPU,
            },
            flags: InstanceFlags::default(),
            dx12_shader_compiler: Default::default(),
            gles_minor_version: Default::default(),
        });

        // Create surface
        let surface = instance.create_surface(window.clone())?;

        // Request adapter
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| anyhow::anyhow!("Failed to find suitable adapter"))?;

        info!("Adapter: {}", adapter.get_info().name);

        // Create device and queue
        // Check which features are supported by the adapter
        let supported_features = adapter.features();
        let required_features = Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | Features::DEPTH_CLIP_CONTROL
            | Features::MULTI_DRAW_INDIRECT
            | Features::PUSH_CONSTANTS
            | Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
            | Features::POLYGON_MODE_LINE
            // Only enable these if supported by the adapter
            | (Features::STORAGE_RESOURCE_BINDING_ARRAY & supported_features)
            | (Features::PARTIALLY_BOUND_BINDING_ARRAY & supported_features);

        // Use adapter's limits for push constants, fallback to 128 if higher than supported
        let max_push_constants = adapter.limits().max_push_constant_size.min(256);
        let max_dynamic_storage_buffers = adapter.limits().max_dynamic_storage_buffers_per_pipeline_layout.min(8);
        let max_dynamic_uniform_buffers = adapter.limits().max_dynamic_uniform_buffers_per_pipeline_layout.min(8);

        let required_limits = Limits {
            max_push_constant_size: max_push_constants,
            max_storage_buffers_per_shader_stage: adapter.limits().max_storage_buffers_per_shader_stage.min(64),
            max_sampled_textures_per_shader_stage: adapter.limits().max_sampled_textures_per_shader_stage.min(64),
            max_samplers_per_shader_stage: adapter.limits().max_samplers_per_shader_stage.min(64),
            max_bind_groups: adapter.limits().max_bind_groups.min(8),
            max_dynamic_uniform_buffers_per_pipeline_layout: max_dynamic_uniform_buffers,
            max_dynamic_storage_buffers_per_pipeline_layout: max_dynamic_storage_buffers,
            ..Default::default()
        };

        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: Some("Main Device"),
                required_features,
                required_limits,
                memory_hints: MemoryHints::Performance,
            }, None) // Trace path
            .await?;

        let device = Arc::new(device);
        let queue = Arc::new(queue);

        // Configure surface
        let size = window.inner_size();
        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(TextureFormat::Bgra8UnormSrgb);

        let present_mode = if config.vsync {
            PresentMode::Fifo
        } else {
            surface_caps
                .present_modes
                .iter()
                .find(|&&m| m == PresentMode::Mailbox)
                .copied()
                .unwrap_or(PresentMode::Fifo)
        };

        let surface_config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: config.max_frames_in_flight,
        };

        surface.configure(&device, &surface_config);

        let msaa_samples = config.msaa_samples.max(1);

        // Create depth texture (multisampled when MSAA is on)
        let (depth_texture, depth_view) = Self::create_depth_texture(&device, &surface_config, "Depth Texture", msaa_samples);

        // Create HDR scene target: MSAA target is resolved into the single-sample HDR texture
        let (hdr_texture, hdr_view, hdr_msaa) = Self::create_scene_target(&device, size.width, size.height, msaa_samples);

        // Create pipeline manager
        let pipeline_manager = PipelineManager::new(&device, surface_format, config)?;

        // Create post-processing targets and bind groups (FXAA, bloom, tonemap)
        let post_linear_sampler = Self::create_post_sampler(&device);
        let post_targets = Self::create_post_targets(&device, size.width, size.height);
        let fxaa_bind_group = Self::create_effect_bind_group(&device, &pipeline_manager.effect_bind_group_layout, &hdr_view, &post_linear_sampler);
        let bloom_extract_bind_group = Self::create_effect_bind_group(&device, &pipeline_manager.effect_bind_group_layout, &hdr_view, &post_linear_sampler);
        let bloom_blur_h_bind_group = Self::create_effect_bind_group(&device, &pipeline_manager.effect_bind_group_layout, &post_targets.bloom_a_view, &post_linear_sampler);
        let bloom_blur_v_bind_group = Self::create_effect_bind_group(&device, &pipeline_manager.effect_bind_group_layout, &post_targets.bloom_b_view, &post_linear_sampler);
        let post_bind_group = Self::create_post_bind_group(&device, &pipeline_manager, &post_targets.fxaa_view, &post_targets.bloom_a_view, &post_linear_sampler);

        // Create camera: close view of the test cubes on the sunlit hill near (20, 140).
        // The camera sits on the sun side so lit cube faces and cast shadows are both visible.
        let mut camera = Camera::new(
            glam::Vec3::new(26.0, 75.0, 113.0),
            glam::Vec3::new(21.0, 54.5, 139.5),
            size.width as f32 / size.height as f32,
        );
        camera.set_fov(38.0);

        // Create uniform buffers and bind groups
        let (camera_uniform, camera_buffer, inv_view_proj_buffer, camera_bind_group) =
            Self::create_camera_uniforms(&device, &pipeline_manager);
        let (light_uniform, light_buffer, light_bind_group) =
            Self::create_light_uniforms(&device, &pipeline_manager);
        let (global_uniform, global_buffer, global_bind_group) =
            Self::create_global_uniforms(&device, &pipeline_manager, &surface_config);

        // Water: shares the camera, light and global uniform buffers; MSAA matches the HDR target
        let water = crate::graphics::water::WaterRenderer::new(
            &device,
            &queue,
            crate::graphics::pipeline::SCENE_FORMAT,
            msaa_samples,
            &camera_buffer,
            &light_buffer,
            &global_buffer,
            WATER_LEVEL,
        );


        // Frame synchronization using device poll (simplified - no fences for now)
        // Frame fences removed - wgpu 23 doesn't have FenceDescriptor

        // Lower sun angle (about 28 degrees up) so hills cast visible shadows
        let directional_light = DirectionalLight::new(
            glam::Vec3::new(-0.75, -0.45, -0.35).normalize(),
            glam::Vec3::new(1.0, 0.95, 0.85),
            3.0,
        );

        // Create terrain first so the test objects can rest on its surface
        let terrain_config = crate::graphics::terrain::TerrainConfig::default();
        let terrain = Some(crate::graphics::terrain::TerrainRenderer::new(&device, &queue, crate::graphics::pipeline::SCENE_FORMAT, terrain_config, config.msaa_samples, &camera_buffer)?);
        let terrain_ref = terrain.as_ref().unwrap();

        // Create test cube (rests on the rendered terrain mesh on the sunlit hill, slightly downhill
        // from the yellow cube so it receives the yellow cube's cast shadow on its top face)
        let test_cube_position = glam::Vec3::new(22.6, terrain_ref.ground_height(22.6, 133.9) + 1.0, 133.9);
        let (test_cube_vertex_buffer, test_cube_index_buffer, test_cube_index_count, test_material_bind_group, test_model_buffer) =
            Self::create_test_cube(&device, &queue, &pipeline_manager, test_cube_position)?;

        // Create colored cubes, each resting on the rendered terrain surface
        let colored_cubes = Self::create_colored_cubes(&device, &queue, &pipeline_manager, terrain_ref)?;

        // Movable markers: orange for the player, blue for the player's car
        let player_marker = Some(Self::create_marker(&device, &queue, &pipeline_manager, terrain_ref, [1.0, 0.45, 0.05])?);
        let vehicle_marker = Some(Self::create_marker(&device, &queue, &pipeline_manager, terrain_ref, [0.1, 0.35, 0.9])?);

        // Objects write depth into the same sun shadow map as the terrain
        let object_shadow_pipeline = Self::create_object_shadow_pipeline(&device, &terrain_ref.object_shadow_layout);
        let test_shadow_bind_group = Self::create_object_shadow_bind_group(&device, &terrain_ref.object_shadow_layout, &terrain_ref.shadow_uniform_buffer, &test_model_buffer);
        // PBR objects sample the real terrain shadow map when receiving shadows (group 4)
        let shadow_bind_group = {
            let terrain = terrain.as_ref().unwrap();
            Self::create_scene_shadow_bind_group(&device, &pipeline_manager, &terrain.shadow_view, &terrain.shadow_sampler, &terrain.shadow_uniform_buffer)
        };

        Ok(Self {
            instance,
            surface,
            adapter,
            device,
            queue,
            window,
            surface_config,
            surface_format,
            frames_in_flight: MAX_FRAMES_IN_FLIGHT,
            current_frame: 0,
            depth_texture,
            depth_view,
            hdr_texture,
            hdr_view,
            hdr_msaa,
            msaa_samples,
            fxaa_texture: post_targets.fxaa_texture,
            fxaa_view: post_targets.fxaa_view,
            bloom_a_texture: post_targets.bloom_a_texture,
            bloom_a_view: post_targets.bloom_a_view,
            bloom_b_texture: post_targets.bloom_b_texture,
            bloom_b_view: post_targets.bloom_b_view,
            fxaa_bind_group,
            bloom_extract_bind_group,
            bloom_blur_h_bind_group,
            bloom_blur_v_bind_group,
            post_bind_group,
            post_linear_sampler,
            pipeline_manager,
            camera,
            camera_uniform,
            camera_buffer,
            camera_bind_group,
            directional_light,
            light_uniform,
            light_buffer,
            light_bind_group,
            global_uniform,
            global_buffer,
            global_bind_group,
            shadow_bind_group,
            object_shadow_pipeline,
            inv_view_proj_buffer,
            test_cube_vertex_buffer,
            test_cube_index_buffer,
            test_cube_index_count,
            test_material_bind_group,
            test_shadow_bind_group,
            _test_model_buffer: test_model_buffer,
            colored_cubes,
            player_marker,
            vehicle_marker,
            terrain,
            water,
            wireframe: false,
            show_bounds: false,
            frame_start: std::time::Instant::now(),
            frame_times: Vec::with_capacity(120),
        })
    }

    fn create_depth_texture(device: &Arc<Device>, config: &SurfaceConfiguration, label: &str, sample_count: u32) -> (Texture, TextureView) {
        let depth_texture = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let depth_view = depth_texture.create_view(&TextureViewDescriptor::default());
        (depth_texture, depth_view)
    }

    /// Create the offscreen HDR scene targets. Returns the single-sample resolved target
    /// (sampled by post-processing) and an optional multisampled target that resolves into it.
    fn create_scene_target(device: &Arc<Device>, width: u32, height: u32, samples: u32) -> (Texture, TextureView, Option<(Texture, TextureView)>) {
        let (texture, view) = Self::create_float_target(device, "HDR Scene Target", width, height);
        let msaa = if samples > 1 {
            let msaa_texture = device.create_texture(&TextureDescriptor {
                label: Some("HDR MSAA Target"),
                size: Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: TextureDimension::D2,
                format: crate::graphics::pipeline::SCENE_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let msaa_view = msaa_texture.create_view(&TextureViewDescriptor::default());
            Some((msaa_texture, msaa_view))
        } else {
            None
        };
        (texture, view, msaa)
    }

    /// Color attachment view for the scene passes: the MSAA target if it exists, else the HDR target
    fn scene_attachment(&self) -> &TextureView {
        match &self.hdr_msaa {
            Some((_, view)) => view,
            None => &self.hdr_view,
        }
    }

    fn create_post_sampler(device: &Arc<Device>) -> Sampler {
        device.create_sampler(&SamplerDescriptor {
            label: Some("Post Linear Sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Nearest,
            ..Default::default()
        })
    }

    fn create_float_target(device: &Arc<Device>, label: &str, width: u32, height: u32) -> (Texture, TextureView) {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: crate::graphics::pipeline::SCENE_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        (texture, view)
    }

    /// Create the FXAA and bloom render targets for a given size
    fn create_post_targets(device: &Arc<Device>, width: u32, height: u32) -> PostTargets {
        let (fxaa_texture, fxaa_view) = Self::create_float_target(device, "FXAA Target", width, height);
        let bw = (width / 2).max(1);
        let bh = (height / 2).max(1);
        let (bloom_a_texture, bloom_a_view) = Self::create_float_target(device, "Bloom Target A", bw, bh);
        let (bloom_b_texture, bloom_b_view) = Self::create_float_target(device, "Bloom Target B", bw, bh);
        PostTargets {
            fxaa_texture,
            fxaa_view,
            bloom_a_texture,
            bloom_a_view,
            bloom_b_texture,
            bloom_b_view,
        }
    }

    fn create_effect_bind_group(
        device: &Arc<Device>,
        layout: &wgpu::BindGroupLayout,
        input_view: &TextureView,
        linear_sampler: &Sampler,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Effect Bind Group"),
            layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(input_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::Sampler(linear_sampler) },
            ],
        })
    }

    fn create_post_bind_group(
        device: &Arc<Device>,
        pipeline_manager: &PipelineManager,
        scene_view: &TextureView,
        bloom_view: &TextureView,
        linear_sampler: &Sampler,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Post Bind Group"),
            layout: &pipeline_manager.post_bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(scene_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(bloom_view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(linear_sampler) },
            ],
        })
    }

    fn create_camera_uniforms(device: &Arc<Device>, pipeline_manager: &PipelineManager) -> (CameraUniform, Buffer, Buffer, BindGroup) {
        let camera_uniform = CameraUniform {
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            view: glam::Mat4::IDENTITY.to_cols_array_2d(),
            proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            position: [0.0, 0.0, 0.0],
            _padding: 0.0,
        };

        let camera_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Camera Uniform Buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Inverse view-proj buffer for sky/atmosphere rendering
        let inv_view_proj_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Inverse View Proj Buffer"),
            size: std::mem::size_of::<[[f32; 4]; 4]>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Camera Bind Group"),
            layout: &pipeline_manager.camera_bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: inv_view_proj_buffer.as_entire_binding(),
                },
            ],
        });

        (camera_uniform, camera_buffer, inv_view_proj_buffer, camera_bind_group)
    }

    fn create_light_uniforms(device: &Arc<Device>, pipeline_manager: &PipelineManager) -> (LightUniform, Buffer, BindGroup) {
        let light_uniform = LightUniform {
            direction: [0.0, 0.0, 0.0],
            _padding1: 0.0,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
        };

        let light_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Light Uniform Buffer"),
            size: std::mem::size_of::<LightUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let light_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Light Bind Group"),
            layout: &pipeline_manager.light_bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: light_buffer.as_entire_binding() },
            ],
        });

        (light_uniform, light_buffer, light_bind_group)
    }

    fn create_global_uniforms(device: &Arc<Device>, pipeline_manager: &PipelineManager, config: &SurfaceConfiguration) -> (GlobalUniform, Buffer, BindGroup) {
        let global_uniform = GlobalUniform {
            time: 0.0,
            delta_time: 0.0,
            resolution: [config.width as f32, config.height as f32],
            _padding: [0.0, 0.0],
            frame_index: 0,
            _pad_scalar: 0.0,
            _padding2: [0.0, 0.0, 0.0],
            _pad_end: 0.0,
        };

        let global_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Global Uniform Buffer"),
            size: std::mem::size_of::<GlobalUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let global_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Global Bind Group"),
            layout: &pipeline_manager.global_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: global_buffer.as_entire_binding(),
            }],
        });

        (global_uniform, global_buffer, global_bind_group)
    }

    /// Bind the terrain shadow map and its light matrix for PBR shadow lookups (group 4)
    fn create_scene_shadow_bind_group(
        device: &Arc<Device>,
        pipeline_manager: &PipelineManager,
        shadow_view: &TextureView,
        shadow_sampler: &Sampler,
        shadow_buffer: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Scene Shadow Bind Group"),
            layout: &pipeline_manager.shadow_bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: shadow_buffer.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(shadow_view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(shadow_sampler) },
            ],
        })
    }

    /// Bind group for an object shadow draw: the shared sun shadow matrix plus this object's model matrix
    fn create_object_shadow_bind_group(
        device: &Arc<Device>,
        layout: &BindGroupLayout,
        shadow_buffer: &Buffer,
        model_buffer: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Object Shadow Bind Group"),
            layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: shadow_buffer.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: model_buffer.as_entire_binding() },
            ],
        })
    }

    /// Depth-only pipeline for objects in the sun shadow pass (group 0 = shadow matrix + model matrix)
    fn create_object_shadow_pipeline(
        device: &Arc<Device>,
        shadow_layout: &BindGroupLayout,
    ) -> RenderPipeline {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Object Shadow Vertex Shader"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/shadow_object.vert.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Object Shadow Pipeline Layout"),
            bind_group_layouts: &[shadow_layout],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Object Shadow Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Vertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
            multiview: None,
            cache: None,
        })
    }

    /// Create test cube vertex/index buffers and material
    fn create_test_cube(device: &Arc<Device>, queue: &Queue, pipeline_manager: &PipelineManager, position: glam::Vec3) -> Result<(Buffer, Buffer, u32, BindGroup, Buffer)> {
        use wgpu::util::DeviceExt;

        // Create a simple test cube
        let vertices = [
            // Front face
            Vertex { position: [-1.0, -1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            // Back face
            Vertex { position: [-1.0, -1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            // Top face
            Vertex { position: [-1.0,  1.0, -1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            // Bottom face
            Vertex { position: [-1.0, -1.0, -1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0,  1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            // Right face
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            // Left face
            Vertex { position: [-1.0, -1.0, -1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0,  1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0, -1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
        ];

        let indices = [
            0, 1, 2,  2, 3, 0,  // Front
            4, 5, 6,  6, 7, 4,  // Back
            8, 11, 10, 10, 9, 8, // Top (CCW seen from above)
            12, 13, 14, 14, 15, 12, // Bottom
            16, 17, 18, 18, 19, 16, // Right
            20, 21, 22, 22, 23, 20, // Left
        ];

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Test Cube Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Test Cube Index Buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Create a simple material (white) and keep the model matrix buffer for the shadow pass
        let model_buffer = Self::create_model_buffer(device, position);
        let material_bind_group = Self::create_test_material_bind_group(device, queue, pipeline_manager, &model_buffer)?;

        Ok((vertex_buffer, index_buffer, indices.len() as u32, material_bind_group, model_buffer))
    }

    /// Create colored cubes for test scene
    fn create_colored_cubes(device: &Arc<Device>, queue: &Queue, pipeline_manager: &PipelineManager, terrain: &crate::graphics::terrain::TerrainRenderer) -> Result<Vec<ColoredCube>> {
        use wgpu::util::DeviceExt;

        // Cube vertices (same for all cubes)
        let vertices = [
            Vertex { position: [-1.0, -1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0, -1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0, -1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0,  1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0, -1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0,  1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0, -1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
        ];

        let indices = [
            0, 1, 2,  2, 3, 0,  // Front
            4, 5, 6,  6, 7, 4,  // Back
            8, 11, 10, 10, 9, 8, // Top (CCW seen from above)
            12, 13, 14, 14, 15, 12, // Bottom
            16, 17, 18, 18, 19, 16, // Right
            20, 21, 22, 22, 23, 20, // Left
        ];

        let index_count = indices.len() as u32;

        // Create shared vertex and index buffers
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Colored Cube Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Colored Cube Index Buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Create colored cubes on the sunlit hill near (20, 140), where the terrain is in direct sun.
        // Cube x/z layout; y is set so each 2 m cube rests on the terrain surface.
        // The sun shines toward (+x, +z), so shadows fall toward (-x, -z).
        // Yellow sits uphill of the white test cube, 2.6 m along the shadow line, so its shadow
        // falls on the white cube's top face (clearly visible from the default camera).
        let cube_layout = [
            (15.0_f32, 135.0_f32, [1.0, 0.0, 0.0]), // Red
            (25.0, 145.0, [1.0, 0.0, 1.0]),         // Magenta
            (15.0, 145.0, [0.0, 0.0, 1.0]),         // Blue
            (25.0, 135.0, [1.0, 1.0, 0.0]),         // Yellow
            (20.0, 140.0, [0.0, 1.0, 0.0]),         // Green
        ];
        let cube_data = cube_layout.map(|(x, z, color)| {
            (glam::Vec3::new(x, terrain.ground_height(x, z) + 1.0, z), color)
        });

        let mut cubes = Vec::new();

        // Wrap buffers in Arc for sharing
        let vertex_buffer = Arc::new(vertex_buffer);
        let index_buffer = Arc::new(index_buffer);

        for (position, color) in cube_data {
            // One model matrix buffer per cube, shared by the PBR material and the shadow pass
            let model_buffer = Self::create_model_buffer(device, position);
            let material_bind_group = Self::create_colored_material_bind_group(device, queue, pipeline_manager, color, &model_buffer)?;
            let shadow_bind_group = Self::create_object_shadow_bind_group(device, &terrain.object_shadow_layout, &terrain.shadow_uniform_buffer, &model_buffer);

            cubes.push(ColoredCube {
                position,
                color,
                vertex_buffer: vertex_buffer.clone(),
                index_buffer: index_buffer.clone(),
                index_count,
                material_bind_group,
                shadow_bind_group,
                _model_buffer: model_buffer,
            });
        }

        Ok(cubes)
    }

    /// Create a movable marker box with its own model buffer
    fn create_marker(
        device: &Arc<Device>,
        queue: &Queue,
        pipeline_manager: &PipelineManager,
        terrain: &crate::graphics::terrain::TerrainRenderer,
        color: [f32; 3],
    ) -> Result<PlayerMarker> {
        use wgpu::util::DeviceExt;

        let vertices = [
            Vertex { position: [-1.0, -1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [ 0.0,  0.0,  1.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 0.0,  0.0, -1.0], tangent: [-1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0, -1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [ 0.0,  1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0, -1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0,  1.0], normal: [ 0.0, -1.0,  0.0], tangent: [ 1.0,  0.0,  0.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0, -1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0, -1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0,  1.0,  1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [ 1.0, -1.0,  1.0], normal: [ 1.0,  0.0,  0.0], tangent: [ 0.0,  0.0, -1.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0, -1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [0.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0, -1.0,  1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [1.0, 0.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0,  1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex { position: [-1.0,  1.0, -1.0], normal: [-1.0,  0.0,  0.0], tangent: [ 0.0,  0.0,  1.0, 1.0], uv: [0.0, 1.0], uv2: [0.0, 0.0] },
        ];
        let indices: [u32; 36] = [
            0, 1, 2, 2, 3, 0, 4, 5, 6, 6, 7, 4, 8, 11, 10, 10, 9, 8,
            12, 13, 14, 14, 15, 12, 16, 17, 18, 18, 19, 16, 20, 21, 22, 22, 23, 20,
        ];
        let vertex_buffer = Arc::new(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Player Marker Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        let index_buffer = Arc::new(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Player Marker Index Buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        }));
        let model_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Player Marker Model Buffer"),
            contents: bytemuck::cast_slice(&glam::Mat4::IDENTITY.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let material_bind_group = Self::create_colored_material_bind_group(device, queue, pipeline_manager, color, &model_buffer)?;
        let shadow_bind_group = Self::create_object_shadow_bind_group(device, &terrain.object_shadow_layout, &terrain.shadow_uniform_buffer, &model_buffer);

        Ok(PlayerMarker {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            material_bind_group,
            shadow_bind_group,
            model_buffer,
        })
    }

    /// Move the player marker to `center` (world position of the marker center)
    pub fn set_player_marker(&mut self, center: glam::Vec3) {
        let Some(marker) = &self.player_marker else { return };
        // Box is 0.7 x 1.8 x 0.7 m (the character capsule is about 1.8 m tall)
        let model = glam::Mat4::from_translation(center) * glam::Mat4::from_scale(glam::Vec3::new(0.35, 0.9, 0.35));
        self.queue.write_buffer(&marker.model_buffer, 0, bytemuck::bytes_of(&model.to_cols_array_2d()));
    }

    /// Move and turn the car marker: `center` is the chassis center, `rotation` the car rotation
    pub fn set_vehicle_marker(&mut self, center: glam::Vec3, rotation: glam::Quat) {
        let Some(marker) = &self.vehicle_marker else { return };
        // Car box is 2.4 x 1.0 x 4.0 m, same size as the chassis collider
        let model = glam::Mat4::from_rotation_translation(rotation, center) * glam::Mat4::from_scale(glam::Vec3::new(1.2, 0.5, 2.0));
        self.queue.write_buffer(&marker.model_buffer, 0, bytemuck::bytes_of(&model.to_cols_array_2d()));
    }

    /// Create a model matrix uniform buffer for an object at `position`
    fn create_model_buffer(device: &Arc<Device>, position: glam::Vec3) -> Buffer {
        use wgpu::util::DeviceExt;
        let model = glam::Mat4::from_translation(position);
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Model Matrix Buffer"),
            contents: bytemuck::cast_slice(&model.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    /// Create a 1x1 solid-color sRGB texture and return its view (for test cube materials)
    fn create_solid_texture(device: &Arc<Device>, queue: &Queue, label: &str, rgba: [u8; 4]) -> TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Create a test material bind group (white)
    fn create_test_material_bind_group(device: &Arc<Device>, queue: &Queue, pipeline_manager: &PipelineManager, model_buffer: &Buffer) -> Result<BindGroup> {
        let albedo = Self::create_solid_texture(device, queue, "Test White Albedo", [255, 255, 255, 255]);
        Self::create_cube_material_bind_group(device, queue, pipeline_manager, &albedo, model_buffer, "Test Material Bind Group")
    }

    /// Create a colored material bind group
    fn create_colored_material_bind_group(device: &Arc<Device>, queue: &Queue, pipeline_manager: &PipelineManager, color: [f32; 3], model_buffer: &Buffer) -> Result<BindGroup> {
        let albedo = Self::create_solid_texture(
            device, queue, "Colored Albedo",
            [(color[0] * 255.0) as u8, (color[1] * 255.0) as u8, (color[2] * 255.0) as u8, 255],
        );
        Self::create_cube_material_bind_group(device, queue, pipeline_manager, &albedo, model_buffer, "Colored Material Bind Group")
    }

    /// Material bind group for a test cube: solid albedo, flat normal, matte non-metal, full AO, black emissive.
    /// The textures are Rgba8UnormSrgb, so the values are decoded to linear before sampling:
    /// normal (188, 188, 255) -> ~(0.5, 0.5, 1.0) = flat tangent-space normal
    /// metallic_roughness (0, 194, 0) -> metallic 0, roughness ~0.55
    fn create_cube_material_bind_group(device: &Arc<Device>, queue: &Queue, pipeline_manager: &PipelineManager, albedo: &TextureView, model_buffer: &Buffer, label: &str) -> Result<BindGroup> {
        let normal = Self::create_solid_texture(device, queue, "Flat Normal Texture", [188, 188, 255, 255]);
        let metallic_roughness = Self::create_solid_texture(device, queue, "Matte Non-Metal Texture", [0, 194, 0, 255]);
        let occlusion = Self::create_solid_texture(device, queue, "Occlusion Texture", [255, 255, 255, 255]);
        let emissive = Self::create_solid_texture(device, queue, "Black Emissive Texture", [0, 0, 0, 255]);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Cube Material Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline_manager.material_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(albedo) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&normal) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&metallic_roughness) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&occlusion) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&emissive) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: model_buffer.as_entire_binding() },
            ],
        });

        Ok(bind_group)
    }


    /// Begin a new frame
    pub fn begin_frame(&mut self) -> Result<Frame> {
        // Use device.poll() for synchronization instead of fences (removed in wgpu 23)
        self.device.poll(Maintain::Wait);

        // Get next surface texture
        let surface_texture = self.surface.get_current_texture()?;
        let view = surface_texture.texture.create_view(&TextureViewDescriptor::default());
        let depth_view = self.depth_texture.create_view(&TextureViewDescriptor::default());

        Ok(Frame {
            surface_texture,
            view,
            depth_view,
        })
    }

    /// Color attachment for a scene render pass. When MSAA is on, the last scene pass
    /// (the transparent pass) resolves the multisampled target into the HDR texture.
    fn scene_color_attachment(&self, load: LoadOp<Color>, resolve: bool) -> RenderPassColorAttachment<'_> {
        RenderPassColorAttachment {
            view: self.scene_attachment(),
            resolve_target: if resolve {
                self.hdr_msaa.as_ref().map(|_| &self.hdr_view)
            } else {
                None
            },
            ops: Operations {
                load,
                store: StoreOp::Store,
            },
        }
    }

    /// Render the scene
    pub fn render_scene(&mut self, frame: &Frame, time: &crate::engine::time::Time) -> Result<()> {
        // Update terrain
        if let Some(terrain) = &mut self.terrain {
            terrain.update(&self.camera, &self.queue);
            // Upload new or changed tile meshes to the GPU
            terrain.upload_tiles(&self.device);
        }

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Frame Encoder"),
        });

        // Update uniforms
        self.update_uniforms(time);
        self.water.update(&self.camera, time, &self.queue);

        // Render passes
        self.render_shadow_pass(&mut encoder)?;
        self.render_geometry_pass(&mut encoder, frame)?;
        // Render terrain
        if let Some(terrain) = &self.terrain {
            self.render_terrain(&mut encoder, frame, terrain)?;
        }
        self.render_lighting_pass(&mut encoder, frame)?;
        self.render_sky_pass(&mut encoder, frame)?;
        self.render_transparent_pass(&mut encoder, frame)?;
        self.render_post_process(&mut encoder, frame)?;

        // Submit
        self.queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    fn render_terrain(&self, encoder: &mut CommandEncoder, frame: &Frame, terrain: &crate::graphics::terrain::TerrainRenderer) -> Result<()> {
        let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Terrain Pass"),
            color_attachments: &[
                Some(self.scene_color_attachment(LoadOp::Load, false)),
            ],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &frame.depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        terrain.render(&mut render_pass, self.wireframe);

        Ok(())
    }

    /// End frame and present
    pub fn end_frame(&mut self, frame: Frame) -> Result<()> {
        frame.surface_texture.present();

        // Advance frame
        self.current_frame = (self.current_frame + 1) % self.frames_in_flight;
        Ok(())
    }

    fn update_uniforms(&mut self, time: &crate::engine::time::Time) {
        // Update camera
        let view = self.camera.view_matrix();
        let proj = self.camera.projection_matrix();
        let view_proj = proj * view;

        self.camera_uniform.view = view.to_cols_array_2d();
        self.camera_uniform.proj = proj.to_cols_array_2d();
        self.camera_uniform.view_proj = view_proj.to_cols_array_2d();
        self.camera_uniform.position = self.camera.position.into();
        self.queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&self.camera_uniform));

        // Update inverse view-proj for sky/atmosphere
        let inv_view_proj = view_proj.inverse();
        self.queue.write_buffer(&self.inv_view_proj_buffer, 0, bytemuck::bytes_of(&inv_view_proj.to_cols_array_2d()));

        // Update light
        self.light_uniform.direction = self.directional_light.direction.into();
        self.light_uniform.color = self.directional_light.base.color.into();
        self.light_uniform.intensity = self.directional_light.base.intensity;
        // Light view-proj for shadows would be computed here
        self.queue.write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&self.light_uniform));

        // Update global
        self.global_uniform.time = time.total_seconds();
        self.global_uniform.delta_time = time.delta_seconds();
        self.global_uniform.frame_index = time.frame as u32;
        self.queue.write_buffer(&self.global_buffer, 0, bytemuck::bytes_of(&self.global_uniform));
    }

    fn render_shadow_pass(&mut self, encoder: &mut CommandEncoder) -> Result<()> {
        // Single-cascade sun shadow: fit the box around the camera, then render
        // terrain and object depth from the light's point of view into the same map.
        if let Some(terrain) = &self.terrain {
            terrain.update_shadow(&self.queue, &self.camera, &self.directional_light);
            let pipeline = &self.object_shadow_pipeline;
            let test_cube_vertex_buffer = &self.test_cube_vertex_buffer;
            let test_cube_index_buffer = &self.test_cube_index_buffer;
            let test_cube_index_count = self.test_cube_index_count;
            let test_shadow_bind_group = &self.test_shadow_bind_group;
            let colored_cubes = &self.colored_cubes;
            let player_marker = &self.player_marker;
            let vehicle_marker = &self.vehicle_marker;
            terrain.render_shadow(encoder, |pass| {
                pass.set_pipeline(pipeline);

                // White test cube at the origin
                pass.set_bind_group(0, test_shadow_bind_group, &[]);
                pass.set_vertex_buffer(0, test_cube_vertex_buffer.slice(..));
                pass.set_index_buffer(test_cube_index_buffer.slice(..), IndexFormat::Uint32);
                pass.draw_indexed(0..test_cube_index_count, 0, 0..1);

                // Colored cubes
                for cube in colored_cubes {
                    pass.set_bind_group(0, &cube.shadow_bind_group, &[]);
                    pass.set_vertex_buffer(0, cube.vertex_buffer.slice(..));
                    pass.set_index_buffer(cube.index_buffer.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed(0..cube.index_count, 0, 0..1);
                }

                // Player and car markers
                for marker in [player_marker, vehicle_marker].into_iter().flatten() {
                    pass.set_bind_group(0, &marker.shadow_bind_group, &[]);
                    pass.set_vertex_buffer(0, marker.vertex_buffer.slice(..));
                    pass.set_index_buffer(marker.index_buffer.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed(0..marker.index_count, 0, 0..1);
                }
            });
        }
        Ok(())
    }

    fn render_geometry_pass(&mut self, encoder: &mut CommandEncoder, frame: &Frame) -> Result<()> {
        // Forward PBR pass (renders into the multisampled HDR scene target)
        let _ = frame;
        let color_attachment = self.scene_color_attachment(LoadOp::Clear(Color::BLACK), false);
        let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Geometry Pass"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &frame.depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        // Set wireframe mode if enabled
        if self.wireframe {
            render_pass.set_pipeline(&self.pipeline_manager.wireframe_pipeline);
        } else {
            render_pass.set_pipeline(&self.pipeline_manager.pbr_pipeline);
        }

        render_pass.set_bind_group(0, &self.camera_bind_group, &[]);
        render_pass.set_bind_group(1, &self.light_bind_group, &[]);
        render_pass.set_bind_group(2, &self.global_bind_group, &[]);
        render_pass.set_bind_group(4, &self.shadow_bind_group, &[]);

        // Draw test cube
        self.draw_test_cube(&mut render_pass)?;

        Ok(())
    }

    fn draw_test_cube(&self, render_pass: &mut RenderPass<'_>) -> Result<()> {
        // Draw test cube at origin
        render_pass.set_vertex_buffer(0, self.test_cube_vertex_buffer.slice(..));
        render_pass.set_index_buffer(self.test_cube_index_buffer.slice(..), IndexFormat::Uint32);
        render_pass.set_bind_group(3, &self.test_material_bind_group, &[]);
        render_pass.draw_indexed(0..self.test_cube_index_count, 0, 0..1);

        // Draw colored cubes
        for cube in &self.colored_cubes {
            render_pass.set_vertex_buffer(0, cube.vertex_buffer.slice(..));
            render_pass.set_index_buffer(cube.index_buffer.slice(..), IndexFormat::Uint32);
            render_pass.set_bind_group(3, &cube.material_bind_group, &[]);
            render_pass.draw_indexed(0..cube.index_count, 0, 0..1);
        }

        // Draw player and car markers
        for marker in [&self.player_marker, &self.vehicle_marker].into_iter().flatten() {
            render_pass.set_vertex_buffer(0, marker.vertex_buffer.slice(..));
            render_pass.set_index_buffer(marker.index_buffer.slice(..), IndexFormat::Uint32);
            render_pass.set_bind_group(3, &marker.material_bind_group, &[]);
            render_pass.draw_indexed(0..marker.index_count, 0, 0..1);
        }

        Ok(())
    }

    fn render_lighting_pass(&mut self, _encoder: &mut CommandEncoder, _frame: &Frame) -> Result<()> {
        // Deferred lighting pass
        Ok(())
    }

    fn render_sky_pass(&mut self, encoder: &mut CommandEncoder, frame: &Frame) -> Result<()> {
        // Sky/atmosphere rendering (full-screen triangle, depth test at far plane).
        let _ = frame;
        let color_attachment = self.scene_color_attachment(LoadOp::Load, false);
        let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Sky Pass"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &frame.depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        render_pass.set_pipeline(&self.pipeline_manager.sky_pipeline);
        render_pass.set_bind_group(0, &self.camera_bind_group, &[]);
        render_pass.set_bind_group(1, &self.light_bind_group, &[]);
        render_pass.set_bind_group(2, &self.global_bind_group, &[]);
        render_pass.draw(0..3, 0..1);

        Ok(())
    }

    fn render_transparent_pass(&mut self, encoder: &mut CommandEncoder, frame: &Frame) -> Result<()> {
        // Transparent objects (water, glass, particles). This is the last scene pass, so the
        // MSAA target resolves into the single-sample HDR texture here.
        let color_attachment = self.scene_color_attachment(LoadOp::Load, true);
        let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Transparent Pass"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &frame.depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        // Water plane: alpha blended, depth tested against the scene, no depth write
        self.water.render(&mut render_pass);

        Ok(())
    }

    fn render_post_process(&mut self, encoder: &mut CommandEncoder, frame: &Frame) -> Result<()> {
        // 1. FXAA: smooth edges of the HDR scene into the FXAA target
        Self::run_fullscreen_pass(encoder, "FXAA Pass", &self.fxaa_view, &self.pipeline_manager.fxaa_pipeline, &self.fxaa_bind_group);
        // 2. Bloom: extract bright pixels to half-res A, then blur A -> B (horizontal) and B -> A (vertical) twice
        Self::run_fullscreen_pass(encoder, "Bloom Extract Pass", &self.bloom_a_view, &self.pipeline_manager.bloom_extract_pipeline, &self.bloom_extract_bind_group);
        for _ in 0..2 {
            Self::run_fullscreen_pass(encoder, "Bloom Blur H Pass", &self.bloom_b_view, &self.pipeline_manager.bloom_blur_h_pipeline, &self.bloom_blur_h_bind_group);
            Self::run_fullscreen_pass(encoder, "Bloom Blur V Pass", &self.bloom_a_view, &self.pipeline_manager.bloom_blur_v_pipeline, &self.bloom_blur_v_bind_group);
        }
        // 3. Final pass: combine FXAA scene + bloom, tonemap, grade, vignette and grain to the swapchain
        let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Post Process Pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &frame.view,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        render_pass.set_pipeline(&self.pipeline_manager.post_pipeline);
        render_pass.set_bind_group(0, &self.global_bind_group, &[]);
        render_pass.set_bind_group(1, &self.post_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
        Ok(())
    }

    fn run_fullscreen_pass(
        encoder: &mut CommandEncoder,
        label: &str,
        target: &TextureView,
        pipeline: &RenderPipeline,
        bind_group: &BindGroup,
    ) {
        let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }

    /// Resize the renderer
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);

        // Recreate depth texture (keeps the MSAA sample count)
        let (depth_texture, depth_view) = Self::create_depth_texture(&self.device, &self.surface_config, "Depth Texture", self.msaa_samples);
        self.depth_texture = depth_texture;
        self.depth_view = depth_view;

        // Recreate HDR scene targets, FXAA/bloom targets and their bind groups
        let (hdr_texture, hdr_view, hdr_msaa) = Self::create_scene_target(&self.device, width, height, self.msaa_samples);
        self.hdr_texture = hdr_texture;
        self.hdr_view = hdr_view;
        self.hdr_msaa = hdr_msaa;
        let post_targets = Self::create_post_targets(&self.device, width, height);
        self.fxaa_texture = post_targets.fxaa_texture;
        self.fxaa_view = post_targets.fxaa_view;
        self.bloom_a_texture = post_targets.bloom_a_texture;
        self.bloom_a_view = post_targets.bloom_a_view;
        self.bloom_b_texture = post_targets.bloom_b_texture;
        self.bloom_b_view = post_targets.bloom_b_view;
        let effect_layout = &self.pipeline_manager.effect_bind_group_layout;
        self.fxaa_bind_group = Self::create_effect_bind_group(&self.device, effect_layout, &self.hdr_view, &self.post_linear_sampler);
        self.bloom_extract_bind_group = Self::create_effect_bind_group(&self.device, effect_layout, &self.hdr_view, &self.post_linear_sampler);
        self.bloom_blur_h_bind_group = Self::create_effect_bind_group(&self.device, effect_layout, &self.bloom_a_view, &self.post_linear_sampler);
        self.bloom_blur_v_bind_group = Self::create_effect_bind_group(&self.device, effect_layout, &self.bloom_b_view, &self.post_linear_sampler);
        self.post_bind_group = Self::create_post_bind_group(
            &self.device,
            &self.pipeline_manager,
            &self.fxaa_view,
            &self.bloom_a_view,
            &self.post_linear_sampler,
        );

        // Update camera aspect
        self.camera.set_aspect(width as f32 / height as f32);

        // Update global uniform resolution
        self.global_uniform.resolution = [width as f32, height as f32];
        self.queue.write_buffer(&self.global_buffer, 0, bytemuck::bytes_of(&self.global_uniform));

        debug!("Renderer resized to {}x{}", width, height);
    }

    /// Set wireframe mode
    pub fn set_wireframe(&mut self, wireframe: bool) {
        self.wireframe = wireframe;
    }

    /// Reload shaders
    pub fn reload_shaders(&mut self) -> Result<()> {
        self.pipeline_manager.reload(&self.device, self.surface_format)?;
        info!("Shaders reloaded");
        Ok(())
    }

    /// Get camera reference
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Get camera mut reference
    pub fn camera_mut(&mut self) -> &mut Camera {
        &mut self.camera
    }

    /// Get device reference
    pub fn device(&self) -> &Device {
        self.device.as_ref()
    }

    /// Get device as Arc
    pub fn device_arc(&self) -> Arc<Device> {
        self.device.clone()
    }

    /// Get queue reference
    pub fn queue(&self) -> &Queue {
        self.queue.as_ref()
    }

    /// Get queue as Arc
    pub fn queue_arc(&self) -> Arc<Queue> {
        self.queue.clone()
    }

    /// Get surface format
    pub fn surface_format(&self) -> TextureFormat {
        self.surface_format
    }

    /// Get window reference
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Get surface configuration
    pub fn surface_config(&self) -> &SurfaceConfiguration {
        &self.surface_config
    }
}

/// Post-processing render targets (FXAA output and half-res bloom ping-pong pair)
struct PostTargets {
    fxaa_texture: Texture,
    fxaa_view: TextureView,
    bloom_a_texture: Texture,
    bloom_a_view: TextureView,
    bloom_b_texture: Texture,
    bloom_b_view: TextureView,
}

/// Frame data for rendering
pub struct Frame {
    pub surface_texture: SurfaceTexture,
    pub view: TextureView,
    pub depth_view: TextureView,
}