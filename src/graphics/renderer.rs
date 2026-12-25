//! Main renderer implementation

use crate::assets::manager::{AlphaMode, AssetManager, MaterialData, ModelAsset};
use crate::engine::config::GraphicsConfig;
use crate::graphics::{
    camera::Camera,
    pipeline::{InstanceData, PipelineManager, Vertex},
    light::DirectionalLight,
    culling::{model_visibility, Aabb, ModelCullReason, ModelVisibility, DEFAULT_MODEL_DRAW_DISTANCE},
    terrain::MAX_TERRAIN_LODS,
};
use crate::world::map::{MapUpdate, WorldMap};
use wgpu::*;
use winit::window::Window;
use anyhow::Result;
use std::sync::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{info, debug};

/// Maximum frames in flight (double/triple buffering)
const MAX_FRAMES_IN_FLIGHT: u32 = 2;

/// Water level of the procedural fallback terrain. Real elevation uses the sea
/// level from its metadata instead.
pub const WATER_LEVEL: f32 = crate::graphics::terrain::PROCEDURAL_SEA_LEVEL;

/// Stable handle to a model batch in the renderer. Removing a batch does not move other handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelHandle(u64);

/// Per-frame render counts for culling, LOD and draw-cost measurement.
#[derive(Debug, Default, Clone, Copy)]
pub struct RenderStats {
    pub terrain_tiles_loaded: usize,
    pub terrain_tiles_drawn: usize,
    pub terrain_tiles_culled: usize,
    pub terrain_lods: [usize; MAX_TERRAIN_LODS],
    pub terrain_uploads: usize,
    pub terrain_draw_calls: usize,
    pub terrain_triangles_drawn: u64,
    pub terrain_shadow_draw_calls: usize,
    pub terrain_shadow_triangles: u64,
    pub model_batches: usize,
    pub model_batches_drawn: usize,
    pub model_batches_culled_frustum: usize,
    pub model_batches_culled_distance: usize,
    pub model_lods_drawn: [usize; 4],
    pub model_opaque_draw_calls: usize,
    pub model_blended_draw_calls: usize,
    pub model_shadow_draw_calls: usize,
    pub model_shadow_triangles: u64,
    pub model_instances_drawn: usize,
    pub model_triangles_drawn: u64,
    pub model_blended_triangles_drawn: u64,
    pub shadow_triangles: u64,
}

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
    // Single-sample opaque scene depth copy sampled by water shading
    scene_depth_texture: Texture,
    scene_depth_view: TextureView,
    water_depth_copy_pipeline: RenderPipeline,
    water_depth_copy_layout: BindGroupLayout,
    water_depth_copy_bind_group: BindGroup,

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

    // Default material resources shared by solid-color materials and missing glTF textures
    default_textures: DefaultTextures,
    material_sampler: Sampler,

    // Test scene objects
    test_cube_vertex_buffer: Buffer,
    test_cube_index_buffer: Buffer,
    test_cube_index_count: u32,
    test_cube_instance_buffer: Buffer,
    test_cube_position: glam::Vec3,
    test_cube_material: GpuMaterial,
    object_shadow_bind_group: BindGroup,

    // Colored cubes for test scene
    colored_cubes: Vec<ColoredCube>,
    // Orange box that marks the player position
    player_marker: Option<PlayerMarker>,
    // Blue box that marks the player's car
    vehicle_marker: Option<PlayerMarker>,
    // Floating ocean buoy markers (red body and white cap each)
    buoys: Vec<BuoyMarker>,

    // Loaded model batches (glTF models and streamed chunk meshes) drawn with the PBR and shadow pipelines
    models: HashMap<u64, ModelBatch>,
    next_model_id: u64,

    // Terrain
    terrain: Option<crate::graphics::terrain::TerrainRenderer>,

    // Water plane (drawn in the transparent pass)
    water: crate::graphics::water::WaterRenderer,
    // Camera depth below the water surface in meters (0 above water); drives the underwater post effect
    underwater_depth: f32,
    // Water column depth at the camera XZ in meters; scales underwater visibility
    water_column_depth: f32,
    // Unsmoothed camera depth below the surface for the water surface shader
    raw_underwater_depth: f32,

    // Debug
    pub wireframe: bool,
    pub show_bounds: bool,

    // Performance tracking
    pub frame_start: std::time::Instant,
    pub frame_times: Vec<f32>,
    stats: Mutex<RenderStats>,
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
    material: GpuMaterial,
    instance_buffer: Buffer,
}

/// Floating ocean buoy marker: a red body and a white cap that bob on the waves
/// at an absolute world XZ position.
struct BuoyMarker {
    abs_x: f32,
    abs_z: f32,
    water_level: f32,
    body: PlayerMarker,
    cap: PlayerMarker,
}

/// Movable box that marks the player position
#[derive(Debug)]
struct PlayerMarker {
    vertex_buffer: Arc<Buffer>,
    index_buffer: Arc<Buffer>,
    index_count: u32,
    material: GpuMaterial,
    instance_buffer: Buffer,
    /// Local transform currently stored in the instance buffer.
    transform: glam::Mat4,
}

/// One mesh of a loaded model, uploaded to the GPU. `material` indexes the batch material list.
#[derive(Debug)]
struct ModelMesh {
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    material: usize,
}

/// One mesh LOD level of a model batch.
#[derive(Debug)]
struct ModelLodLevel {
    meshes: Vec<ModelMesh>,
    materials: Vec<GpuMaterial>,
}

/// A batch of instances of one model: mesh buffers are uploaded once and drawn
/// with GPU instancing (one draw call per mesh for all instances in the batch).
/// A batch can hold several mesh LOD levels and is culled by frustum and distance.
#[derive(Debug)]
struct ModelBatch {
    lods: Vec<ModelLodLevel>,
    instance_buffer: Buffer,
    instance_count: u32,
    /// CPU copy of the instance transforms, so a floating-origin rebase can shift them.
    instances: Vec<glam::Mat4>,
    /// Combined local render-space bounds over all instances, used for culling.
    bounds: Aabb,
    /// Distance thresholds for switching to the next LOD level.
    lod_distances: Vec<f32>,
    /// Model batches farther than this from the camera are culled.
    draw_distance: f32,
}

/// A material bind group (group 3) with its pipeline state flags
#[derive(Debug)]
struct GpuMaterial {
    bind_group: BindGroup,
    alpha_mode: AlphaMode,
    double_sided: bool,
    _uniform_buffer: Buffer,
}

/// 1x1 default textures used when a material has no texture in a slot
#[derive(Debug)]
struct DefaultTextures {
    albedo: TextureView,
    normal: TextureView,
    metallic_roughness: TextureView,
    occlusion: TextureView,
    emissive: TextureView,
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
/// Layout matches the WGSL GlobalUniform (64 bytes, vec3 aligned to 16).
/// `underwater_depth` and `water_column_depth` are read by `post.frag.wgsl` and
/// `water.frag.wgsl`; other shaders use the first 48 bytes.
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
    /// Camera depth below the water surface in meters (0 above water).
    underwater_depth: f32,
    /// Water column depth at the camera XZ in meters (0 on dry land).
    water_column_depth: f32,
    /// Real (unsmoothed) camera depth below the surface; the water surface shader
    /// uses it to switch between its top and underside shading.
    raw_underwater_depth: f32,
    _pad_underwater: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<GlobalUniform>() == 64);

/// Per-material uniform (group 3, binding 6). Matches MaterialUniform in pbr.frag.wgsl.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialUniform {
    pub base_color_factor: [f32; 4],
    pub emissive_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub alpha_mode: u32,
    pub alpha_cutoff: f32,
    pub double_sided: u32,
    pub _padding: f32,
}

impl MaterialUniform {
    /// Build the GPU material uniform from glTF material data.
    pub fn from_material(material: &MaterialData) -> Self {
        Self {
            base_color_factor: material.albedo_factor,
            emissive_factor: [material.emissive_factor[0], material.emissive_factor[1], material.emissive_factor[2], 0.0],
            metallic_factor: material.metallic_factor,
            roughness_factor: material.roughness_factor,
            normal_scale: material.normal_scale,
            occlusion_strength: material.occlusion_strength,
            alpha_mode: match material.alpha_mode {
                AlphaMode::Opaque => 0,
                AlphaMode::Mask => 1,
                AlphaMode::Blend => 2,
            },
            alpha_cutoff: material.alpha_cutoff,
            double_sided: if material.double_sided { 1 } else { 0 },
            _padding: 0.0,
        }
    }

    /// Default glTF material: white base color, fully metallic, fully rough.
    pub fn default_gltf() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_factor: [0.0, 0.0, 0.0, 0.0],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            alpha_mode: 0,
            alpha_cutoff: 0.5,
            double_sided: 0,
            _padding: 0.0,
        }
    }

    /// Solid-color non-metal material used by the test cubes and markers.
    pub fn solid_color(color: [f32; 3], roughness: f32) -> Self {
        Self {
            base_color_factor: [color[0], color[1], color[2], 1.0],
            emissive_factor: [0.0, 0.0, 0.0, 0.0],
            metallic_factor: 0.0,
            roughness_factor: roughness,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            alpha_mode: 0,
            alpha_cutoff: 0.5,
            double_sided: 0,
            _padding: 0.0,
        }
    }
}


impl Renderer {
    /// Create a new renderer with the procedural terrain fallback.
    pub async fn new(window: Arc<Window>, config: &GraphicsConfig) -> Result<Self> {
        let terrain_config = crate::graphics::terrain::TerrainConfig::default();
        let heightmap = crate::graphics::terrain::HeightmapSampler::new(
            terrain_config.tile_size,
            terrain_config.height_scale,
        );
        Self::new_with_heightmap(window, config, heightmap).await
    }

    /// Create a new renderer with the given terrain heightmap sampler (real elevation
    /// or procedural fallback). The water plane uses `heightmap.sea_level()`.
    pub async fn new_with_heightmap(
        window: Arc<Window>,
        config: &GraphicsConfig,
        heightmap: crate::graphics::terrain::HeightmapSampler,
    ) -> Result<Self> {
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
        let (scene_depth_texture, scene_depth_view) = Self::create_scene_depth_texture(&device, size.width, size.height);

        // Create HDR scene target: MSAA target is resolved into the single-sample HDR texture
        let (hdr_texture, hdr_view, hdr_msaa) = Self::create_scene_target(&device, size.width, size.height, msaa_samples);

        // Create pipeline manager
        let pipeline_manager = PipelineManager::new(&device, surface_format, config)?;

        // Default material textures and sampler (shared by solid-color materials and missing glTF texture slots)
        let default_textures = Self::create_default_textures(&device, &queue);
        let material_sampler = Self::create_material_sampler(&device);

        // Create post-processing targets and bind groups (FXAA, bloom, tonemap)
        let post_linear_sampler = Self::create_post_sampler(&device);
        let post_targets = Self::create_post_targets(&device, size.width, size.height);
        let fxaa_bind_group = Self::create_effect_bind_group(&device, &pipeline_manager.effect_bind_group_layout, &hdr_view, &post_linear_sampler);
        let bloom_extract_bind_group = Self::create_effect_bind_group(&device, &pipeline_manager.effect_bind_group_layout, &hdr_view, &post_linear_sampler);
        let bloom_blur_h_bind_group = Self::create_effect_bind_group(&device, &pipeline_manager.effect_bind_group_layout, &post_targets.bloom_a_view, &post_linear_sampler);
        let bloom_blur_v_bind_group = Self::create_effect_bind_group(&device, &pipeline_manager.effect_bind_group_layout, &post_targets.bloom_b_view, &post_linear_sampler);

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
        // Created after the camera uniforms: the underwater post pass samples the
        // scene depth copy and uses the inverse view-projection and camera buffers.
        let post_bind_group = Self::create_post_bind_group(
            &device,
            &pipeline_manager,
            &post_targets.fxaa_view,
            &post_targets.bloom_a_view,
            &post_linear_sampler,
            &scene_depth_view,
            &inv_view_proj_buffer,
            &camera_buffer,
        );

        // Copy the opaque scene depth into a single-sample texture for water shading.
        let (water_depth_copy_pipeline, water_depth_copy_layout, water_depth_copy_bind_group) =
            Self::create_water_depth_copy(&device, msaa_samples, &depth_view);

        // Water: shares the camera, light, global and inverse view-projection buffers;
        // MSAA matches the HDR target
        let water = crate::graphics::water::WaterRenderer::new(
            &device,
            &queue,
            crate::graphics::pipeline::SCENE_FORMAT,
            msaa_samples,
            &camera_buffer,
            &light_buffer,
            &global_buffer,
            &inv_view_proj_buffer,
            &scene_depth_view,
            heightmap.sea_level(),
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
        let terrain = Some(crate::graphics::terrain::TerrainRenderer::new(&device, &queue, crate::graphics::pipeline::SCENE_FORMAT, terrain_config, config.msaa_samples, &camera_buffer, heightmap)?);
        let terrain_ref = terrain.as_ref().unwrap();

        // Create test cube (rests on the rendered terrain mesh on the sunlit hill, slightly downhill
        // from the yellow cube so it receives the yellow cube's cast shadow on its top face)
        let test_cube_position = glam::Vec3::new(22.6, terrain_ref.ground_height(22.6, 133.9) + 1.0, 133.9);
        let (test_cube_vertex_buffer, test_cube_index_buffer, test_cube_index_count, test_cube_material, test_cube_instance_buffer) =
            Self::create_test_cube(&device, &pipeline_manager, &default_textures, &material_sampler, test_cube_position)?;

        // Create colored cubes, each resting on the rendered terrain surface
        let colored_cubes = Self::create_colored_cubes(&device, &pipeline_manager, &default_textures, &material_sampler, terrain_ref)?;

        // Movable markers: orange for the player, blue for the player's car
        let player_marker = Some(Self::create_marker(&device, &pipeline_manager, &default_textures, &material_sampler, [1.0, 0.45, 0.05])?);
        let vehicle_marker = Some(Self::create_marker(&device, &pipeline_manager, &default_textures, &material_sampler, [0.1, 0.35, 0.9])?);

        // Objects write depth into the same sun shadow map as the terrain
        let object_shadow_pipeline = Self::create_object_shadow_pipeline(&device, &terrain_ref.object_shadow_layout);
        let object_shadow_bind_group = Self::create_object_shadow_bind_group(&device, &terrain_ref.object_shadow_layout, &terrain_ref.shadow_uniform_buffer);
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
            scene_depth_texture,
            scene_depth_view,
            water_depth_copy_pipeline,
            water_depth_copy_layout,
            water_depth_copy_bind_group,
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
            default_textures,
            material_sampler,
            test_cube_vertex_buffer,
            test_cube_index_buffer,
            test_cube_index_count,
            test_cube_instance_buffer,
            test_cube_position,
            test_cube_material,
            object_shadow_bind_group,
            colored_cubes,
            player_marker,
            vehicle_marker,
            buoys: Vec::new(),
            models: HashMap::new(),
            next_model_id: 1,
            terrain,
            water,
            underwater_depth: 0.0,
            water_column_depth: 0.0,
            raw_underwater_depth: 0.0,
            wireframe: false,
            show_bounds: false,
            frame_start: std::time::Instant::now(),
            frame_times: Vec::with_capacity(120),
            stats: Mutex::new(RenderStats::default()),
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

    /// Create the single-sample scene depth copy target sampled by water shading.
    fn create_scene_depth_texture(device: &Arc<Device>, width: u32, height: u32) -> (Texture, TextureView) {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Water Scene Depth Texture"),
            size: Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: crate::graphics::water::WATER_SCENE_DEPTH_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        (texture, view)
    }

    fn create_water_depth_copy_bind_group(device: &Device, layout: &BindGroupLayout, depth_view: &TextureView) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Water Depth Copy Bind Group"),
            layout,
            entries: &[BindGroupEntry { binding: 0, resource: BindingResource::TextureView(depth_view) }],
        })
    }

    /// Create the full-screen pass that copies opaque scene depth into a
    /// single-sample R32Float texture for water shading.
    fn create_water_depth_copy(
        device: &Device,
        sample_count: u32,
        depth_view: &TextureView,
    ) -> (RenderPipeline, BindGroupLayout, BindGroup) {
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Water Depth Copy Layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: sample_count > 1,
                },
                count: None,
            }],
        });
        let bind_group = Self::create_water_depth_copy_bind_group(device, &layout, depth_view);
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Water Depth Copy Shader"),
            source: ShaderSource::Wgsl(crate::graphics::water::scene_depth_copy_shader(sample_count).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Water Depth Copy Pipeline Layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Water Depth Copy Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format: crate::graphics::water::WATER_SCENE_DEPTH_FORMAT,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        (pipeline, layout, bind_group)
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
        scene_depth_view: &TextureView,
        inverse_view_proj_buffer: &Buffer,
        camera_buffer: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Post Bind Group"),
            layout: &pipeline_manager.post_bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(scene_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(bloom_view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(linear_sampler) },
                BindGroupEntry { binding: 3, resource: BindingResource::TextureView(scene_depth_view) },
                BindGroupEntry { binding: 4, resource: inverse_view_proj_buffer.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: camera_buffer.as_entire_binding() },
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
            underwater_depth: 0.0,
            water_column_depth: 0.0,
            raw_underwater_depth: 0.0,
            _pad_underwater: [0.0, 0.0],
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

    /// Bind group for object shadow draws: the shared sun shadow matrix (group 0).
    /// Object transforms come from per-instance vertex buffers.
    fn create_object_shadow_bind_group(
        device: &Arc<Device>,
        layout: &BindGroupLayout,
        shadow_buffer: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Object Shadow Bind Group"),
            layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: shadow_buffer.as_entire_binding() },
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
                buffers: &[Vertex::desc(), InstanceData::desc()],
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

    /// Create test cube vertex/index buffers, material and one-instance buffer
    fn create_test_cube(device: &Arc<Device>, pipeline_manager: &PipelineManager, defaults: &DefaultTextures, sampler: &Sampler, position: glam::Vec3) -> Result<(Buffer, Buffer, u32, GpuMaterial, Buffer)> {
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

        // White non-metal material; the cube transform lives in a one-instance vertex buffer
        let material = Self::create_solid_material(device, pipeline_manager, defaults, sampler, [1.0, 1.0, 1.0], 0.55, "Test Cube Material")?;
        let instance_buffer = Self::create_instance_buffer(device, &[glam::Mat4::from_translation(position)], "Test Cube Instance Buffer");

        Ok((vertex_buffer, index_buffer, indices.len() as u32, material, instance_buffer))
    }

    /// Create colored cubes for test scene
    fn create_colored_cubes(device: &Arc<Device>, pipeline_manager: &PipelineManager, defaults: &DefaultTextures, sampler: &Sampler, terrain: &crate::graphics::terrain::TerrainRenderer) -> Result<Vec<ColoredCube>> {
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
            let material = Self::create_solid_material(device, pipeline_manager, defaults, sampler, color, 0.55, "Colored Cube Material")?;
            let instance_buffer = Self::create_instance_buffer(device, &[glam::Mat4::from_translation(position)], "Colored Cube Instance Buffer");

            cubes.push(ColoredCube {
                position,
                color,
                vertex_buffer: vertex_buffer.clone(),
                index_buffer: index_buffer.clone(),
                index_count,
                material,
                instance_buffer,
            });
        }

        Ok(cubes)
    }

    /// Create a movable marker box with its own instance buffer
    fn create_marker(
        device: &Arc<Device>,
        pipeline_manager: &PipelineManager,
        defaults: &DefaultTextures,
        sampler: &Sampler,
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
        let instance_buffer = Self::create_instance_buffer(device, &[glam::Mat4::IDENTITY], "Player Marker Instance Buffer");
        let material = Self::create_solid_material(device, pipeline_manager, defaults, sampler, color, 0.55, "Marker Material")?;

        Ok(PlayerMarker {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            material,
            instance_buffer,
            transform: glam::Mat4::IDENTITY,
        })
    }

    /// Move the player marker to `center` (local position of the marker center)
    pub fn set_player_marker(&mut self, center: glam::Vec3) {
        let Some(marker) = &mut self.player_marker else { return };
        // Box is 0.7 x 1.8 x 0.7 m (the character capsule is about 1.8 m tall)
        let model = glam::Mat4::from_translation(center) * glam::Mat4::from_scale(glam::Vec3::new(0.35, 0.9, 0.35));
        marker.transform = model;
        let instance = InstanceData::from_matrix(model);
        self.queue.write_buffer(&marker.instance_buffer, 0, bytemuck::bytes_of(&instance));
    }

    /// Move and turn the car marker: `center` is the local chassis center, `rotation` the car rotation
    pub fn set_vehicle_marker(&mut self, center: glam::Vec3, rotation: glam::Quat) {
        let Some(marker) = &mut self.vehicle_marker else { return };
        // Car box is 2.4 x 1.0 x 4.0 m, same size as the chassis collider
        let model = glam::Mat4::from_rotation_translation(rotation, center) * glam::Mat4::from_scale(glam::Vec3::new(1.2, 0.5, 2.0));
        marker.transform = model;
        let instance = InstanceData::from_matrix(model);
        self.queue.write_buffer(&marker.instance_buffer, 0, bytemuck::bytes_of(&instance));
    }

    /// Place floating ocean buoy markers: each `(abs_x, abs_z, water_level)` gets a
    /// red body and a white cap that bob on the drawn waves. Replaces earlier markers.
    pub fn set_buoys(&mut self, buoys: &[(f32, f32, f32)]) -> Result<()> {
        self.buoys.clear();
        for &(abs_x, abs_z, water_level) in buoys {
            let body = Self::create_marker(
                &self.device,
                &self.pipeline_manager,
                &self.default_textures,
                &self.material_sampler,
                [0.95, 0.12, 0.08],
            )?;
            let cap = Self::create_marker(
                &self.device,
                &self.pipeline_manager,
                &self.default_textures,
                &self.material_sampler,
                [0.95, 0.95, 0.90],
            )?;
            self.buoys.push(BuoyMarker { abs_x, abs_z, water_level, body, cap });
        }
        Ok(())
    }

    /// Move the buoy markers to the wave surface at their absolute XZ positions.
    /// Buoys stay at absolute coordinates, so a floating-origin rebase needs no shift.
    fn update_buoys(&mut self, time_seconds: f32, world_origin: glam::Vec3) {
        for buoy in &mut self.buoys {
            let wave = crate::graphics::water::wave_height_at(buoy.abs_x, buoy.abs_z, time_seconds);
            let surface = buoy.water_level + wave;
            let local_x = buoy.abs_x - world_origin.x;
            let local_z = buoy.abs_z - world_origin.z;
            // Red body: 1.6 m wide, 2.8 m tall, from 0.35 m below to 2.45 m above the surface.
            let body_model = glam::Mat4::from_translation(glam::Vec3::new(local_x, surface + 1.05, local_z))
                * glam::Mat4::from_scale(glam::Vec3::new(0.8, 1.4, 0.8));
            // White cap on top.
            let cap_model = glam::Mat4::from_translation(glam::Vec3::new(local_x, surface + 2.85, local_z))
                * glam::Mat4::from_scale(glam::Vec3::new(0.5, 0.45, 0.5));
            for (marker, model) in [(&mut buoy.body, body_model), (&mut buoy.cap, cap_model)] {
                marker.transform = model;
                let instance = InstanceData::from_matrix(model);
                self.queue.write_buffer(&marker.instance_buffer, 0, bytemuck::bytes_of(&instance));
            }
        }
    }

    /// Shift all rendered local positions by `-shift` after a floating-origin rebase.
    /// `shift` is the origin change (new origin minus old origin): camera, test cubes,
    /// markers and every model instance move into the new local frame. Terrain tiles
    /// apply the origin in their vertex shader, and the water plane is always local.
    pub fn rebase_origin(&mut self, shift: glam::Vec3) {
        if shift == glam::Vec3::ZERO {
            return;
        }
        let translate = glam::Mat4::from_translation(-shift);
        self.camera.position -= shift;

        self.test_cube_position -= shift;
        let instance = InstanceData::from_matrix(glam::Mat4::from_translation(self.test_cube_position));
        self.queue.write_buffer(&self.test_cube_instance_buffer, 0, bytemuck::bytes_of(&instance));

        for cube in &mut self.colored_cubes {
            cube.position -= shift;
            let instance = InstanceData::from_matrix(glam::Mat4::from_translation(cube.position));
            self.queue.write_buffer(&cube.instance_buffer, 0, bytemuck::bytes_of(&instance));
        }

        for marker in [&mut self.player_marker, &mut self.vehicle_marker].into_iter().flatten() {
            marker.transform = translate * marker.transform;
            let instance = InstanceData::from_matrix(marker.transform);
            self.queue.write_buffer(&marker.instance_buffer, 0, bytemuck::bytes_of(&instance));
        }

        let translation = translate.w_axis.truncate();
        for batch in self.models.values_mut() {
            for transform in &mut batch.instances {
                *transform = translate * *transform;
            }
            let data: Vec<InstanceData> = batch.instances.iter().map(|&m| InstanceData::from_matrix(m)).collect();
            self.queue.write_buffer(&batch.instance_buffer, 0, bytemuck::cast_slice(&data));
            batch.bounds = batch.bounds.translated(translation);
        }
    }

    /// Surface height of the rendered terrain mesh at (x, z)
    pub fn ground_height(&self, x: f32, z: f32) -> f32 {
        self.terrain.as_ref().map(|t| t.ground_height(x, z)).unwrap_or(0.0)
    }

    /// Copy loaded chunk data from a map update into terrain and water rendering.
    /// Terrain tiles rebuild from the changed chunks and water uses their water levels.
    pub fn apply_map_update(&mut self, update: &MapUpdate, map: &WorldMap) {
        if let Some(terrain) = self.terrain.as_mut() {
            terrain.apply_map_update(update, map);
        }
        self.water.apply_map_update(update, map);
    }

    /// Loaded chunks currently used by terrain and water rendering.
    pub fn chunk_render_counts(&self) -> (usize, usize) {
        (
            self.terrain.as_ref().map(|t| t.loaded_chunk_count()).unwrap_or(0),
            self.water.chunk_count(),
        )
    }

    /// Upload a loaded model and draw it with the PBR and sun shadow pipelines.
    /// `transform` places the model in the world. Returns a handle for later removal.
    pub fn add_model(&mut self, model: &ModelAsset, asset_manager: &AssetManager, transform: glam::Mat4) -> Result<ModelHandle> {
        self.add_model_instanced(model, asset_manager, std::slice::from_ref(&transform))
    }

    /// Upload a loaded model once and draw one GPU-instanced copy per transform.
    /// Mesh buffers are shared by all instances; each mesh is drawn with one instanced draw call.
    pub fn add_model_instanced(
        &mut self,
        model: &ModelAsset,
        asset_manager: &AssetManager,
        transforms: &[glam::Mat4],
    ) -> Result<ModelHandle> {
        self.add_model_instanced_lod(
            &[model],
            &[],
            DEFAULT_MODEL_DRAW_DISTANCE,
            asset_manager,
            transforms,
        )
    }

    /// Upload a model with one or more mesh LOD levels. Level 0 is the full mesh;
    /// `lod_distances[i]` is the distance where the batch switches to level `i + 1`.
    /// Batches are frustum- and distance-culled using their combined instance bounds.
    pub fn add_model_instanced_lod(
        &mut self,
        lods: &[&ModelAsset],
        lod_distances: &[f32],
        draw_distance: f32,
        asset_manager: &AssetManager,
        transforms: &[glam::Mat4],
    ) -> Result<ModelHandle> {
        if lods.is_empty() {
            return Err(anyhow::anyhow!("Model has no LOD levels"));
        }
        if transforms.is_empty() {
            return Err(anyhow::anyhow!("Model has no instances"));
        }

        let mut levels = Vec::new();
        let mut local_bounds: Option<Aabb> = None;
        for model in lods {
            let level = self.upload_model_lod(model, asset_manager)?;
            if level.meshes.is_empty() {
                continue;
            }
            let model_bounds = Aabb::from_points(
                model
                    .meshes
                    .iter()
                    .filter(|mesh| !mesh.vertices.is_empty() && !mesh.indices.is_empty())
                    .flat_map(|mesh| [mesh.bounds.0, mesh.bounds.1]),
            );
            local_bounds = Some(match local_bounds {
                Some(bounds) => bounds.union(&model_bounds),
                None => model_bounds,
            });
            levels.push(level);
        }
        if levels.is_empty() {
            return Err(anyhow::anyhow!("Model has no drawable meshes"));
        }

        let local_bounds = local_bounds.unwrap_or_else(|| Aabb::new(glam::Vec3::ZERO, glam::Vec3::ZERO));
        let bounds = Self::bounds_for_instances(&local_bounds, transforms);
        let instance_buffer = Self::create_instance_buffer(&self.device, transforms, "Model Instance Buffer");

        let id = self.next_model_id;
        self.next_model_id += 1;
        let handle = ModelHandle(id);
        self.models.insert(id, ModelBatch {
            lods: levels,
            instance_buffer,
            instance_count: transforms.len() as u32,
            instances: transforms.to_vec(),
            bounds,
            lod_distances: lod_distances.to_vec(),
            draw_distance: draw_distance.max(0.0),
        });
        Ok(handle)
    }

    fn bounds_for_instances(local_bounds: &Aabb, instances: &[glam::Mat4]) -> Aabb {
        let mut bounds = Aabb::new(glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
        for transform in instances {
            bounds = bounds.union(&local_bounds.transformed(transform));
        }
        bounds
    }

    /// Upload one LOD level's materials and mesh buffers.
    fn upload_model_lod(&self, model: &ModelAsset, asset_manager: &AssetManager) -> Result<ModelLodLevel> {
        use wgpu::util::DeviceExt;
        let mut materials = Vec::with_capacity(model.materials.len() + 1);
        for material in &model.materials {
            materials.push(self.create_gltf_material(material, asset_manager)?);
        }
        let fallback_material = materials.len();
        materials.push(self.create_default_material()?);

        let mut meshes = Vec::with_capacity(model.meshes.len());
        for mesh in &model.meshes {
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let vertex_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Model Vertex Buffer"),
                contents: bytemuck::cast_slice(&mesh.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Model Index Buffer"),
                contents: bytemuck::cast_slice(&mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            let material = mesh
                .material_index
                .filter(|&index| index < model.materials.len())
                .unwrap_or(fallback_material);
            meshes.push(ModelMesh {
                vertex_buffer,
                index_buffer,
                index_count: mesh.indices.len() as u32,
                material,
            });
        }
        Ok(ModelLodLevel { meshes, materials })
    }

    /// Remove a model batch and release its vertex buffers, instance buffer and material bind groups.
    pub fn remove_model(&mut self, handle: ModelHandle) -> bool {
        self.models.remove(&handle.0).is_some()
    }

    /// Number of model batches currently loaded in the renderer.
    pub fn model_count(&self) -> usize {
        self.models.len()
    }

    /// Render statistics from the last `render_scene` call.
    pub fn frame_stats(&self) -> RenderStats {
        *self.stats.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn with_stats(&self, update: impl FnOnce(&mut RenderStats)) {
        let mut stats = self.stats.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        update(&mut stats);
    }

    /// Create a per-instance vertex buffer holding one model matrix per instance.
    fn create_instance_buffer(device: &Arc<Device>, transforms: &[glam::Mat4], label: &str) -> Buffer {
        use wgpu::util::DeviceExt;
        let instances: Vec<InstanceData> = transforms.iter().map(|&m| InstanceData::from_matrix(m)).collect();
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        })
    }

    /// Create a 1x1 texture with the given format and return its view.
    fn create_solid_texture(device: &Arc<Device>, queue: &Queue, label: &str, rgba: [u8; 4], format: TextureFormat) -> TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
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

    /// Default 1x1 textures for material slots without a texture.
    /// Albedo is sRGB; normal, metallic-roughness, occlusion and emissive are linear data.
    fn create_default_textures(device: &Arc<Device>, queue: &Queue) -> DefaultTextures {
        DefaultTextures {
            albedo: Self::create_solid_texture(device, queue, "Default Albedo", [255, 255, 255, 255], TextureFormat::Rgba8UnormSrgb),
            normal: Self::create_solid_texture(device, queue, "Default Normal", [128, 128, 255, 255], TextureFormat::Rgba8Unorm),
            metallic_roughness: Self::create_solid_texture(device, queue, "Default Metallic-Roughness", [255, 255, 255, 255], TextureFormat::Rgba8Unorm),
            occlusion: Self::create_solid_texture(device, queue, "Default Occlusion", [255, 255, 255, 255], TextureFormat::Rgba8Unorm),
            emissive: Self::create_solid_texture(device, queue, "Default Emissive", [255, 255, 255, 255], TextureFormat::Rgba8Unorm),
        }
    }

    /// Shared sampler for material textures: repeat, trilinear filtering with mipmaps.
    fn create_material_sampler(device: &Arc<Device>) -> Sampler {
        device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Material Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        })
    }

    /// Build a material bind group from a uniform and five texture views.
    fn create_material_bind_group(
        device: &Arc<Device>,
        pipeline_manager: &PipelineManager,
        sampler: &Sampler,
        uniform: &MaterialUniform,
        textures: [&TextureView; 5],
        alpha_mode: AlphaMode,
        double_sided: bool,
        label: &str,
    ) -> Result<GpuMaterial> {
        use wgpu::util::DeviceExt;
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Material Uniform Buffer"),
            contents: bytemuck::bytes_of(uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline_manager.material_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(textures[0]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(textures[1]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(textures[2]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(textures[3]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(textures[4]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: uniform_buffer.as_entire_binding() },
            ],
        });
        Ok(GpuMaterial { bind_group, alpha_mode, double_sided, _uniform_buffer: uniform_buffer })
    }

    /// Solid-color material that uses the default textures and material factors.
    fn create_solid_material(
        device: &Arc<Device>,
        pipeline_manager: &PipelineManager,
        defaults: &DefaultTextures,
        sampler: &Sampler,
        color: [f32; 3],
        roughness: f32,
        label: &str,
    ) -> Result<GpuMaterial> {
        let uniform = MaterialUniform::solid_color(color, roughness);
        let textures = [&defaults.albedo, &defaults.normal, &defaults.metallic_roughness, &defaults.occlusion, &defaults.emissive];
        Self::create_material_bind_group(device, pipeline_manager, sampler, &uniform, textures, AlphaMode::Opaque, false, label)
    }

    /// Fallback material for glTF primitives without a material.
    fn create_default_material(&self) -> Result<GpuMaterial> {
        let uniform = MaterialUniform::default_gltf();
        let textures = [
            &self.default_textures.albedo,
            &self.default_textures.normal,
            &self.default_textures.metallic_roughness,
            &self.default_textures.occlusion,
            &self.default_textures.emissive,
        ];
        Self::create_material_bind_group(
            &self.device,
            &self.pipeline_manager,
            &self.material_sampler,
            &uniform,
            textures,
            AlphaMode::Opaque,
            false,
            "Default glTF Material",
        )
    }

    /// Material bind group for a glTF material: its own textures and factors.
    fn create_gltf_material(&self, material: &MaterialData, asset_manager: &AssetManager) -> Result<GpuMaterial> {
        let albedo = material.albedo_texture.and_then(|h| asset_manager.get(h)).map(|t| &t.view).unwrap_or(&self.default_textures.albedo);
        let normal = material.normal_texture.and_then(|h| asset_manager.get(h)).map(|t| &t.view).unwrap_or(&self.default_textures.normal);
        let metallic_roughness = material.metallic_roughness_texture.and_then(|h| asset_manager.get(h)).map(|t| &t.view).unwrap_or(&self.default_textures.metallic_roughness);
        let occlusion = material.occlusion_texture.and_then(|h| asset_manager.get(h)).map(|t| &t.view).unwrap_or(&self.default_textures.occlusion);
        let emissive = material.emissive_texture.and_then(|h| asset_manager.get(h)).map(|t| &t.view).unwrap_or(&self.default_textures.emissive);
        let uniform = MaterialUniform::from_material(material);
        Self::create_material_bind_group(
            &self.device,
            &self.pipeline_manager,
            &self.material_sampler,
            &uniform,
            [albedo, normal, metallic_roughness, occlusion, emissive],
            material.alpha_mode,
            material.double_sided,
            &format!("glTF Material: {}", material.name),
        )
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

    /// Render the scene. `world_origin` is the absolute position of local (0, 0, 0)
    /// (the floating-origin offset), used for terrain tile streaming and water phases.
    pub fn render_scene(&mut self, frame: &Frame, time: &crate::engine::time::Time, world_origin: glam::Vec3) -> Result<()> {
        // Reset per-frame stats and record loaded model batch count.
        let mut frame_stats = RenderStats::default();
        frame_stats.model_batches = self.models.len();
        *self.stats.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = frame_stats;

        // Update terrain
        if let Some(terrain) = &mut self.terrain {
            terrain.update(&self.camera, &self.queue, world_origin);
            // Upload new or changed tile meshes to the GPU
            terrain.upload_tiles(&self.device);
            let terrain_stats = terrain.stats();
            self.with_stats(|stats| {
                stats.terrain_tiles_loaded = terrain_stats.loaded_tiles;
                stats.terrain_lods = terrain_stats.lod_counts;
                stats.terrain_uploads = terrain_stats.uploads;
            });
        }

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Frame Encoder"),
        });

        // Buoy markers bob on the drawn waves; then update uniforms and water.
        self.update_buoys(time.total_seconds(), world_origin);
        self.update_uniforms(time);
        self.water.update(&self.device, &self.camera, time, &self.queue, world_origin);

        // Render passes
        self.render_shadow_pass(&mut encoder)?;
        self.render_geometry_pass(&mut encoder, frame)?;
        // Render terrain
        if let Some(terrain) = &self.terrain {
            self.render_terrain(&mut encoder, frame, terrain)?;
        }
        self.render_lighting_pass(&mut encoder, frame)?;
        self.render_sky_pass(&mut encoder, frame)?;
        self.render_water_depth_copy(&mut encoder)?;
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

        let stats = terrain.render(&mut render_pass, self.wireframe);
        self.with_stats(|frame_stats| {
            frame_stats.terrain_tiles_drawn = stats.tiles_drawn;
            frame_stats.terrain_tiles_culled = stats.tiles_culled;
            frame_stats.terrain_draw_calls = stats.draw_calls;
            frame_stats.terrain_triangles_drawn = stats.triangles_drawn;
        });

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
        self.global_uniform.underwater_depth = self.underwater_depth;
        self.global_uniform.water_column_depth = self.water_column_depth;
        self.global_uniform.raw_underwater_depth = self.raw_underwater_depth;
        self.queue.write_buffer(&self.global_buffer, 0, bytemuck::bytes_of(&self.global_uniform));
    }

    fn render_shadow_pass(&mut self, encoder: &mut CommandEncoder) -> Result<()> {
        // Single sun shadow map: fit the box around the camera, then render
        // terrain and object depth from the light's point of view into the same map.
        if self.terrain.is_none() {
            return Ok(());
        }
        if let Some(terrain) = &mut self.terrain {
            terrain.update_shadow(&self.queue, &self.camera, &self.directional_light);
        }
        let Some(terrain) = &self.terrain else {
            return Ok(());
        };
        let planes = self.camera.frustum_planes();
        let camera_pos = self.camera.position;
        let stats_cell = &self.stats;
        let models = &self.models;
        let pipeline = &self.object_shadow_pipeline;
        let object_shadow_bind_group = &self.object_shadow_bind_group;
        let test_cube_vertex_buffer = &self.test_cube_vertex_buffer;
        let test_cube_index_buffer = &self.test_cube_index_buffer;
        let test_cube_instance_buffer = &self.test_cube_instance_buffer;
        let test_cube_index_count = self.test_cube_index_count;
        let colored_cubes = &self.colored_cubes;
        let player_marker = &self.player_marker;
        let vehicle_marker = &self.vehicle_marker;
        let buoys = &self.buoys;
        let terrain_stats = terrain.render_shadow(encoder, |pass| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, object_shadow_bind_group, &[]);

            // White test cube
            pass.set_vertex_buffer(0, test_cube_vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, test_cube_instance_buffer.slice(..));
            pass.set_index_buffer(test_cube_index_buffer.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..test_cube_index_count, 0, 0..1);

            // Colored cubes
            for cube in colored_cubes {
                pass.set_vertex_buffer(0, cube.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, cube.instance_buffer.slice(..));
                pass.set_index_buffer(cube.index_buffer.slice(..), IndexFormat::Uint32);
                pass.draw_indexed(0..cube.index_count, 0, 0..1);
            }

            // Player and car markers, and ocean buoys
            for marker in [player_marker, vehicle_marker].into_iter().flatten() {
                pass.set_vertex_buffer(0, marker.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, marker.instance_buffer.slice(..));
                pass.set_index_buffer(marker.index_buffer.slice(..), IndexFormat::Uint32);
                pass.draw_indexed(0..marker.index_count, 0, 0..1);
            }
            for buoy in buoys {
                for marker in [&buoy.body, &buoy.cap] {
                    pass.set_vertex_buffer(0, marker.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, marker.instance_buffer.slice(..));
                    pass.set_index_buffer(marker.index_buffer.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed(0..marker.index_count, 0, 0..1);
                }
            }

            // Visible model batches at their selected LOD (one instanced draw per mesh)
            let mut stats = stats_cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            for model in models.values() {
                let ModelVisibility::Visible { lod, .. } = model_visibility(
                    &model.bounds,
                    &planes,
                    camera_pos,
                    model.draw_distance,
                    &model.lod_distances,
                ) else {
                    continue;
                };
                let lod = lod.min(model.lods.len().saturating_sub(1));
                let Some(level) = model.lods.get(lod) else { continue; };
                for mesh in &level.meshes {
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, model.instance_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..model.instance_count);
                    let triangles = (mesh.index_count as u64 / 3) * model.instance_count as u64;
                    stats.model_shadow_draw_calls += 1;
                    stats.model_shadow_triangles += triangles;
                    stats.shadow_triangles += triangles;
                }
            }
        });
        self.with_stats(|stats| {
            stats.terrain_shadow_draw_calls = terrain_stats.draw_calls;
            stats.terrain_shadow_triangles = terrain_stats.triangles_drawn;
            stats.shadow_triangles += terrain_stats.triangles_drawn;
        });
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

        render_pass.set_bind_group(0, &self.camera_bind_group, &[]);
        render_pass.set_bind_group(1, &self.light_bind_group, &[]);
        render_pass.set_bind_group(2, &self.global_bind_group, &[]);
        render_pass.set_bind_group(4, &self.shadow_bind_group, &[]);

        // Draw cubes, markers and loaded glTF models
        self.draw_objects(&mut render_pass)?;

        Ok(())
    }

    fn draw_objects(&self, render_pass: &mut RenderPass<'_>) -> Result<()> {
        let wireframe = self.wireframe;

        // Test cube
        self.draw_mesh(
            render_pass,
            &self.test_cube_vertex_buffer,
            &self.test_cube_instance_buffer,
            &self.test_cube_index_buffer,
            self.test_cube_index_count,
            1,
            &self.test_cube_material,
            wireframe,
        );

        // Colored cubes
        for cube in &self.colored_cubes {
            self.draw_mesh(
                render_pass,
                &cube.vertex_buffer,
                &cube.instance_buffer,
                &cube.index_buffer,
                cube.index_count,
                1,
                &cube.material,
                wireframe,
            );
        }

        // Player and car markers
        for marker in [&self.player_marker, &self.vehicle_marker].into_iter().flatten() {
            self.draw_mesh(
                render_pass,
                &marker.vertex_buffer,
                &marker.instance_buffer,
                &marker.index_buffer,
                marker.index_count,
                1,
                &marker.material,
                wireframe,
            );
        }

        // Ocean buoy markers
        for buoy in &self.buoys {
            for marker in [&buoy.body, &buoy.cap] {
                self.draw_mesh(
                    render_pass,
                    &marker.vertex_buffer,
                    &marker.instance_buffer,
                    &marker.index_buffer,
                    marker.index_count,
                    1,
                    &marker.material,
                    wireframe,
                );
            }
        }

        // Loaded model batches: cull, choose a LOD, then draw opaque and alpha-mask
        // materials. Alpha-blended materials draw in the transparent pass.
        let planes = self.camera.frustum_planes();
        let camera_pos = self.camera.position;
        let mut stats = self.stats.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        for model in self.models.values() {
            let lod = match model_visibility(
                &model.bounds,
                &planes,
                camera_pos,
                model.draw_distance,
                &model.lod_distances,
            ) {
                ModelVisibility::Culled(ModelCullReason::Frustum) => {
                    stats.model_batches_culled_frustum += 1;
                    continue;
                }
                ModelVisibility::Culled(ModelCullReason::Distance) => {
                    stats.model_batches_culled_distance += 1;
                    continue;
                }
                ModelVisibility::Visible { lod, .. } => lod,
            };
            let lod = lod.min(model.lods.len().saturating_sub(1));
            let Some(level) = model.lods.get(lod) else { continue; };
            let mut drew = false;
            let mut triangles = 0u64;
            for mesh in &level.meshes {
                let material = &level.materials[mesh.material];
                if material.alpha_mode == AlphaMode::Blend {
                    continue;
                }
                self.draw_mesh(
                    render_pass,
                    &mesh.vertex_buffer,
                    &model.instance_buffer,
                    &mesh.index_buffer,
                    mesh.index_count,
                    model.instance_count,
                    material,
                    wireframe,
                );
                stats.model_opaque_draw_calls += 1;
                triangles += (mesh.index_count as u64 / 3) * model.instance_count as u64;
                drew = true;
            }
            if drew {
                stats.model_batches_drawn += 1;
                stats.model_lods_drawn[lod.min(3)] += 1;
                stats.model_instances_drawn += model.instance_count as usize;
                stats.model_triangles_drawn += triangles;
            }
        }

        Ok(())
    }

    /// Select the PBR pipeline variant for a material's alpha mode and double-sided flag.
    fn pbr_pipeline_for(&self, material: &GpuMaterial) -> &RenderPipeline {
        match (material.alpha_mode, material.double_sided) {
            (AlphaMode::Blend, false) => &self.pipeline_manager.pbr_blend_pipeline,
            (AlphaMode::Blend, true) => &self.pipeline_manager.pbr_blend_double_sided_pipeline,
            (_, false) => &self.pipeline_manager.pbr_pipeline,
            (_, true) => &self.pipeline_manager.pbr_double_sided_pipeline,
        }
    }

    /// Draw one mesh with GPU instancing: vertex buffer 0 is the mesh, vertex buffer 1 holds one model matrix per instance.
    fn draw_mesh(
        &self,
        render_pass: &mut RenderPass<'_>,
        vertex_buffer: &Buffer,
        instance_buffer: &Buffer,
        index_buffer: &Buffer,
        index_count: u32,
        instance_count: u32,
        material: &GpuMaterial,
        wireframe: bool,
    ) {
        let pipeline = if wireframe {
            &self.pipeline_manager.wireframe_pipeline
        } else {
            self.pbr_pipeline_for(material)
        };
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(3, &material.bind_group, &[]);
        render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
        render_pass.set_vertex_buffer(1, instance_buffer.slice(..));
        render_pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
        render_pass.draw_indexed(0..index_count, 0, 0..instance_count);
    }

    /// Draw alpha-blended model meshes in the transparent pass, using the same
    /// culling and LOD choice as the opaque pass.
    fn draw_blended_models(&self, render_pass: &mut RenderPass<'_>) {
        let planes = self.camera.frustum_planes();
        let camera_pos = self.camera.position;
        let mut stats = self.stats.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        for model in self.models.values() {
            let ModelVisibility::Visible { lod, .. } = model_visibility(
                &model.bounds,
                &planes,
                camera_pos,
                model.draw_distance,
                &model.lod_distances,
            ) else {
                continue;
            };
            let lod = lod.min(model.lods.len().saturating_sub(1));
            let Some(level) = model.lods.get(lod) else { continue; };
            for mesh in &level.meshes {
                let material = &level.materials[mesh.material];
                if material.alpha_mode != AlphaMode::Blend {
                    continue;
                }
                render_pass.set_pipeline(self.pbr_pipeline_for(material));
                render_pass.set_bind_group(3, &material.bind_group, &[]);
                render_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                render_pass.set_vertex_buffer(1, model.instance_buffer.slice(..));
                render_pass.set_index_buffer(mesh.index_buffer.slice(..), IndexFormat::Uint32);
                render_pass.draw_indexed(0..mesh.index_count, 0, 0..model.instance_count);
                stats.model_blended_draw_calls += 1;
                stats.model_blended_triangles_drawn += (mesh.index_count as u64 / 3) * model.instance_count as u64;
            }
        }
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

    fn render_water_depth_copy(&self, encoder: &mut CommandEncoder) -> Result<()> {
        let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Water Depth Copy Pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &self.scene_depth_view,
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
        render_pass.set_pipeline(&self.water_depth_copy_pipeline);
        render_pass.set_bind_group(0, &self.water_depth_copy_bind_group, &[]);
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

        // Alpha-blended glTF materials: depth tested against the scene, no depth write
        render_pass.set_bind_group(0, &self.camera_bind_group, &[]);
        render_pass.set_bind_group(1, &self.light_bind_group, &[]);
        render_pass.set_bind_group(2, &self.global_bind_group, &[]);
        render_pass.set_bind_group(4, &self.shadow_bind_group, &[]);
        self.draw_blended_models(&mut render_pass);

        // Water: samples the opaque scene depth copy, runs a depth-only pre-pass,
        // then alpha blends with a depth test and no depth write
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
        self.water_depth_copy_bind_group = Self::create_water_depth_copy_bind_group(
            &self.device,
            &self.water_depth_copy_layout,
            &self.depth_view,
        );
        let (scene_depth_texture, scene_depth_view) = Self::create_scene_depth_texture(&self.device, width, height);
        self.scene_depth_texture = scene_depth_texture;
        self.scene_depth_view = scene_depth_view;
        self.water.set_scene_depth_view(&self.device, &self.scene_depth_view);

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
            &self.scene_depth_view,
            &self.inv_view_proj_buffer,
            &self.camera_buffer,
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

    /// Add a splash ripple at absolute world XZ (strength 0..1), e.g. when the player
    /// enters or leaves the water. Drawn by the water shader as expanding rings.
    pub fn add_water_splash(&mut self, x: f32, z: f32, strength: f32) {
        self.water.add_splash(x, z, strength);
    }

    /// Set how far the camera is below the water surface in meters (0 above water),
    /// the water column depth at the camera XZ in meters, and the real unsmoothed
    /// camera depth. The post pass blends with `camera_depth`; the water surface
    /// switches to its underside shading with `raw_camera_depth`.
    pub fn set_underwater_view(&mut self, camera_depth: f32, water_column_depth: f32, raw_camera_depth: f32) {
        self.underwater_depth = camera_depth.max(0.0);
        self.water_column_depth = water_column_depth.max(0.0);
        self.raw_underwater_depth = raw_camera_depth.max(0.0);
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