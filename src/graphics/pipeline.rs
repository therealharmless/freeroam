//! Render pipeline management

use crate::engine::config::GraphicsConfig;
use wgpu::*;
use anyhow::Result;
use std::sync::Arc;

/// Format of the offscreen HDR scene target. All scene pipelines render to it,
/// and the post-processing pass tonemaps from it to the swapchain.
pub const SCENE_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Pipeline manager handling all render pipelines
pub struct PipelineManager {
    // Bind group layouts
    pub camera_bind_group_layout: BindGroupLayout,
    pub light_bind_group_layout: BindGroupLayout,
    pub global_bind_group_layout: BindGroupLayout,
    pub material_bind_group_layout: BindGroupLayout,
    pub shadow_bind_group_layout: BindGroupLayout,
    pub effect_bind_group_layout: BindGroupLayout,

    // Pipelines
    pub pbr_pipeline: RenderPipeline,
    pub pbr_double_sided_pipeline: RenderPipeline,
    pub pbr_blend_pipeline: RenderPipeline,
    pub pbr_blend_double_sided_pipeline: RenderPipeline,
    pub wireframe_pipeline: RenderPipeline,
    pub sky_pipeline: RenderPipeline,
    pub post_pipeline: RenderPipeline,
    pub fxaa_pipeline: RenderPipeline,
    pub bloom_extract_pipeline: RenderPipeline,
    pub bloom_blur_h_pipeline: RenderPipeline,
    pub bloom_blur_v_pipeline: RenderPipeline,

    // Shader modules
    pbr_vertex: ShaderModule,
    pbr_fragment: ShaderModule,
    sky_vertex: ShaderModule,
    sky_fragment: ShaderModule,
    post_vertex: ShaderModule,
    post_fragment: ShaderModule,
    fxaa_fragment: ShaderModule,
    bloom_fragment: ShaderModule,

    // Config for reload
    config: GraphicsConfig,

    // Bind group layout for post-processing (used by post pipeline)
    pub post_bind_group_layout: BindGroupLayout,
}

impl PipelineManager {
    /// Create new pipeline manager
    pub fn new(device: &Arc<Device>, surface_format: TextureFormat, config: &GraphicsConfig) -> Result<Self> {
        // Create bind group layouts
        let camera_bind_group_layout = Self::create_camera_bind_group_layout(device);
        let light_bind_group_layout = Self::create_light_bind_group_layout(device);
        let global_bind_group_layout = Self::create_global_bind_group_layout(device);
        let material_bind_group_layout = Self::create_material_bind_group_layout(device);
        let shadow_bind_group_layout = Self::create_shadow_bind_group_layout(device);
        let post_bind_group_layout = Self::create_post_bind_group_layout(device);
        let effect_bind_group_layout = Self::create_effect_bind_group_layout(device);

        // Load shaders
        let pbr_vertex = Self::load_shader(device, "pbr_vertex", include_str!("../../shaders/pbr.vert.wgsl"));
        let pbr_fragment = Self::load_shader(device, "pbr_fragment", include_str!("../../shaders/pbr.frag.wgsl"));
        let sky_vertex = Self::load_shader(device, "sky_vertex", include_str!("../../shaders/sky.vert.wgsl"));
        let sky_fragment = Self::load_shader(device, "sky_fragment", include_str!("../../shaders/sky.frag.wgsl"));
        let post_vertex = Self::load_shader(device, "post_vertex", include_str!("../../shaders/post.vert.wgsl"));
        let post_fragment = Self::load_shader(device, "post_fragment", include_str!("../../shaders/post.frag.wgsl"));
        let fxaa_fragment = Self::load_shader(device, "fxaa_fragment", include_str!("../../shaders/fxaa.wgsl"));
        let bloom_fragment = Self::load_shader(device, "bloom_fragment", include_str!("../../shaders/bloom.wgsl"));

        // Create pipelines
        let pbr_pipeline = Self::create_pbr_pipeline(
            device,
            SCENE_FORMAT,
            &camera_bind_group_layout,
            &light_bind_group_layout,
            &global_bind_group_layout,
            &material_bind_group_layout,
            &shadow_bind_group_layout,
            &pbr_vertex,
            &pbr_fragment,
            config,
            "PBR Pipeline",
            Some(Face::Back),
            BlendState::REPLACE,
            true,
        )?;
        let pbr_double_sided_pipeline = Self::create_pbr_pipeline(
            device,
            SCENE_FORMAT,
            &camera_bind_group_layout,
            &light_bind_group_layout,
            &global_bind_group_layout,
            &material_bind_group_layout,
            &shadow_bind_group_layout,
            &pbr_vertex,
            &pbr_fragment,
            config,
            "PBR Double-Sided Pipeline",
            None,
            BlendState::REPLACE,
            true,
        )?;
        let pbr_blend_pipeline = Self::create_pbr_pipeline(
            device,
            SCENE_FORMAT,
            &camera_bind_group_layout,
            &light_bind_group_layout,
            &global_bind_group_layout,
            &material_bind_group_layout,
            &shadow_bind_group_layout,
            &pbr_vertex,
            &pbr_fragment,
            config,
            "PBR Blend Pipeline",
            Some(Face::Back),
            BlendState::ALPHA_BLENDING,
            false,
        )?;
        let pbr_blend_double_sided_pipeline = Self::create_pbr_pipeline(
            device,
            SCENE_FORMAT,
            &camera_bind_group_layout,
            &light_bind_group_layout,
            &global_bind_group_layout,
            &material_bind_group_layout,
            &shadow_bind_group_layout,
            &pbr_vertex,
            &pbr_fragment,
            config,
            "PBR Blend Double-Sided Pipeline",
            None,
            BlendState::ALPHA_BLENDING,
            false,
        )?;

        let wireframe_pipeline = Self::create_wireframe_pipeline(
            device,
            SCENE_FORMAT,
            &camera_bind_group_layout,
            &light_bind_group_layout,
            &global_bind_group_layout,
            &material_bind_group_layout,
            &shadow_bind_group_layout,
            &pbr_vertex,
            &pbr_fragment,
            config,
        )?;

        let sky_pipeline = Self::create_sky_pipeline(
            device,
            SCENE_FORMAT,
            &camera_bind_group_layout,
            &light_bind_group_layout,
            &global_bind_group_layout,
            &sky_vertex,
            &sky_fragment,
            config.msaa_samples,
        )?;

        let post_pipeline = Self::create_post_pipeline(
            device,
            surface_format,
            &global_bind_group_layout,
            &post_bind_group_layout,
            &post_vertex,
            &post_fragment,
        )?;

        let fxaa_pipeline = Self::create_effect_pipeline(
            device,
            "FXAA Pipeline",
            &effect_bind_group_layout,
            &post_vertex,
            &fxaa_fragment,
            "fs_main",
        )?;
        let bloom_extract_pipeline = Self::create_effect_pipeline(
            device,
            "Bloom Extract Pipeline",
            &effect_bind_group_layout,
            &post_vertex,
            &bloom_fragment,
            "fs_extract",
        )?;
        let bloom_blur_h_pipeline = Self::create_effect_pipeline(
            device,
            "Bloom Blur H Pipeline",
            &effect_bind_group_layout,
            &post_vertex,
            &bloom_fragment,
            "fs_blur_h",
        )?;
        let bloom_blur_v_pipeline = Self::create_effect_pipeline(
            device,
            "Bloom Blur V Pipeline",
            &effect_bind_group_layout,
            &post_vertex,
            &bloom_fragment,
            "fs_blur_v",
        )?;

        Ok(Self {
            camera_bind_group_layout,
            light_bind_group_layout,
            global_bind_group_layout,
            material_bind_group_layout,
            shadow_bind_group_layout,
            effect_bind_group_layout,
            post_bind_group_layout,
            pbr_pipeline,
            pbr_double_sided_pipeline,
            pbr_blend_pipeline,
            pbr_blend_double_sided_pipeline,
            wireframe_pipeline,
            sky_pipeline,
            post_pipeline,
            fxaa_pipeline,
            bloom_extract_pipeline,
            bloom_blur_h_pipeline,
            bloom_blur_v_pipeline,
            pbr_vertex,
            pbr_fragment,
            sky_vertex,
            sky_fragment,
            post_vertex,
            post_fragment,
            fxaa_fragment,
            bloom_fragment,
            config: config.clone(),
        })
    }

    /// Reload all shaders and pipelines
    pub fn reload(&mut self, device: &Arc<Device>, surface_format: TextureFormat) -> Result<()> {
        // Reload shaders
        self.pbr_vertex = Self::load_shader(device, "pbr_vertex", include_str!("../../shaders/pbr.vert.wgsl"));
        self.pbr_fragment = Self::load_shader(device, "pbr_fragment", include_str!("../../shaders/pbr.frag.wgsl"));
        self.sky_vertex = Self::load_shader(device, "sky_vertex", include_str!("../../shaders/sky.vert.wgsl"));
        self.sky_fragment = Self::load_shader(device, "sky_fragment", include_str!("../../shaders/sky.frag.wgsl"));
        self.post_vertex = Self::load_shader(device, "post_vertex", include_str!("../../shaders/post.vert.wgsl"));
        self.post_fragment = Self::load_shader(device, "post_fragment", include_str!("../../shaders/post.frag.wgsl"));
        self.fxaa_fragment = Self::load_shader(device, "fxaa_fragment", include_str!("../../shaders/fxaa.wgsl"));
        self.bloom_fragment = Self::load_shader(device, "bloom_fragment", include_str!("../../shaders/bloom.wgsl"));

        // Recreate pipelines
        self.pbr_pipeline = Self::create_pbr_pipeline(
            device,
            SCENE_FORMAT,
            &self.camera_bind_group_layout,
            &self.light_bind_group_layout,
            &self.global_bind_group_layout,
            &self.material_bind_group_layout,
            &self.shadow_bind_group_layout,
            &self.pbr_vertex,
            &self.pbr_fragment,
            &self.config,
            "PBR Pipeline",
            Some(Face::Back),
            BlendState::REPLACE,
            true,
        )?;
        self.pbr_double_sided_pipeline = Self::create_pbr_pipeline(
            device,
            SCENE_FORMAT,
            &self.camera_bind_group_layout,
            &self.light_bind_group_layout,
            &self.global_bind_group_layout,
            &self.material_bind_group_layout,
            &self.shadow_bind_group_layout,
            &self.pbr_vertex,
            &self.pbr_fragment,
            &self.config,
            "PBR Double-Sided Pipeline",
            None,
            BlendState::REPLACE,
            true,
        )?;
        self.pbr_blend_pipeline = Self::create_pbr_pipeline(
            device,
            SCENE_FORMAT,
            &self.camera_bind_group_layout,
            &self.light_bind_group_layout,
            &self.global_bind_group_layout,
            &self.material_bind_group_layout,
            &self.shadow_bind_group_layout,
            &self.pbr_vertex,
            &self.pbr_fragment,
            &self.config,
            "PBR Blend Pipeline",
            Some(Face::Back),
            BlendState::ALPHA_BLENDING,
            false,
        )?;
        self.pbr_blend_double_sided_pipeline = Self::create_pbr_pipeline(
            device,
            SCENE_FORMAT,
            &self.camera_bind_group_layout,
            &self.light_bind_group_layout,
            &self.global_bind_group_layout,
            &self.material_bind_group_layout,
            &self.shadow_bind_group_layout,
            &self.pbr_vertex,
            &self.pbr_fragment,
            &self.config,
            "PBR Blend Double-Sided Pipeline",
            None,
            BlendState::ALPHA_BLENDING,
            false,
        )?;

        self.wireframe_pipeline = Self::create_wireframe_pipeline(
            device,
            SCENE_FORMAT,
            &self.camera_bind_group_layout,
            &self.light_bind_group_layout,
            &self.global_bind_group_layout,
            &self.material_bind_group_layout,
            &self.shadow_bind_group_layout,
            &self.pbr_vertex,
            &self.pbr_fragment,
            &self.config,
        )?;

        self.sky_pipeline = Self::create_sky_pipeline(
            device,
            SCENE_FORMAT,
            &self.camera_bind_group_layout,
            &self.light_bind_group_layout,
            &self.global_bind_group_layout,
            &self.sky_vertex,
            &self.sky_fragment,
            self.config.msaa_samples,
        )?;

        self.post_pipeline = Self::create_post_pipeline(
            device,
            surface_format,
            &self.global_bind_group_layout,
            &self.post_bind_group_layout,
            &self.post_vertex,
            &self.post_fragment,
        )?;

        let effect_layout = &self.effect_bind_group_layout;
        self.fxaa_pipeline = Self::create_effect_pipeline(device, "FXAA Pipeline", effect_layout, &self.post_vertex, &self.fxaa_fragment, "fs_main")?;
        self.bloom_extract_pipeline = Self::create_effect_pipeline(device, "Bloom Extract Pipeline", effect_layout, &self.post_vertex, &self.bloom_fragment, "fs_extract")?;
        self.bloom_blur_h_pipeline = Self::create_effect_pipeline(device, "Bloom Blur H Pipeline", effect_layout, &self.post_vertex, &self.bloom_fragment, "fs_blur_h")?;
        self.bloom_blur_v_pipeline = Self::create_effect_pipeline(device, "Bloom Blur V Pipeline", effect_layout, &self.post_vertex, &self.bloom_fragment, "fs_blur_v")?;

        Ok(())
    }

    fn load_shader(device: &Device, label: &str, source: &str) -> ShaderModule {
        device.create_shader_module(ShaderModuleDescriptor {
            label: Some(label),
            source: ShaderSource::Wgsl(source.into()),
        })
    }

    // ============ Bind Group Layouts ============

    fn create_camera_bind_group_layout(device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Camera Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Inverse view-projection matrix (for sky/atmosphere rendering)
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    fn create_light_bind_group_layout(device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Light Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    fn create_global_bind_group_layout(device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Global Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    fn create_material_bind_group_layout(device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Material Bind Group Layout"),
            entries: &[
                // Albedo texture
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Normal map
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Metallic-roughness texture
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Occlusion texture (linear)
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Emissive texture (sRGB)
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Sampler
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                // Material factors (base color, metallic, roughness, normal scale, occlusion, alpha, emissive)
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    fn create_shadow_bind_group_layout(device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Shadow Bind Group Layout"),
            entries: &[
                // Shadow uniform buffer
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Shadow map texture (single 2D depth texture)
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Shadow sampler
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        })
    }

    fn create_post_bind_group_layout(device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Post Bind Group Layout"),
            entries: &[
                // Scene texture
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Bloom texture
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Linear sampler
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                // Single-sample opaque scene depth copy (read with textureLoad)
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: false },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Inverse view-projection matrix (depth unprojection)
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Camera uniform (camera position for underwater fog distance)
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    fn create_effect_bind_group_layout(device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Effect Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        })
    }

    // ============ Pipeline Creation ============

    /// Create a full-screen post effect pipeline (FXAA or bloom pass)
    fn create_effect_pipeline(
        device: &Device,
        label: &str,
        effect_layout: &BindGroupLayout,
        vertex_shader: &ShaderModule,
        fragment_shader: &ShaderModule,
        fragment_entry: &str,
    ) -> Result<RenderPipeline> {
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[effect_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: vertex_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: fragment_shader,
                entry_point: Some(fragment_entry),
                targets: &[Some(ColorTargetState {
                    format: SCENE_FORMAT,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        Ok(pipeline)
    }

    fn create_pbr_pipeline(
        device: &Device,
        surface_format: TextureFormat,
        camera_layout: &BindGroupLayout,
        light_layout: &BindGroupLayout,
        global_layout: &BindGroupLayout,
        material_layout: &BindGroupLayout,
        shadow_layout: &BindGroupLayout,
        vertex_shader: &ShaderModule,
        fragment_shader: &ShaderModule,
        config: &GraphicsConfig,
        label: &str,
        cull_mode: Option<Face>,
        blend: BlendState,
        depth_write: bool,
    ) -> Result<RenderPipeline> {
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[
                camera_layout,
                light_layout,
                global_layout,
                material_layout,
                shadow_layout,
            ],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: vertex_shader,
                entry_point: Some("vs_main"),
                buffers: &[Vertex::desc(), InstanceData::desc()],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: fragment_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format: surface_format,
                    blend: Some(blend),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: depth_write,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: config.msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        Ok(pipeline)
    }

    fn create_wireframe_pipeline(
        device: &Device,
        surface_format: TextureFormat,
        camera_layout: &BindGroupLayout,
        light_layout: &BindGroupLayout,
        global_layout: &BindGroupLayout,
        material_layout: &BindGroupLayout,
        shadow_layout: &BindGroupLayout,
        vertex_shader: &ShaderModule,
        fragment_shader: &ShaderModule,
        config: &GraphicsConfig,
    ) -> Result<RenderPipeline> {
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Wireframe Pipeline Layout"),
            // Uses the PBR shaders, so the layout mirrors the PBR pipeline (groups 3 and 4 hold material and shadow data)
            bind_group_layouts: &[camera_layout, light_layout, global_layout, material_layout, shadow_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Wireframe Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: vertex_shader,
                entry_point: Some("vs_main"),
                buffers: &[Vertex::desc(), InstanceData::desc()],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: fragment_shader,
                entry_point: Some("fs_wireframe"),
                targets: &[Some(ColorTargetState {
                    format: surface_format,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: Some(Face::Back),
                unclipped_depth: false,
                polygon_mode: PolygonMode::Line,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: config.msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        Ok(pipeline)
    }

    fn create_sky_pipeline(
        device: &Device,
        surface_format: TextureFormat,
        camera_layout: &BindGroupLayout,
        light_layout: &BindGroupLayout,
        global_layout: &BindGroupLayout,
        vertex_shader: &ShaderModule,
        fragment_shader: &ShaderModule,
        msaa_samples: u32,
    ) -> Result<RenderPipeline> {
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Sky Pipeline Layout"),
            bind_group_layouts: &[camera_layout, light_layout, global_layout],
            push_constant_ranges: &[],
        });

        let color_target = ColorTargetState {
            format: surface_format,
            blend: Some(BlendState::ALPHA_BLENDING),
            write_mask: ColorWrites::ALL,
        };

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Sky Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: vertex_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: fragment_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(color_target)],
                compilation_options: PipelineCompilationOptions::default(),
            }),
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
                depth_write_enabled: false,
                depth_compare: CompareFunction::LessEqual,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        Ok(pipeline)
    }

    fn create_post_pipeline(
        device: &Device,
        surface_format: TextureFormat,
        global_layout: &BindGroupLayout,
        post_layout: &BindGroupLayout,
        vertex_shader: &ShaderModule,
        fragment_shader: &ShaderModule,
    ) -> Result<RenderPipeline> {
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Post Pipeline Layout"),
            bind_group_layouts: &[global_layout, post_layout],
            push_constant_ranges: &[],
        });

        let post_color_target = ColorTargetState {
            format: surface_format,
            blend: Some(BlendState::REPLACE),
            write_mask: ColorWrites::ALL,
        };

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Post Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: vertex_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: fragment_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(post_color_target)],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        Ok(pipeline)
    }
}

/// Vertex structure for meshes
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4], // w = handedness
    pub uv: [f32; 2],
    pub uv2: [f32; 2], // Lightmap UV
}

impl Vertex {
    pub fn desc() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &[
                VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 40,
                    shader_location: 3,
                    format: VertexFormat::Float32x2,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 4,
                    format: VertexFormat::Float32x2,
                },
            ],
        }
    }
}

/// Per-instance model matrix for GPU instancing (vertex buffer slot 1, step mode Instance).
/// The four columns are passed as vertex attributes at locations 5 to 8.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceData {
    pub model: [[f32; 4]; 4],
}

impl InstanceData {
    pub fn from_matrix(matrix: glam::Mat4) -> Self {
        Self { model: matrix.to_cols_array_2d() }
    }

    pub fn desc() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceData>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: &[
                VertexAttribute {
                    offset: 0,
                    shader_location: 5,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 16,
                    shader_location: 6,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 32,
                    shader_location: 7,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 8,
                    format: VertexFormat::Float32x4,
                },
            ],
        }
    }
}