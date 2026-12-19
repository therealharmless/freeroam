//! Sky and atmosphere rendering

use crate::graphics::camera::Camera;
use crate::graphics::light::DirectionalLight;
use wgpu::*;
use glam::{Vec3, Mat4, FloatExt};

/// Sky rendering system
#[allow(dead_code)]
pub struct SkyRenderer {
    // Pipelines
    sky_pipeline: RenderPipeline,
    atmosphere_pipeline: RenderPipeline,

    // Resources
    sky_bind_group: BindGroup,
    sky_bind_group_layout: BindGroupLayout,

    // Uniforms
    sky_uniform: SkyUniform,
    sky_buffer: Buffer,

    // Sun/moon
    sun_direction: Vec3,
    sun_color: Vec3,
    sun_intensity: f32,
    sun_angular_radius: f32,

    // Atmosphere
    rayleigh_scattering: Vec3,
    mie_scattering: Vec3,
    rayleigh_scale_height: f32,
    mie_scale_height: f32,
    planet_radius: f32,
    atmosphere_radius: f32,

    // Stars
    star_texture: Option<Texture>,
    star_bind_group: Option<BindGroup>,

    // Time of day
    time_of_day: f32, // 0.0 - 1.0
    day_duration: f32, // Seconds for full cycle
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    time_of_day: f32,
    sun_direction: [f32; 3],
    sun_color: [f32; 3],
    sun_intensity: f32,
    sun_angular_radius: f32,
    rayleigh_scattering: [f32; 3],
    mie_scattering: [f32; 3],
    rayleigh_scale_height: f32,
    mie_scale_height: f32,
    planet_radius: f32,
    atmosphere_radius: f32,
    _padding: [f32; 2],
}

impl SkyRenderer {
    pub fn new(device: &Device, format: TextureFormat) -> Self {
        // Create bind group layout
        let sky_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Sky Bind Group Layout"),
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
        });

        // Create uniform buffer
        let sky_uniform = SkyUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            view: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 0.0],
            time_of_day: 0.5,
            sun_direction: [0.0, -1.0, 0.0],
            sun_color: [1.0, 0.95, 0.85],
            sun_intensity: 1.0,
            sun_angular_radius: 0.0093, // ~0.53 degrees in radians
            rayleigh_scattering: [5.8e-6, 13.5e-6, 33.1e-6],
            mie_scattering: [21.8e-6, 21.8e-6, 21.8e-6],
            rayleigh_scale_height: 8000.0,
            mie_scale_height: 1200.0,
            planet_radius: 6360000.0,
            atmosphere_radius: 6420000.0,
            _padding: [0.0, 0.0],
        };

        let sky_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Sky Uniform Buffer"),
            size: std::mem::size_of::<SkyUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sky_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Sky Bind Group"),
            layout: &sky_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: sky_buffer.as_entire_binding(),
            }],
        });

        // Load shaders
        let sky_vertex = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Sky Vertex Shader"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/sky.vert.wgsl").into()),
        });

        let sky_fragment = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Sky Fragment Shader"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/sky.frag.wgsl").into()),
        });

        // Create sky pipeline
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Sky Pipeline Layout"),
            bind_group_layouts: &[&sky_bind_group_layout],
            push_constant_ranges: &[],
        });

        let sky_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Sky Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &sky_vertex,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &sky_fragment,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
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
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Atmosphere pipeline (for volumetric scattering) - create separate pipeline
        let atmosphere_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Atmosphere Shader"),
            source: ShaderSource::Wgsl(
                r#"
                @vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
                    let pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
                    return vec4<f32>(pos[idx], 0.0, 1.0);
                }
                @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.5, 0.7, 1.0, 1.0); }
            "#
                .into(),
            ),
        });

        let atmosphere_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Atmosphere Layout"),
            bind_group_layouts: &[&sky_bind_group_layout],
            push_constant_ranges: &[],
        });

        let atmosphere_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Atmosphere Pipeline"),
            layout: Some(&atmosphere_layout),
            vertex: VertexState {
                module: &atmosphere_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &atmosphere_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format: TextureFormat::Bgra8UnormSrgb,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            sky_pipeline,
            atmosphere_pipeline,
            sky_bind_group,
            sky_bind_group_layout,
            sky_uniform,
            sky_buffer,
            sun_direction: Vec3::new(-0.5, -1.0, -0.3).normalize(),
            sun_color: Vec3::new(1.0, 0.95, 0.85),
            sun_intensity: 3.0,
            sun_angular_radius: 0.0093,
            rayleigh_scattering: Vec3::new(5.8e-6, 13.5e-6, 33.1e-6),
            mie_scattering: Vec3::splat(21.8e-6),
            rayleigh_scale_height: 8000.0,
            mie_scale_height: 1200.0,
            planet_radius: 6360000.0,
            atmosphere_radius: 6420000.0,
            star_texture: None,
            star_bind_group: None,
            time_of_day: 0.5, // Noon
            day_duration: 1200.0, // 20 minutes
        }
    }

    /// Update sky parameters
    pub fn update(&mut self, camera: &Camera, light: &DirectionalLight, time: &crate::engine::time::Time, queue: &Queue) {
        // Update time of day
        self.time_of_day = (time.total_seconds() / self.day_duration) % 1.0;

        // Update sun from light
        self.sun_direction = light.direction;
        self.sun_color = light.base.color;
        self.sun_intensity = light.base.intensity;

        // Update uniform
        self.sky_uniform.view_proj = camera.view_proj_matrix().to_cols_array_2d();
        self.sky_uniform.view = camera.view_matrix().to_cols_array_2d();
        self.sky_uniform.camera_pos = camera.position.into();
        self.sky_uniform.time_of_day = self.time_of_day;
        self.sky_uniform.sun_direction = self.sun_direction.into();
        self.sky_uniform.sun_color = self.sun_color.into();
        self.sky_uniform.sun_intensity = self.sun_intensity;
        self.sky_uniform.sun_angular_radius = self.sun_angular_radius;
        self.sky_uniform.rayleigh_scattering = self.rayleigh_scattering.into();
        self.sky_uniform.mie_scattering = self.mie_scattering.into();
        self.sky_uniform.rayleigh_scale_height = self.rayleigh_scale_height;
        self.sky_uniform.mie_scale_height = self.mie_scale_height;
        self.sky_uniform.planet_radius = self.planet_radius;
        self.sky_uniform.atmosphere_radius = self.atmosphere_radius;

        queue.write_buffer(&self.sky_buffer, 0, bytemuck::bytes_of(&self.sky_uniform));
    }

    /// Render sky
    pub fn render(&self, render_pass: &mut RenderPass<'_>) {
        render_pass.set_pipeline(&self.sky_pipeline);
        render_pass.set_bind_group(0, &self.sky_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }

    /// Set time of day manually (0.0 - 1.0)
    pub fn set_time_of_day(&mut self, time: f32) {
        self.time_of_day = time.clamp(0.0, 1.0);
    }

    /// Get current sun direction based on time of day
    pub fn compute_sun_direction(&self) -> Vec3 {
        let angle = self.time_of_day * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
        Vec3::new(angle.cos(), angle.sin(), 0.0).normalize()
    }

    /// Get sun color based on time of day
    pub fn compute_sun_color(&self) -> Vec3 {
        let sun_dir = self.compute_sun_direction();
        let sun_height = sun_dir.y;

        if sun_height > 0.1 {
            // Day
            Vec3::new(1.0, 0.95, 0.85)
        } else if sun_height > -0.1 {
            // Sunset/sunrise
            let t = (sun_height + 0.1) / 0.2;
            Vec3::new(1.0, 0.5, 0.2).lerp(Vec3::new(1.0, 0.95, 0.85), t)
        } else {
            // Night
            Vec3::new(0.3, 0.35, 0.5)
        }
    }

    /// Get ambient color based on time of day
    pub fn compute_ambient_color(&self) -> Vec3 {
        let sun_dir = self.compute_sun_direction();
        let sun_height = sun_dir.y;

        if sun_height > 0.2 {
            // Day - blue sky ambient
            Vec3::new(0.3, 0.4, 0.6) * 0.3
        } else if sun_height > -0.2 {
            // Sunset - warm ambient
            let t = (sun_height + 0.2) / 0.4;
            Vec3::new(0.6, 0.3, 0.1).lerp(Vec3::new(0.3, 0.4, 0.6), t) * 0.2
        } else {
            // Night - dark blue ambient
            Vec3::new(0.05, 0.07, 0.15) * 0.1
        }
    }

    /// Get fog color based on time of day
    pub fn compute_fog_color(&self) -> Vec3 {
        let ambient = self.compute_ambient_color();
        ambient * 1.5
    }
}

/// Procedural sky parameters for different weather conditions
#[derive(Debug, Clone)]
pub struct SkyParameters {
    /// Cloud coverage (0.0 - 1.0)
    pub cloud_coverage: f32,
    /// Cloud density
    pub cloud_density: f32,
    /// Cloud height (meters)
    pub cloud_height: f32,
    /// Fog density
    pub fog_density: f32,
    /// Fog height falloff
    pub fog_height_falloff: f32,
    /// Precipitation (0.0 - 1.0)
    pub precipitation: f32,
    /// Wind direction
    pub wind_direction: Vec3,
    /// Wind speed
    pub wind_speed: f32,
}

impl Default for SkyParameters {
    fn default() -> Self {
        Self {
            cloud_coverage: 0.3,
            cloud_density: 0.5,
            cloud_height: 2000.0,
            fog_density: 0.001,
            fog_height_falloff: 0.1,
            precipitation: 0.0,
            wind_direction: Vec3::new(1.0, 0.0, 0.0),
            wind_speed: 5.0,
        }
    }
}

/// Weather system
pub struct WeatherSystem {
    current: SkyParameters,
    target: SkyParameters,
    transition_time: f32,
    transition_timer: f32,
}

impl WeatherSystem {
    pub fn new() -> Self {
        Self {
            current: SkyParameters::default(),
            target: SkyParameters::default(),
            transition_time: 300.0, // 5 minutes
            transition_timer: 0.0,
        }
    }

    pub fn update(&mut self, dt: f32) {
        if self.transition_timer > 0.0 {
            self.transition_timer -= dt;
            let t = 1.0 - (self.transition_timer / self.transition_time).clamp(0.0, 1.0);
            self.lerp_parameters(t);
        }
    }

    pub fn set_weather(&mut self, params: SkyParameters, transition_time: f32) {
        self.target = params;
        self.transition_time = transition_time;
        self.transition_timer = transition_time;
    }

    fn lerp_parameters(&mut self, t: f32) {
        self.current.cloud_coverage = self.current.cloud_coverage.lerp(self.target.cloud_coverage, t);
        self.current.cloud_density = self.current.cloud_density.lerp(self.target.cloud_density, t);
        self.current.cloud_height = self.current.cloud_height.lerp(self.target.cloud_height, t);
        self.current.fog_density = self.current.fog_density.lerp(self.target.fog_density, t);
        self.current.fog_height_falloff = self.current.fog_height_falloff.lerp(self.target.fog_height_falloff, t);
        self.current.precipitation = self.current.precipitation.lerp(self.target.precipitation, t);
        self.current.wind_direction = self.current.wind_direction.lerp(self.target.wind_direction, t);
        self.current.wind_speed = self.current.wind_speed.lerp(self.target.wind_speed, t);
    }

    pub fn current(&self) -> &SkyParameters {
        &self.current
    }
}