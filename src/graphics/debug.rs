//! Debug rendering utilities

use wgpu::*;
use glam::{Vec3, Mat4, Quat, Vec4};
use std::collections::VecDeque;

/// Debug render system for drawing lines, shapes, text
#[allow(dead_code)]
pub struct DebugRenderer {
    // Line rendering
    line_pipeline: RenderPipeline,
    line_bind_group_layout: BindGroupLayout,
    line_vertices: Vec<DebugLineVertex>,
    line_vertex_buffer: Buffer,
    line_index_buffer: Buffer,
    max_lines: usize,

    // Shape rendering (wireframe boxes, spheres, etc.)
    shape_pipeline: RenderPipeline,

    // Text rendering (would use glyph atlas)
    // text_pipeline: RenderPipeline,

    // Uniforms
    debug_uniform: DebugUniform,
    debug_buffer: Buffer,
    debug_bind_group: BindGroup,

    // Settings
    pub enabled: bool,
    pub depth_test: bool,
}

/// Debug line vertex
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DebugLineVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

impl DebugLineVertex {
    pub fn desc() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: std::mem::size_of::<DebugLineVertex>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &[
                VertexAttribute { offset: 0, shader_location: 0, format: VertexFormat::Float32x3 },
                VertexAttribute { offset: 12, shader_location: 1, format: VertexFormat::Float32x4 },
            ],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DebugUniform {
    view_proj: [[f32; 4]; 4],
}

impl DebugRenderer {
    pub fn new(device: &Device, queue: &Queue, format: TextureFormat, max_lines: usize) -> Self {
        let max_lines = max_lines.max(10000);

        // Bind group layout
        let line_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Debug Bind Group Layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // Uniform buffer
        let debug_uniform = DebugUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
        };

        let debug_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Debug Uniform Buffer"),
            size: std::mem::size_of::<DebugUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let debug_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Debug Bind Group"),
            layout: &line_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: debug_buffer.as_entire_binding(),
            }],
        });

        // Vertex buffer
        let line_vertex_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Debug Line Vertex Buffer"),
            size: (max_lines * 2 * std::mem::size_of::<DebugLineVertex>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Index buffer (simple sequential indices)
        let indices: Vec<u32> = (0..(max_lines * 2) as u32).collect();
        let line_index_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Debug Line Index Buffer"),
            size: (indices.len() * std::mem::size_of::<u32>()) as u64,
            usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&line_index_buffer, 0, bytemuck::cast_slice(&indices));

        // Shaders
        let line_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Debug Line Shader"),
            source: ShaderSource::Wgsl(
                r#"
                struct DebugUniform {
                    view_proj: mat4x4<f32>,
                }

                @group(0) @binding(0)
                var<uniform> debug: DebugUniform;

                struct VertexInput {
                    @location(0) position: vec3<f32>,
                    @location(1) color: vec4<f32>,
                }

                struct VertexOutput {
                    @builtin(position) position: vec4<f32>,
                    @location(0) color: vec4<f32>,
                }

                @vertex
                fn vs_main(input: VertexInput) -> VertexOutput {
                    var output: VertexOutput;
                    output.position = debug.view_proj * vec4<f32>(input.position, 1.0);
                    output.color = input.color;
                    return output;
                }

                @fragment
                fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
                    return input.color;
                }
            "#.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Debug Line Pipeline Layout"),
            bind_group_layouts: &[&line_bind_group_layout],
            push_constant_ranges: &[],
        });

        let line_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Debug Line Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &line_shader,
                entry_point: Some("vs_main"),
                buffers: &[DebugLineVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &line_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Line,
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

        let shape_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Debug Shape Shader"),
            source: ShaderSource::Wgsl(
                r#"
                struct DebugUniform {
                    view_proj: mat4x4<f32>,
                }

                @group(0) @binding(0)
                var<uniform> debug: DebugUniform;

                struct VertexInput {
                    @location(0) position: vec3<f32>,
                    @location(1) color: vec4<f32>,
                }

                struct VertexOutput {
                    @builtin(position) position: vec4<f32>,
                    @location(0) color: vec4<f32>,
                }

                @vertex
                fn vs_main(input: VertexInput) -> VertexOutput {
                    var output: VertexOutput;
                    output.position = debug.view_proj * vec4<f32>(input.position, 1.0);
                    output.color = input.color;
                    return output;
                }

                @fragment
                fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
                    return input.color;
                }
            "#.into()),
        });

        let shape_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Debug Shape Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shape_shader,
                entry_point: Some("vs_main"),
                buffers: &[DebugLineVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shape_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Line,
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

        Self {
            line_pipeline,
            line_bind_group_layout,
            line_vertices: Vec::with_capacity(max_lines * 2),
            line_vertex_buffer,
            line_index_buffer,
            max_lines,
            shape_pipeline,
            debug_uniform,
            debug_buffer,
            debug_bind_group,
            enabled: true,
            depth_test: true,
        }
    }

    /// Update view-projection matrix
    pub fn set_view_proj(&mut self, view_proj: Mat4, queue: &Queue) {
        self.debug_uniform.view_proj = view_proj.to_cols_array_2d();
        queue.write_buffer(&self.debug_buffer, 0, bytemuck::bytes_of(&self.debug_uniform));
    }

    /// Clear all debug lines
    pub fn clear(&mut self) {
        self.line_vertices.clear();
    }

    /// Add a line
    pub fn add_line(&mut self, start: Vec3, end: Vec3, color: [f32; 4]) {
        if self.line_vertices.len() >= self.max_lines * 2 {
            return;
        }

        self.line_vertices.push(DebugLineVertex { position: start.into(), color });
        self.line_vertices.push(DebugLineVertex { position: end.into(), color });
    }

    /// Add a line with different colors at each end
    pub fn add_line_gradient(&mut self, start: Vec3, start_color: [f32; 4], end: Vec3, end_color: [f32; 4]) {
        if self.line_vertices.len() >= self.max_lines * 2 {
            return;
        }

        self.line_vertices.push(DebugLineVertex { position: start.into(), color: start_color });
        self.line_vertices.push(DebugLineVertex { position: end.into(), color: end_color });
    }

    /// Add a box (wireframe)
    pub fn add_box(&mut self, center: Vec3, half_extents: Vec3, rotation: Quat, color: [f32; 4]) {
        let corners = [
            Vec3::new(-half_extents.x, -half_extents.y, -half_extents.z),
            Vec3::new(half_extents.x, -half_extents.y, -half_extents.z),
            Vec3::new(half_extents.x, half_extents.y, -half_extents.z),
            Vec3::new(-half_extents.x, half_extents.y, -half_extents.z),
            Vec3::new(-half_extents.x, -half_extents.y, half_extents.z),
            Vec3::new(half_extents.x, -half_extents.y, half_extents.z),
            Vec3::new(half_extents.x, half_extents.y, half_extents.z),
            Vec3::new(-half_extents.x, half_extents.y, half_extents.z),
        ];

        let rotated_corners: Vec<_> = corners.iter()
            .map(|c| center + rotation * *c)
            .collect();

        // 12 edges of a cube
        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 0), // Bottom
            (4, 5), (5, 6), (6, 7), (7, 4), // Top
            (0, 4), (1, 5), (2, 6), (3, 7), // Sides
        ];

        for (a, b) in edges {
            self.add_line(rotated_corners[a], rotated_corners[b], color);
        }
    }

    /// Add a sphere (wireframe)
    pub fn add_sphere(&mut self, center: Vec3, radius: f32, color: [f32; 4], segments: u32) {
        let segments = segments.max(8).min(64);
        let rings = segments / 2;

        for ring in 0..=rings {
            let phi = std::f32::consts::PI * ring as f32 / rings as f32;
            let y = radius * phi.cos();
            let r = radius * phi.sin();

            for seg in 0..segments {
                let theta = 2.0 * std::f32::consts::PI * seg as f32 / segments as f32;
                let x = r * theta.cos();
                let z = r * theta.sin();

                let next_theta = 2.0 * std::f32::consts::PI * ((seg + 1) % segments) as f32 / segments as f32;
                let next_x = r * next_theta.cos();
                let next_z = r * next_theta.sin();

                self.add_line(
                    center + Vec3::new(x, y, z),
                    center + Vec3::new(next_x, y, next_z),
                    color
                );
            }
        }

        // Vertical lines
        for seg in 0..segments {
            let theta = 2.0 * std::f32::consts::PI * seg as f32 / segments as f32;
            let x = radius * theta.cos();
            let z = radius * theta.sin();

            self.add_line(
                center + Vec3::new(x, -radius, z),
                center + Vec3::new(x, radius, z),
                color
            );
        }
    }

    /// Add a frustum
    pub fn add_frustum(&mut self, view_proj: Mat4, color: [f32; 4]) {
        // Extract frustum corners from inverse view-proj
        let inv = view_proj.inverse();
        let corners_ndc = [
            Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, -1.0), Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0), Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0), Vec3::new(-1.0, 1.0, 1.0),
        ];

        let corners: Vec<_> = corners_ndc.iter()
            .map(|c| {
                let v = inv * Vec4::new(c.x, c.y, c.z, 1.0);
                Vec3::new(v.x, v.y, v.z) / v.w
            })
            .collect();

        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 0), // Near
            (4, 5), (5, 6), (6, 7), (7, 4), // Far
            (0, 4), (1, 5), (2, 6), (3, 7), // Sides
        ];

        for (a, b) in edges {
            self.add_line(corners[a], corners[b], color);
        }
    }

    /// Add coordinate axes
    pub fn add_axes(&mut self, origin: Vec3, rotation: Quat, scale: f32) {
        let x = origin + rotation * Vec3::X * scale;
        let y = origin + rotation * Vec3::Y * scale;
        let z = origin + rotation * Vec3::Z * scale;

        self.add_line(origin, x, [1.0, 0.0, 0.0, 1.0]);
        self.add_line(origin, y, [0.0, 1.0, 0.0, 1.0]);
        self.add_line(origin, z, [0.0, 0.0, 1.0, 1.0]);
    }

    /// Add a grid
    pub fn add_grid(&mut self, center: Vec3, size: f32, divisions: u32, color: [f32; 4], axis_color: [f32; 4]) {
        let half = size * 0.5;
        let step = size / divisions as f32;

        for i in 0..=divisions {
            let offset = -half + i as f32 * step;
            let is_axis = i == divisions / 2;
            let c = if is_axis { axis_color } else { color };

            // X lines
            self.add_line(
                Vec3::new(center.x - half, center.y, center.z + offset),
                Vec3::new(center.x + half, center.y, center.z + offset),
                c
            );

            // Z lines
            self.add_line(
                Vec3::new(center.x + offset, center.y, center.z - half),
                Vec3::new(center.x + offset, center.y, center.z + half),
                c
            );
        }
    }

    /// Add an arrow
    pub fn add_arrow(&mut self, start: Vec3, end: Vec3, color: [f32; 4], head_size: f32) {
        self.add_line(start, end, color);

        let dir = (end - start).normalize();
        let right = dir.cross(Vec3::Y).normalize();
        let up = right.cross(dir).normalize();

        let head_base = end - dir * head_size;
        let head_right = head_base + right * head_size * 0.5;
        let head_left = head_base - right * head_size * 0.5;
        let head_up = head_base + up * head_size * 0.5;
        let head_down = head_base - up * head_size * 0.5;

        self.add_line(end, head_right, color);
        self.add_line(end, head_left, color);
        self.add_line(end, head_up, color);
        self.add_line(end, head_down, color);
    }

    /// Upload vertices to GPU
    pub fn upload(&mut self, queue: &Queue) {
        if self.line_vertices.is_empty() {
            return;
        }

        queue.write_buffer(
            &self.line_vertex_buffer,
            0,
            bytemuck::cast_slice(&self.line_vertices)
        );
    }

    /// Render debug lines
    pub fn render(&self, render_pass: &mut RenderPass<'_>) {
        if !self.enabled || self.line_vertices.is_empty() {
            return;
        }

        render_pass.set_pipeline(&self.line_pipeline);
        render_pass.set_bind_group(0, &self.debug_bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.line_vertex_buffer.slice(..));
        render_pass.set_index_buffer(self.line_index_buffer.slice(..), IndexFormat::Uint32);
        render_pass.draw_indexed(0..(self.line_vertices.len() as u32), 0, 0..1);
    }

    /// Draw AABB
    pub fn draw_aabb(&mut self, min: Vec3, max: Vec3, color: [f32; 4]) {
        let center = (min + max) * 0.5;
        let half = (max - min) * 0.5;
        self.add_box(center, half, Quat::IDENTITY, color);
    }

    /// Draw transform (position + rotation + scale)
    pub fn draw_transform(&mut self, position: Vec3, rotation: Quat, scale: Vec3) {
        let axis_scale = scale.max_element();
        self.add_axes(position, rotation, axis_scale);
    }

    /// Draw ray
    pub fn draw_ray(&mut self, origin: Vec3, direction: Vec3, distance: f32, color: [f32; 4]) {
        self.add_line(origin, origin + direction.normalize() * distance, color);
    }

    /// Draw circle (in XZ plane)
    pub fn draw_circle(&mut self, center: Vec3, radius: f32, color: [f32; 4], segments: u32) {
        let segments = segments.max(8).min(128);
        for i in 0..segments {
            let a1 = 2.0 * std::f32::consts::PI * i as f32 / segments as f32;
            let a2 = 2.0 * std::f32::consts::PI * (i + 1) as f32 / segments as f32;

            let p1 = center + Vec3::new(a1.cos() * radius, 0.0, a1.sin() * radius);
            let p2 = center + Vec3::new(a2.cos() * radius, 0.0, a2.sin() * radius);

            self.add_line(p1, p2, color);
        }
    }

    /// Draw capsule
    pub fn draw_capsule(&mut self, start: Vec3, end: Vec3, radius: f32, color: [f32; 4], segments: u32) {
        let dir = (end - start).normalize();
        let height = (end - start).length();
        let center = (start + end) * 0.5;

        // Create rotation to align capsule with direction
        let rotation = Quat::from_rotation_arc(Vec3::Y, dir);

        // Draw cylinder part
        let half_height = (height - radius * 2.0).max(0.0) * 0.5;

        for i in 0..segments {
            let a1 = 2.0 * std::f32::consts::PI * i as f32 / segments as f32;
            let a2 = 2.0 * std::f32::consts::PI * (i + 1) as f32 / segments as f32;

            let c1 = Vec3::new(a1.cos() * radius, half_height, a1.sin() * radius);
            let c2 = Vec3::new(a2.cos() * radius, half_height, a2.sin() * radius);
            let c3 = Vec3::new(a1.cos() * radius, -half_height, a1.sin() * radius);
            let c4 = Vec3::new(a2.cos() * radius, -half_height, a2.sin() * radius);

            // Top ring
            self.add_line(center + rotation * c1, center + rotation * c2, color);
            // Bottom ring
            self.add_line(center + rotation * c3, center + rotation * c4, color);
            // Vertical lines
            self.add_line(center + rotation * c1, center + rotation * c3, color);
        }

        // Draw hemisphere caps
        self.add_sphere(start, radius, color, segments);
        self.add_sphere(end, radius, color, segments);
    }
}

/// Debug overlay for UI-style debug info
pub struct DebugOverlay {
    // Would integrate with egui for full UI
    pub show_fps: bool,
    pub show_frame_time: bool,
    pub show_memory: bool,
    pub show_draw_calls: bool,
    pub show_entity_count: bool,
}

impl DebugOverlay {
    pub fn new() -> Self {
        Self {
            show_fps: true,
            show_frame_time: true,
            show_memory: false,
            show_draw_calls: true,
            show_entity_count: false,
        }
    }
}

/// Performance metrics collector
pub struct PerfMetrics {
    pub frame_time: f32,
    pub gpu_time: f32,
    pub cpu_time: f32,
    pub draw_calls: u32,
    pub triangle_count: u32,
    pub texture_memory: u64,
    pub buffer_memory: u64,
    pub entity_count: u32,
}

impl PerfMetrics {
    pub fn new() -> Self {
        Self {
            frame_time: 0.0,
            gpu_time: 0.0,
            cpu_time: 0.0,
            draw_calls: 0,
            triangle_count: 0,
            texture_memory: 0,
            buffer_memory: 0,
            entity_count: 0,
        }
    }
}

/// Debug command buffer for deferred debug drawing
pub struct DebugCommandBuffer {
    commands: VecDeque<DebugCommand>,
}

#[derive(Debug, Clone)]
pub enum DebugCommand {
    Line { start: Vec3, end: Vec3, color: [f32; 4] },
    Box { center: Vec3, half_extents: Vec3, rotation: Quat, color: [f32; 4] },
    Sphere { center: Vec3, radius: f32, color: [f32; 4] },
    Axes { origin: Vec3, rotation: Quat, scale: f32 },
    Grid { center: Vec3, size: f32, divisions: u32 },
    Text { position: Vec3, text: String, color: [f32; 4] },
}

impl DebugCommandBuffer {
    pub fn new() -> Self {
        Self {
            commands: VecDeque::with_capacity(1000),
        }
    }

    pub fn clear(&mut self) {
        self.commands.clear();
    }

    pub fn line(&mut self, start: Vec3, end: Vec3, color: [f32; 4]) {
        self.commands.push_back(DebugCommand::Line { start, end, color });
    }

    pub fn box_(&mut self, center: Vec3, half_extents: Vec3, rotation: Quat, color: [f32; 4]) {
        self.commands.push_back(DebugCommand::Box { center, half_extents, rotation, color });
    }

    pub fn sphere(&mut self, center: Vec3, radius: f32, color: [f32; 4]) {
        self.commands.push_back(DebugCommand::Sphere { center, radius, color });
    }

    pub fn axes(&mut self, origin: Vec3, rotation: Quat, scale: f32) {
        self.commands.push_back(DebugCommand::Axes { origin, rotation, scale });
    }

    pub fn grid(&mut self, center: Vec3, size: f32, divisions: u32) {
        self.commands.push_back(DebugCommand::Grid { center, size, divisions });
    }

    pub fn execute(&self, renderer: &mut DebugRenderer) {
        for cmd in &self.commands {
            match cmd {
                DebugCommand::Line { start, end, color } => renderer.add_line(*start, *end, *color),
                DebugCommand::Box { center, half_extents, rotation, color } =>
                    renderer.add_box(*center, *half_extents, *rotation, *color),
                DebugCommand::Sphere { center, radius, color } =>
                    renderer.add_sphere(*center, *radius, *color, 16),
                DebugCommand::Axes { origin, rotation, scale } =>
                    renderer.add_axes(*origin, *rotation, *scale),
                DebugCommand::Grid { center, size, divisions } =>
                    renderer.add_grid(*center, *size, *divisions, [0.3, 0.3, 0.3, 0.5], [1.0, 1.0, 1.0, 1.0]),
                DebugCommand::Text { .. } => {} // Would need text rendering
            }
        }
    }
}