//! Debug overlay UI using egui

use crate::engine::config::DebugConfig;
use crate::engine::time::Time;
use crate::graphics::Renderer;
use egui::{Context, ViewportId, Widget, menu, Layout, Align, TopBottomPanel};
use wgpu::*;
use anyhow::Result;
use std::cell::RefCell;

/// Swim display data: depth below the surface, remaining air and visibility.
#[derive(Debug, Clone, Copy, Default)]
pub struct SwimHud {
    /// True while the player is in the water (swimming or wading).
    pub visible: bool,
    /// Depth below the surface in meters.
    pub depth_m: f32,
    /// Remaining air as a fraction of the full breath (0..1).
    pub air: f32,
    /// True while the player's head is below the surface.
    pub underwater: bool,
    /// Horizontal distance to the nearest ocean buoy in meters (0 hides it).
    pub buoy_distance_m: f32,
}

/// Draw the swim display at the top center of the screen.
fn draw_swim_hud(ctx: &Context, hud: SwimHud) {
    if !hud.visible {
        return;
    }
    let air = hud.air.clamp(0.0, 1.0);
    let air_color = if air > 0.5 {
        egui::Color32::from_rgb(90, 200, 255)
    } else if air > 0.2 {
        egui::Color32::YELLOW
    } else {
        egui::Color32::from_rgb(255, 80, 70)
    };
    egui::Area::new(egui::Id::new("swim_hud"))
        .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 14.0))
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::none()
                .fill(egui::Color32::from_black_alpha(170))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("Depth {:.1} m", hud.depth_m.max(0.0)))
                                .color(egui::Color32::WHITE)
                                .strong(),
                        );
                        ui.add_space(14.0);
                        ui.label(
                            egui::RichText::new(format!("Air {:.0}%", air * 100.0)).color(air_color),
                        );
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(140.0, 12.0), egui::Sense::hover());
                        let painter = ui.painter();
                        painter.rect_filled(rect, 2.0, egui::Color32::from_black_alpha(180));
                        let mut fill = rect;
                        fill.set_width(rect.width() * air);
                        painter.rect_filled(fill, 2.0, air_color);
                        if hud.buoy_distance_m > 0.0 {
                            ui.add_space(14.0);
                            ui.label(
                                egui::RichText::new(format!("Buoy {:.0} m", hud.buoy_distance_m))
                                    .color(egui::Color32::from_rgb(255, 225, 120)),
                            );
                        }
                    });
                });
        });
}

/// Debug overlay using egui
#[allow(dead_code)]
pub struct DebugOverlay {
    egui_context: Context,
    egui_renderer: egui_wgpu::Renderer,
    egui_state: egui_winit::State,
    show_stats: RefCell<bool>,
    show_performance: RefCell<bool>,
    show_memory: RefCell<bool>,
    show_debug_info: RefCell<bool>,
    show_settings: RefCell<bool>,
    frame_history: Vec<f32>,
    frame_time_history: Vec<f32>,
    max_history: usize,
}

impl DebugOverlay {
    pub fn new(renderer: &Renderer, config: &DebugConfig) -> Result<Self> {
        let egui_context = Context::default();
        egui_context.set_visuals(egui::Visuals::dark());

        let device = renderer.device();
        let _queue = renderer.queue();
        let window = renderer.window();

        let egui_renderer = egui_wgpu::Renderer::new(
            device,
            renderer.surface_format(),
            None, // output_depth_format
            1, // msaa_samples
            true, // dithering
        );

        let egui_state = egui_winit::State::new(
            egui_context.clone(),
            ViewportId::ROOT,
            window,
            Some(1.0),
            None,
            None,
        );

        Ok(Self {
            egui_context,
            egui_renderer,
            egui_state,
            show_stats: RefCell::new(config.show_fps),
            show_performance: RefCell::new(config.show_frame_time),
            show_memory: RefCell::new(config.show_memory),
            show_debug_info: RefCell::new(config.show_draw_calls),
            show_settings: RefCell::new(false),
            frame_history: Vec::with_capacity(120),
            frame_time_history: Vec::with_capacity(120),
            max_history: 120,
        })
    }

    /// Handle winit events
    pub fn handle_event(&mut self, event: &winit::event::WindowEvent, window: &winit::window::Window) -> bool {
        self.egui_state.on_window_event(window, event).consumed
    }

    /// Update and render debug UI
    pub fn render(
        &mut self,
        frame: &crate::graphics::renderer::Frame,
        time: &Time,
        config: &mut DebugConfig,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        window: &winit::window::Window,
        encoder: &mut CommandEncoder,
        hud: SwimHud,
    ) -> Result<()> {
        // Update history
        self.frame_history.push(time.fps);
        self.frame_time_history.push(time.frame_time_ms);

        if self.frame_history.len() > self.max_history {
            self.frame_history.remove(0);
        }
        if self.frame_time_history.len() > self.max_history {
            self.frame_time_history.remove(0);
        }

        // Begin egui frame - extract data needed for closure to avoid borrow conflict
        let raw_input = self.egui_state.take_egui_input(window);
        let _time = *time;
        let _config = config.clone();

        let full_output = self.egui_context.run(raw_input, move |ctx| {
            draw_swim_hud(ctx, hud);
        });

        // Handle platform output
        self.egui_state.handle_platform_output(window, full_output.platform_output);

        // Paint and render
        let paint_jobs = self.egui_context.tessellate(full_output.shapes, full_output.pixels_per_point);

        // Upload textures
        for (id, image_delta) in full_output.textures_delta.set {
            self.egui_renderer.update_texture(
                device,
                queue,
                id,
                &image_delta,
            );
        }

        let surface_config = frame.surface_texture.texture.size();
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [surface_config.width, surface_config.height],
            pixels_per_point: window.scale_factor() as f32,
        };

        // Update buffers first (doesn't need render pass)
        self.egui_renderer.update_buffers(
            device,
            queue,
            encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        // Render egui - use a wrapper to satisfy lifetime requirements
        // We create a temporary struct that holds the render pass and implements the required trait
        struct RenderPassWrapper<'a> {
            pass: RenderPass<'a>,
        }

        impl<'a> std::ops::Deref for RenderPassWrapper<'a> {
            type Target = RenderPass<'a>;
            fn deref(&self) -> &Self::Target {
                &self.pass
            }
        }

        impl<'a> std::ops::DerefMut for RenderPassWrapper<'a> {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.pass
            }
        }

        // Create render pass and wrap it
        let mut render_pass = RenderPassWrapper {
            pass: encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Debug UI Pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &frame.view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            }),
        };

        // SAFETY: We're extending the lifetime of the render pass to 'static.
        // This is safe because the wrapper is used immediately and dropped before the encoder.
        // The 'static requirement is a limitation of egui_wgpu's API.
        let render_pass: &mut RenderPassWrapper<'static> = unsafe { std::mem::transmute(&mut render_pass) };

        self.egui_renderer.render(render_pass, &paint_jobs, &screen_descriptor);

        // Cleanup old textures
        for id in full_output.textures_delta.free {
            self.egui_renderer.free_texture(&id);
        }

        Ok(())
    }

    #[allow(dead_code)]
    fn draw_ui(&mut self, ctx: &Context, time: &Time, config: &mut DebugConfig) {
        // Main menu bar
        TopBottomPanel::top("menu_bar").show(ctx, |ui| {
            menu::bar(ui, |ui| {
                ui.menu_button("Debug", |ui| {
                    if ui.button("Stats").clicked() {
                        *self.show_stats.borrow_mut() = !*self.show_stats.borrow();
                        // ui.close();
                    }
                    if ui.button("Performance").clicked() {
                        *self.show_performance.borrow_mut() = !*self.show_performance.borrow();
                        // ui.close();
                    }
                    if ui.button("Memory").clicked() {
                        *self.show_memory.borrow_mut() = !*self.show_memory.borrow();
                        // ui.close();
                    }
                    if ui.button("Settings").clicked() {
                        *self.show_settings.borrow_mut() = !*self.show_settings.borrow();
                        // ui.close();
                    }
                    ui.separator();
                    if ui.button("Reload Shaders").clicked() {
                        // Trigger shader reload
                        // ui.close();
                    }
                });

                ui.menu_button("View", |ui| {
                    if ui.button("Wireframe").clicked() {
                        config.wireframe = !config.wireframe;
                        // ui.close();
                    }
                    if ui.button("Show Collision").clicked() {
                        config.show_collision = !config.show_collision;
                        // ui.close();
                    }
                    if ui.button("Show NavMesh").clicked() {
                        config.show_navmesh = !config.show_navmesh;
                        // ui.close();
                    }
                });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    egui::Label::new(format!("FPS: {:.1}", time.fps)).ui(ui);
                });
            });
        });

        // Stats panel
        let mut show_stats = self.show_stats.borrow_mut().clone();
        if show_stats {
            egui::Window::new("Statistics")
                .open(&mut show_stats)
                .default_pos([10.0, 40.0])
                .show(ctx, |ui| {
                    ui.heading("Frame Stats");
                    ui.separator();

                    egui::Grid::new("stats_grid").num_columns(2).show(ui, |ui| {
                        ui.label("FPS:");
                        ui.label(format!("{:.1}", time.fps));
                        ui.end_row();

                        ui.label("Frame Time:");
                        ui.label(format!("{:.2} ms", time.frame_time_ms));
                        ui.end_row();

                        ui.label("Frame:");
                        ui.label(format!("{}", time.frame));
                        ui.end_row();

                        ui.label("Fixed Steps:");
                        ui.label(format!("{}", time.fixed_step));
                        ui.end_row();

                        ui.label("Time Scale:");
                        ui.label(format!("{:.2}", time.time_scale));
                        ui.end_row();

                        ui.label("Total Time:");
                        ui.label(format!("{:.1} s", time.total_seconds()));
                        ui.end_row();
                    });

                    ui.separator();
                    ui.heading("Renderer Stats");
                    // Would add draw calls, triangle count, etc.
                });
            *self.show_stats.borrow_mut() = show_stats;
        }

        // Performance panel
        let mut show_performance = self.show_performance.borrow_mut().clone();
        if show_performance {
            egui::Window::new("Performance")
                .open(&mut show_performance)
                .default_pos([10.0, 250.0])
                .show(ctx, |ui| {
                    ui.heading("FPS History");
                    ui.separator();

                    // Simple text display instead of plot
                    if let Some(&last_fps) = self.frame_history.last() {
                        ui.label(format!("Current FPS: {:.1}", last_fps));
                    }
                    if let Some(&_avg_fps) = self.frame_history.last() {
                        let avg = self.frame_history.iter().sum::<f32>() / self.frame_history.len() as f32;
                        ui.label(format!("Avg FPS: {:.1}", avg));
                    }
                    if let Some(&last_ft) = self.frame_time_history.last() {
                        ui.label(format!("Frame Time: {:.2} ms", last_ft));
                    }
                    if let Some(&_avg_ft) = self.frame_time_history.last() {
                        let avg = self.frame_time_history.iter().sum::<f32>() / self.frame_time_history.len() as f32;
                        ui.label(format!("Avg Frame Time: {:.2} ms", avg));
                    }
                });
            *self.show_performance.borrow_mut() = show_performance;
        }

        // Memory panel
        let mut show_memory = self.show_memory.borrow_mut().clone();
        if show_memory {
            egui::Window::new("Memory")
                .open(&mut show_memory)
                .default_pos([10.0, 500.0])
                .show(ctx, |ui| {
                    ui.heading("Memory Usage");
                    ui.separator();

                    // Would query actual memory usage from renderer
                    egui::Grid::new("memory_grid").num_columns(2).show(ui, |ui| {
                        ui.label("GPU Memory:");
                        ui.label("N/A");
                        ui.end_row();

                        ui.label("CPU Memory:");
                        ui.label("N/A");
                        ui.end_row();

                        ui.label("Texture Memory:");
                        ui.label("N/A");
                        ui.end_row();

                        ui.label("Buffer Memory:");
                        ui.label("N/A");
                        ui.end_row();
                    });
                });
            *self.show_memory.borrow_mut() = show_memory;
        }

        // Settings panel
        let mut show_settings = self.show_settings.borrow_mut().clone();
        if show_settings {
            egui::Window::new("Settings")
                .open(&mut show_settings)
                .default_size([300.0, 400.0])
                .show(ctx, |ui| {
                    ui.heading("Graphics Settings");
                    ui.separator();

                    egui::CollapsingHeader::new("Rendering")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.checkbox(&mut config.wireframe, "Wireframe");
                            ui.checkbox(&mut config.show_collision, "Show Collision");
                            ui.checkbox(&mut config.show_navmesh, "Show NavMesh");
                        });

                    egui::CollapsingHeader::new("Debug")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.checkbox(&mut config.show_fps, "Show FPS");
                            ui.checkbox(&mut config.show_frame_time, "Show Frame Time");
                            ui.checkbox(&mut config.show_memory, "Show Memory");
                            ui.checkbox(&mut config.show_draw_calls, "Show Draw Calls");
                        });

                    ui.separator();
                    ui.heading("Input Settings");
                    // Mouse sensitivity, key bindings, etc.
                });
            *self.show_settings.borrow_mut() = show_settings;
        }

        // Debug info overlay (compact, always visible)
        if config.show_fps || config.show_frame_time || config.show_draw_calls {
            egui::Window::new("Debug Info")
                .fixed_pos([10.0, 10.0])
                .collapsible(false)
                .resizable(false)
                .title_bar(false)
                .frame(egui::Frame::none().fill(egui::Color32::from_black_alpha(180)))
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        if config.show_fps {
                            ui.colored_label(
                                if time.fps >= 55.0 { egui::Color32::GREEN }
                                else if time.fps >= 30.0 { egui::Color32::YELLOW }
                                else { egui::Color32::RED },
                                format!("FPS: {:.1}", time.fps)
                            );
                        }
                        if config.show_frame_time {
                            ui.label(format!("| {:.2} ms", time.frame_time_ms));
                        }
                        if config.show_draw_calls {
                            ui.label("| Draw Calls: N/A");
                        }
                    });
                });
        }
    }

    /// Resize handler
    pub fn resize(&mut self, _width: u32, _height: u32) {
        // Egui handles resize automatically via screen_descriptor
    }
}

/// Debug UI state for persistent settings
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DebugUIState {
    pub show_stats: bool,
    pub show_performance: bool,
    pub show_memory: bool,
    pub show_settings: bool,
    pub window_positions: std::collections::HashMap<String, [f32; 2]>,
}

impl Default for DebugUIState {
    fn default() -> Self {
        Self {
            show_stats: true,
            show_performance: false,
            show_memory: false,
            show_settings: false,
            window_positions: Default::default(),
        }
    }
}