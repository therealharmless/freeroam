//! Main application loop and initialization

use crate::engine::{Config, Time};
use crate::graphics::{Renderer, camera::{CameraController, CameraInput, Vec2}};
use crate::ui::debug_overlay::DebugOverlay;
use crate::assets::AssetManager;
use wgpu;
use winit::{
    application::ApplicationHandler,
    event::{WindowEvent, DeviceEvent, ElementState, KeyEvent, MouseButton},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{PhysicalKey, KeyCode},
    window::{CursorGrabMode, Window, WindowAttributes, WindowId},
};
use anyhow::Result;
use futures::executor::block_on;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{info, error};

/// Main application struct
pub struct App {
    config: Config,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    debug_overlay: Option<DebugOverlay>,
    asset_manager: Option<AssetManager>,
    time: Time,
    fixed_accumulator: Duration,
    last_frame_time: Instant,
    running: bool,
    minimized: bool,

    // Camera and input
    camera_controller: CameraController,
    camera_input: CameraInput,
    #[allow(dead_code)]
    last_mouse_position: Option<winit::dpi::PhysicalPosition<f64>>,
    cursor_captured: bool,
}

impl App {
    /// Create a new application instance
    pub fn new() -> Result<Self> {
        let config = Config::load(None)?;

        Ok(Self {
            config,
            window: None,
            renderer: None,
            debug_overlay: None,
            asset_manager: None,
            time: Time::new(),
            fixed_accumulator: Duration::ZERO,
            last_frame_time: Instant::now(),
            running: true,
            minimized: false,

            // Camera and input
            camera_controller: CameraController::default(),
            camera_input: CameraInput::default(),
            last_mouse_position: None,
            cursor_captured: false,
        })
    }

    /// Run the application main loop
    pub fn run(mut self) -> Result<()> {
        info!("Initializing event loop");

        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);

        // Run the event loop - this takes ownership of self
        event_loop.run_app(&mut self)?;

        Ok(())
    }

    /// Initialize window and renderer (called on Resumed event)
    fn init_window_and_renderer(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        // Fit the window inside the primary monitor (at most 90% of it)
        let mut width = self.config.window.width;
        let mut height = self.config.window.height;
        if let Some(monitor) = event_loop.primary_monitor() {
            let max_w = monitor.size().width * 9 / 10;
            let max_h = monitor.size().height * 9 / 10;
            if width > max_w || height > max_h {
                let scale = (max_w as f32 / width as f32).min(max_h as f32 / height as f32);
                width = (width as f32 * scale) as u32;
                height = (height as f32 * scale) as u32;
            }
        }

        let window_attrs = WindowAttributes::default()
            .with_title(&self.config.window.title)
            .with_inner_size(winit::dpi::PhysicalSize::new(width, height))
            .with_fullscreen(if self.config.window.fullscreen {
                Some(winit::window::Fullscreen::Borderless(None))
            } else {
                None
            })
            .with_resizable(self.config.window.resizable)
            .with_maximized(self.config.window.maximized)
            .with_visible(self.config.window.visible);

        let window = Arc::new(event_loop.create_window(window_attrs)?);

        // Center the window on the primary monitor
        if let Some(monitor) = event_loop.primary_monitor() {
            let monitor_size = monitor.size();
            let monitor_pos = monitor.position();
            let window_size = window.outer_size();
            let x = monitor_pos.x + (monitor_size.width.saturating_sub(window_size.width) / 2) as i32;
            let y = monitor_pos.y + (monitor_size.height.saturating_sub(window_size.height) / 2) as i32;
            window.set_outer_position(winit::dpi::PhysicalPosition::new(x, y));
        }

        // Set cursor state
        self.cursor_captured = self.config.window.cursor_grabbed;
        if self.cursor_captured {
            if window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                let _ = window.set_cursor_grab(CursorGrabMode::Confined);
            }
            window.set_cursor_visible(false);
        } else {
            window.set_cursor_visible(self.config.window.cursor_visible);
        }

        // Initialize renderer
        let renderer = block_on(Renderer::new(
            window.clone(),
            &self.config.graphics,
        ))?;

        // Initialize camera controller with the renderer's camera
        self.camera_controller = CameraController::default();
        self.camera_controller.mode = crate::graphics::camera::CameraMode::Free;
        self.camera_controller.rotation_speed = 0.0022 * self.config.gameplay.mouse_sensitivity;

        // Initialize debug overlay
        let debug_overlay = DebugOverlay::new(&renderer, &self.config.debug)?;

        // Initialize asset manager
        let asset_manager = AssetManager::new(&renderer)?;

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.debug_overlay = Some(debug_overlay);
        self.asset_manager = Some(asset_manager);
        self.last_frame_time = Instant::now();

        info!("Window and renderer initialized successfully");
        Ok(())
    }

    /// Main update loop
    fn update(&mut self) -> Result<()> {
        let now = Instant::now();
        let frame_time = now - self.last_frame_time;
        self.last_frame_time = now;

        self.time.update(frame_time);
        self.fixed_accumulator += frame_time;

        // Fixed timestep updates (physics, gameplay)
        while self.time.should_fixed_update(self.fixed_accumulator) {
            self.fixed_update()?;
            self.time.consume_fixed_delta(&mut self.fixed_accumulator);
        }

        // Variable timestep updates (rendering, UI)
        self.variable_update()?;

        Ok(())
    }

    /// Fixed timestep update (60 Hz)
    fn fixed_update(&mut self) -> Result<()> {
        // Physics simulation
        // Gameplay logic
        // AI updates
        Ok(())
    }

    /// Variable timestep update
    fn variable_update(&mut self) -> Result<()> {
        // Update camera from keyboard/mouse input
        let dt = self.time.delta_seconds().min(0.1);
        if let Some(renderer) = &mut self.renderer {
            if self.cursor_captured {
                self.camera_controller.update(renderer.camera_mut(), dt, &self.camera_input);
            }
        }
        // Mouse motion is relative per frame; reset it after use
        self.camera_input.mouse_delta = Vec2::ZERO;
        self.camera_input.scroll_delta = 0.0;

        // Update animations
        // Prepare render data
        Ok(())
    }

    /// Render a frame
    fn render(&mut self) -> Result<()> {
        if self.minimized {
            return Ok(());
        }

        let Some(renderer) = &mut self.renderer else { return Ok(()) };
        let Some(window) = &self.window else { return Ok(()) };
        let Some(debug_overlay) = &mut self.debug_overlay else { return Ok(()) };

        // Get device and queue as Arc before begin_frame to avoid borrow conflicts
        let device = renderer.device_arc();
        let queue = renderer.queue_arc();

        // Begin frame
        let frame = renderer.begin_frame()?;

        // Render scene
        renderer.render_scene(&frame, &self.time)?;

        // Create command encoder for debug overlay
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Debug UI Encoder"),
        });

        // Render debug overlay
        debug_overlay.render(
            &frame,
            &self.time,
            &mut self.config.debug,
            &device,
            &queue,
            window,
            &mut encoder,
        )?;

        // End frame
        renderer.end_frame(frame)?;

        Ok(())
    }

    /// Handle window events
    fn handle_window_event(&mut self, event: WindowEvent, event_loop: &ActiveEventLoop) {
        let Some(renderer) = &mut self.renderer else { return };
        let Some(debug_overlay) = &mut self.debug_overlay else { return };
        let Some(window) = self.window.clone() else { return };

        // Let debug overlay handle events first
        if debug_overlay.handle_event(&event, &window) {
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                info!("Close requested");
                self.running = false;
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if size.width == 0 || size.height == 0 {
                    self.minimized = true;
                } else {
                    self.minimized = false;
                    renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, inner_size_writer: _ } => {
                // Handle DPI changes
                info!("Scale factor changed: {}", scale_factor);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.render() {
                    error!("Render error: {}", e);
                }
                // Request next frame
                window.request_redraw();
            }
            WindowEvent::KeyboardInput { event: key_event, .. } => {
                self.handle_keyboard_input(key_event);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Right {
                    self.camera_input.right_mouse_down = state == ElementState::Pressed;
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                self.camera_input.scroll_delta += scroll;
            }
            WindowEvent::CursorMoved { position: _position, .. } => {
                // Mouse look uses raw motion from DeviceEvent::MouseMotion
            }
            WindowEvent::Focused(focused) => {
                info!("Window focused: {}", focused);
                if focused && self.cursor_captured {
                    if window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                        let _ = window.set_cursor_grab(CursorGrabMode::Confined);
                    }
                    window.set_cursor_visible(false);
                } else if !focused {
                    // Do not keep stale key state while the window is not focused
                    self.clear_movement_keys();
                }
            }
            _ => {}
        }
    }

    /// Set or release mouse capture for camera look
    fn set_cursor_captured(&mut self, capture: bool) {
        if let Some(window) = &self.window {
            if capture {
                if window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                    let _ = window.set_cursor_grab(CursorGrabMode::Confined);
                }
                window.set_cursor_visible(false);
            } else {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                window.set_cursor_visible(true);
            }
        }
        self.cursor_captured = capture;
        if !capture {
            self.clear_movement_keys();
        }
    }

    /// Clear all movement input flags
    fn clear_movement_keys(&mut self) {
        self.camera_input.forward = false;
        self.camera_input.backward = false;
        self.camera_input.left = false;
        self.camera_input.right = false;
        self.camera_input.up = false;
        self.camera_input.down = false;
        self.camera_input.sprint = false;
        self.camera_input.right_mouse_down = false;
        self.camera_input.mouse_delta = Vec2::ZERO;
    }

    /// Update a movement flag for a key. Returns true when the key is a movement key.
    fn set_movement_key(&mut self, key: KeyCode, pressed: bool) -> bool {
        match key {
            KeyCode::KeyW | KeyCode::ArrowUp => self.camera_input.forward = pressed,
            KeyCode::KeyS | KeyCode::ArrowDown => self.camera_input.backward = pressed,
            KeyCode::KeyA | KeyCode::ArrowLeft => self.camera_input.left = pressed,
            KeyCode::KeyD | KeyCode::ArrowRight => self.camera_input.right = pressed,
            KeyCode::Space => self.camera_input.up = pressed,
            KeyCode::KeyC | KeyCode::ControlLeft => self.camera_input.down = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => self.camera_input.sprint = pressed,
            _ => return false,
        }
        true
    }

    /// Handle keyboard input
    fn handle_keyboard_input(&mut self, event: KeyEvent) {
        if let PhysicalKey::Code(code) = event.physical_key {
            let pressed = event.state == ElementState::Pressed;
            if code == KeyCode::Escape && pressed && !event.repeat {
                // Release the mouse so the user can use the UI; press again to recapture
                self.set_cursor_captured(!self.cursor_captured);
                return;
            }
            if self.set_movement_key(code, pressed) {
                return;
            }
        }
        match (event.physical_key, event.state) {
            (PhysicalKey::Code(KeyCode::F1), ElementState::Pressed) => {
                self.config.debug.show_fps = !self.config.debug.show_fps;
            }
            (PhysicalKey::Code(KeyCode::F2), ElementState::Pressed) => {
                self.config.debug.wireframe = !self.config.debug.wireframe;
                if let Some(renderer) = &mut self.renderer {
                    renderer.set_wireframe(self.config.debug.wireframe);
                }
            }
            (PhysicalKey::Code(KeyCode::F3), ElementState::Pressed) => {
                self.config.debug.show_collision = !self.config.debug.show_collision;
            }
            (PhysicalKey::Code(KeyCode::F4), ElementState::Pressed) => {
                self.config.debug.show_navmesh = !self.config.debug.show_navmesh;
            }
            (PhysicalKey::Code(KeyCode::F5), ElementState::Pressed) => {
                // Reload shaders
                if let Some(renderer) = &mut self.renderer {
                    if let Err(e) = renderer.reload_shaders() {
                        error!("Shader reload failed: {}", e);
                    } else {
                        info!("Shaders reloaded");
                    }
                }
            }
            (PhysicalKey::Code(KeyCode::F11), ElementState::Pressed) => {
                if let Some(window) = &self.window {
                    let fullscreen = window.fullscreen().is_some();
                    window.set_fullscreen(if fullscreen { None } else { Some(winit::window::Fullscreen::Borderless(None)) });
                }
            }
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            if let Err(e) = self.init_window_and_renderer(event_loop) {
                error!("Failed to initialize: {}", e);
                event_loop.exit();
            }
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Window suspended (e.g. on mobile)
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        self.handle_window_event(event, event_loop);
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        // Handle raw device events (mouse motion, gamepad, etc.)
        match event {
            DeviceEvent::MouseMotion { delta } => {
                // Raw mouse movement for camera control (only while the cursor is captured)
                if self.cursor_captured {
                    self.camera_input.mouse_delta.x += delta.0 as f32;
                    self.camera_input.mouse_delta.y += delta.1 as f32;
                }
            }
            DeviceEvent::Key(_raw_key_event) => {
                // Raw keyboard input
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Main loop iteration - update and request redraw
        if self.running {
            if let Err(e) = self.update() {
                error!("Update error: {}", e);
                self.running = false;
            }

            if let Some(window) = &self.window {
                window.request_redraw();
            }
        } else if let Some(_window) = &self.window {
            // Exit cleanly
            // event_loop.exit() would be called from CloseRequested
        }
    }
}