//! Main application loop and initialization

use crate::engine::{Config, Time};
use crate::graphics::{Renderer, camera::{CameraInput, Vec2}};
use crate::gameplay::player::{Player, PlayerInput};
use glam::{Quat, Vec3};
use crate::ui::debug_overlay::DebugOverlay;
use crate::assets::AssetManager;
use crate::graphics::terrain::{HeightmapSampler, TerrainConfig};
use crate::physics::world::{PhysicsConfig, PhysicsWorld};
use crate::world::map::WorldMap;
use crate::graphics::renderer::WATER_LEVEL;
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
    physics_world: Option<PhysicsWorld>,
    world_map: Option<WorldMap>,
    time: Time,
    fixed_accumulator: Duration,
    last_frame_time: Instant,
    running: bool,
    minimized: bool,

    // Player and input
    player: Option<Player>,
    camera_input: CameraInput,
    jump_was_down: bool,
    enter_vehicle_request: bool,
    gear_up_request: bool,
    gear_down_request: bool,
    trace_timer: f32,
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
            physics_world: None,
            world_map: None,
            time: Time::new(),
            fixed_accumulator: Duration::ZERO,
            last_frame_time: Instant::now(),
            running: true,
            minimized: false,

            // Player and input
            player: None,
            camera_input: CameraInput::default(),
            jump_was_down: false,
            enter_vehicle_request: false,
            gear_up_request: false,
            gear_down_request: false,
            trace_timer: 0.0,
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
        let mut renderer = block_on(Renderer::new(
            window.clone(),
            &self.config.graphics,
        ))?;

        // Initialize debug overlay
        let debug_overlay = DebugOverlay::new(&renderer, &self.config.debug)?;

        // Initialize asset manager
        let mut asset_manager = AssetManager::new(&renderer)?;

        // World map: same tiling as the terrain (256 m tiles, 65 x 65 grid, water at WATER_LEVEL)
        let terrain_cfg = TerrainConfig::default();
        let world_map = WorldMap::new(
            terrain_cfg.tile_size,
            terrain_cfg.height_scale,
            terrain_cfg.tile_size,
            terrain_cfg.tile_resolution,
            2,
            WATER_LEVEL,
        );

        // Preload the modelled region's road and sign textures with the asset loader.
        {
            let layout = world_map.layout();
            info!("Map layout: {}", layout.summary());
            let mut texture_paths: Vec<&str> = layout.roads.iter().map(|road| road.surface_texture).collect();
            texture_paths.extend(layout.signs.iter().map(|sign| sign.texture));
            texture_paths.sort_unstable();
            texture_paths.dedup();
            let mut loaded = 0usize;
            for rel_path in &texture_paths {
                match asset_manager.load::<crate::assets::manager::TextureAsset>(std::path::Path::new(rel_path)) {
                    Ok(_) => loaded += 1,
                    Err(e) => error!("Failed to load map texture {}: {}", rel_path, e),
                }
            }
            info!("Map textures loaded: {}/{} ({} roads, {} signs)", loaded, texture_paths.len(), layout.roads.len(), layout.signs.len());
        }

        // Physics world with one terrain heightfield around the origin (1024 m, 4 m cells)
        let mut physics_world = {
            let sampler = HeightmapSampler::new(terrain_cfg.tile_size, terrain_cfg.height_scale);
            let res = 257u32;
            let size = 1024.0f32;
            let mut heights = vec![0.0f32; (res * res) as usize];
            for iz in 0..res {
                for ix in 0..res {
                    let wx = (ix as f32 / (res - 1) as f32 - 0.5) * size;
                    let wz = (iz as f32 / (res - 1) as f32 - 0.5) * size;
                    heights[(iz * res + ix) as usize] = sampler.sample(wx, wz);
                }
            }
            let mut physics = PhysicsWorld::new(PhysicsConfig::default())?;
            physics.add_heightfield(&heights, res, res, size, 1.0);
            info!("Physics world ready: {} bodies, terrain heightfield {}x{} over {} m", physics.body_count(), res, res, size);
            physics
        };

        // Spawn the player on the terrain near the hill with the test cubes
        let mut world_map = world_map;
        let spawn_x = 26.0;
        let spawn_z = 113.0;
        let spawn = Vec3::new(spawn_x, world_map.height_at(spawn_x, spawn_z) + 0.5, spawn_z);
        let mut player = Player::new(&mut physics_world, spawn)?;
        player.camera_mut().set_aspect(renderer.camera.aspect);
        player.camera_mut().set_fov(70.0);
        renderer.camera.position = player.camera().position;
        renderer.camera.rotation = player.camera().rotation;
        renderer.camera.set_fov(player.camera().fov.to_degrees());
        renderer.set_player_marker(player.position() + Vec3::Y * 0.9);
        info!("Player spawned at {:?} (terrain height {:.2})", spawn, world_map.height_at(spawn_x, spawn_z));

        // Park a car a few meters to the right of the spawn point; press F next to it to get in
        let car_x = spawn_x + 7.0;
        let car_z = spawn_z;
        let car_pos = Vec3::new(car_x, world_map.height_at(car_x, car_z) + 1.2, car_z);
        player.spawn_vehicle(&mut physics_world, car_pos, Quat::IDENTITY)?;
        if let Some(state) = player.vehicle_state(&physics_world) {
            renderer.set_vehicle_marker(state.position, state.rotation);
        }
        info!("Vehicle parked at {:?} (terrain height {:.2}); press F near it to enter", car_pos, world_map.height_at(car_x, car_z));

        let initial_focus = renderer.camera.position;
        let initial_update = world_map.update(initial_focus);
        info!("World map ready: {} chunks loaded near {:?} (water level {})", initial_update.loaded.len(), initial_focus, WATER_LEVEL);

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.physics_world = Some(physics_world);
        self.world_map = Some(world_map);
        self.player = Some(player);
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
        let dt = self.time.fixed_delta_seconds().max(1.0 / 240.0);

        // Player input from the camera key state
        let space = self.camera_input.up;
        let input = PlayerInput {
            move_direction: Vec3::new(
                (self.camera_input.right as i32 - self.camera_input.left as i32) as f32,
                0.0,
                (self.camera_input.forward as i32 - self.camera_input.backward as i32) as f32,
            ),
            jump: space && !self.jump_was_down,
            crouch: self.camera_input.down,
            sprint: self.camera_input.sprint,
            enter_vehicle: self.enter_vehicle_request,
            handbrake: space,
            gear_up: self.gear_up_request,
            gear_down: self.gear_down_request,
            ..Default::default()
        };
        self.jump_was_down = space;

        // Player update (character movement, camera follow) and physics step
        if let (Some(player), Some(physics)) = (&mut self.player, &mut self.physics_world) {
            player.update(physics, dt, &input);
            physics.step(dt, 1);
        }
        self.enter_vehicle_request = false;
        self.gear_up_request = false;
        self.gear_down_request = false;
        Ok(())
    }

    /// Variable timestep update
    fn variable_update(&mut self) -> Result<()> {
        let dt = self.time.delta_seconds().min(0.1);

        // Mouse look turns the player camera; copy it to the renderer camera and move the player marker
        if let Some(renderer) = &mut self.renderer {
            if let Some(player) = &mut self.player {
                if self.cursor_captured {
                    let sens = 0.0022 * self.config.gameplay.mouse_sensitivity;
                    let d = self.camera_input.mouse_delta;
                    player.camera_mut().rotate(-d.x * sens, -d.y * sens);
                }
                player.camera_mut().set_aspect(renderer.camera.aspect);
                renderer.camera.position = player.camera().position;
                renderer.camera.rotation = player.camera().rotation;
                renderer.camera.set_fov(player.camera().fov.to_degrees());
                renderer.set_player_marker(player.position() + Vec3::Y * 0.9);
                if let Some(physics) = &self.physics_world {
                    if let Some(vehicle) = player.vehicle_state(physics) {
                        renderer.set_vehicle_marker(vehicle.position, vehicle.rotation);
                    }
                }
            }
        }
        // Mouse motion is relative per frame; reset it after use
        self.camera_input.mouse_delta = Vec2::ZERO;
        self.camera_input.scroll_delta = 0.0;

        // Optional player trace for control tests: set FREEROAM_TRACE=1
        if std::env::var_os("FREEROAM_TRACE").is_some() {
            self.trace_timer += dt;
            if self.trace_timer >= 0.2 {
                self.trace_timer = 0.0;
                if let Some(player) = &self.player {
                    let p = player.position();
                    let c = player.camera();
                    info!(
                        target: "trace",
                        "pos=({:.2},{:.2},{:.2}) ground={} state={:?} yaw={:.1} pitch={:.1} cursor={} veh={} keys=W{}A{}S{}D{} Sp{} Sh{} C{}",
                        p.x, p.y, p.z, player.is_on_ground(), player.character_state(),
                        c.rotation.x.to_degrees(), c.rotation.y.to_degrees(), self.cursor_captured, player.is_in_vehicle() as u8,
                        self.camera_input.forward as u8, self.camera_input.left as u8, self.camera_input.backward as u8,
                        self.camera_input.right as u8, self.camera_input.up as u8, self.camera_input.sprint as u8, self.camera_input.down as u8,
                    );
                }
            }
        }

        // Stream map chunks around the camera
        if let (Some(renderer), Some(map)) = (&self.renderer, &mut self.world_map) {
            let update = map.update(renderer.camera.position);
            if !update.is_empty() {
                info!("Map chunks: loaded {}, unloaded {}, total {}", update.loaded.len(), update.unloaded.len(), map.loaded_count());
            }
        }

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
        self.jump_was_down = false;
        self.enter_vehicle_request = false;
        self.gear_up_request = false;
        self.gear_down_request = false;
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
            if std::env::var_os("FREEROAM_TRACE").is_some() {
                info!(target: "key", "{:?} pressed={} repeat={}", code, pressed, event.repeat);
            }
            if code == KeyCode::Escape && pressed && !event.repeat {
                // Release the mouse so the user can use the UI; press again to recapture
                self.set_cursor_captured(!self.cursor_captured);
                return;
            }
            if code == KeyCode::KeyF && pressed && !event.repeat {
                // Enter or leave the car (next to the car when on foot)
                self.enter_vehicle_request = true;
                return;
            }
            if code == KeyCode::KeyE && pressed && !event.repeat {
                // Manual shift up in a vehicle (takes over the automatic gearbox)
                self.gear_up_request = true;
                return;
            }
            if code == KeyCode::KeyQ && pressed && !event.repeat {
                // Manual shift down in a vehicle
                self.gear_down_request = true;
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