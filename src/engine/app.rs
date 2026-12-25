//! Main application loop and initialization

use crate::engine::{Config, Time};
use crate::graphics::{Renderer, camera::{CameraInput, Vec2}};
use crate::gameplay::player::{Player, PlayerInput};
use glam::{Quat, Vec3};
use crate::ui::debug_overlay::{DebugOverlay, SwimHud};
use crate::assets::AssetManager;
use crate::graphics::terrain::{HeightmapSampler, TerrainConfig};
use crate::physics::chunk_stream::ChunkPhysics;
use crate::physics::world::{PhysicsConfig, PhysicsWorld};
use crate::world::chunk_format::FileChunkProvider;
use crate::world::map::WorldMap;
use crate::world::object_stream::ChunkObjectStreamer;
use crate::world::origin::FloatingOrigin;
use crate::world::elevation::{RealElevation, DEFAULT_ELEVATION_CONFIG};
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
use tracing::{info, error, warn};

/// Main application struct
pub struct App {
    config: Config,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    debug_overlay: Option<DebugOverlay>,
    asset_manager: Option<AssetManager>,
    physics_world: Option<PhysicsWorld>,
    world_map: Option<WorldMap>,
    chunk_objects: Option<ChunkObjectStreamer>,
    chunk_physics: Option<ChunkPhysics>,
    origin: FloatingOrigin,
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
    // Smoothed camera depth below the water surface for the post blend
    underwater_depth_smooth: f32,
    // Last water state and last in-water position, to emit entry and exit splashes
    was_in_water: bool,
    last_water_pos: Option<Vec3>,
    // Ocean buoys: (absolute x, absolute z, water level)
    buoys: Vec<crate::gameplay::ocean::Buoy>,
    #[allow(dead_code)]
    last_mouse_position: Option<winit::dpi::PhysicalPosition<f64>>,
    cursor_captured: bool,

    // Optional performance budget logging: set FREEROAM_STATS=1
    stats_enabled: bool,
    stats_window_start: Instant,
    stats_frames: u32,
    stats_update_frames: u32,
    stats_update_ns: u64,
    stats_fixed_ns: u64,
    stats_variable_ns: u64,
    stats_render_ns: u64,
}

/// How far ahead of the swimmer to look for a reachable shore, in meters.
const SWIM_EXIT_PROBE_DISTANCE: f32 = 0.8;

/// True when an environment flag is set to an enabled value (`1`, `true`, `yes`, `on`).
/// Unset, empty, `0`, `false`, `no` and `off` keep the flag disabled.
fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name)
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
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
            chunk_objects: None,
            chunk_physics: None,
            origin: FloatingOrigin::new(),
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
            underwater_depth_smooth: 0.0,
            was_in_water: false,
            last_water_pos: None,
            buoys: Vec::new(),
            last_mouse_position: None,
            cursor_captured: false,

            stats_enabled: env_flag_enabled("FREEROAM_STATS"),
            stats_window_start: Instant::now(),
            stats_frames: 0,
            stats_update_frames: 0,
            stats_update_ns: 0,
            stats_fixed_ns: 0,
            stats_variable_ns: 0,
            stats_render_ns: 0,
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

        // Terrain heightmap: real elevation when available, procedural fallback otherwise.
        let terrain_cfg = TerrainConfig::default();
        let heightmap = match RealElevation::load(std::path::Path::new(DEFAULT_ELEVATION_CONFIG)) {
            Ok(real) => {
                info!(
                    "Real elevation loaded: {} ({}x{}, sea level {:.1} m, heights {:.1}..{:.1} m, world X {:.0}..{:.0} Z {:.0}..{:.0})",
                    real.name(),
                    real.width(),
                    real.height(),
                    real.sea_level(),
                    real.min_height(),
                    real.max_height(),
                    real.origin()[0],
                    real.origin()[0] + real.size_m()[0],
                    real.origin()[1],
                    real.origin()[1] + real.size_m()[1],
                );
                if let Some(attribution) = real.attribution() {
                    info!("Elevation data: {}", attribution);
                }
                HeightmapSampler::from_real(real)
            }
            Err(e) => {
                warn!("Real elevation unavailable ({}); using procedural terrain fallback", e);
                HeightmapSampler::new(terrain_cfg.tile_size, terrain_cfg.height_scale)
            }
        };
        info!(
            "Terrain heightmap ready: sea level {:.1} m, {} source",
            heightmap.sea_level(),
            if heightmap.is_real_elevation() { "real elevation" } else { "procedural fallback" }
        );

        // Initialize renderer
        let mut renderer = block_on(Renderer::new_with_heightmap(
            window.clone(),
            &self.config.graphics,
            heightmap.clone(),
        ))?;

        // Initialize debug overlay
        let debug_overlay = DebugOverlay::new(&renderer, &self.config.debug)?;

        // Initialize asset manager
        let mut asset_manager = AssetManager::new(&renderer)?;

        // World map: same tiling as the terrain (256 m tiles, 65 x 65 grid, water at the sampler sea level)
        let mut world_map = WorldMap::from_sampler(
            terrain_cfg.tile_size,
            terrain_cfg.tile_resolution,
            2,
            heightmap,
        );
        // File-backed chunks: when assets/chunks exists, chunk files are loaded and
        // missing coordinates fall back to the terrain generator.
        let chunk_dir = std::path::Path::new("assets/chunks");
        if chunk_dir.is_dir() {
            world_map = world_map.with_chunk_provider(Arc::new(FileChunkProvider::new(chunk_dir)));
            info!("Chunk files enabled: {}", chunk_dir.display());
        } else {
            info!("Chunk files: {} not found, generating chunks from terrain", chunk_dir.display());
        }

        // Preload the modelled region's road and sign textures and prepare chunk object streaming.
        info!("Map layout: {}", world_map.layout().summary());
        let mut chunk_objects = ChunkObjectStreamer::new(world_map.layout(), &mut asset_manager);
        info!("Chunk object streamer ready: {} material texture(s)", chunk_objects.texture_count());

        // Ocean buoy markers near the west bay: visible goals for swimmers.
        let buoys = crate::gameplay::ocean::place_buoys(
            &crate::gameplay::ocean::BUOY_SITES,
            crate::gameplay::ocean::BUOY_MIN_DEPTH,
            |x, z| (world_map.water_level_at(x, z), world_map.height_at(x, z)),
        );
        if let Err(e) = renderer.set_buoys(&buoys) {
            error!("Failed to place ocean buoys: {}", e);
        }
        info!("Ocean buoys placed: {} (sites in water at least {:.1} m deep)", buoys.len(), crate::gameplay::ocean::BUOY_MIN_DEPTH);

        // Floating origin: keep local coordinates near the spawn point, even when it is far from (0, 0).
        let spawn_x = 26.0_f32;
        let spawn_z = 113.0_f32;
        let mut origin = FloatingOrigin::new();
        origin.snap_to(Vec3::new(spawn_x, 0.0, spawn_z).as_dvec3());
        if origin.offset() != Vec3::ZERO {
            // The renderer's built-in test scene starts in absolute coordinates; move it into the local frame.
            renderer.rebase_origin(origin.offset());
        }
        info!(
            "Floating origin ready: local origin at ({:.0}, {:.0}), rebase distance {} m",
            origin.origin().x,
            origin.origin().z,
            origin.rebase_distance()
        );

        // Stream the initial map chunks now so models, player, objects and physics use
        // loaded chunk heights and water data from the first frame.
        let initial_focus = origin.absolute_vec3(renderer.camera.position);
        let initial_update = world_map.update(initial_focus);
        renderer.apply_map_update(&initial_update, &world_map);
        let (terrain_chunks, water_chunks) = renderer.chunk_render_counts();
        info!(
            "Chunk rendering data ready: {} terrain chunk(s), {} water chunk(s)",
            terrain_chunks,
            water_chunks
        );

        // General mesh path: load glTF models with their materials and draw them with the PBR and shadow pipelines
        {
            let model_path = std::path::Path::new("models/test_monument.gltf");
            match asset_manager.load_gltf(model_path) {
                Ok(handle) => {
                    if let Some(model) = asset_manager.get(handle) {
                        // Place the test model in front of the spawn point so it is in the default view
                        let model_x = 28.0;
                        let model_z = 106.0;
                        let model_y = renderer.ground_height(model_x, model_z);
                        let local = origin.to_local(Vec3::new(model_x, model_y, model_z));
                        let transform = glam::Mat4::from_translation(local);
                        match renderer.add_model(model, &asset_manager, transform) {
                            Ok(_) => info!(
                                "Test model loaded at ({}, {}, {}): {} mesh(es), {} material(s), {} vertices, {} indices",
                                model_x,
                                model_y,
                                model_z,
                                model.meshes.len(),
                                model.materials.len(),
                                model.meshes.iter().map(|m| m.vertices.len()).sum::<usize>(),
                                model.meshes.iter().map(|m| m.indices.len()).sum::<usize>()
                            ),
                            Err(e) => error!("Failed to add test model: {}", e),
                        }
                    }
                }
                Err(e) => error!("Failed to load test model: {}", e),
            }
        }

        // Textured multi-material test model drawn as one GPU-instanced batch (3 copies)
        {
            let model_path = std::path::Path::new("models/test_material_panel.gltf");
            match asset_manager.load_gltf(model_path) {
                Ok(handle) => {
                    if let Some(model) = asset_manager.get(handle) {
                        let placements = [(31.0_f32, 104.0_f32), (33.5, 105.0), (36.0, 106.0)];
                        let transforms: Vec<glam::Mat4> = placements
                            .iter()
                            .map(|&(x, z)| {
                                let y = renderer.ground_height(x, z);
                                glam::Mat4::from_translation(origin.to_local(Vec3::new(x, y, z)))
                            })
                            .collect();
                        match renderer.add_model_instanced(model, &asset_manager, &transforms) {
                            Ok(_) => info!(
                                "Material test model loaded: {} instance(s), {} mesh(es), {} material(s), {} vertices, {} indices",
                                transforms.len(),
                                model.meshes.len(),
                                model.materials.len(),
                                model.meshes.iter().map(|m| m.vertices.len()).sum::<usize>(),
                                model.meshes.iter().map(|m| m.indices.len()).sum::<usize>()
                            ),
                            Err(e) => error!("Failed to add material test model: {}", e),
                        }
                    }
                }
                Err(e) => error!("Failed to load material test model: {}", e),
            }
        }

        // Physics world: terrain heightfields and static object colliders stream with map chunks.
        let mut physics_world = PhysicsWorld::new(PhysicsConfig::default())?;
        let mut chunk_physics = ChunkPhysics::new();
        info!("Physics world ready: chunked terrain physics follows map chunks ({} initial bodies)", physics_world.body_count());

        // Spawn the player on the terrain near the hill with the test cubes (local coordinates)
        let spawn_abs = Vec3::new(spawn_x, world_map.height_at(spawn_x, spawn_z) + 0.5, spawn_z);
        let spawn = origin.to_local(spawn_abs);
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
        let car_abs = Vec3::new(car_x, world_map.height_at(car_x, car_z) + 1.2, car_z);
        let car_pos = origin.to_local(car_abs);
        player.spawn_vehicle(&mut physics_world, car_pos, Quat::IDENTITY)?;
        if let Some(state) = player.vehicle_state(&physics_world) {
            renderer.set_vehicle_marker(state.position, state.rotation);
        }
        info!("Vehicle parked at {:?} (terrain height {:.2}); press F near it to enter", car_pos, world_map.height_at(car_x, car_z));

        info!("World map ready: {} chunks loaded near {:?} (water level {:.1})", initial_update.loaded.len(), initial_focus, world_map.water_level());
        let origin_offset = origin.offset();
        chunk_objects.apply_update(&initial_update, &world_map, &mut asset_manager, origin_offset, &mut renderer);
        chunk_physics.apply_update(&initial_update, &world_map, |x, z| renderer.ground_height(x, z), origin_offset, &mut physics_world);

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.physics_world = Some(physics_world);
        self.world_map = Some(world_map);
        self.chunk_objects = Some(chunk_objects);
        self.chunk_physics = Some(chunk_physics);
        self.origin = origin;
        self.player = Some(player);
        self.buoys = buoys;
        self.debug_overlay = Some(debug_overlay);
        self.asset_manager = Some(asset_manager);
        self.last_frame_time = Instant::now();
        self.stats_window_start = Instant::now();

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

        let update_start = Instant::now();
        let mut fixed_ns = 0u64;

        // Fixed timestep updates (physics, gameplay)
        while self.time.should_fixed_update(self.fixed_accumulator) {
            let fixed_start = Instant::now();
            self.fixed_update()?;
            fixed_ns += fixed_start.elapsed().as_nanos() as u64;
            self.time.consume_fixed_delta(&mut self.fixed_accumulator);
        }

        // Variable timestep updates (rendering, UI)
        let variable_start = Instant::now();
        self.variable_update()?;
        let variable_ns = variable_start.elapsed().as_nanos() as u64;
        if self.stats_enabled {
            self.stats_update_frames += 1;
            self.stats_fixed_ns += fixed_ns;
            self.stats_variable_ns += variable_ns;
            self.stats_update_ns += update_start.elapsed().as_nanos() as u64;
        }

        Ok(())
    }

    /// Fixed timestep update (60 Hz)
    fn fixed_update(&mut self) -> Result<()> {
        let dt = self.time.fixed_delta_seconds().max(1.0 / 240.0);

        // Water at the player's feet drives wading and swimming. The surface height
        // includes the drawn wave so a swimmer bobs with the water.
        let now = self.time.total_seconds();
        let (water_depth, water_surface_y) = match (&self.player, &self.world_map) {
            (Some(player), Some(map)) => {
                let feet_abs = self.origin.absolute_vec3(player.position());
                (
                    map.water_depth_at(feet_abs.x, feet_abs.z),
                    crate::graphics::water::water_surface_height_at(
                        map.water_level_at(feet_abs.x, feet_abs.z),
                        feet_abs.x,
                        feet_abs.z,
                        now,
                    ),
                )
            }
            _ => (0.0, 0.0),
        };

        // Player input from the camera key state
        let space = self.camera_input.up;
        let move_direction = Vec3::new(
            (self.camera_input.right as i32 - self.camera_input.left as i32) as f32,
            0.0,
            (self.camera_input.forward as i32 - self.camera_input.backward as i32) as f32,
        );

        // Look ahead for a reachable shore when swimming toward land, so steep banks
        // and ledges up to the climb height can be climbed out onto.
        let climb_out = match (&self.player, &self.world_map) {
            (Some(player), Some(map)) if player.is_swimming() && move_direction.length_squared() > 0.0 => {
                let feet_abs = self.origin.absolute_vec3(player.position());
                crate::gameplay::player::swim_shore_probe(
                    feet_abs,
                    move_direction,
                    player.camera().rotation.x,
                    SWIM_EXIT_PROBE_DISTANCE,
                    player.swim_depth(),
                    player.swim_exit_climb_height(),
                    |x, z| (map.water_level_at(x, z), map.height_at(x, z)),
                )
                .map(|target_abs| self.origin.to_local(target_abs))
            }
            _ => None,
        };

        let input = PlayerInput {
            move_direction,
            jump: space && !self.jump_was_down,
            crouch: self.camera_input.down,
            sprint: self.camera_input.sprint,
            enter_vehicle: self.enter_vehicle_request,
            handbrake: space,
            gear_up: self.gear_up_request,
            gear_down: self.gear_down_request,
            water_depth,
            water_surface_y,
            // Space is held to swim up; crouch (C/Ctrl) is held to dive.
            rise: space,
            climb_out,
            ..Default::default()
        };
        self.jump_was_down = space;

        // Player update (character movement, camera follow) and physics step
        if let (Some(player), Some(physics)) = (&mut self.player, &mut self.physics_world) {
            player.update(physics, dt, &input);
            physics.step(dt, 1);
        }

        // Splash when the player enters or leaves the water (ripples on the surface).
        let mut splash: Option<(Vec3, f32)> = None;
        if let Some(player) = &self.player {
            let in_water = player.is_swimming() || player.is_wading();
            let feet_abs = self.origin.absolute_vec3(player.position());
            if in_water {
                self.last_water_pos = Some(feet_abs);
                if !self.was_in_water {
                    splash = Some((feet_abs, if player.is_swimming() { 1.0 } else { 0.6 }));
                }
            } else if self.was_in_water {
                // Splash where the player left the water, not on the dry shore.
                if let Some(pos) = self.last_water_pos.take() {
                    splash = Some((pos, 0.5));
                }
            }
            self.was_in_water = in_water;
        }
        if let (Some((pos, strength)), Some(renderer)) = (splash, self.renderer.as_mut()) {
            renderer.add_water_splash(pos.x, pos.z, strength);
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

        // Rebase the local world near the camera before streaming and rendering.
        self.update_floating_origin();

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
                        "pos=({:.2},{:.2},{:.2}) ground={} state={:?} dive={:.2} air={:.0} subm={} yaw={:.1} pitch={:.1} cursor={} veh={} keys=W{}A{}S{}D{} Sp{} Sh{} C{}",
                        p.x, p.y, p.z, player.is_on_ground(), player.character_state(), player.dive_depth(),
                        player.breath_fraction() * 100.0, player.is_head_underwater() as u8,
                        c.rotation.x.to_degrees(), c.rotation.y.to_degrees(), self.cursor_captured, player.is_in_vehicle() as u8,
                        self.camera_input.forward as u8, self.camera_input.left as u8, self.camera_input.backward as u8,
                        self.camera_input.right as u8, self.camera_input.up as u8, self.camera_input.sprint as u8, self.camera_input.down as u8,
                    );
                }
            }
        }

        // Stream map chunks around the absolute camera position: worker threads generate,
        // the main thread commits 2 per frame. Chunk streaming uses absolute coordinates, so a
        // floating-origin rebase does not change the focus or force chunk reloads.
        let camera_local = self.renderer.as_ref().map(|r| r.camera.position).unwrap_or(Vec3::ZERO);
        let focus_abs = self.origin.absolute_vec3(camera_local);
        let origin_offset = self.origin.offset();
        let map_update = match &mut self.world_map {
            Some(map) if self.renderer.is_some() => map.update_async(focus_abs, 2),
            _ => crate::world::map::MapUpdate::default(),
        };
        if !map_update.is_empty() {
            if let (Some(map), Some(renderer), Some(chunk_objects), Some(asset_manager)) =
                (&self.world_map, &mut self.renderer, &mut self.chunk_objects, &mut self.asset_manager)
            {
                renderer.apply_map_update(&map_update, map);
                chunk_objects.apply_update(&map_update, map, asset_manager, origin_offset, renderer);
            }
            if let (Some(map), Some(renderer), Some(chunk_physics), Some(physics_world)) =
                (&self.world_map, &self.renderer, &mut self.chunk_physics, &mut self.physics_world)
            {
                chunk_physics.apply_update(&map_update, map, |x, z| renderer.ground_height(x, z), origin_offset, physics_world);
            }
            if let Some(map) = &self.world_map {
                info!(
                    "Map chunks: loaded {}, unloaded {}, total {}, pending {}",
                    map_update.loaded.len(),
                    map_update.unloaded.len(),
                    map.loaded_count(),
                    map.pending_count()
                );
            }
        }

        // Update animations
        // Prepare render data
        Ok(())
    }

    /// Rebase the local world near the camera when it moves past the rebase distance.
    /// Moves physics bodies, the player's cached state, renderer transforms and camera by
    /// `-shift`, then writes the new local origin to logs. Absolute map streaming is unchanged.
    fn update_floating_origin(&mut self) {
        let Some(renderer) = &self.renderer else { return; };
        let abs_focus = self.origin.absolute(renderer.camera.position);
        let Some(shift) = self.origin.maybe_rebase(abs_focus) else { return; };

        if let Some(physics) = &mut self.physics_world {
            physics.translate_all(-shift);
        }
        if let Some(player) = &mut self.player {
            player.shift_local(shift);
        }
        if let Some(renderer) = &mut self.renderer {
            renderer.rebase_origin(shift);
        }

        // Refresh the markers from the shifted local positions.
        if let (Some(renderer), Some(player)) = (&mut self.renderer, &self.player) {
            renderer.set_player_marker(player.position() + Vec3::Y * 0.9);
            if let Some(physics) = &self.physics_world {
                if let Some(vehicle) = player.vehicle_state(physics) {
                    renderer.set_vehicle_marker(vehicle.position, vehicle.rotation);
                }
            }
        }

        info!(
            "Floating origin: rebased to ({:.0}, {:.0}) shift ({:.0}, {:.0}), count {}",
            self.origin.origin().x,
            self.origin.origin().z,
            shift.x,
            shift.z,
            self.origin.rebase_count()
        );
    }

    /// Render a frame
    fn render(&mut self) -> Result<()> {
        if self.minimized {
            return Ok(());
        }

        let world_origin = self.origin.offset();
        let Some(renderer) = &mut self.renderer else { return Ok(()) };
        let Some(window) = &self.window else { return Ok(()) };
        let Some(debug_overlay) = &mut self.debug_overlay else { return Ok(()) };

        // Get device and queue as Arc before begin_frame to avoid borrow conflicts
        let device = renderer.device_arc();
        let queue = renderer.queue_arc();

        // Underwater camera view: sample the water at the camera's absolute XZ.
        let camera_abs = self.origin.absolute_vec3(renderer.camera.position);
        let (raw_underwater_depth, water_column_depth) = match &self.world_map {
            Some(map) => {
                let water_level = map.water_level_at(camera_abs.x, camera_abs.z);
                let water_column = map.water_depth_at(camera_abs.x, camera_abs.z);
                let surface = crate::graphics::water::water_surface_height_at(
                    water_level,
                    camera_abs.x,
                    camera_abs.z,
                    self.time.total_seconds(),
                );
                (
                    crate::graphics::water::camera_underwater_depth(camera_abs.y, surface, water_column),
                    water_column,
                )
            }
            None => (0.0, 0.0),
        };
        // Blend the post effect over a short time near the surface; the water surface
        // uses the raw depth so it switches on the real crossing.
        let render_dt = self.time.delta_seconds().min(0.1);
        self.underwater_depth_smooth = crate::graphics::water::smooth_underwater_depth(
            self.underwater_depth_smooth,
            raw_underwater_depth,
            render_dt,
        );
        renderer.set_underwater_view(self.underwater_depth_smooth, water_column_depth, raw_underwater_depth);

        // Begin frame
        let frame = renderer.begin_frame()?;
        // Measure CPU render work after the surface acquire wait.
        let render_start = Instant::now();

        // Render scene
        renderer.render_scene(&frame, &self.time, world_origin)?;

        // Create command encoder for debug overlay
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Debug UI Encoder"),
        });

        // Swim display: depth below the surface, remaining air and distance to the nearest buoy.
        let buoy_distance_m = match (&self.player, &self.buoys) {
            (Some(player), buoys) if !buoys.is_empty() => {
                let player_abs = self.origin.absolute_vec3(player.position());
                crate::gameplay::ocean::nearest_buoy_distance(player_abs, buoys).unwrap_or(0.0)
            }
            _ => 0.0,
        };
        let hud = match &self.player {
            Some(player) => SwimHud {
                visible: player.is_swimming() || player.is_wading() || player.is_head_underwater(),
                depth_m: player.depth_below_surface(),
                air: player.breath_fraction(),
                underwater: player.is_head_underwater(),
                buoy_distance_m,
            },
            None => SwimHud::default(),
        };

        // Render debug overlay
        debug_overlay.render(
            &frame,
            &self.time,
            &mut self.config.debug,
            &device,
            &queue,
            window,
            &mut encoder,
            hud,
        )?;
        // Submit the UI commands before presenting the frame
        queue.submit(std::iter::once(encoder.finish()));

        // End frame
        renderer.end_frame(frame)?;
        self.record_render_stats(render_start.elapsed().as_nanos() as u64);

        Ok(())
    }

    /// Accumulate frame stage times and log a performance budget line about once per second.
    fn record_render_stats(&mut self, render_ns: u64) {
        if !self.stats_enabled {
            return;
        }
        self.stats_frames += 1;
        self.stats_render_ns += render_ns;

        let elapsed = self.stats_window_start.elapsed().as_secs_f32();
        if elapsed < 1.0 || self.stats_frames == 0 {
            return;
        }

        let frames = self.stats_frames as f64;
        let update_frames = self.stats_update_frames.max(1) as f64;
        let fps = frames / elapsed as f64;
        let frame_ms = elapsed as f64 * 1000.0 / frames;
        let budget_ok = frame_ms <= 16.67;
        let fixed_ms = self.stats_fixed_ns as f64 / update_frames / 1_000_000.0;
        let variable_ms = self.stats_variable_ns as f64 / update_frames / 1_000_000.0;
        let update_ms = self.stats_update_ns as f64 / update_frames / 1_000_000.0;
        let render_ms = self.stats_render_ns as f64 / frames / 1_000_000.0;
        let stats = self.renderer.as_ref().map(|r| r.frame_stats()).unwrap_or_default();

        info!(
            target: "stats",
            "fps={:.1} frame_ms={:.2} budget_60hz={} target_ms=16.67 update_ms={:.2} fixed_ms={:.2} variable_ms={:.2} render_ms={:.2} | terrain loaded={} drawn={} culled={} uploads={} lods={:?} draws={} tris={} shadow_draws={} shadow_tris={} | models batches={} drawn={} cull_frustum={} cull_distance={} lods={:?} opaque_draws={} blended_draws={} shadow_draws={} instances={} tris={} blended_tris={} shadow_tris={}",
            fps,
            frame_ms,
            if budget_ok { "PASS" } else { "FAIL" },
            update_ms,
            fixed_ms,
            variable_ms,
            render_ms,
            stats.terrain_tiles_loaded,
            stats.terrain_tiles_drawn,
            stats.terrain_tiles_culled,
            stats.terrain_uploads,
            stats.terrain_lods,
            stats.terrain_draw_calls,
            stats.terrain_triangles_drawn,
            stats.terrain_shadow_draw_calls,
            stats.terrain_shadow_triangles,
            stats.model_batches,
            stats.model_batches_drawn,
            stats.model_batches_culled_frustum,
            stats.model_batches_culled_distance,
            stats.model_lods_drawn,
            stats.model_opaque_draw_calls,
            stats.model_blended_draw_calls,
            stats.model_shadow_draw_calls,
            stats.model_instances_drawn,
            stats.model_triangles_drawn,
            stats.model_blended_triangles_drawn,
            stats.model_shadow_triangles,
        );

        self.stats_window_start = Instant::now();
        self.stats_frames = 0;
        self.stats_update_frames = 0;
        self.stats_update_ns = 0;
        self.stats_fixed_ns = 0;
        self.stats_variable_ns = 0;
        self.stats_render_ns = 0;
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