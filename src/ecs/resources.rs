//! ECS Resources

use crate::graphics::Renderer;
use crate::physics::world::PhysicsWorld;
use crate::audio::mixer::AudioMixer;
use crate::assets::manager::AssetManager;
use crate::ai::navmesh::NavMesh;
use crate::world::streaming::WorldStreamer;
use crate::engine::time::Time;
use crate::engine::config::Config;
use glam::Vec3;
use std::collections::HashMap;
use std::sync::Arc;
use wgpu::{Device, Queue, TextureView};
use slotmap::SlotMap;

slotmap::new_key_type! { pub struct ResourceId; }

/// Time resource
pub type TimeResource = Time;

/// Input resource
#[derive(Debug, Default)]
pub struct InputResource {
    pub keys: HashMap<KeyCode, KeyState>,
    pub mouse_position: glam::Vec2,
    pub mouse_delta: glam::Vec2,
    pub mouse_buttons: HashMap<MouseButton, KeyState>,
    pub scroll_delta: f32,
    pub gamepads: HashMap<u32, GamepadState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyCode {
    // Letters
    A, B, C, D, E, F, G, H, I, J, K, L, M,
    N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    // Numbers
    Digit0, Digit1, Digit2, Digit3, Digit4,
    Digit5, Digit6, Digit7, Digit8, Digit9,
    // Function keys
    F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
    // Special
    Escape, Tab, CapsLock, ShiftLeft, ShiftRight,
    ControlLeft, ControlRight, AltLeft, AltRight,
    Space, Enter, Backspace, Delete, Insert,
    Home, End, PageUp, PageDown,
    ArrowUp, ArrowDown, ArrowLeft, ArrowRight,
    // Numpad
    Numpad0, Numpad1, Numpad2, Numpad3, Numpad4,
    Numpad5, Numpad6, Numpad7, Numpad8, Numpad9,
    NumpadAdd, NumpadSubtract, NumpadMultiply, NumpadDivide, NumpadEnter, NumpadDecimal,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KeyState {
    Released,
    Pressed,
    Held,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Forward,
    Back,
}

#[derive(Debug, Clone)]
pub struct GamepadState {
    pub connected: bool,
    pub left_stick: glam::Vec2,
    pub right_stick: glam::Vec2,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub buttons: HashMap<GamepadButton, KeyState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GamepadButton {
    South, East, West, North,
    LeftShoulder, RightShoulder,
    LeftTrigger, RightTrigger,
    Select, Start,
    LeftThumb, RightThumb,
    DPadUp, DPadDown, DPadLeft, DPadRight,
}

/// Graphics settings resource
#[derive(Debug, Clone)]
pub struct GraphicsSettings {
    pub vsync: bool,
    pub msaa_samples: u32,
    pub shadow_quality: ShadowQuality,
    pub texture_quality: TextureQuality,
    pub lod_bias: f32,
    pub view_distance: f32,
    pub fov: f32,
    pub motion_blur: bool,
    pub depth_of_field: bool,
    pub bloom: bool,
    pub ssao: bool,
    pub ssr: bool,
    pub taa: bool,
    pub fxaa: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShadowQuality {
    Low,
    Medium,
    High,
    Ultra,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TextureQuality {
    Low,
    Medium,
    High,
    Ultra,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            vsync: true,
            msaa_samples: 4,
            shadow_quality: ShadowQuality::High,
            texture_quality: TextureQuality::High,
            lod_bias: 0.0,
            view_distance: 1000.0,
            fov: 75.0,
            motion_blur: true,
            depth_of_field: true,
            bloom: true,
            ssao: true,
            ssr: false,
            taa: true,
            fxaa: true,
        }
    }
}

/// Game state resource
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GameState {
    MainMenu,
    Loading,
    Playing,
    Paused,
    Settings,
    GameOver,
    Credits,
}

/// Player stats resource
#[derive(Debug, Clone)]
pub struct PlayerStats {
    pub health: f32,
    pub max_health: f32,
    pub armor: f32,
    pub max_armor: f32,
    pub stamina: f32,
    pub max_stamina: f32,
    pub money: i64,
    pub score: i64,
    pub wanted_level: u8,
    pub current_weapon: u32,
    pub ammo: HashMap<u32, i32>,
    pub position: glam::Vec3,
    pub rotation: glam::Quat,
    pub in_vehicle: bool,
    pub vehicle_entity: Option<u64>,
}

impl Default for PlayerStats {
    fn default() -> Self {
        Self {
            health: 100.0,
            max_health: 100.0,
            armor: 0.0,
            max_armor: 100.0,
            stamina: 100.0,
            max_stamina: 100.0,
            money: 0,
            score: 0,
            wanted_level: 0,
            current_weapon: 0,
            ammo: HashMap::new(),
            position: glam::Vec3::ZERO,
            rotation: glam::Quat::IDENTITY,
            in_vehicle: false,
            vehicle_entity: None,
        }
    }
}

/// World state resource
#[derive(Debug, Clone)]
pub struct WorldState {
    pub time_of_day: f32,        // 0.0 - 1.0
    pub weather: WeatherType,
    pub weather_intensity: f32,
    pub wind: glam::Vec3,
    pub gravity: glam::Vec3,
    pub active_missions: Vec<String>,
    pub completed_missions: Vec<String>,
    pub discovered_locations: Vec<String>,
    pub gang_territories: HashMap<String, f32>, // territory -> control
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeatherType {
    Clear,
    Cloudy,
    Rain,
    Thunderstorm,
    Snow,
    Fog,
    Sandstorm,
}

impl Default for WorldState {
    fn default() -> Self {
        Self {
            time_of_day: 0.5,
            weather: WeatherType::Clear,
            weather_intensity: 0.0,
            wind: glam::Vec3::ZERO,
            gravity: glam::Vec3::new(0.0, -9.81, 0.0),
            active_missions: Vec::new(),
            completed_missions: Vec::new(),
            discovered_locations: Vec::new(),
            gang_territories: HashMap::new(),
        }
    }
}

/// Resource manager for global resources
pub struct ResourceManager {
    resources: HashMap<ResourceId, Box<dyn std::any::Any + Send + Sync>>,
    renderer: Option<Renderer>,
    physics_world: Option<PhysicsWorld>,
    audio_mixer: Option<AudioMixer>,
    asset_manager: Option<AssetManager>,
    nav_mesh: Option<NavMesh>,
    world_streamer: Option<WorldStreamer>,
}

impl ResourceManager {
    pub fn new() -> Self {
        Self {
            resources: HashMap::new(),
            renderer: None,
            physics_world: None,
            audio_mixer: None,
            asset_manager: None,
            nav_mesh: None,
            world_streamer: None,
        }
    }

    pub fn set_renderer(&mut self, renderer: Renderer) {
        self.renderer = Some(renderer);
    }

    pub fn renderer(&self) -> Option<&Renderer> {
        self.renderer.as_ref()
    }

    pub fn renderer_mut(&mut self) -> Option<&mut Renderer> {
        self.renderer.as_mut()
    }

    pub fn set_physics_world(&mut self, physics_world: PhysicsWorld) {
        self.physics_world = Some(physics_world);
    }

    pub fn physics_world(&self) -> Option<&PhysicsWorld> {
        self.physics_world.as_ref()
    }

    pub fn physics_world_mut(&mut self) -> Option<&mut PhysicsWorld> {
        self.physics_world.as_mut()
    }

    pub fn set_audio_mixer(&mut self, audio_mixer: AudioMixer) {
        self.audio_mixer = Some(audio_mixer);
    }

    pub fn audio_mixer(&self) -> Option<&AudioMixer> {
        self.audio_mixer.as_ref()
    }

    pub fn audio_mixer_mut(&mut self) -> Option<&mut AudioMixer> {
        self.audio_mixer.as_mut()
    }

    pub fn set_asset_manager(&mut self, asset_manager: AssetManager) {
        self.asset_manager = Some(asset_manager);
    }

    pub fn asset_manager(&self) -> Option<&AssetManager> {
        self.asset_manager.as_ref()
    }

    pub fn asset_manager_mut(&mut self) -> Option<&mut AssetManager> {
        self.asset_manager.as_mut()
    }

    pub fn set_nav_mesh(&mut self, nav_mesh: NavMesh) {
        self.nav_mesh = Some(nav_mesh);
    }

    pub fn nav_mesh(&self) -> Option<&NavMesh> {
        self.nav_mesh.as_ref()
    }

    pub fn nav_mesh_mut(&mut self) -> Option<&mut NavMesh> {
        self.nav_mesh.as_mut()
    }

    pub fn set_world_streamer(&mut self, world_streamer: WorldStreamer) {
        self.world_streamer = Some(world_streamer);
    }

    pub fn world_streamer(&self) -> Option<&WorldStreamer> {
        self.world_streamer.as_ref()
    }

    pub fn world_streamer_mut(&mut self) -> Option<&mut WorldStreamer> {
        self.world_streamer.as_mut()
    }

    /// Add a generic resource
    pub fn add_resource<T: Send + Sync + 'static>(&mut self, resource: T) -> ResourceId {
        let id = ResourceId::default();
        self.resources.insert(id, Box::new(resource));
        id
    }

    /// Get a resource
    pub fn get_resource<T: Send + Sync + 'static>(&self, id: ResourceId) -> Option<&T> {
        self.resources.get(&id)?.downcast_ref::<T>()
    }

    /// Get mutable resource
    pub fn get_resource_mut<T: Send + Sync + 'static>(&mut self, id: ResourceId) -> Option<&mut T> {
        self.resources.get_mut(&id)?.downcast_mut::<T>()
    }

    /// Remove resource
    pub fn remove_resource<T: Send + Sync + 'static>(&mut self, id: ResourceId) -> Option<T> {
        self.resources.remove(&id)?.downcast::<T>().ok().map(|b| *b)
    }
}

/// Frame graph resource for rendering
pub struct FrameGraph {
    pub passes: Vec<RenderPass>,
    pub resources: HashMap<String, FrameGraphResource>,
}

pub struct RenderPass {
    pub name: String,
    pub read_resources: Vec<String>,
    pub write_resources: Vec<String>,
    pub execute: Box<dyn FnOnce(&mut RenderContext) + Send + Sync>,
}

impl std::fmt::Debug for RenderPass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderPass")
            .field("name", &self.name)
            .field("read_resources", &self.read_resources)
            .field("write_resources", &self.write_resources)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct FrameGraphResource {
    pub name: String,
    pub resource_type: FrameGraphResourceType,
    pub size: Option<(u32, u32)>,
    pub format: Option<TextureFormat>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FrameGraphResourceType {
    Texture,
    Buffer,
    RenderTarget,
    DepthStencil,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TextureFormat {
    R8Unorm,
    Rg8Unorm,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    R16Float,
    Rg16Float,
    Rgba16Float,
    R32Float,
    Rg32Float,
    Rgba32Float,
    Depth32Float,
    Depth24PlusStencil8,
}

pub struct RenderContext {
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    pub encoder: wgpu::CommandEncoder,
    pub resources: HashMap<String, wgpu::TextureView>,
}

impl std::fmt::Debug for RenderContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderContext")
            .field("resources", &self.resources.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Profiling resource
pub struct Profiler {
    pub scopes: Vec<ProfileScope>,
    pub current_frame: u64,
    pub frame_times: Vec<f32>,
    pub gpu_times: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ProfileScope {
    pub name: String,
    pub start_time: f64,
    pub end_time: Option<f64>,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
}

impl Profiler {
    pub fn new() -> Self {
        Self {
            scopes: Vec::new(),
            current_frame: 0,
            frame_times: Vec::with_capacity(120),
            gpu_times: Vec::with_capacity(120),
        }
    }

    pub fn begin_scope(&mut self, name: &str) -> usize {
        let scope = ProfileScope {
            name: name.to_string(),
            start_time: 0.0, // Would use high-res timer
            end_time: None,
            parent: None,
            children: Vec::new(),
        };
        let index = self.scopes.len();
        self.scopes.push(scope);
        index
    }

    pub fn end_scope(&mut self, index: usize) {
        if let Some(scope) = self.scopes.get_mut(index) {
            scope.end_time = Some(0.0); // Would use high-res timer
        }
    }

    pub fn frame_time(&self) -> f32 {
        self.frame_times.last().copied().unwrap_or(0.0)
    }

    pub fn average_frame_time(&self) -> f32 {
        if self.frame_times.is_empty() {
            return 0.0;
        }
        self.frame_times.iter().sum::<f32>() / self.frame_times.len() as f32
    }
}

/// Settings resource
pub struct SettingsResource {
    pub graphics: GraphicsSettings,
    pub audio: AudioSettings,
    pub gameplay: GameplaySettings,
    pub controls: ControlSettings,
    pub accessibility: AccessibilitySettings,
}

#[derive(Debug, Clone)]
pub struct AudioSettings {
    pub master_volume: f32,
    pub music_volume: f32,
    pub sfx_volume: f32,
    pub voice_volume: f32,
    pub enable_hrtf: bool,
    pub speaker_config: SpeakerConfig,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeakerConfig {
    Stereo,
    Quad,
    Surround5_1,
    Surround7_1,
    Headphones,
}

#[derive(Debug, Clone)]
pub struct GameplaySettings {
    pub difficulty: Difficulty,
    pub auto_save: bool,
    pub auto_aim: bool,
    pub subtitles: bool,
    pub haptic_feedback: bool,
    pub vibration: bool,
    pub camera_shake: bool,
    pub motion_blur: bool,
    pub inverted_y: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Difficulty {
    Easy,
    Normal,
    Hard,
    Realistic,
}

#[derive(Debug, Clone)]
pub struct ControlSettings {
    pub mouse_sensitivity: f32,
    pub controller_sensitivity: f32,
    pub invert_y: bool,
    pub key_bindings: HashMap<String, KeyCode>,
    pub controller_bindings: HashMap<String, GamepadButton>,
    pub dead_zone: f32,
}

#[derive(Debug, Clone)]
pub struct AccessibilitySettings {
    pub color_blind_mode: ColorBlindMode,
    pub high_contrast: bool,
    pub large_text: bool,
    pub screen_reader: bool,
    pub reduce_motion: bool,
    pub hold_to_crouch: bool,
    pub toggle_aim: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColorBlindMode {
    None,
    Protanopia,
    Deuteranopia,
    Tritanopia,
    Achromatopsia,
}

/// Debug resource
pub struct DebugResource {
    pub show_fps: bool,
    pub show_frame_time: bool,
    pub show_memory: bool,
    pub show_draw_calls: bool,
    pub show_physics: bool,
    pub show_navmesh: bool,
    pub show_ai: bool,
    pub wireframe: bool,
    pub show_bounds: bool,
    pub log_level: String,
    pub profiler_enabled: bool,
}

impl Default for DebugResource {
    fn default() -> Self {
        Self {
            show_fps: true,
            show_frame_time: true,
            show_memory: false,
            show_draw_calls: true,
            show_physics: false,
            show_navmesh: false,
            show_ai: false,
            wireframe: false,
            show_bounds: false,
            log_level: "info".to_string(),
            profiler_enabled: true,
        }
    }
}