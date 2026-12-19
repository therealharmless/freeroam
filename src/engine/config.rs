//! Configuration system

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub window: WindowConfig,
    pub graphics: GraphicsConfig,
    pub audio: AudioConfig,
    pub gameplay: GameplayConfig,
    pub debug: DebugConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub fullscreen: bool,
    pub resizable: bool,
    pub maximized: bool,
    pub visible: bool,
    pub cursor_visible: bool,
    pub cursor_grabbed: bool,
    pub vsync: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphicsConfig {
    pub backend: GraphicsBackend,
    pub msaa_samples: u32,
    pub max_frames_in_flight: u32,
    pub shader_hot_reload: bool,
    pub enable_debug_markers: bool,
    pub texture_anisotropy: u32,
    pub shadow_map_size: u32,
    pub cascade_count: u32,
    pub vsync: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GraphicsBackend {
    Auto,
    Vulkan,
    Dx12,
    Metal,
    Gl,
    WebGpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub master_volume: f32,
    pub music_volume: f32,
    pub sfx_volume: f32,
    pub voice_volume: f32,
    pub sample_rate: u32,
    pub buffer_size: u32,
    pub enable_hrtf: bool,
    pub max_sources: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameplayConfig {
    pub fov: f32,
    pub mouse_sensitivity: f32,
    pub controller_sensitivity: f32,
    pub invert_y: bool,
    pub show_hud: bool,
    pub show_subtitles: bool,
    pub difficulty: Difficulty,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Difficulty {
    Easy,
    Normal,
    Hard,
    Realistic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugConfig {
    pub show_fps: bool,
    pub show_frame_time: bool,
    pub show_memory: bool,
    pub show_draw_calls: bool,
    pub wireframe: bool,
    pub show_collision: bool,
    pub show_navmesh: bool,
    pub log_level: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            window: WindowConfig::default(),
            graphics: GraphicsConfig::default(),
            audio: AudioConfig::default(),
            gameplay: GameplayConfig::default(),
            debug: DebugConfig::default(),
        }
    }
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "FreeRoam".to_string(),
            width: 1920,
            height: 1080,
            fullscreen: false,
            vsync: true,
            resizable: true,
            maximized: false,
            visible: true,
            cursor_visible: false,
            cursor_grabbed: true,
        }
    }
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        #[cfg(target_os = "windows")]
        let backend = GraphicsBackend::Dx12;
        #[cfg(not(target_os = "windows"))]
        let backend = GraphicsBackend::Auto;

        Self {
            backend,
            msaa_samples: 4,
            max_frames_in_flight: 2,
            shader_hot_reload: true,
            enable_debug_markers: true,
            texture_anisotropy: 16,
            shadow_map_size: 2048,
            cascade_count: 4,
            vsync: true,
        }
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            master_volume: 1.0,
            music_volume: 0.7,
            sfx_volume: 1.0,
            voice_volume: 1.0,
            sample_rate: 48000,
            buffer_size: 1024,
            enable_hrtf: true,
            max_sources: 256,
        }
    }
}

impl Default for GameplayConfig {
    fn default() -> Self {
        Self {
            fov: 75.0,
            mouse_sensitivity: 1.0,
            controller_sensitivity: 1.0,
            invert_y: false,
            show_hud: true,
            show_subtitles: true,
            difficulty: Difficulty::Normal,
        }
    }
}

impl Default for DebugConfig {
    fn default() -> Self {
        Self {
            show_fps: true,
            show_frame_time: true,
            show_memory: false,
            show_draw_calls: true,
            wireframe: false,
            show_collision: false,
            show_navmesh: false,
            log_level: "info".to_string(),
        }
    }
}

impl Config {
    pub fn load(path: Option<&PathBuf>) -> anyhow::Result<Self> {
        if let Some(path) = path {
            if path.exists() {
                let content = std::fs::read_to_string(path)?;
                return Ok(ron::from_str(&content)?);
            }
        }
        Ok(Self::default())
    }

    pub fn save(&self, path: &PathBuf) -> anyhow::Result<()> {
        let content = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())?;
        std::fs::write(path, content)?;
        Ok(())
    }
}