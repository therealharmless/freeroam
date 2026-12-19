//! Linux platform-specific implementation

use crate::engine::config::GraphicsBackend;
use anyhow::Result;
use std::path::PathBuf;
use tracing::{info, debug};

/// Linux platform initialization
pub fn init() -> Result<()> {
    info!("Initializing Linux platform");

    // Set up Linux-specific paths
    setup_paths()?;

    // Check for Wayland or X11
    detect_display_server()?;

    Ok(())
}

fn setup_paths() -> Result<()> {
    // Use XDG directories
    let data_dir = dirs::data_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".local/share")))
        .ok_or_else(|| anyhow::anyhow!("Could not get data directory"))?;

    let game_data_dir = data_dir.join("gta-style-game");
    std::fs::create_dir_all(&game_data_dir)?;

    std::env::set_var("GTA_STYLE_GAME_DATA", &game_data_dir);

    Ok(())
}

fn detect_display_server() -> Result<()> {
    if std::env::var("WAYLAND_DISPLAY").is_ok() {
        info!("Running on Wayland");
        std::env::set_var("DISPLAY_SERVER", "wayland");
    } else if std::env::var("DISPLAY").is_ok() {
        info!("Running on X11");
        std::env::set_var("DISPLAY_SERVER", "x11");
    } else {
        info!("No display server detected (headless?)");
        std::env::set_var("DISPLAY_SERVER", "none");
    }

    Ok(())
}

/// Get preferred graphics backend for Linux
pub fn preferred_graphics_backend() -> GraphicsBackend {
    // Vulkan is preferred on Linux
    if vulkan_supported() {
        GraphicsBackend::Vulkan
    } else {
        GraphicsBackend::Auto
    }
}

fn vulkan_supported() -> bool {
    // Check if Vulkan is available
    std::process::Command::new("vulkaninfo")
        .arg("--summary")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Linux-specific file dialogs (using zenity/kdialog)
pub fn open_file_dialog(filter: &str) -> Option<PathBuf> {
    // Try zenity first
    if let Ok(output) = std::process::Command::new("zenity")
        .args(["--file-selection", "--title=Open File", &format!("--file-filter={}", filter)])
        .output()
    {
        if output.status.success() {
            let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
        }
    }

    // Try kdialog
    if let Ok(output) = std::process::Command::new("kdialog")
        .args(["--getopenfilename", ".", filter])
        .output()
    {
        if output.status.success() {
            let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
        }
    }

    None
}

pub fn save_file_dialog(filter: &str) -> Option<PathBuf> {
    if let Ok(output) = std::process::Command::new("zenity")
        .args(["--file-selection", "--save", "--title=Save File", &format!("--file-filter={}", filter)])
        .output()
    {
        if output.status.success() {
            let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
        }
    }

    if let Ok(output) = std::process::Command::new("kdialog")
        .args(["--getsavefilename", ".", filter])
        .output()
    {
        if output.status.success() {
            let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
        }
    }

    None
}

/// Linux message box
pub fn show_message_box(title: &str, message: &str, _flags: u32) -> i32 {
    // Try zenity
    if let Ok(output) = std::process::Command::new("zenity")
        .args(["--info", "--title", title, "--text", message])
        .output()
    {
        return output.status.code().unwrap_or(0);
    }

    // Try kdialog
    if let Ok(output) = std::process::Command::new("kdialog")
        .args(["--msgbox", message, title])
        .output()
    {
        return output.status.code().unwrap_or(0);
    }

    0
}

/// Linux gamepad support (using SDL2 or evdev)
pub mod gamepad {
    use glam::Vec2;

    #[derive(Debug, Clone, Copy)]
    pub struct GamepadState {
        pub connected: bool,
        pub left_stick: Vec2,
        pub right_stick: Vec2,
        pub left_trigger: f32,
        pub right_trigger: f32,
        pub buttons: GamepadButtons,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GamepadButtons {
        pub south: bool,      // A / Cross
        pub east: bool,       // B / Circle
        pub west: bool,       // X / Square
        pub north: bool,      // Y / Triangle
        pub left_shoulder: bool,
        pub right_shoulder: bool,
        pub left_trigger_btn: bool,
        pub right_trigger_btn: bool,
        pub select: bool,
        pub start: bool,
        pub left_thumb: bool,
        pub right_thumb: bool,
        pub dpad_up: bool,
        pub dpad_down: bool,
        pub dpad_left: bool,
        pub dpad_right: bool,
    }

    pub fn get_state(device_id: u32) -> Option<GamepadState> {
        // Would use SDL2 or evdev to read gamepad state
        // Placeholder implementation
        None
    }
}

/// Linux audio (PipeWire/PulseAudio/ALSA)
pub mod audio {
    pub fn get_default_sink() -> Option<String> {
        // Query PipeWire/PulseAudio for default sink
        std::process::Command::new("pactl")
            .args(["get-default-sink"])
            .output()
            .ok()
            .and_then(|o| {
                if o.status.success() {
                    Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
                } else {
                    None
                }
            })
    }

    pub fn set_default_sink(name: &str) -> anyhow::Result<()> {
        let status = std::process::Command::new("pactl")
            .args(["set-default-sink", name])
            .status()?;
        if status.success() {
            Ok(())
        } else {
            Err(anyhow::anyhow!("Failed to set default sink"))
        }
    }
}