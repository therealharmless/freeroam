//! macOS platform-specific implementation

use crate::engine::config::GraphicsBackend;
use anyhow::Result;
use std::path::PathBuf;
use tracing::{info, debug};

/// macOS platform initialization
pub fn init() -> Result<()> {
    info!("Initializing macOS platform");

    // Set up macOS-specific paths
    setup_paths()?;

    // Check for Metal support
    check_metal_support()?;

    Ok(())
}

fn setup_paths() -> Result<()> {
    // Use Application Support directory
    let home = dirs::home_dir()
        .ok_or_else(|| anyhow::anyhow!("Could not get home directory"))?;

    let app_support = home.join("Library/Application Support");
    let game_data_dir = app_support.join("GTAStyleGame");
    std::fs::create_dir_all(&game_data_dir)?;

    std::env::set_var("GTA_STYLE_GAME_DATA", &game_data_dir);

    Ok(())
}

fn check_metal_support() -> Result<()> {
    // Check macOS version for Metal support
    let output = std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output()?;

    if output.status.success() {
        let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
        info!("macOS version: {}", version);

        // Parse version (Metal requires 10.11+)
        if let Some(major_minor) = version.split('.').take(2).collect::<Vec<_>>().get(0..2) {
            if let (Ok(major), Ok(minor)) = (major_minor[0].parse::<u32>(), major_minor[1].parse::<u32>()) {
                if major > 10 || (major == 10 && minor >= 11) {
                    info!("Metal supported");
                    return Ok(());
                }
            }
        }
    }

    Err(anyhow::anyhow!("Metal not supported on this macOS version"))
}

/// Get preferred graphics backend for macOS
pub fn preferred_graphics_backend() -> GraphicsBackend {
    // Metal is preferred on macOS
    GraphicsBackend::Metal
}

/// macOS-specific file dialogs (using osascript)
pub fn open_file_dialog(filter: &str) -> Option<PathBuf> {
    let script = format!(
        r#"tell application "System Events" to choose file with prompt "Open File" of type {{"{}"}}"#,
        filter.replace('.', "")
    );

    let output = std::process::Command::new("osascript")
        .args(["-e", &script])
        .output()
        .ok()?;

    if output.status.success() {
        let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !path.is_empty() {
            return Some(PathBuf::from(path));
        }
    }

    None
}

pub fn save_file_dialog(filter: &str) -> Option<PathBuf> {
    let script = format!(
        r#"tell application "System Events" to choose file name with prompt "Save File" default name "untitled.{}"#,
        filter.replace('.', "")
    );

    let output = std::process::Command::new("osascript")
        .args(["-e", &script])
        .output()
        .ok()?;

    if output.status.success() {
        let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !path.is_empty() {
            return Some(PathBuf::from(path));
        }
    }

    None
}

/// macOS message box
pub fn show_message_box(title: &str, message: &str, _flags: u32) -> i32 {
    let script = format!(
        r#"display dialog "{}" with title "{}" buttons {{"OK"}} default button "OK""#,
        message.replace('"', "\\\""),
        title.replace('"', "\\\"")
    );

    let output = std::process::Command::new("osascript")
        .args(["-e", &script])
        .output();

    match output {
        Ok(output) => output.status.code().unwrap_or(0),
        Err(_) => 0,
    }
}

/// macOS gamepad support (using GameController framework)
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
        pub a: bool,
        pub b: bool,
        pub x: bool,
        pub y: bool,
        pub left_shoulder: bool,
        pub right_shoulder: bool,
        pub left_trigger_btn: bool,
        pub right_trigger_btn: bool,
        pub dpad_up: bool,
        pub dpad_down: bool,
        pub dpad_left: bool,
        pub dpad_right: bool,
        pub menu: bool,
        pub options: bool,
        pub left_thumb: bool,
        pub right_thumb: bool,
    }

    pub fn get_state(controller_index: usize) -> Option<GamepadState> {
        // Would use GameController framework
        // Placeholder implementation
        None
    }
}

/// macOS audio (Core Audio)
pub mod audio {
    pub fn get_default_output_device() -> Option<String> {
        // Query Core Audio for default output device
        None
    }

    pub fn set_default_output_device(_device_id: &str) -> anyhow::Result<()> {
        // Set default output device
        Ok(())
    }
}

/// macOS Metal helpers (requires objc2 and objc2-metal features)
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal {
    use objc2::rc::Retained;
    use objc2_metal::{MTLDevice, MTLCreateSystemDefaultDevice};

    pub fn create_device() -> Option<Retained<MTLDevice>> {
        unsafe { MTLCreateSystemDefaultDevice() }
    }

    pub fn device_name(device: &MTLDevice) -> String {
        unsafe { device.name().to_string() }
    }

    pub fn device_max_threads_per_threadgroup(device: &MTLDevice) -> (u64, u64, u64) {
        let tg = unsafe { device.maxThreadsPerThreadgroup() };
        (tg.width, tg.height, tg.depth)
    }
}