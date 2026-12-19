//! Windows platform-specific implementation

use crate::engine::config::GraphicsBackend;
use anyhow::Result;
use std::path::PathBuf;
use tracing::info;

/// Windows platform initialization
pub fn init() -> anyhow::Result<()> {
    info!("Initializing Windows platform");

    // Set up Windows-specific paths
    setup_paths()?;

    // Initialize COM for DirectX
    unsafe {
        let hr = windows::Win32::System::Com::CoInitializeEx(
            None,
            windows::Win32::System::Com::COINIT_MULTITHREADED,
        );
        if hr.is_err() {
            return Err(anyhow::anyhow!("Failed to initialize COM: {:?}", hr));
        }
    }

    // Set process DPI awareness (simplified)
    #[cfg(target_os = "windows")]
    unsafe {
        // Try to set DPI awareness - use SetProcessDPIAware for basic support
        use windows::Win32::UI::WindowsAndMessaging::*;
        let _ = SetProcessDPIAware();
    }

    Ok(())
}

fn setup_paths() -> Result<()> {
    // Get local app data for game data
    let local_app_data = dirs::data_local_dir()
        .ok_or_else(|| anyhow::anyhow!("Could not get local app data directory"))?;

    let game_data_dir = local_app_data.join("GTAStyleGame");
    std::fs::create_dir_all(&game_data_dir)?;

    // Set environment variable for game data path
    std::env::set_var("GTA_STYLE_GAME_DATA", &game_data_dir);

    Ok(())
}

/// Get preferred graphics backend for Windows
pub fn preferred_graphics_backend() -> GraphicsBackend {
    // Check for DirectX 12 support
    if dx12_supported() {
        GraphicsBackend::Dx12
    } else if vulkan_supported() {
        GraphicsBackend::Vulkan
    } else {
        GraphicsBackend::Auto
    }
}

fn dx12_supported() -> bool {
    // Check if DX12 is available
    // In practice, would use DXGI to check adapter support
    true // Windows 10+ has DX12
}

fn vulkan_supported() -> bool {
    // Check if Vulkan is available
    // Would query Vulkan instance
    true
}

/// Windows-specific file dialogs
pub fn open_file_dialog(_filter: &str) -> Option<PathBuf> {
    // Would use Windows File Dialog (IFileDialog)
    None
}

pub fn save_file_dialog(_filter: &str) -> Option<PathBuf> {
    // Would use Windows File Dialog (IFileDialog)
    None
}

/// Windows-specific message box
pub fn show_message_box(title: &str, message: &str, flags: u32) -> i32 {
    unsafe {
        let title_wide = encode_wide(title);
        let message_wide = encode_wide(message);
        windows::Win32::UI::WindowsAndMessaging::MessageBoxW(
            None,
            windows::core::PCWSTR::from_raw(message_wide.as_ptr()),
            windows::core::PCWSTR::from_raw(title_wide.as_ptr()),
            windows::Win32::UI::WindowsAndMessaging::MESSAGEBOX_STYLE(flags),
        ).0 as i32
    }
}

fn encode_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Windows high-resolution timer
pub struct HighResolutionTimer {
    frequency: i64,
    start: i64,
}

impl HighResolutionTimer {
    pub fn new() -> Self {
        let mut frequency = 0i64;
        unsafe {
            let _ = windows::Win32::System::Performance::QueryPerformanceFrequency(&mut frequency);
        }

        let mut start = 0i64;
        unsafe {
            let _ = windows::Win32::System::Performance::QueryPerformanceCounter(&mut start);
        }

        Self { frequency, start }
    }

    pub fn elapsed_seconds(&self) -> f64 {
        let mut current = 0i64;
        unsafe {
            let _ = windows::Win32::System::Performance::QueryPerformanceCounter(&mut current);
        }
        (current - self.start) as f64 / self.frequency as f64
    }

    pub fn elapsed_millis(&self) -> f64 {
        self.elapsed_seconds() * 1000.0
    }
}

/// Windows gamepad (XInput) support (requires Win32_Gaming feature)
#[cfg(feature = "xinput")]
pub mod xinput {
    use windows::Win32::Gaming::XInput::*;
    use glam::Vec2;

    pub const MAX_CONTROLLERS: u32 = 4;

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
        pub left_thumb: bool,
        pub right_thumb: bool,
        pub dpad_up: bool,
        pub dpad_down: bool,
        pub dpad_left: bool,
        pub dpad_right: bool,
        pub start: bool,
        pub back: bool,
    }

    pub fn get_state(controller_index: u32) -> Option<GamepadState> {
        if controller_index >= MAX_CONTROLLERS {
            return None;
        }

        let mut state = XINPUT_STATE::default();
        let result = unsafe { XInputGetState(controller_index, &mut state) };

        if result != 0 {
            return None; // Not connected
        }

        let gp = state.Gamepad;

        Some(GamepadState {
            connected: true,
            left_stick: Vec2::new(
                (gp.sThumbLX as f32 / 32767.0).clamp(-1.0, 1.0),
                (gp.sThumbLY as f32 / 32767.0).clamp(-1.0, 1.0),
            ),
            right_stick: Vec2::new(
                (gp.sThumbRX as f32 / 32767.0).clamp(-1.0, 1.0),
                (gp.sThumbRY as f32 / 32767.0).clamp(-1.0, 1.0),
            ),
            left_trigger: gp.bLeftTrigger as f32 / 255.0,
            right_trigger: gp.bRightTrigger as f32 / 255.0,
            buttons: GamepadButtons {
                a: (gp.wButtons.0 & XINPUT_GAMEPAD_A.0) != 0,
                b: (gp.wButtons.0 & XINPUT_GAMEPAD_B.0) != 0,
                x: (gp.wButtons.0 & XINPUT_GAMEPAD_X.0) != 0,
                y: (gp.wButtons.0 & XINPUT_GAMEPAD_Y.0) != 0,
                left_shoulder: (gp.wButtons.0 & XINPUT_GAMEPAD_LEFT_SHOULDER.0) != 0,
                right_shoulder: (gp.wButtons.0 & XINPUT_GAMEPAD_RIGHT_SHOULDER.0) != 0,
                left_thumb: (gp.wButtons.0 & XINPUT_GAMEPAD_LEFT_THUMB.0) != 0,
                right_thumb: (gp.wButtons.0 & XINPUT_GAMEPAD_RIGHT_THUMB.0) != 0,
                dpad_up: (gp.wButtons.0 & XINPUT_GAMEPAD_DPAD_UP.0) != 0,
                dpad_down: (gp.wButtons.0 & XINPUT_GAMEPAD_DPAD_DOWN.0) != 0,
                dpad_left: (gp.wButtons.0 & XINPUT_GAMEPAD_DPAD_LEFT.0) != 0,
                dpad_right: (gp.wButtons.0 & XINPUT_GAMEPAD_DPAD_RIGHT.0) != 0,
                start: (gp.wButtons.0 & XINPUT_GAMEPAD_START.0) != 0,
                back: (gp.wButtons.0 & XINPUT_GAMEPAD_BACK.0) != 0,
            },
        })
    }

    pub fn set_vibration(controller_index: u32, left_motor: f32, right_motor: f32) {
        if controller_index >= MAX_CONTROLLERS {
            return;
        }

        let vibration = XINPUT_VIBRATION {
            wLeftMotorSpeed: (left_motor.clamp(0.0, 1.0) * 65535.0) as u16,
            wRightMotorSpeed: (right_motor.clamp(0.0, 1.0) * 65535.0) as u16,
        };

        unsafe {
            XInputSetState(controller_index, &vibration);
        }
    }
}

/// Windows audio (WASAPI) helpers
pub mod wasapi {
    use windows::Win32::Media::Audio::*;
    use windows::Win32::System::Com::*;

    pub fn init_audio_client() -> anyhow::Result<IAudioClient> {
        // Initialize COM
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr.is_err() {
            return Err(anyhow::anyhow!("Failed to initialize COM: {:?}", hr));
        }

        // Get default audio endpoint
        let enumerator: IMMDeviceEnumerator = unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)? };
        let endpoint = unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eConsole)? };

        // Activate audio client
        let client: IAudioClient = unsafe { endpoint.Activate(CLSCTX_ALL, None)? };

        Ok(client)
    }
}