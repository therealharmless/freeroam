//! Platform-specific code

pub mod windows;
pub mod linux;
pub mod macos;

#[cfg(target_os = "windows")]
pub use windows as current;

#[cfg(target_os = "linux")]
pub use linux as current;

#[cfg(target_os = "macos")]
pub use macos as current;