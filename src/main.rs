//! FreeRoam - Main Entry Point
//!
//! A GTA-inspired open-world game and engine built in Rust with wgpu.

use freeroam::App;
use anyhow::Result;

fn main() -> Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    tracing::info!("Starting FreeRoam v0.1.0");

    // Create and run application
    let mut app = App::new()?;
    app.run()?;

    tracing::info!("Shutting down gracefully");
    Ok(())
}