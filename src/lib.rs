//! FreeRoam Library
//!
//! A GTA-inspired open-world game and engine built in Rust with wgpu.

pub mod engine;
pub mod graphics;
pub mod audio;
pub mod physics;
pub mod gameplay;
pub mod ai;
pub mod world;
pub mod ui;
pub mod assets;
pub mod platform;
pub mod ecs;
pub mod utils;

/// Re-export commonly used types
pub use engine::App;
pub use engine::config::Config;
pub use graphics::Renderer;
pub use graphics::camera::Camera;
pub use ecs::World;
pub use ecs::Entity;
pub use ecs::components::{Transform, RigidBody};
pub use graphics::camera::Camera as CameraComponent;
pub use physics::world::{PhysicsWorld, PhysicsConfig, PhysicsLayer, BodyID};
pub use physics::vehicle::{VehiclePhysics, VehicleConfig, VehicleInput};
pub use physics::character::{CharacterController, CharacterConfig, CharacterInput};