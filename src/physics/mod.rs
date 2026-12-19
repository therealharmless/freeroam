//! Physics system

pub mod world;
pub mod vehicle;
pub mod character;

pub use world::PhysicsWorld;
pub use vehicle::VehiclePhysics;
pub use character::CharacterController;