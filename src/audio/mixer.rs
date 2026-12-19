//! Audio mixer

use crate::audio::sources::AudioSource;
use anyhow::Result;
use std::collections::HashMap;
use tracing::{info, debug};

/// Audio mixer for managing multiple audio sources
pub struct AudioMixer {
    master_volume: f32,
    music_volume: f32,
    sfx_volume: f32,
    voice_volume: f32,
    sample_rate: u32,
    buffer_size: u32,
    sources: HashMap<u64, Box<dyn AudioSource>>,
    next_source_id: u64,
    buses: HashMap<String, AudioBus>,
}

#[derive(Debug, Clone)]
pub struct AudioBus {
    pub name: String,
    pub volume: f32,
    pub muted: bool,
    pub effects: Vec<AudioEffect>,
    pub send_level: f32,
    pub send_target: Option<String>,
}

#[derive(Debug, Clone)]
pub enum AudioEffect {
    Reverb { room_size: f32, damping: f32, wet_level: f32, dry_level: f32 },
    Delay { delay_time: f32, feedback: f32, wet_level: f32 },
    Chorus { rate: f32, depth: f32, wet_level: f32 },
    Distortion { gain: f32, threshold: f32 },
    EQ { low_gain: f32, mid_gain: f32, high_gain: f32 },
    Compressor { threshold: f32, ratio: f32, attack: f32, release: f32 },
    Filter { filter_type: FilterType, frequency: f32, q: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilterType {
    LowPass,
    HighPass,
    BandPass,
    Notch,
}

impl AudioMixer {
    pub fn new(sample_rate: u32, buffer_size: u32) -> Self {
        info!("Initializing audio mixer at {} Hz", sample_rate);

        let mut buses = HashMap::new();

        // Default buses
        buses.insert("master".to_string(), AudioBus {
            name: "master".to_string(),
            volume: 1.0,
            muted: false,
            effects: Vec::new(),
            send_level: 0.0,
            send_target: None,
        });

        buses.insert("music".to_string(), AudioBus {
            name: "music".to_string(),
            volume: 1.0,
            muted: false,
            effects: Vec::new(),
            send_level: 1.0,
            send_target: Some("master".to_string()),
        });

        buses.insert("sfx".to_string(), AudioBus {
            name: "sfx".to_string(),
            volume: 1.0,
            muted: false,
            effects: Vec::new(),
            send_level: 1.0,
            send_target: Some("master".to_string()),
        });

        buses.insert("voice".to_string(), AudioBus {
            name: "voice".to_string(),
            volume: 1.0,
            muted: false,
            effects: Vec::new(),
            send_level: 1.0,
            send_target: Some("master".to_string()),
        });

        buses.insert("ambient".to_string(), AudioBus {
            name: "ambient".to_string(),
            volume: 0.5,
            muted: false,
            effects: Vec::new(),
            send_level: 1.0,
            send_target: Some("master".to_string()),
        });

        Self {
            master_volume: 1.0,
            music_volume: 1.0,
            sfx_volume: 1.0,
            voice_volume: 1.0,
            sample_rate,
            buffer_size,
            sources: HashMap::new(),
            next_source_id: 1,
            buses,
        }
    }

    /// Add an audio source
    pub fn add_source(&mut self, source: Box<dyn AudioSource>) -> u64 {
        let id = self.next_source_id;
        self.next_source_id += 1;
        self.sources.insert(id, source);
        id
    }

    /// Remove an audio source
    pub fn remove_source(&mut self, id: u64) -> Option<Box<dyn AudioSource>> {
        self.sources.remove(&id)
    }

    /// Get source by ID
    pub fn source(&self, id: u64) -> Option<&dyn AudioSource> {
        self.sources.get(&id).map(|s| s.as_ref())
    }

    /// Get mutable source
    pub fn source_mut(&mut self, id: u64) -> Option<&mut dyn AudioSource> {
        if let Some(s) = self.sources.get_mut(&id) {
            Some(s.as_mut())
        } else {
            None
        }
    }

    /// Update mixer (process all sources)
    pub fn update(&mut self, dt: f32) {
        // Update all sources
        let mut to_remove = Vec::new();

        for (id, source) in &mut self.sources {
            source.update(dt);

            // Remove finished non-looping sources
            if !source.is_looping() && source.is_finished() {
                to_remove.push(*id);
            }
        }

        for id in to_remove {
            self.sources.remove(&id);
        }

        // Process bus effects
        for bus in self.buses.values_mut() {
            Self::process_bus_effects(bus);
        }
    }

    fn process_bus_effects(_bus: &mut AudioBus) {
        // In a real implementation, this would process the audio buffer through effects
        // For now, just a placeholder
    }

    /// Set master volume
    pub fn set_master_volume(&mut self, volume: f32) {
        self.master_volume = volume.clamp(0.0, 1.0);
    }

    /// Set category volume
    pub fn set_music_volume(&mut self, volume: f32) {
        self.music_volume = volume.clamp(0.0, 1.0);
        if let Some(bus) = self.buses.get_mut("music") {
            bus.volume = self.music_volume;
        }
    }

    pub fn set_sfx_volume(&mut self, volume: f32) {
        self.sfx_volume = volume.clamp(0.0, 1.0);
        if let Some(bus) = self.buses.get_mut("sfx") {
            bus.volume = self.sfx_volume;
        }
    }

    pub fn set_voice_volume(&mut self, volume: f32) {
        self.voice_volume = volume.clamp(0.0, 1.0);
        if let Some(bus) = self.buses.get_mut("voice") {
            bus.volume = self.voice_volume;
        }
    }

    /// Get volumes
    pub fn master_volume(&self) -> f32 { self.master_volume }
    pub fn music_volume(&self) -> f32 { self.music_volume }
    pub fn sfx_volume(&self) -> f32 { self.sfx_volume }
    pub fn voice_volume(&self) -> f32 { self.voice_volume }

    /// Mute/unmute bus
    pub fn set_bus_muted(&mut self, bus_name: &str, muted: bool) {
        if let Some(bus) = self.buses.get_mut(bus_name) {
            bus.muted = muted;
        }
    }

    /// Add effect to bus
    pub fn add_bus_effect(&mut self, bus_name: &str, effect: AudioEffect) {
        if let Some(bus) = self.buses.get_mut(bus_name) {
            bus.effects.push(effect);
        }
    }

    /// Remove effect from bus
    pub fn remove_bus_effect(&mut self, bus_name: &str, index: usize) {
        if let Some(bus) = self.buses.get_mut(bus_name) {
            if index < bus.effects.len() {
                bus.effects.remove(index);
            }
        }
    }

    /// Set bus send
    pub fn set_bus_send(&mut self, bus_name: &str, level: f32, target: Option<String>) {
        if let Some(bus) = self.buses.get_mut(bus_name) {
            bus.send_level = level.clamp(0.0, 1.0);
            bus.send_target = target;
        }
    }

    /// Play a one-shot sound
    pub fn play_oneshot(&mut self, source: Box<dyn AudioSource>) -> u64 {
        let id = self.add_source(source);
        if let Some(src) = self.sources.get_mut(&id) {
            src.play();
        }
        id
    }

    /// Stop all sources
    pub fn stop_all(&mut self) {
        for source in self.sources.values_mut() {
            source.stop();
        }
    }

    /// Pause all sources
    pub fn pause_all(&mut self) {
        for source in self.sources.values_mut() {
            source.pause();
        }
    }

    /// Resume all sources
    pub fn resume_all(&mut self) {
        for source in self.sources.values_mut() {
            source.resume();
        }
    }

    /// Get number of active sources
    pub fn active_source_count(&self) -> usize {
        self.sources.len()
    }
}

/// Audio listener (for 3D audio)
pub struct AudioListener {
    pub position: glam::Vec3,
    pub velocity: glam::Vec3,
    pub orientation: glam::Quat,
}

impl AudioListener {
    pub fn new() -> Self {
        Self {
            position: glam::Vec3::ZERO,
            velocity: glam::Vec3::ZERO,
            orientation: glam::Quat::IDENTITY,
        }
    }

    pub fn set_position(&mut self, position: glam::Vec3) {
        self.position = position;
    }

    pub fn set_velocity(&mut self, velocity: glam::Vec3) {
        self.velocity = velocity;
    }

    pub fn set_orientation(&mut self, orientation: glam::Quat) {
        self.orientation = orientation;
    }
}