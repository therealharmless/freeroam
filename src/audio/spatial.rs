//! Spatial audio system

use glam::Vec3;

/// Spatial audio processor
#[allow(dead_code)]
pub struct SpatialAudio {
    listener: AudioListener,
    hrir_database: HRIRDatabase,
    reverb_zones: Vec<ReverbZone>,
    occlusion_enabled: bool,
    max_distance: f32,
    doppler_factor: f32,
}

#[derive(Debug, Clone)]
pub struct AudioListener {
    pub position: Vec3,
    pub velocity: Vec3,
    pub orientation: glam::Quat,
}

impl AudioListener {
    pub fn new() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            orientation: glam::Quat::IDENTITY,
        }
    }

    pub fn set_transform(&mut self, position: Vec3, velocity: Vec3, orientation: glam::Quat) {
        self.position = position;
        self.velocity = velocity;
        self.orientation = orientation;
    }

    /// Get forward vector
    pub fn forward(&self) -> Vec3 {
        self.orientation * Vec3::NEG_Z
    }

    /// Get up vector
    pub fn up(&self) -> Vec3 {
        self.orientation * Vec3::Y
    }

    /// Get right vector
    pub fn right(&self) -> Vec3 {
        self.orientation * Vec3::X
    }
}

/// HRTF (Head-Related Transfer Function) database
#[allow(dead_code)]
pub struct HRIRDatabase {
    hrir_data: Vec<HRIRData>,
    sample_rate: u32,
}

#[derive(Debug, Clone)]
pub struct HRIRData {
    pub azimuth: f32,    // -180 to 180 degrees
    pub elevation: f32,  // -90 to 90 degrees
    pub distance: f32,   // Meters
    pub left_ir: Vec<f32>,
    pub right_ir: Vec<f32>,
}

impl HRIRDatabase {
    pub fn new(sample_rate: u32) -> Self {
        // In a real implementation, this would load from files
        // For now, create a minimal database
        Self {
            hrir_data: Vec::new(),
            sample_rate,
        }
    }

    /// Get HRIR for direction
    pub fn get_hrir(&self, _azimuth: f32, _elevation: f32, _distance: f32) -> Option<(&HRIRData, &HRIRData)> {
        // Find closest match
        // Simplified: return first
        if self.hrir_data.is_empty() {
            None
        } else {
            Some((&self.hrir_data[0], &self.hrir_data[0]))
        }
    }
}

/// Reverb zone for environmental audio
#[derive(Debug, Clone)]
pub struct ReverbZone {
    pub name: String,
    pub bounds: [Vec3; 2], // min, max
    pub reverb_preset: ReverbPreset,
    pub priority: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReverbPreset {
    None,
    Room,
    Hall,
    Chamber,
    Cathedral,
    Cave,
    Arena,
    Hangar,
    CarpetedHallway,
    StoneRoom,
    Auditorium,
    ConcertHall,
    Custom,
}

impl ReverbPreset {
    pub fn parameters(&self) -> ReverbParameters {
        match self {
            ReverbPreset::None => ReverbParameters {
                room_size: 0.0,
                damping: 0.0,
                wet_level: 0.0,
                dry_level: 1.0,
                pre_delay: 0.0,
                width: 1.0,
            },
            ReverbPreset::Room => ReverbParameters {
                room_size: 0.4,
                damping: 0.5,
                wet_level: 0.3,
                dry_level: 0.7,
                pre_delay: 0.02,
                width: 1.0,
            },
            ReverbPreset::Hall => ReverbParameters {
                room_size: 0.8,
                damping: 0.3,
                wet_level: 0.5,
                dry_level: 0.5,
                pre_delay: 0.04,
                width: 1.5,
            },
            ReverbPreset::Cathedral => ReverbParameters {
                room_size: 1.0,
                damping: 0.2,
                wet_level: 0.7,
                dry_level: 0.3,
                pre_delay: 0.1,
                width: 2.0,
            },
            ReverbPreset::Cave => ReverbParameters {
                room_size: 0.9,
                damping: 0.1,
                wet_level: 0.6,
                dry_level: 0.4,
                pre_delay: 0.05,
                width: 1.2,
            },
            _ => ReverbParameters::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReverbParameters {
    pub room_size: f32,      // 0.0 - 1.0
    pub damping: f32,        // 0.0 - 1.0
    pub wet_level: f32,      // 0.0 - 1.0
    pub dry_level: f32,      // 0.0 - 1.0
    pub pre_delay: f32,      // Seconds
    pub width: f32,          // Stereo width
}

impl Default for ReverbParameters {
    fn default() -> Self {
        Self {
            room_size: 0.5,
            damping: 0.5,
            wet_level: 0.3,
            dry_level: 0.7,
            pre_delay: 0.02,
            width: 1.0,
        }
    }
}

impl SpatialAudio {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            listener: AudioListener::new(),
            hrir_database: HRIRDatabase::new(sample_rate),
            reverb_zones: Vec::new(),
            occlusion_enabled: true,
            max_distance: 1000.0,
            doppler_factor: 1.0,
        }
    }

    /// Update listener position
    pub fn set_listener(&mut self, position: Vec3, velocity: Vec3, orientation: glam::Quat) {
        self.listener.set_transform(position, velocity, orientation);
    }

    /// Get listener reference
    pub fn listener(&self) -> &AudioListener {
        &self.listener
    }

    /// Add reverb zone
    pub fn add_reverb_zone(&mut self, zone: ReverbZone) {
        self.reverb_zones.push(zone);
        // Sort by priority
        self.reverb_zones.sort_by_key(|z| -z.priority);
    }

    /// Remove reverb zone
    pub fn remove_reverb_zone(&mut self, name: &str) {
        self.reverb_zones.retain(|z| z.name != name);
    }

    /// Get active reverb zone at position
    pub fn reverb_at(&self, position: Vec3) -> Option<ReverbParameters> {
        for zone in &self.reverb_zones {
            if position.x >= zone.bounds[0].x && position.x <= zone.bounds[1].x &&
               position.y >= zone.bounds[0].y && position.y <= zone.bounds[1].y &&
               position.z >= zone.bounds[0].z && position.z <= zone.bounds[1].z {
                return Some(zone.reverb_preset.parameters());
            }
        }
        None
    }

    /// Calculate 3D audio parameters for a source
    pub fn calculate_spatial_params(&self, source_pos: Vec3, source_vel: Vec3) -> SpatialParams {
        let to_source = source_pos - self.listener.position;
        let distance = to_source.length();
        let direction = if distance > 0.0 { to_source / distance } else { Vec3::ZERO };

        // Distance attenuation
        let attenuation = self.distance_attenuation(distance);

        // Doppler shift
        let doppler = self.calculate_doppler(source_vel);

        // Directional panning (simplified stereo)
        let (left_gain, right_gain) = self.stereo_pan(direction);

        // HRTF (would use HRIR database)
        let hrtf_left = 1.0;
        let hrtf_right = 1.0;

        // Occlusion
        let occlusion = if self.occlusion_enabled {
            self.calculate_occlusion(source_pos)
        } else {
            1.0
        };

        // Reverb
        let reverb = self.reverb_at(source_pos).unwrap_or_default();

        SpatialParams {
            distance,
            direction,
            attenuation,
            doppler,
            left_gain,
            right_gain,
            hrtf_left,
            hrtf_right,
            occlusion,
            reverb_send: reverb.wet_level,
        }
    }

    fn distance_attenuation(&self, distance: f32) -> f32 {
        if distance <= 1.0 {
            1.0
        } else if distance >= self.max_distance {
            0.0
        } else {
            // Inverse distance law with rolloff
            1.0 / (1.0 + distance * 0.1)
        }
    }

    fn calculate_doppler(&self, source_vel: Vec3) -> f32 {
        let listener_vel = self.listener.velocity;
        let relative_vel = source_vel - listener_vel;
        let to_source = (self.listener.position - source_vel).normalize_or_zero(); // Simplified

        let speed_of_sound = 343.0;
        let radial_vel = relative_vel.dot(to_source);

        1.0 + (radial_vel / speed_of_sound) * self.doppler_factor
    }

    fn stereo_pan(&self, direction: Vec3) -> (f32, f32) {
        // Convert direction to listener space
        let forward = self.listener.forward();
        let right = self.listener.right();

        let forward_dot = direction.dot(forward);
        let right_dot = direction.dot(right);

        let angle = right_dot.atan2(forward_dot);
        let pan = (angle / std::f32::consts::FRAC_PI_2).clamp(-1.0, 1.0);

        // Equal power panning
        let left = ((1.0 - pan) * 0.5).sqrt();
        let right = ((1.0 + pan) * 0.5).sqrt();

        (left, right)
    }

    fn calculate_occlusion(&self, _source_pos: Vec3) -> f32 {
        // Raycast from listener to source
        // Simplified: return 1.0 (no occlusion)
        // Real implementation would check for obstacles
        1.0
    }

    /// Enable/disable occlusion
    pub fn set_occlusion_enabled(&mut self, enabled: bool) {
        self.occlusion_enabled = enabled;
    }

    /// Set max distance
    pub fn set_max_distance(&mut self, distance: f32) {
        self.max_distance = distance.max(1.0);
    }

    /// Set doppler factor
    pub fn set_doppler_factor(&mut self, factor: f32) {
        self.doppler_factor = factor.max(0.0);
    }
}

/// Spatial audio parameters for a source
#[derive(Debug, Clone)]
pub struct SpatialParams {
    pub distance: f32,
    pub direction: Vec3,
    pub attenuation: f32,
    pub doppler: f32,
    pub left_gain: f32,
    pub right_gain: f32,
    pub hrtf_left: f32,
    pub hrtf_right: f32,
    pub occlusion: f32,
    pub reverb_send: f32,
}

/// Audio emitter for attaching to entities
pub struct AudioEmitter {
    pub source_id: u64,
    pub position: Vec3,
    pub velocity: Vec3,
    pub spatial_params: SpatialParams,
    pub min_distance: f32,
    pub max_distance: f32,
    pub cone_inner_angle: f32,
    pub cone_outer_angle: f32,
    pub cone_outer_gain: f32,
}

impl AudioEmitter {
    pub fn new(source_id: u64) -> Self {
        Self {
            source_id,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            spatial_params: SpatialParams {
                distance: 0.0,
                direction: Vec3::ZERO,
                attenuation: 1.0,
                doppler: 1.0,
                left_gain: 1.0,
                right_gain: 1.0,
                hrtf_left: 1.0,
                hrtf_right: 1.0,
                occlusion: 1.0,
                reverb_send: 0.0,
            },
            min_distance: 1.0,
            max_distance: 100.0,
            cone_inner_angle: 360.0,
            cone_outer_angle: 360.0,
            cone_outer_gain: 1.0,
        }
    }

    pub fn update(&mut self, spatial_audio: &SpatialAudio) {
        self.spatial_params = spatial_audio.calculate_spatial_params(self.position, self.velocity);
    }

    /// Apply directional cone
    pub fn apply_cone(&self, gain: f32) -> f32 {
        // In a real implementation, would calculate angle between
        // emitter forward and listener direction
        gain
    }
}