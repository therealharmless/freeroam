//! Wanted level system (1-5 stars)

use crate::physics::world::PhysicsWorld;
use crate::ai::police::PoliceAI;
use glam::Vec3;
use std::collections::VecDeque;
use tracing::{info, debug};

/// Wanted level (0-5 stars)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WantedLevel(pub u8);

impl WantedLevel {
    pub const NONE: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const TWO: Self = Self(2);
    pub const THREE: Self = Self(3);
    pub const FOUR: Self = Self(4);
    pub const FIVE: Self = Self(5);

    pub fn new(level: u8) -> Self {
        Self(level.min(5))
    }

    pub fn increase(&mut self) {
        self.0 = (self.0 + 1).min(5);
    }

    pub fn decrease(&mut self) {
        if self.0 > 0 {
            self.0 -= 1;
        }
    }

    pub fn set(&mut self, level: u8) {
        self.0 = level.min(5);
    }

    pub fn value(&self) -> u8 {
        self.0
    }

    pub fn is_active(&self) -> bool {
        self.0 > 0
    }

    /// Get heat decay rate (stars per second)
    pub fn decay_rate(&self) -> f32 {
        match self.0 {
            1 => 0.1,   // Very slow decay
            2 => 0.08,
            3 => 0.05,
            4 => 0.03,
            5 => 0.01,  // Barely decays
            _ => 1.0,
        }
    }

    /// Get police response intensity
    pub fn police_intensity(&self) -> f32 {
        match self.0 {
            1 => 0.2,
            2 => 0.4,
            3 => 0.6,
            4 => 0.8,
            5 => 1.0,
            _ => 0.0,
        }
    }

    /// Get max police spawn distance
    pub fn max_spawn_distance(&self) -> f32 {
        match self.0 {
            1 => 50.0,
            2 => 100.0,
            4 => 300.0,
            5 => 500.0,
            _ => 50.0,
        }
    }

    /// Get police vehicle types available
    pub fn police_vehicle_types(&self) -> Vec<PoliceVehicleType> {
        match self.0 {
            1 => vec![PoliceVehicleType::Cruiser],
            2 => vec![PoliceVehicleType::Cruiser, PoliceVehicleType::Interceptor],
            3 => vec![PoliceVehicleType::Cruiser, PoliceVehicleType::Interceptor, PoliceVehicleType::SUV],
            4 => vec![PoliceVehicleType::Cruiser, PoliceVehicleType::Interceptor, PoliceVehicleType::SUV, PoliceVehicleType::Helicopter],
            5 => vec![PoliceVehicleType::Cruiser, PoliceVehicleType::Interceptor, PoliceVehicleType::SUV, PoliceVehicleType::Helicopter, PoliceVehicleType::SWATVan, PoliceVehicleType::Tank],
            _ => vec![],
        }
    }

    /// Get police weapons
    pub fn police_weapons(&self) -> Vec<PoliceWeapon> {
        match self.0 {
            1 => vec![PoliceWeapon::Pistol],
            2 => vec![PoliceWeapon::Pistol, PoliceWeapon::Shotgun],
            3 => vec![PoliceWeapon::Pistol, PoliceWeapon::Shotgun, PoliceWeapon::SMG],
            4 => vec![PoliceWeapon::Pistol, PoliceWeapon::Shotgun, PoliceWeapon::SMG, PoliceWeapon::AssaultRifle],
            5 => vec![PoliceWeapon::Pistol, PoliceWeapon::Shotgun, PoliceWeapon::SMG, PoliceWeapon::AssaultRifle, PoliceWeapon::Sniper],
            _ => vec![],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoliceVehicleType {
    Cruiser,
    Interceptor,
    SUV,
    Motorcycle,
    Helicopter,
    SWATVan,
    Tank,
    Boat,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoliceWeapon {
    Pistol,
    Shotgun,
    SMG,
    AssaultRifle,
    Sniper,
    GrenadeLauncher,
}

/// Crime types that increase wanted level
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CrimeType {
    // Minor (1 star)
    Speeding,
    RunningRedLight,
    HitAndRunMinor,
    Trespassing,
    PublicDisturbance,

    // Moderate (2 stars)
    RecklessDriving,
    VehicleTheft,
    Assault,
    Robbery,
    EvadingPolice,

    // Serious (3 stars)
    ArmedRobbery,
    GrandTheftAuto,
    Manslaughter,
    PoliceAssault,
    MajorPropertyDamage,

    // Major (4 stars)
    Murder,
    BankRobbery,
    Terrorism,
    MassDestruction,
    CopKiller,

    // Maximum (5 stars)
    NationalThreat,
    MilitaryTarget,
    Assassination,
}

impl CrimeType {
    pub fn base_stars(&self) -> u8 {
        match self {
            CrimeType::Speeding | CrimeType::RunningRedLight | CrimeType::HitAndRunMinor | CrimeType::Trespassing | CrimeType::PublicDisturbance => 1,
            CrimeType::RecklessDriving | CrimeType::VehicleTheft | CrimeType::Assault | CrimeType::Robbery | CrimeType::EvadingPolice => 2,
            CrimeType::ArmedRobbery | CrimeType::GrandTheftAuto | CrimeType::Manslaughter | CrimeType::PoliceAssault | CrimeType::MajorPropertyDamage => 3,
            CrimeType::Murder | CrimeType::BankRobbery | CrimeType::Terrorism | CrimeType::MassDestruction | CrimeType::CopKiller => 4,
            CrimeType::NationalThreat | CrimeType::MilitaryTarget | CrimeType::Assassination => 5,
        }
    }

    pub fn heat_amount(&self) -> f32 {
        match self {
            CrimeType::Speeding => 10.0,
            CrimeType::RunningRedLight => 15.0,
            CrimeType::HitAndRunMinor => 25.0,
            CrimeType::Trespassing => 20.0,
            CrimeType::PublicDisturbance => 15.0,
            CrimeType::RecklessDriving => 30.0,
            CrimeType::VehicleTheft => 50.0,
            CrimeType::Assault => 40.0,
            CrimeType::Robbery => 60.0,
            CrimeType::EvadingPolice => 80.0,
            CrimeType::ArmedRobbery => 100.0,
            CrimeType::GrandTheftAuto => 80.0,
            CrimeType::Manslaughter => 120.0,
            CrimeType::PoliceAssault => 150.0,
            CrimeType::MajorPropertyDamage => 100.0,
            CrimeType::Murder => 200.0,
            CrimeType::BankRobbery => 250.0,
            CrimeType::Terrorism => 300.0,
            CrimeType::MassDestruction => 400.0,
            CrimeType::CopKiller => 500.0,
            CrimeType::NationalThreat => 1000.0,
            CrimeType::MilitaryTarget => 1000.0,
            CrimeType::Assassination => 500.0,
        }
    }
}

/// Wanted system managing heat, police response, and wanted level
pub struct WantedSystem {
    current_level: WantedLevel,
    heat: f32,              // Current heat (0-1000+)
    max_heat: f32,          // Heat needed for next star
    heat_decay_timer: f32,  // Timer before decay starts
    last_crime_time: f32,
    last_seen_position: Vec3,
    last_seen_time: f32,
    is_hidden: bool,
    search_radius: f32,
    police_spawned: Vec<PoliceUnit>,
    crime_history: VecDeque<CrimeRecord>,
}

#[derive(Debug, Clone)]
pub struct CrimeRecord {
    pub crime_type: CrimeType,
    pub position: Vec3,
    pub time: f32,
    pub witnesses: u32,
}

#[derive(Debug, Clone)]
pub struct PoliceUnit {
    pub unit_type: PoliceVehicleType,
    pub position: Vec3,
    pub target_position: Vec3,
    pub state: PoliceUnitState,
    pub spawned_time: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoliceUnitState {
    Patrolling,
    Investigating,
    Pursuing,
    Searching,
    SettingUpRoadblock,
    CallingBackup,
    ReturningToStation,
}

impl WantedSystem {
    pub fn new() -> Self {
        Self {
            current_level: WantedLevel::NONE,
            heat: 0.0,
            max_heat: 100.0,
            heat_decay_timer: 0.0,
            last_crime_time: 0.0,
            last_seen_position: Vec3::ZERO,
            last_seen_time: 0.0,
            is_hidden: false,
            search_radius: 50.0,
            police_spawned: Vec::new(),
            crime_history: VecDeque::with_capacity(100),
        }
    }

    /// Report a crime
    pub fn report_crime(&mut self, crime: CrimeType, position: Vec3, witnesses: u32, time: f32) {
        let heat_gain = crime.heat_amount() * (1.0 + witnesses as f32 * 0.1);
        self.heat += heat_gain;
        self.last_crime_time = time;
        self.last_seen_position = position;
        self.last_seen_time = time;
        self.is_hidden = false;

        // Add to history
        self.crime_history.push_back(CrimeRecord {
            crime_type: crime,
            position,
            time,
            witnesses,
        });
        if self.crime_history.len() > 100 {
            self.crime_history.pop_front();
        }

        // Update wanted level based on heat
        self.update_wanted_level();

        info!("Crime reported: {:?}, heat: {:.1}, level: {}", crime, self.heat, self.current_level.value());
    }

    /// Update wanted level based on heat
    fn update_wanted_level(&mut self) {
        let new_level = match self.heat {
            h if h >= 1000.0 => 5,
            h if h >= 500.0 => 4,
            h if h >= 200.0 => 3,
            h if h >= 80.0 => 2,
            h if h >= 20.0 => 1,
            _ => 0,
        };

        self.current_level = WantedLevel::new(new_level);
        self.max_heat = match self.current_level.value() {
            0 => 20.0,
            1 => 80.0,
            2 => 200.0,
            3 => 500.0,
            4 => 1000.0,
            5 => f32::INFINITY,
            _ => 20.0,
        };

        // Update search radius
        self.search_radius = match self.current_level.value() {
            1 => 100.0,
            2 => 200.0,
            3 => 400.0,
            4 => 800.0,
            5 => 1500.0,
            _ => 50.0,
        };
    }

    /// Update system
    pub fn update(&mut self, dt: f32, player_position: Vec3, player_visible: bool, time: f32) {
        // Update heat decay
        if self.heat > 0.0 {
            if self.heat_decay_timer > 0.0 {
                self.heat_decay_timer -= dt;
            } else {
                let decay = self.current_level.decay_rate() * dt;
                self.heat = (self.heat - decay).max(0.0);
                self.update_wanted_level();
            }
        }

        // Update visibility
        if player_visible {
            self.last_seen_position = player_position;
            self.last_seen_time = time;
            self.is_hidden = false;
            self.heat_decay_timer = 5.0; // Reset decay timer when seen
        } else if self.last_seen_time > 0.0 && time - self.last_seen_time > 10.0 {
            self.is_hidden = true;
        }

        // Spawn police based on wanted level
        self.update_police_spawning(dt, player_position, time);

        // Update existing police
        self.update_police(dt, player_position);
    }

    fn update_police_spawning(&mut self, dt: f32, player_position: Vec3, time: f32) {
        let target_police = match self.current_level.value() {
            1 => 2,
            2 => 4,
            3 => 8,
            4 => 12,
            5 => 20,
            _ => 0,
        };

        let current_police = self.police_spawned.len();

        if current_police < target_police {
            // Spawn new police
            let spawn_chance = self.current_level.police_intensity() * dt * 2.0;
            if rand::random::<f32>() < spawn_chance {
                self.spawn_police(player_position, time);
            }
        }
    }

    fn spawn_police(&mut self, player_position: Vec3, time: f32) {
        let vehicle_types = self.current_level.police_vehicle_types();
        if vehicle_types.is_empty() {
            return;
        }

        let unit_type = vehicle_types[rand::random::<usize>() % vehicle_types.len()];

        // Spawn at distance
        let angle = rand::random::<f32>() * std::f32::consts::TAU;
        let distance = 100.0 + rand::random::<f32>() * self.current_level.max_spawn_distance();
        let spawn_pos = player_position + Vec3::new(
            angle.cos() * distance,
            0.0,
            angle.sin() * distance,
        );

        self.police_spawned.push(PoliceUnit {
            unit_type,
            position: spawn_pos,
            target_position: player_position,
            state: PoliceUnitState::Investigating,
            spawned_time: time,
        });
    }

    fn update_police(&mut self, dt: f32, player_position: Vec3) {
        for unit in &mut self.police_spawned {
            match unit.state {
                PoliceUnitState::Investigating => {
                    // Move to last known position
                    if (unit.position - unit.target_position).length() < 20.0 {
                        unit.state = PoliceUnitState::Searching;
                    }
                }
                PoliceUnitState::Pursuing => {
                    // Chase player
                    unit.target_position = player_position;
                }
                PoliceUnitState::Searching => {
                    // Search area
                }
                PoliceUnitState::SettingUpRoadblock => {}
                PoliceUnitState::CallingBackup => {}
                PoliceUnitState::ReturningToStation => {}
                PoliceUnitState::Patrolling => {}
            }
        }

        // Remove old/returned units
        self.police_spawned.retain(|u| u.state != PoliceUnitState::ReturningToStation);
    }

    /// Player hides (enters hideout, changes clothes, etc.)
    pub fn hide(&mut self) {
        self.is_hidden = true;
        self.heat_decay_timer = 2.0;
    }

    /// Player changes vehicle (reduces heat if not seen)
    pub fn change_vehicle(&mut self, seen: bool) {
        if !seen && self.is_hidden {
            self.heat *= 0.5;
            self.update_wanted_level();
        }
    }

    /// Pay bribe (reduces wanted level)
    pub fn pay_bribe(&mut self, amount: f32) {
        self.heat = (self.heat - amount).max(0.0);
        self.update_wanted_level();
    }

    /// Get current wanted level
    pub fn level(&self) -> WantedLevel {
        self.current_level
    }

    /// Get heat (0-1000+)
    pub fn heat(&self) -> f32 {
        self.heat
    }

    /// Get heat percentage for current level
    pub fn heat_percentage(&self) -> f32 {
        if self.max_heat.is_infinite() {
            1.0
        } else {
            (self.heat / self.max_heat).clamp(0.0, 1.0)
        }
    }

    /// Check if police are actively pursuing
    pub fn is_being_pursued(&self) -> bool {
        self.police_spawned.iter().any(|u| u.state == PoliceUnitState::Pursuing)
    }

    /// Get spawned police units
    pub fn police_units(&self) -> &[PoliceUnit] {
        &self.police_spawned
    }

    /// Get last known position
    pub fn last_known_position(&self) -> Vec3 {
        self.last_seen_position
    }

    /// Get search radius
    pub fn search_radius(&self) -> f32 {
        self.search_radius
    }

    /// Force wanted level (for missions)
    pub fn set_level(&mut self, level: u8) {
        self.current_level = WantedLevel::new(level);
        self.heat = match level {
            1 => 50.0,
            2 => 150.0,
            3 => 350.0,
            4 => 750.0,
            5 => 1500.0,
            _ => 0.0,
        };
    }

    /// Clear wanted level (for cheats/missions)
    pub fn clear(&mut self) {
        self.current_level = WantedLevel::NONE;
        self.heat = 0.0;
        self.police_spawned.clear();
        self.is_hidden = false;
    }
}