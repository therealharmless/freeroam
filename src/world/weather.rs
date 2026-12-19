//! Weather and time-of-day system

use glam::{Vec3, Vec4};
use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use tracing::{info, debug};

/// Weather configuration
#[derive(Debug, Clone)]
pub struct WeatherConfig {
    pub time_scale: f32,           // Game seconds per real second
    pub day_length: f32,           // Real seconds for full day
    pub weather_transition_time: f32, // Seconds to transition between weather
    pub max_weather_intensity: f32,
    pub enable_volumetric_clouds: bool,
    pub enable_precipitation: bool,
    pub enable_fog: bool,
    pub enable_wind: bool,
}

impl Default for WeatherConfig {
    fn default() -> Self {
        Self {
            time_scale: 60.0,      // 1 game minute = 1 real second
            day_length: 1200.0,    // 20 minutes per day
            weather_transition_time: 300.0, // 5 minutes
            max_weather_intensity: 1.0,
            enable_volumetric_clouds: true,
            enable_precipitation: true,
            enable_fog: true,
            enable_wind: true,
        }
    }
}

/// Weather types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeatherType {
    Clear,
    PartlyCloudy,
    Overcast,
    LightRain,
    HeavyRain,
    Thunderstorm,
    LightSnow,
    HeavySnow,
    Blizzard,
    Fog,
    Mist,
    Sandstorm,
    Heatwave,
}

/// Time of day phases
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimeOfDay {
    Dawn,      // 5:00 - 7:00
    Morning,   // 7:00 - 10:00
    Midday,    // 10:00 - 16:00
    Evening,   // 16:00 - 19:00
    Dusk,      // 19:00 - 21:00
    Night,     // 21:00 - 5:00
}

/// Weather state
#[derive(Debug, Clone)]
pub struct WeatherState {
    pub weather_type: WeatherType,
    pub intensity: f32,           // 0.0 - 1.0
    pub cloud_coverage: f32,      // 0.0 - 1.0
    pub precipitation: f32,       // 0.0 - 1.0
    pub wind_speed: f32,          // m/s
    pub wind_direction: Vec3,     // Normalized
    pub temperature: f32,         // Celsius
    pub humidity: f32,            // 0.0 - 1.0
    pub pressure: f32,            // hPa
    pub visibility: f32,          // Meters
    pub fog_density: f32,         // 0.0 - 1.0
    pub fog_height: f32,          // Meters
    pub lightning_active: bool,
    pub lightning_timer: f32,
}

/// Weather system
pub struct WeatherSystem {
    config: WeatherConfig,
    current_state: WeatherState,
    target_state: WeatherState,
    transition_timer: f32,
    transition_duration: f32,

    // Time
    game_time: f32,               // Seconds since epoch
    time_of_day: f32,             // 0.0 - 1.0
    day_phase: TimeOfDay,

    // Volumetric clouds
    cloud_layer: CloudLayer,
    cloud_offset: Vec3,

    // Precipitation
    rain_particles: Vec<RainParticle>,
    snow_particles: Vec<SnowParticle>,

    // Procedural generation
    rng: ChaCha8Rng,
    weather_schedule: Vec<ScheduledWeather>,
    next_weather_change: f32,
}

#[derive(Debug, Clone)]
pub struct ScheduledWeather {
    pub time_of_day: f32,         // 0.0 - 1.0
    pub weather_type: WeatherType,
    pub probability: f32,
    pub min_duration: f32,
    pub max_duration: f32,
}

#[derive(Debug, Clone)]
pub struct CloudLayer {
    pub coverage: f32,
    pub density: f32,
    pub altitude: f32,            // Meters
    pub thickness: f32,           // Meters
    pub speed: f32,
    pub direction: Vec3,
    pub color: Vec3,
    pub shadow_intensity: f32,
}

#[derive(Debug, Clone)]
pub struct RainParticle {
    pub position: Vec3,
    pub velocity: Vec3,
    pub size: f32,
    pub lifetime: f32,
    pub max_lifetime: f32,
}

#[derive(Debug, Clone)]
pub struct SnowParticle {
    pub position: Vec3,
    pub velocity: Vec3,
    pub size: f32,
    pub rotation: f32,
    pub rotation_speed: f32,
    pub lifetime: f32,
    pub max_lifetime: f32,
}

impl WeatherSystem {
    pub fn new(config: WeatherConfig) -> Self {
        info!("Initializing weather system");

        let mut rng = ChaCha8Rng::seed_from_u64(42);

        // Default weather schedule
        let weather_schedule = vec![
            ScheduledWeather { time_of_day: 0.0, weather_type: WeatherType::Clear, probability: 0.3, min_duration: 300.0, max_duration: 1200.0 },
            ScheduledWeather { time_of_day: 0.2, weather_type: WeatherType::PartlyCloudy, probability: 0.4, min_duration: 600.0, max_duration: 1800.0 },
            ScheduledWeather { time_of_day: 0.4, weather_type: WeatherType::Overcast, probability: 0.2, min_duration: 300.0, max_duration: 900.0 },
            ScheduledWeather { time_of_day: 0.6, weather_type: WeatherType::LightRain, probability: 0.15, min_duration: 200.0, max_duration: 600.0 },
            ScheduledWeather { time_of_day: 0.8, weather_type: WeatherType::Fog, probability: 0.1, min_duration: 400.0, max_duration: 1000.0 },
        ];

        let initial_state = WeatherState {
            weather_type: WeatherType::Clear,
            intensity: 0.0,
            cloud_coverage: 0.1,
            precipitation: 0.0,
            wind_speed: 2.0,
            wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
            temperature: 22.0,
            humidity: 0.5,
            pressure: 1013.25,
            visibility: 10000.0,
            fog_density: 0.0,
            fog_height: 100.0,
            lightning_active: false,
            lightning_timer: 0.0,
        };

        Self {
            config,
            current_state: initial_state.clone(),
            target_state: initial_state,
            transition_timer: 0.0,
            transition_duration: 0.0,
            game_time: 0.0,
            time_of_day: 0.5, // Noon
            day_phase: TimeOfDay::Midday,
            cloud_layer: CloudLayer {
                coverage: 0.1,
                density: 0.1,
                altitude: 2000.0,
                thickness: 500.0,
                speed: 5.0,
                direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                color: Vec3::new(0.9, 0.9, 0.95),
                shadow_intensity: 0.1,
            },
            cloud_offset: Vec3::ZERO,
            rain_particles: Vec::new(),
            snow_particles: Vec::new(),
            rng,
            weather_schedule,
            next_weather_change: 600.0,
        }
    }

    /// Update weather system
    pub fn update(&mut self, dt: f32) {
        // Update game time
        self.game_time += dt * self.config.time_scale;
        self.time_of_day = (self.game_time / self.config.day_length) % 1.0;

        // Update day phase
        self.update_day_phase();

        // Update weather transition
        if self.transition_timer > 0.0 {
            self.transition_timer -= dt;
            let t = 1.0 - (self.transition_timer / self.transition_duration).clamp(0.0, 1.0);
            self.interpolate_weather(t);
        }

        // Check for scheduled weather changes
        self.check_weather_schedule();

        // Update cloud layer
        self.update_clouds(dt);

        // Update precipitation
        self.update_precipitation(dt);

        // Update wind
        self.update_wind(dt);

        // Update temperature based on time of day
        self.update_temperature();

        // Update fog
        self.update_fog();

        // Lightning
        if self.current_state.lightning_active {
            self.current_state.lightning_timer -= dt;
            if self.current_state.lightning_timer <= 0.0 {
                self.current_state.lightning_active = false;
                // Schedule next lightning
                if matches!(self.current_state.weather_type, WeatherType::Thunderstorm) {
                    self.current_state.lightning_timer = self.rng.gen_range(2.0..10.0);
                }
            }
        }
    }

    fn update_day_phase(&mut self) {
        self.day_phase = match self.time_of_day {
            t if t >= 0.208 && t < 0.292 => TimeOfDay::Dawn,     // 5:00-7:00
            t if t >= 0.292 && t < 0.417 => TimeOfDay::Morning,   // 7:00-10:00
            t if t >= 0.417 && t < 0.667 => TimeOfDay::Midday,    // 10:00-16:00
            t if t >= 0.667 && t < 0.792 => TimeOfDay::Evening,   // 16:00-19:00
            t if t >= 0.792 && t < 0.875 => TimeOfDay::Dusk,      // 19:00-21:00
            _ => TimeOfDay::Night,                                 // 21:00-5:00
        };
    }

    fn check_weather_schedule(&mut self) {
        self.next_weather_change -= 1.0; // Simplified: check every second

        if self.next_weather_change <= 0.0 {
            // Find applicable weather for current time - collect data first
            let candidates: Vec<ScheduledWeather> = self.weather_schedule
                .iter()
                .filter(|w| (w.time_of_day - self.time_of_day).abs() < 0.1)
                .cloned()
                .collect();

            if !candidates.is_empty() {
                // Weighted random selection
                let total_prob: f32 = candidates.iter().map(|w| w.probability).sum();
                let mut target = self.rng.gen::<f32>() * total_prob;

                for candidate in candidates {
                    target -= candidate.probability;
                    if target <= 0.0 {
                        self.transition_to_weather(&candidate);
                        break;
                    }
                }
            }

            // Schedule next check
            self.next_weather_change = self.rng.gen_range(300.0..1800.0);
        }
    }

    fn transition_to_weather(&mut self, scheduled: &ScheduledWeather) {
        self.target_state = Self::weather_type_to_state(scheduled.weather_type);
        self.transition_duration = self.config.weather_transition_time;
        self.transition_timer = self.transition_duration;

        // Set duration for this weather
        self.next_weather_change = self.rng.gen_range(scheduled.min_duration..scheduled.max_duration);

        info!("Transitioning to {:?} over {:.1}s", scheduled.weather_type, self.transition_duration);
    }

    fn weather_type_to_state(weather: WeatherType) -> WeatherState {
        match weather {
            WeatherType::Clear => WeatherState {
                weather_type: WeatherType::Clear,
                intensity: 0.0,
                cloud_coverage: 0.05,
                precipitation: 0.0,
                wind_speed: 2.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 25.0,
                humidity: 0.3,
                pressure: 1020.0,
                visibility: 20000.0,
                fog_density: 0.0,
                fog_height: 100.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::PartlyCloudy => WeatherState {
                weather_type: WeatherType::PartlyCloudy,
                intensity: 0.3,
                cloud_coverage: 0.4,
                precipitation: 0.0,
                wind_speed: 3.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 22.0,
                humidity: 0.5,
                pressure: 1015.0,
                visibility: 15000.0,
                fog_density: 0.0,
                fog_height: 100.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::Overcast => WeatherState {
                weather_type: WeatherType::Overcast,
                intensity: 0.6,
                cloud_coverage: 0.9,
                precipitation: 0.0,
                wind_speed: 4.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 18.0,
                humidity: 0.7,
                pressure: 1010.0,
                visibility: 10000.0,
                fog_density: 0.1,
                fog_height: 200.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::LightRain => WeatherState {
                weather_type: WeatherType::LightRain,
                intensity: 0.4,
                cloud_coverage: 0.8,
                precipitation: 0.3,
                wind_speed: 5.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 16.0,
                humidity: 0.85,
                pressure: 1005.0,
                visibility: 5000.0,
                fog_density: 0.2,
                fog_height: 150.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::HeavyRain => WeatherState {
                weather_type: WeatherType::HeavyRain,
                intensity: 0.8,
                cloud_coverage: 1.0,
                precipitation: 0.8,
                wind_speed: 8.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 14.0,
                humidity: 0.95,
                pressure: 1000.0,
                visibility: 2000.0,
                fog_density: 0.4,
                fog_height: 100.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::Thunderstorm => WeatherState {
                weather_type: WeatherType::Thunderstorm,
                intensity: 1.0,
                cloud_coverage: 1.0,
                precipitation: 0.9,
                wind_speed: 12.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 15.0,
                humidity: 0.9,
                pressure: 995.0,
                visibility: 1000.0,
                fog_density: 0.3,
                fog_height: 100.0,
                lightning_active: true,
                lightning_timer: 5.0,
            },
            WeatherType::LightSnow => WeatherState {
                weather_type: WeatherType::LightSnow,
                intensity: 0.3,
                cloud_coverage: 0.7,
                precipitation: 0.2,
                wind_speed: 3.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: -2.0,
                humidity: 0.8,
                pressure: 1015.0,
                visibility: 8000.0,
                fog_density: 0.1,
                fog_height: 200.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::HeavySnow => WeatherState {
                weather_type: WeatherType::HeavySnow,
                intensity: 0.7,
                cloud_coverage: 0.9,
                precipitation: 0.6,
                wind_speed: 6.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: -8.0,
                humidity: 0.9,
                pressure: 1010.0,
                visibility: 1000.0,
                fog_density: 0.3,
                fog_height: 100.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::Blizzard => WeatherState {
                weather_type: WeatherType::Blizzard,
                intensity: 1.0,
                cloud_coverage: 1.0,
                precipitation: 1.0,
                wind_speed: 20.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: -15.0,
                humidity: 0.85,
                pressure: 1000.0,
                visibility: 100.0,
                fog_density: 0.8,
                fog_height: 50.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::Fog => WeatherState {
                weather_type: WeatherType::Fog,
                intensity: 0.5,
                cloud_coverage: 0.3,
                precipitation: 0.0,
                wind_speed: 1.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 10.0,
                humidity: 1.0,
                pressure: 1018.0,
                visibility: 200.0,
                fog_density: 0.8,
                fog_height: 50.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::Mist => WeatherState {
                weather_type: WeatherType::Mist,
                intensity: 0.2,
                cloud_coverage: 0.2,
                precipitation: 0.0,
                wind_speed: 0.5,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 12.0,
                humidity: 0.95,
                pressure: 1020.0,
                visibility: 1000.0,
                fog_density: 0.4,
                fog_height: 30.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::Sandstorm => WeatherState {
                weather_type: WeatherType::Sandstorm,
                intensity: 0.9,
                cloud_coverage: 0.6,
                precipitation: 0.0,
                wind_speed: 25.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 35.0,
                humidity: 0.1,
                pressure: 1005.0,
                visibility: 50.0,
                fog_density: 0.6,
                fog_height: 200.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
            WeatherType::Heatwave => WeatherState {
                weather_type: WeatherType::Heatwave,
                intensity: 0.3,
                cloud_coverage: 0.1,
                precipitation: 0.0,
                wind_speed: 1.0,
                wind_direction: Vec3::new(1.0, 0.0, 0.0).normalize(),
                temperature: 40.0,
                humidity: 0.15,
                pressure: 1010.0,
                visibility: 20000.0,
                fog_density: 0.0,
                fog_height: 100.0,
                lightning_active: false,
                lightning_timer: 0.0,
            },
        }
    }

    fn interpolate_weather(&mut self, t: f32) {
        self.current_state.intensity = self.lerp(self.current_state.intensity, self.target_state.intensity, t);
        self.current_state.cloud_coverage = self.lerp(self.current_state.cloud_coverage, self.target_state.cloud_coverage, t);
        self.current_state.precipitation = self.lerp(self.current_state.precipitation, self.target_state.precipitation, t);
        self.current_state.wind_speed = self.lerp(self.current_state.wind_speed, self.target_state.wind_speed, t);
        self.current_state.wind_direction = self.current_state.wind_direction.lerp(self.target_state.wind_direction, t).normalize_or_zero();
        self.current_state.temperature = self.lerp(self.current_state.temperature, self.target_state.temperature, t);
        self.current_state.humidity = self.lerp(self.current_state.humidity, self.target_state.humidity, t);
        self.current_state.pressure = self.lerp(self.current_state.pressure, self.target_state.pressure, t);
        self.current_state.visibility = self.lerp(self.current_state.visibility, self.target_state.visibility, t);
        self.current_state.fog_density = self.lerp(self.current_state.fog_density, self.target_state.fog_density, t);
        self.current_state.fog_height = self.lerp(self.current_state.fog_height, self.target_state.fog_height, t);

        // Switch weather type at midpoint
        if t > 0.5 {
            self.current_state.weather_type = self.target_state.weather_type;
        }

        // Update cloud layer
        self.cloud_layer.coverage = self.current_state.cloud_coverage;
        self.cloud_layer.density = self.current_state.intensity * 0.5 + 0.1;
    }

    fn lerp(&self, a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }

    fn update_clouds(&mut self, dt: f32) {
        // Move cloud offset
        self.cloud_offset += self.cloud_layer.direction * self.cloud_layer.speed * dt;

        // Wrap offset
        let wrap = 10000.0;
        self.cloud_offset.x = (self.cloud_offset.x % wrap + wrap) % wrap;
        self.cloud_offset.z = (self.cloud_offset.z % wrap + wrap) % wrap;

        // Update cloud layer properties based on weather
        match self.current_state.weather_type {
            WeatherType::Clear => {
                self.cloud_layer.coverage = 0.05;
                self.cloud_layer.density = 0.05;
            }
            WeatherType::PartlyCloudy => {
                self.cloud_layer.coverage = 0.4;
                self.cloud_layer.density = 0.3;
            }
            WeatherType::Overcast | WeatherType::LightRain | WeatherType::HeavyRain => {
                self.cloud_layer.coverage = 0.9;
                self.cloud_layer.density = 0.7;
            }
            WeatherType::Thunderstorm => {
                self.cloud_layer.coverage = 1.0;
                self.cloud_layer.density = 1.0;
            }
            _ => {}
        }
    }

    fn update_precipitation(&mut self, dt: f32) {
        // Update rain particles
        if self.current_state.precipitation > 0.0 && matches!(
            self.current_state.weather_type,
            WeatherType::LightRain | WeatherType::HeavyRain | WeatherType::Thunderstorm
        ) {
            self.spawn_rain_particles(dt);
        }

        // Update snow particles
        if self.current_state.precipitation > 0.0 && matches!(
            self.current_state.weather_type,
            WeatherType::LightSnow | WeatherType::HeavySnow | WeatherType::Blizzard
        ) {
            self.spawn_snow_particles(dt);
        }

        // Update existing particles
        self.rain_particles.retain_mut(|p| {
            p.position += p.velocity * dt;
            p.lifetime -= dt;
            p.lifetime > 0.0
        });

        self.snow_particles.retain_mut(|p| {
            p.position += p.velocity * dt;
            p.rotation += p.rotation_speed * dt;
            p.lifetime -= dt;
            p.lifetime > 0.0
        });
    }

    fn spawn_rain_particles(&mut self, dt: f32) {
        let spawn_count = (self.current_state.precipitation * 1000.0 * dt) as usize;

        for _ in 0..spawn_count.min(100) {
            let pos = Vec3::new(
                self.rng.gen_range(-50.0..50.0),
                100.0,
                self.rng.gen_range(-50.0..50.0),
            );

            let vel = Vec3::new(
                self.current_state.wind_direction.x * 2.0,
                -20.0 - self.rng.gen::<f32>() * 10.0,
                self.current_state.wind_direction.z * 2.0,
            );

            self.rain_particles.push(RainParticle {
                position: pos,
                velocity: vel,
                size: self.rng.gen_range(0.5..2.0),
                lifetime: 5.0,
                max_lifetime: 5.0,
            });
        }
    }

    fn spawn_snow_particles(&mut self, dt: f32) {
        let spawn_count = (self.current_state.precipitation * 500.0 * dt) as usize;

        for _ in 0..spawn_count.min(50) {
            let pos = Vec3::new(
                self.rng.gen_range(-50.0..50.0),
                100.0,
                self.rng.gen_range(-50.0..50.0),
            );

            let vel = Vec3::new(
                self.current_state.wind_direction.x * 1.0,
                -2.0 - self.rng.gen::<f32>() * 2.0,
                self.current_state.wind_direction.z * 1.0,
            );

            self.snow_particles.push(SnowParticle {
                position: pos,
                velocity: vel,
                size: self.rng.gen_range(0.1..0.5),
                rotation: self.rng.gen::<f32>() * std::f32::consts::TAU,
                rotation_speed: self.rng.gen_range(-2.0..2.0),
                lifetime: 10.0,
                max_lifetime: 10.0,
            });
        }
    }

    fn update_wind(&mut self, dt: f32) {
        // Add turbulence
        let turbulence = Vec3::new(
            (self.rng.gen::<f32>() - 0.5) * 0.1,
            0.0,
            (self.rng.gen::<f32>() - 0.5) * 0.1,
        );

        self.current_state.wind_direction = (self.current_state.wind_direction + turbulence * dt).normalize_or_zero();

        // Slowly change wind speed
        let target_speed = match self.current_state.weather_type {
            WeatherType::Blizzard => 20.0,
            WeatherType::Thunderstorm => 12.0,
            WeatherType::HeavyRain => 8.0,
            WeatherType::Sandstorm => 25.0,
            WeatherType::Clear => 2.0,
            _ => 5.0,
        };

        self.current_state.wind_speed += (target_speed - self.current_state.wind_speed) * dt * 0.1;
    }

    fn update_temperature(&mut self) {
        // Temperature varies with time of day
        let day_temp = match self.current_state.weather_type {
            WeatherType::Clear => 28.0,
            WeatherType::PartlyCloudy => 24.0,
            WeatherType::Overcast => 18.0,
            WeatherType::LightRain => 16.0,
            WeatherType::HeavyRain => 14.0,
            WeatherType::Thunderstorm => 15.0,
            WeatherType::LightSnow => -2.0,
            WeatherType::HeavySnow => -8.0,
            WeatherType::Blizzard => -15.0,
            WeatherType::Fog => 10.0,
            WeatherType::Mist => 12.0,
            WeatherType::Sandstorm => 35.0,
            WeatherType::Heatwave => 40.0,
        };

        let night_temp = day_temp - 10.0;

        // Cosine interpolation
        let time_factor = (self.time_of_day * std::f32::consts::TAU).cos();
        let target_temp = night_temp + (day_temp - night_temp) * 0.5 * (1.0 + time_factor);

        self.current_state.temperature += (target_temp - self.current_state.temperature) * 0.01;
    }

    fn update_fog(&mut self) {
        // Fog based on weather and time
        match self.current_state.weather_type {
            WeatherType::Fog => {
                self.current_state.fog_density = 0.8;
                self.current_state.fog_height = 50.0;
            }
            WeatherType::Mist => {
                self.current_state.fog_density = 0.4;
                self.current_state.fog_height = 30.0;
            }
            WeatherType::LightRain | WeatherType::HeavyRain => {
                self.current_state.fog_density = 0.2;
                self.current_state.fog_height = 100.0;
            }
            WeatherType::LightSnow | WeatherType::HeavySnow => {
                self.current_state.fog_density = 0.3;
                self.current_state.fog_height = 80.0;
            }
            WeatherType::Blizzard => {
                self.current_state.fog_density = 0.8;
                self.current_state.fog_height = 50.0;
            }
            WeatherType::Sandstorm => {
                self.current_state.fog_density = 0.6;
                self.current_state.fog_height = 200.0;
            }
            _ => {
                // Natural fog at night/dawn
                if matches!(self.day_phase, TimeOfDay::Dawn | TimeOfDay::Night) {
                    self.current_state.fog_density = 0.1;
                    self.current_state.fog_height = 100.0;
                } else {
                    self.current_state.fog_density = 0.0;
                }
            }
        }
    }

    /// Get current weather state
    pub fn state(&self) -> &WeatherState {
        &self.current_state
    }

    /// Get time of day (0.0 - 1.0)
    pub fn time_of_day(&self) -> f32 {
        self.time_of_day
    }

    /// Get day phase
    pub fn day_phase(&self) -> TimeOfDay {
        self.day_phase
    }

    /// Get sun direction
    pub fn sun_direction(&self) -> Vec3 {
        let angle = self.time_of_day * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
        Vec3::new(angle.cos(), angle.sin(), 0.0).normalize()
    }

    /// Get sun color
    pub fn sun_color(&self) -> Vec3 {
        let sun_dir = self.sun_direction();
        let height = sun_dir.y;

        if height > 0.1 {
            // Day
            Vec3::new(1.0, 0.95, 0.85)
        } else if height > -0.1 {
            // Sunrise/sunset
            let t = (height + 0.1) / 0.2;
            Vec3::new(1.0, 0.5, 0.2).lerp(Vec3::new(1.0, 0.95, 0.85), t)
        } else {
            // Night
            Vec3::new(0.3, 0.35, 0.5)
        }
    }

    /// Get ambient color
    pub fn ambient_color(&self) -> Vec3 {
        let sun_dir = self.sun_direction();
        let height = sun_dir.y;

        if height > 0.2 {
            Vec3::new(0.3, 0.4, 0.6) * 0.3
        } else if height > -0.2 {
            let t = (height + 0.2) / 0.4;
            Vec3::new(0.6, 0.3, 0.1).lerp(Vec3::new(0.3, 0.4, 0.6), t) * 0.2
        } else {
            Vec3::new(0.05, 0.07, 0.15) * 0.1
        }
    }

    /// Get fog color
    pub fn fog_color(&self) -> Vec3 {
        match self.current_state.weather_type {
            WeatherType::Sandstorm => Vec3::new(0.8, 0.6, 0.4),
            WeatherType::Fog | WeatherType::Mist => Vec3::new(0.6, 0.6, 0.65),
            WeatherType::HeavyRain | WeatherType::Thunderstorm => Vec3::new(0.4, 0.45, 0.5),
            WeatherType::Blizzard => Vec3::new(0.9, 0.9, 0.95),
            _ => self.ambient_color() * 1.5,
        }
    }

    /// Get rain particles for rendering
    pub fn rain_particles(&self) -> &[RainParticle] {
        &self.rain_particles
    }

    /// Get snow particles for rendering
    pub fn snow_particles(&self) -> &[SnowParticle] {
        &self.snow_particles
    }

    /// Get cloud layer for rendering
    pub fn cloud_layer(&self) -> &CloudLayer {
        &self.cloud_layer
    }

    /// Get cloud offset
    pub fn cloud_offset(&self) -> Vec3 {
        self.cloud_offset
    }

    /// Force weather change
    pub fn set_weather(&mut self, weather: WeatherType, transition_time: f32) {
        self.target_state = Self::weather_type_to_state(weather);
        self.transition_duration = transition_time;
        self.transition_timer = transition_time;
        self.next_weather_change = self.rng.gen_range(300.0..1800.0);
    }

    /// Set time of day
    pub fn set_time_of_day(&mut self, time: f32) {
        self.time_of_day = time.clamp(0.0, 1.0);
        self.game_time = self.time_of_day * self.config.day_length;
        self.update_day_phase();
    }

    /// Get wind vector for physics
    pub fn wind_vector(&self) -> Vec3 {
        self.current_state.wind_direction * self.current_state.wind_speed
    }
}