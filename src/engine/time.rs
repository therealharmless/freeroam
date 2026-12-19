//! Time management for game loop

use std::time::{Duration, Instant};

/// Game time state
#[derive(Debug, Clone, Copy)]
pub struct Time {
    /// Total time since startup
    pub total: Duration,
    /// Time since last frame (delta time)
    pub delta: Duration,
    /// Time since last fixed update
    pub fixed_delta: Duration,
    /// Current frame number
    pub frame: u64,
    /// Current fixed step number
    pub fixed_step: u64,
    /// Time scale (1.0 = normal, 0.0 = paused, 0.5 = half speed)
    pub time_scale: f32,
    /// FPS (smoothed)
    pub fps: f32,
    /// Frame time in ms (smoothed)
    pub frame_time_ms: f32,
}

impl Default for Time {
    fn default() -> Self {
        Self {
            total: Duration::ZERO,
            delta: Duration::ZERO,
            fixed_delta: Duration::from_secs_f64(1.0 / 60.0), // 60 Hz fixed timestep
            frame: 0,
            fixed_step: 0,
            time_scale: 1.0,
            fps: 60.0,
            frame_time_ms: 16.67,
        }
    }
}

impl Time {
    /// Create a new Time instance
    pub fn new() -> Self {
        Self::default()
    }

    /// Update time for a new frame
    pub fn update(&mut self, frame_time: Duration) {
        let scaled_delta = frame_time.mul_f32(self.time_scale);
        self.delta = scaled_delta;
        self.total += scaled_delta;
        self.frame += 1;

        // Smooth FPS calculation (exponential moving average)
        let frame_time_secs = frame_time.as_secs_f32();
        let instant_fps = 1.0 / frame_time_secs.max(0.0001);
        self.fps = self.fps * 0.9 + instant_fps * 0.1;
        self.frame_time_ms = self.frame_time_ms * 0.9 + (frame_time_secs * 1000.0) * 0.1;
    }

    /// Check if a fixed update should run
    pub fn should_fixed_update(&self, accumulator: Duration) -> bool {
        accumulator >= self.fixed_delta
    }

    /// Consume fixed delta from accumulator
    pub fn consume_fixed_delta(&mut self, accumulator: &mut Duration) {
        *accumulator -= self.fixed_delta;
        self.fixed_step += 1;
    }

    /// Get delta time in seconds
    pub fn delta_seconds(&self) -> f32 {
        self.delta.as_secs_f32()
    }

    /// Get total time in seconds
    pub fn total_seconds(&self) -> f32 {
        self.total.as_secs_f32()
    }

    /// Get fixed delta in seconds
    pub fn fixed_delta_seconds(&self) -> f32 {
        self.fixed_delta.as_secs_f32()
    }

    /// Set time scale (for slow motion, pause, etc.)
    pub fn set_time_scale(&mut self, scale: f32) {
        self.time_scale = scale.clamp(0.0, 10.0);
    }

    /// Pause the game
    pub fn pause(&mut self) {
        self.time_scale = 0.0;
    }

    /// Resume the game
    pub fn resume(&mut self) {
        self.time_scale = 1.0;
    }

    /// Check if paused
    pub fn is_paused(&self) -> bool {
        self.time_scale == 0.0
    }
}

/// High-resolution timer helper
pub struct Timer {
    start: Instant,
}

impl Timer {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    pub fn elapsed_seconds(&self) -> f32 {
        self.elapsed().as_secs_f32()
    }

    pub fn reset(&mut self) {
        self.start = Instant::now();
    }
}

impl Default for Timer {
    fn default() -> Self {
        Self::new()
    }
}

/// Frame limiter for targeting specific FPS
pub struct FrameLimiter {
    target_frame_time: Duration,
    last_frame: Instant,
}

impl FrameLimiter {
    pub fn new(target_fps: u32) -> Self {
        Self {
            target_frame_time: Duration::from_secs_f64(1.0 / target_fps as f64),
            last_frame: Instant::now(),
        }
    }

    /// Wait until target frame time has elapsed
    pub fn wait(&mut self) {
        let elapsed = self.last_frame.elapsed();
        if elapsed < self.target_frame_time {
            std::thread::sleep(self.target_frame_time - elapsed);
        }
        self.last_frame = Instant::now();
    }

    pub fn set_target_fps(&mut self, fps: u32) {
        self.target_frame_time = Duration::from_secs_f64(1.0 / fps as f64);
    }
}