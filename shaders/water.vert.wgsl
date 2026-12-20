// Water Vertex Shader
// Gerstner wave displacement for realistic water motion

// Common shader definitions and structures

// Camera uniform
struct CameraUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    position: vec3<f32>,
    _padding: f32,
}

// Light uniform
struct LightUniform {
    direction: vec3<f32>,
    _padding1: f32,
    color: vec3<f32>,
    intensity: f32,
    view_proj: mat4x4<f32>,
}

// Global uniform
struct GlobalUniform {
    time: f32,
    delta_time: f32,
    resolution: vec2<f32>,
    _padding: vec2<f32>,
    frame_index: u32,
    _padding2: vec3<f32>,
}

// Material parameters
struct MaterialParams {
    base_color_factor: vec4<f32>,
    metallic_factor: f32,
    roughness_factor: f32,
    alpha_mode: u32,
    alpha_cutoff: f32,
    double_sided: u32,
    _padding: vec2<f32>,
}

// Constants
const PI: f32 = 3.14159265359;
const PI2: f32 = 6.28318530718;
const RECIP_PI: f32 = 0.31830988618;
const EPSILON: f32 = 1e-5;

// Utility functions
fn saturate(x: f32) -> f32 {
    return clamp(x, 0.0, 1.0);
}

fn saturate_vec3(v: vec3<f32>) -> vec3<f32> {
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn half_vector(v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    return normalize(v + l);
}

fn reflect(v: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return v - 2.0 * dot(v, n) * n;
}

fn refract(v: vec3<f32>, n: vec3<f32>, eta: f32) -> vec3<f32> {
    let cos_theta = dot(-v, n);
    let k = 1.0 - eta * eta * (1.0 - cos_theta * cos_theta);
    if k < 0.0 {
        return vec3<f32>(0.0);
    }
    return eta * v + (eta * cos_theta - sqrt(k)) * n;
}

// Schlick's Fresnel approximation
fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(1.0 - cos_theta, 5.0);
}

// GGX Normal Distribution Function
fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let n_dot_h = max(dot(n, h), 0.0);
    let n_dot_h2 = n_dot_h * n_dot_h;
    let denom = n_dot_h2 * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// Smith Geometry Function
fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / (n_dot_v * (1.0 - k) + k);
}

fn geometry_smith(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    let n_dot_v = max(dot(n, v), 0.0);
    let n_dot_l = max(dot(n, l), 0.0);
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

// ACES Tone Mapping
fn aces_tonemap(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return saturate_vec3((color * (a * color + b)) / (color * (c * color + d) + e));
}

// Reinhard Tone Mapping
fn reinhard_tonemap(hdr_color: vec3<f32>, white: f32) -> vec3<f32> {
    let color = hdr_color / (hdr_color + vec3<f32>(white));
    return saturate_vec3(color);
}

// Filmic Tone Mapping (Unreal-style)
fn filmic_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 0.22;
    let b = 0.30;
    let c = 0.10;
    let d = 0.20;
    let e = 0.01;
    let f = 0.30;
    return saturate_vec3((x * (a * x + b * vec3<f32>(1.0)) + c * vec3<f32>(1.0)) / (x * (d * x + e * vec3<f32>(1.0)) + f * vec3<f32>(1.0)) - vec3<f32>(0.01) / vec3<f32>(1.03));
}

// sRGB to linear
fn srgb_to_linear(color: vec3<f32>) -> vec3<f32> {
    return select(
        color / vec3<f32>(12.92),
        pow((color + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4)),
        color <= vec3<f32>(0.04045)
    );
}

// Linear to sRGB
fn linear_to_srgb(color: vec3<f32>) -> vec3<f32> {
    return select(
        color * vec3<f32>(12.92),
        vec3<f32>(1.055) * pow(color, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055),
        color <= vec3<f32>(0.0031308)
    );
}

// Perturb normal from normal map
fn perturb_normal(normal: vec3<f32>, tangent: vec3<f32>, bitangent: vec3<f32>, normal_ts: vec3<f32>) -> vec3<f32> {
    let tbn = mat3x3<f32>(tangent, bitangent, normal);
    return normalize(tbn * normal_ts);
}

// Calculate mip level for texture sampling
fn calc_mip_level(uv: vec2<f32>, texture_size: vec2<f32>) -> f32 {
    let dx = dpdx(uv) * texture_size;
    let dy = dpdy(uv) * texture_size;
    let d = max(length(dx), length(dy));
    return log2(max(d, EPSILON));
}

// Hash function for random
fn hash(x: vec2<f32>) -> f32 {
    return fract(sin(dot(x, vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

fn hash3(x: vec3<f32>) -> f32 {
    return fract(sin(dot(x, vec3<f32>(12.9898, 78.233, 53.539))) * 43758.5453);
}

// Random in unit sphere
fn random_in_unit_sphere(seed: vec3<f32>) -> vec3<f32> {
    let p = vec3<f32>(
        hash3(seed + vec3<f32>(1.0, 0.0, 0.0)),
        hash3(seed + vec3<f32>(0.0, 1.0, 0.0)),
        hash3(seed + vec3<f32>(0.0, 0.0, 1.0))
    );
    return normalize(p * 2.0 - 1.0);
}

// Blue noise dithering
fn blue_noise_dither(x: f32, uv: vec2<f32>, frame: u32) -> f32 {
    // Simplified - would use actual blue noise texture
    return fract(x + hash(uv + vec2<f32>(f32(frame)) * 0.01));
}

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) view_dir: vec3<f32>,
    @location(4) depth: f32,
    @location(5) water_surface_y: f32,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(0) @binding(3)
var<uniform> water: WaterUniform;

struct WaterUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    camera_pos: vec3<f32>,
    time: f32,
    water_level: f32,
    wave_amplitude: f32,
    wave_frequency: f32,
    wave_speed: f32,
    water_color_shallow: vec3<f32>,
    water_color_deep: vec3<f32>,
    fresnel_power: f32,
    fresnel_scale: f32,
    refractive_index: f32,
    depth_scale: f32,
    _pad_origin: f32,
    origin: vec3<f32>,
    _pad_end: f32,
}

// Gerstner wave parameters
struct GerstnerWave {
    direction: vec2<f32>,    // Wave direction (normalized)
    amplitude: f32,          // Wave amplitude
    frequency: f32,          // Wave frequency (wavelength = 2*PI/frequency)
    speed: f32,              // Wave speed
    phase: f32,              // Phase offset
}

// Multiple Gerstner waves for realistic water
fn gerstner_waves(pos: vec2<f32>, time: f32, amplitude: f32, frequency: f32, speed: f32) -> vec3<f32> {
    var displacement = vec3<f32>(0.0);

    // Wave 1 - Large swells
    {
        let dir = normalize(vec2<f32>(0.8, 0.6));
        let k = frequency * 0.5;
        let w = speed * 0.7;
        let a = amplitude * 1.0;
        let phase = dot(dir, pos) * k + time * w;
        let c = cos(phase);
        displacement.x += dir.x * a * c;
        displacement.z += dir.y * a * c;
        displacement.y += a * sin(phase);
    }

    // Wave 2 - Medium waves
    {
        let dir = normalize(vec2<f32>(-0.3, 0.95));
        let k = frequency * 1.2;
        let w = speed * 1.1;
        let a = amplitude * 0.4;
        let phase = dot(dir, pos) * k + time * w + 2.1;
        let c = cos(phase);
        displacement.x += dir.x * a * c;
        displacement.z += dir.y * a * c;
        displacement.y += a * sin(phase);
    }

    // Wave 3 - Small ripples
    {
        let dir = normalize(vec2<f32>(0.6, -0.8));
        let k = frequency * 3.0;
        let w = speed * 1.8;
        let a = amplitude * 0.15;
        let phase = dot(dir, pos) * k + time * w + 4.7;
        let c = cos(phase);
        displacement.x += dir.x * a * c;
        displacement.z += dir.y * a * c;
        displacement.y += a * sin(phase);
    }

    // Wave 4 - Micro detail
    {
        let dir = normalize(vec2<f32>(-0.9, -0.4));
        let k = frequency * 8.0;
        let w = speed * 3.0;
        let a = amplitude * 0.05;
        let phase = dot(dir, pos) * k + time * w + 1.3;
        let c = cos(phase);
        displacement.x += dir.x * a * c;
        displacement.z += dir.y * a * c;
        displacement.y += a * sin(phase);
    }

    return displacement;
}

// Calculate normal from Gerstner wave derivatives
fn gerstner_normal(pos: vec2<f32>, time: f32, amplitude: f32, frequency: f32, speed: f32) -> vec3<f32> {
    let eps = 0.01;
    let center = gerstner_waves(pos, time, amplitude, frequency, speed);
    let dx = gerstner_waves(pos + vec2<f32>(eps, 0.0), time, amplitude, frequency, speed);
    let dz = gerstner_waves(pos + vec2<f32>(0.0, eps), time, amplitude, frequency, speed);

    let tangent_x = vec3<f32>(eps + dx.x - center.x, dx.y - center.y, dx.z - center.z);
    let tangent_z = vec3<f32>(dz.x - center.x, dz.y - center.y, eps + dz.z - center.z);

    return normalize(cross(tangent_z, tangent_x));
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;

    // Gerstner waves use absolute world XZ so the surface stays anchored across origin rebases.
    let absolute_xz = input.position.xz + water.origin.xz;
    let displacement = gerstner_waves(absolute_xz, water.time, water.wave_amplitude, water.wave_frequency, water.wave_speed);
    let local_pos = input.position + displacement;

    // Ensure water level. Vertex Y may hold a per-chunk offset above the base level.
    output.world_pos = vec3<f32>(local_pos.x, water.water_level + local_pos.y, local_pos.z);
    output.water_surface_y = water.water_level + input.position.y;

    // Calculate normal
    output.normal = gerstner_normal(absolute_xz, water.time, water.wave_amplitude, water.wave_frequency, water.wave_speed);

    // UV coordinates (scroll with waves), anchored in absolute world space
    output.uv = absolute_xz * 0.05 + water.time * 0.02 * vec2<f32>(0.5, 0.3);

    // View direction
    output.view_dir = normalize(camera.position - output.world_pos);

    // Transform to clip space
    output.position = camera.view_proj * vec4<f32>(output.world_pos, 1.0);

    // Depth for foam/shallow calculations
    output.depth = output.position.z / output.position.w;

    return output;
}