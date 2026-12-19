// Sky/Atmosphere Fragment Shader
// Implements physically-based sky rendering (Preetham / Hosek-Wilkie model)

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

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_dir: vec3<f32>,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(0) @binding(4)
var<uniform> inverse_view_proj: mat4x4<f32>;

@group(1) @binding(0)
var<uniform> light: LightUniform;

@group(2) @binding(0)
var<uniform> global: GlobalUniform;

// Sun disk constants (radians)
const SUN_ANGULAR_RADIUS: f32 = 0.0093;
const SUN_HALO_SIZE: f32 = 0.05;

// Atmosphere parameters
struct AtmosphereParams {
    rayleigh_scattering: vec3<f32>,
    mie_scattering: vec3<f32>,
    rayleigh_scale_height: f32,
    mie_scale_height: f32,
    planet_radius: f32,
    atmosphere_radius: f32,
    density_falloff: f32,
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let view_dir = normalize(input.world_dir);
    let sun_dir = -light.direction;

    // Sun disk
    let sun_angle = acos(max(dot(view_dir, sun_dir), -1.0));
    let sun_disk = 1.0 - smoothstep(
        SUN_ANGULAR_RADIUS,
        SUN_ANGULAR_RADIUS + SUN_HALO_SIZE,
        sun_angle
    );

    // Sun color with halo (same color/intensity as the directional light, boosted so the
    // sun is much brighter than the sky and feeds the bloom pass)
    let sun_color = light.color * light.intensity * sun_disk * 4.0;

    // Atmosphere scattering (simplified Preetham)
    let atmosphere_color = compute_atmosphere(view_dir, sun_dir, global.time);

    // Combine
    let sky_color = atmosphere_color + sun_color;

    // Add stars at night only
    let stars = compute_stars(view_dir, sun_dir, global.time);

    // Output linear HDR; tonemapping and gamma are done in the post pass
    return vec4<f32>(sky_color + stars, 1.0);
}

fn compute_atmosphere(view_dir: vec3<f32>, sun_dir: vec3<f32>, time: f32) -> vec3<f32> {
    // Simplified atmospheric scattering
    // Based on Preetham model

    let atmosphere: AtmosphereParams = AtmosphereParams(
        vec3<f32>(5.8e-6, 13.5e-6, 33.1e-6), // Rayleigh scattering coefficients (RGB)
        vec3<f32>(4.0e-6),                    // Mie scattering coefficient
        8000.0,                                // Rayleigh scale height
        1200.0,                                // Mie scale height
        6360000.0,                             // Planet radius (Earth)
        6420000.0,                             // Atmosphere radius
        0.25                                   // Density falloff
    );

    // Zenith angle
    let cos_theta = max(dot(view_dir, vec3<f32>(0.0, 1.0, 0.0)), 0.0);
    let theta = acos(cos_theta);

    // Sun angle
    let cos_sun = max(dot(sun_dir, vec3<f32>(0.0, 1.0, 0.0)), -1.0);
    let sun_theta = acos(cos_sun);

    // Phase functions
    let rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    let g = 0.76; // Mie asymmetry parameter
    let mie_phase = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * cos_theta, 1.5));

    // Optical depth
    let h = camera.position.y;
    let ray_optical_depth = exp(-h / atmosphere.rayleigh_scale_height);
    let mie_optical_depth = exp(-h / atmosphere.mie_scale_height);

    // Scattering
    let rayleigh = atmosphere.rayleigh_scattering * rayleigh_phase * ray_optical_depth;
    let mie = atmosphere.mie_scattering * mie_phase * mie_optical_depth;

    // Intensity based on sun height
    let sun_intensity = max(cos_sun, 0.0);
    let sky_color = (rayleigh + mie) * sun_intensity * 26000.0;

    // Night sky
    let night_color = vec3<f32>(0.01, 0.015, 0.03) * (1.0 - sun_intensity);

    return sky_color + night_color;
}

fn compute_stars(view_dir: vec3<f32>, sun_dir: vec3<f32>, time: f32) -> vec3<f32> {
    // Stars fade out when the sun is above the horizon
    let night = smoothstep(0.05, -0.15, sun_dir.y);
    if (night <= 0.0) {
        return vec3<f32>(0.0);
    }

    // Procedural stars
    let uv = vec2<f32>(
        atan(view_dir.z / view_dir.x),
        asin(view_dir.y)
    );

    let star_noise = hash(uv * 1000.0 + time * 0.1);
    let star = step(0.999, star_noise) * vec3<f32>(1.0) * smoothstep(0.0, 0.5, star_noise);

    return star * 0.1 * night;
}

// Fog for distance blending
fn atmospheric_fog(color: vec3<f32>, distance: f32, fog_density: f32, fog_color: vec3<f32>) -> vec3<f32> {
    let fog_factor = 1.0 - exp(-distance * fog_density);
    return mix(color, fog_color, fog_factor);
}