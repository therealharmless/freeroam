// Water Fragment Shader
// Realistic water rendering with reflection, refraction, fresnel, foam, caustics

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
    underwater_depth: f32,
    water_column_depth: f32,
    raw_underwater_depth: f32,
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
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) view_dir: vec3<f32>,
    @location(4) water_surface_y: f32,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(0) @binding(1)
var<uniform> light: LightUniform;

@group(0) @binding(2)
var<uniform> global: GlobalUniform;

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
    // Recent splashes: [absolute x, absolute z, age in seconds, strength].
    splashes: array<vec4<f32>, 4>,
}

@group(0) @binding(3)
var<uniform> water: WaterUniform;

@group(0) @binding(4)
var<uniform> inverse_view_proj: mat4x4<f32>;

@group(1) @binding(0)
var normal_map_0: texture_2d<f32>;

@group(1) @binding(1)
var normal_map_1: texture_2d<f32>;

@group(1) @binding(2)
var foam_texture: texture_2d<f32>;

@group(1) @binding(3)
var caustics_texture: texture_2d<f32>;

@group(1) @binding(4)
var reflection_texture: texture_2d<f32>;

@group(1) @binding(5)
var refraction_texture: texture_2d<f32>;

@group(1) @binding(7)
var linear_sampler: sampler;

@group(1) @binding(8)
var repeat_sampler: sampler;

@group(2) @binding(0)
var scene_depth_texture: texture_2d<f32>;

// Depth-only pre-pass entry point: color writes are masked off in the pipeline.
@fragment
fn fs_depth() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let world_pos = input.world_pos;
    let view_dir = normalize(input.view_dir);
    let normal = normalize(input.normal);

    // Sample normal maps for detail
    let normal_uv_0 = input.uv * 4.0;
    let normal_uv_1 = input.uv * 8.0 + vec2<f32>(water.time * 0.03, 0.0);

    let normal_map_0_sample = textureSample(normal_map_0, repeat_sampler, normal_uv_0).rgb * 2.0 - 1.0;
    let normal_map_1_sample = textureSample(normal_map_1, repeat_sampler, normal_uv_1).rgb * 2.0 - 1.0;

    // Blend normal maps
    let detail_normal = normalize(normal_map_0_sample + normal_map_1_sample * 0.5);

    // Camera below the wave surface at its own XZ (raw depth from the app, with the
    // same wave height as the vertex shader): draw the underside and stop here.
    if (global.raw_underwater_depth > 0.0) {
        return underwater_surface(world_pos, view_dir, normal, detail_normal);
    }

    // Perturb normal with detail
    let final_normal = perturb_normal(normal, detail_normal);

    // Light direction
    let light_dir = -light.direction;
    let half_vec = half_vector(view_dir, light_dir);

    // Fresnel term
    let n_dot_v = max(dot(final_normal, view_dir), 0.0);
    let fresnel = saturate(pow(1.0 - n_dot_v, water.fresnel_power) * water.fresnel_scale);

    // Water color based on the true distance to the ground
    let depth = calculate_water_depth(input.position.xy, input.water_surface_y);
    let water_color = mix(water.water_color_deep, water.water_color_shallow, exp(-depth / water.depth_scale));

    // Reflection
    let reflect_dir = reflect(-view_dir, final_normal);
    let reflection_uv = calc_reflection_uv(reflect_dir);
    let reflection = textureSample(reflection_texture, linear_sampler, reflection_uv).rgb;

    // Refraction offset grows with the real water depth
    let refract_dir = refract(-view_dir, final_normal, 1.0 / water.refractive_index);
    let refraction_uv = calc_refraction_uv(refract_dir, depth);
    let refraction = textureSample(refraction_texture, linear_sampler, refraction_uv).rgb;

    // Combine reflection and refraction (Fresnel blend)
    let surface_color = mix(refraction, reflection, fresnel);

    // Water volume color (scattering)
    let volume_color = water_color * (1.0 - exp(-depth * 0.5));

    // Sun specular on water
    let n_dot_h = max(dot(final_normal, half_vec), 0.0);
    let specular = pow(n_dot_h, 200.0) * fresnel * 3.0;
    let sun_specular = light.color * light.intensity * specular;

    // Foam and splash rings from recent water entries and exits
    let foam = calculate_foam(world_pos, final_normal, view_dir, depth);
    let splash = splash_rings(world_pos.xz + water.origin.xz);
    let foam_color = vec3<f32>(1.0, 1.0, 1.0) * saturate(foam + splash.x * 0.9);

    // Caustics (underwater)
    let caustics = calculate_caustics(world_pos, depth);

    // Combine everything
    var color = surface_color * (1.0 - fresnel * 0.5) + volume_color;
    color += sun_specular;
    color += foam_color;
    color += caustics * 0.3;
    color += vec3<f32>(0.30, 0.50, 0.60) * saturate(splash.y) * 0.6;

    // Alpha (for transparency sorting)
    let alpha = 1.0 - fresnel * 0.3;

    // Output linear HDR; tonemapping and gamma are done in the post pass
    return vec4<f32>(color, alpha);
}

// Expanding ripple rings and foam from recent water entries and exits.
// Returns (foam ring strength, highlight strength). Each splash is
// [absolute x, absolute z, age in seconds, strength].
fn splash_rings(abs_xz: vec2<f32>) -> vec2<f32> {
    var foam = 0.0;
    var highlight = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let splash = water.splashes[i];
        let strength = splash.w;
        if (strength > 0.0) {
            let age = splash.z;
            let dist = length(abs_xz - splash.xy);
            let radius = age * 2.4;
            let decay = max(1.0 - age / 2.5, 0.0) * strength;
            let ring_a = exp(-pow((dist - radius) / 0.28, 2.0));
            let ring_b = exp(-pow((dist - radius * 0.62) / 0.22, 2.0)) * 0.6;
            let churn = exp(-dist * dist / 0.35) * max(1.0 - age * 2.5, 0.0);
            let ripple = (ring_a + ring_b) * decay;
            foam += ripple;
            highlight += ripple * 0.7 + churn * decay * 0.6;
        }
    }
    return vec2<f32>(foam, highlight);
}

// Shared with the post-process underwater view (`post.frag.wgsl`).
// Deepness of the water column, 0 in shallow water and 1 in deep ocean; matches
// `underwater_depth_factor` in `src/graphics/water.rs`.
fn underwater_murk() -> f32 {
    let column = clamp((global.water_column_depth - 2.0) / (40.0 - 2.0), 0.0, 1.0);
    let deep = column * column * (3.0 - 2.0 * column);
    let below_surface = clamp(global.underwater_depth / 60.0, 0.0, 1.0);
    return clamp(deep * 0.65 + below_surface * 0.35, 0.0, 1.0);
}

// Underside of the water surface seen from below: Snell's window shows the bright
// sky above within about 48.6 degrees of vertical; glancing angles mirror the dark water.
fn underwater_surface(world_pos: vec3<f32>, view_dir: vec3<f32>, surface_normal: vec3<f32>, detail_normal: vec3<f32>) -> vec4<f32> {
    // Looking up from below, the surface normal points away from the camera.
    let cos_up = saturate(dot(surface_normal, -view_dir));
    // Ripple detail wobbles the window edge.
    let ripple = detail_normal.x * 0.6 + detail_normal.z * 0.4;
    let window = smoothstep(0.62, 0.72, cos_up + ripple * 0.05);
    // Through the window the sky is bright; at glancing angles the surface mirrors the water.
    // Wave slope adds light and dark bands so the ceiling reads as moving water.
    let sky = mix(vec3<f32>(0.56, 0.84, 0.98), vec3<f32>(0.86, 0.97, 1.00), saturate(0.5 + (surface_normal.x + surface_normal.z) * 1.5)) + vec3<f32>(0.22, 0.15, 0.05) * (0.5 + 0.5 * ripple);
    let reflection = (water.water_color_shallow * 0.28 + water.water_color_deep * 0.22) * (0.8 + 0.4 * saturate(0.5 + (surface_normal.x - surface_normal.z) * 1.5));
    var color = mix(reflection, sky, window);
    let splash = splash_rings(world_pos.xz + water.origin.xz);
    color += vec3<f32>(0.45, 0.72, 0.85) * saturate(splash.x) * 0.5;
    let dist = length(camera.position - world_pos);
    let murk = underwater_murk();
    let fog_color = mix(vec3<f32>(0.10, 0.42, 0.55), vec3<f32>(0.015, 0.055, 0.13), murk);
    let fog_density = mix(0.025, 0.10, murk);
    let fog = 1.0 - exp(-dist * fog_density);
    color = mix(color, fog_color, fog);
    // The window stays see-through so the scene above the surface shows through;
    // the mirror angles are nearly opaque.
    let alpha = mix(0.94, 0.55, window);
    return vec4<f32>(color, alpha);
}

fn perturb_normal(base_normal: vec3<f32>, detail_normal: vec3<f32>) -> vec3<f32> {
    // Simple normal blending
    // For proper tangent space blending, would need tangent/bitangent
    return normalize(base_normal + detail_normal * 0.3);
}

// A zero water column at the surface is missing water depth, not a shore.
// The epsilon absorbs depth-unprojection error on a flat floor.
const FLAT_SEA_LEVEL_EPSILON: f32 = 0.01;

fn calculate_water_depth(pixel: vec2<f32>, water_surface_y: f32) -> f32 {
    let depth_size = vec2<i32>(textureDimensions(scene_depth_texture));
    let coord = clamp(vec2<i32>(pixel), vec2<i32>(0), depth_size - vec2<i32>(1));
    let raw_depth = textureLoad(scene_depth_texture, coord, 0).r;

    // Clear depth means no ground was drawn behind the water at this pixel.
    if (raw_depth >= 1.0) {
        return max(water.depth_scale, 0.0);
    }

    let size = vec2<f32>(depth_size);
    let ndc = vec3<f32>(
        (pixel.x / size.x) * 2.0 - 1.0,
        1.0 - (pixel.y / size.y) * 2.0,
        raw_depth,
    );
    let ground = inverse_view_proj * vec4<f32>(ndc, 1.0);
    let ground_y = ground.y / ground.w;
    let column = water_surface_y - ground_y;

    // A flat floor at the water surface has a zero column. Treat it as deep
    // water instead of shore. Shelves below the surface and shore overlaps
    // above it keep their real shallow depth.
    if (abs(column) <= FLAT_SEA_LEVEL_EPSILON) {
        return max(water.depth_scale, 0.0);
    }
    return max(column, 0.0);
}

fn calc_reflection_uv(reflect_dir: vec3<f32>) -> vec2<f32> {
    // Convert reflection direction to cubemap/environment map UV
    // Simplified: use spherical coordinates
    let u = 0.5 + atan2(reflect_dir.z, reflect_dir.x) * 0.15915494; // 1/(2*PI)
    let v = 0.5 - asin(clamp(reflect_dir.y, -1.0, 1.0)) * 0.31830988; // 1/PI
    return vec2<f32>(u, v);
}

fn calc_refraction_uv(refract_dir: vec3<f32>, depth: f32) -> vec2<f32> {
    // Offset UV based on refraction
    let offset = refract_dir.xy * depth * 0.01;
    let u = 0.5 + atan2(refract_dir.z, refract_dir.x) * 0.15915494 + offset.x;
    let v = 0.5 - asin(clamp(refract_dir.y, -1.0, 1.0)) * 0.31830988 + offset.y;
    return vec2<f32>(u, v);
}

fn calculate_foam(world_pos: vec3<f32>, normal: vec3<f32>, view_dir: vec3<f32>, depth: f32) -> f32 {
    var foam = 0.0;

    // Shore foam (shallow water)
    let shore_foam = 1.0 - smoothstep(0.0, 2.0, depth);
    foam += shore_foam * 0.5;

    // Wave crest foam (based on normal Y)
    let crest_foam = pow(saturate(1.0 - normal.y), 4.0);
    foam += crest_foam * 0.3;

    // Texture-based foam
    let foam_uv = (world_pos.xz + water.origin.xz) * 0.05 + vec2<f32>(water.time * 0.01, 0.0);
    let foam_tex = textureSample(foam_texture, repeat_sampler, foam_uv).r;
    foam += foam_tex * 0.2;

    // View-dependent foam (fresnel)
    let view_foam = pow(1.0 - max(dot(normal, view_dir), 0.0), 3.0) * 0.1;
    foam += view_foam;

    return saturate(foam);
}

fn calculate_caustics(world_pos: vec3<f32>, depth: f32) -> vec3<f32> {
    // Only apply caustics underwater
    if (depth <= 0.0) {
        return vec3<f32>(0.0);
    }

    // Animate caustics
    let caustics_uv = (world_pos.xz + water.origin.xz) * 0.1 + vec2<f32>(water.time * 0.02, water.time * 0.01);
    let caustics = textureSample(caustics_texture, repeat_sampler, caustics_uv).rgb;

    // Fade with depth
    let fade = exp(-depth * 0.1);

    return caustics * fade * 2.0;
}

// Underwater rendering
@fragment
fn fs_underwater(input: VertexOutput) -> @location(0) vec4<f32> {
    let world_pos = input.world_pos;
    let view_dir = normalize(input.view_dir);

    // Underwater fog
    let fog_color = vec3<f32>(0.05, 0.2, 0.4);
    let fog_density = 0.05;
    let dist = length(camera.position - world_pos);
    let fog_factor = 1.0 - exp(-dist * fog_density);

    // Caustics on underwater surfaces
    let caustics = calculate_caustics(world_pos, water.water_level - camera.position.y);

    // Distortion uses absolute world XZ so it stays anchored across origin rebases.
    let absolute_xz = world_pos.xz + water.origin.xz;
    let distortion_uv = input.uv + vec2<f32>(
        sin(water.time * 2.0 + absolute_xz.x * 0.1) * 0.01,
        cos(water.time * 1.5 + absolute_xz.y * 0.1) * 0.01
    );

    let base_color = vec3<f32>(0.1, 0.3, 0.5) + caustics;
    let final_color = mix(base_color, fog_color, fog_factor);

    return vec4<f32>(sqrt(aces_tonemap(final_color)), 1.0);
}