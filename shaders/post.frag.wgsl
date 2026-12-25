// Post-Processing Fragment Shader
// Final pass: combines the FXAA-smoothed scene with bloom, then applies ACES
// tonemapping, vignette and film grain. Output is linear; the sRGB swapchain
// target encodes it to sRGB in hardware.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

struct GlobalUniform {
    time: f32,
    delta_time: f32,
    resolution: vec2<f32>,
    _padding: vec2<f32>,
    frame_index: u32,
    _padding2: vec3<f32>,
    underwater_depth: f32,
    water_column_depth: f32,
    _padding3: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> global: GlobalUniform;

@group(1) @binding(0)
var scene_texture: texture_2d<f32>;

@group(1) @binding(1)
var bloom_texture: texture_2d<f32>;

@group(1) @binding(2)
var linear_sampler_: sampler;

// Single-sample opaque scene depth copy, used to measure fog distance underwater.
@group(1) @binding(3)
var scene_depth_texture: texture_2d<f32>;

@group(1) @binding(4)
var<uniform> inverse_view_proj: mat4x4<f32>;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    position: vec3<f32>,
    _padding: f32,
}

@group(1) @binding(5)
var<uniform> camera: CameraUniform;

// ACES tone mapping
fn aces_tonemap(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((color * (a * color + b)) / (color * (c * color + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Slight darkening toward the screen corners
fn vignette(color: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let dist = distance(uv, vec2<f32>(0.5)) * 1.4;
    return color * mix(0.85, 1.0, smoothstep(0.9, 0.4, dist));
}

fn hash(x: vec2<f32>) -> f32 {
    return fract(sin(dot(x, vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

fn film_grain(color: vec3<f32>, uv: vec2<f32>, frame: u32) -> vec3<f32> {
    let grain_amount = 0.006;
    let noise = hash(uv * 100.0 + vec2<f32>(f32(frame % 60) * 10.0));
    return color + (noise - 0.5) * 2.0 * grain_amount;
}

// Underwater light shafts: soft slanted bands that lean across the screen.
fn underwater_light_shafts(uv: vec2<f32>, time: f32) -> f32 {
    // Lean the bands with screen height so they read as beams from the surface.
    let p = vec2<f32>(uv.x + uv.y * 0.35, uv.y);
    let band_a = sin(p.x * 17.0 + time * 0.32 + sin(p.x * 6.0 + time * 0.17) * 1.6);
    let band_b = sin(p.x * 29.0 - time * 0.2 + 1.9 + p.y * 2.0);
    let band_c = sin(p.x * 8.5 + time * 0.1 + 2.7);
    let mask = smoothstep(-0.15, 0.95, band_a * 0.55 + band_b * 0.25 + band_c * 0.4);
    let beams = pow(mask, 3.0) * (0.35 + 0.65 * smoothstep(1.0, 0.0, uv.y));
    return beams;
}

// Underwater drifting specks: two layers of small motes that shift with the camera
// position and time, so they give a sense of depth and motion.
fn underwater_specks(uv: vec2<f32>, aspect: f32, time: f32, camera_pos: vec3<f32>) -> f32 {
    let p = vec2<f32>(uv.x * aspect, uv.y);
    // Layer 1: larger, faster motes near the camera.
    let a = p * 6.0 + vec2<f32>(camera_pos.x * 0.22 + time * 0.07, camera_pos.y * 0.22 + time * 0.04);
    let cell_a = floor(a);
    let local_a = fract(a) - vec2<f32>(0.5);
    let rnd_a = hash(cell_a);
    let offset_a = (vec2<f32>(hash(cell_a + vec2<f32>(1.7, 3.1)), hash(cell_a + vec2<f32>(5.3, 0.7))) - vec2<f32>(0.5)) * 0.5;
    let drift_a = vec2<f32>(sin(time * 0.35 + rnd_a * 6.283), cos(time * 0.27 + rnd_a * 4.1)) * 0.1;
    let radius_a = mix(0.02, 0.05, hash(cell_a + vec2<f32>(9.2, 4.4)));
    let speck_a = smoothstep(radius_a, 0.0, length(local_a - offset_a - drift_a)) * step(0.6, rnd_a);
    // Layer 2: smaller, slower motes farther away.
    let b = p * 11.0 + vec2<f32>(camera_pos.x * 0.12 - time * 0.04, camera_pos.y * 0.12 + time * 0.025);
    let cell_b = floor(b);
    let local_b = fract(b) - vec2<f32>(0.5);
    let rnd_b = hash(cell_b);
    let offset_b = (vec2<f32>(hash(cell_b + vec2<f32>(2.9, 7.3)), hash(cell_b + vec2<f32>(8.1, 1.5))) - vec2<f32>(0.5)) * 0.55;
    let drift_b = vec2<f32>(cos(time * 0.22 + rnd_b * 5.3), sin(time * 0.31 + rnd_b * 7.9)) * 0.08;
    let radius_b = mix(0.015, 0.035, hash(cell_b + vec2<f32>(3.4, 8.8)));
    let speck_b = smoothstep(radius_b, 0.0, length(local_b - offset_b - drift_b)) * step(0.68, rnd_b);
    let twinkle = 0.65 + 0.35 * sin(time * 1.1 + rnd_a * 9.0);
    return speck_a * twinkle + speck_b * 0.6;
}

// Underwater camera view: blue tint and distance fog whose strength changes with
// the water depth. Shallow water stays clear and bright; deep water gets darker
// with thicker fog and a deeper blue. Matches `underwater_depth_factor` in
// `src/graphics/water.rs`. The effect fades in over the first 0.35 m below the
// surface so crossing the surface is not a hard cut.
fn underwater_murk() -> f32 {
    let column = clamp((global.water_column_depth - 2.0) / (40.0 - 2.0), 0.0, 1.0);
    let deep = column * column * (3.0 - 2.0 * column);
    let below_surface = clamp(global.underwater_depth / 60.0, 0.0, 1.0);
    return clamp(deep * 0.65 + below_surface * 0.35, 0.0, 1.0);
}

fn apply_underwater(color_in: vec3<f32>, pixel: vec2<f32>, uv: vec2<f32>) -> vec3<f32> {
    let enter = clamp(global.underwater_depth / 0.35, 0.0, 1.0);
    let murk = underwater_murk();
    let fog_color = mix(vec3<f32>(0.10, 0.42, 0.55), vec3<f32>(0.015, 0.055, 0.13), murk);
    let tint = mix(vec3<f32>(0.80, 0.96, 1.0), vec3<f32>(0.42, 0.62, 0.88), murk);
    let brightness = mix(1.0, 0.62, murk);
    let fog_density = mix(0.025, 0.10, murk);
    let base_fog = mix(0.04, 0.16, murk);

    // Distance to the opaque scene from the single-sample depth copy. Clear depth
    // (sky or the water surface) keeps its own shading and gets no distance fog.
    let depth_size = vec2<i32>(textureDimensions(scene_depth_texture));
    let coord = clamp(vec2<i32>(pixel), vec2<i32>(0), depth_size - vec2<i32>(1));
    let raw_depth = textureLoad(scene_depth_texture, coord, 0).r;
    var fog_distance = 0.0;
    if (raw_depth < 0.9999) {
        let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, raw_depth);
        let clip = inverse_view_proj * vec4<f32>(ndc, 1.0);
        let scene_pos = clip.xyz / clip.w;
        fog_distance = length(scene_pos - camera.position);
    }

    var color = color_in * tint * brightness;
    let distance_fog = 1.0 - exp(-fog_distance * fog_density);
    let fog = clamp(distance_fog + base_fog, 0.0, 1.0) * enter;
    color = mix(color, fog_color, fog);

    // Light shafts from the surface fade with depth; drifting specks give the water motion.
    let aspect = max(global.resolution.x / max(global.resolution.y, 1.0), 0.1);
    let shaft_fade = exp(-max(global.underwater_depth - 0.5, 0.0) / 16.0);
    let shafts = underwater_light_shafts(uv, global.time) * shaft_fade;
    let specks = underwater_specks(uv, aspect, global.time, camera.position);
    let effects = enter * mix(1.0, 0.55, murk);
    color += vec3<f32>(0.42, 0.75, 1.0) * shafts * 0.26 * effects;
    color += vec3<f32>(0.70, 0.90, 1.0) * specks * 0.5 * effects;
    return color;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let uv = input.uv;

    let scene_color = textureSample(scene_texture, linear_sampler_, uv).rgb;
    let bloom = textureSample(bloom_texture, linear_sampler_, uv).rgb;

    // Combine scene + bloom (linear HDR); the scene is already FXAA-smoothed
    var color = scene_color + bloom * 0.8;

    if (global.underwater_depth > 0.0) {
        color = apply_underwater(color, input.position.xy, uv);
    }

    color = aces_tonemap(color);
    color = vignette(color, uv);
    color = film_grain(color, uv, global.frame_index);

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
