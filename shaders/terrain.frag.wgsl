// Terrain Fragment Shader
// Texture splatting with multiple layers, triplanar mapping, detail textures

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

// Terrain uniform (must match vertex shader)
struct TerrainUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _padding1: f32,
    tile_size: f32,
    height_scale: f32,
    uv_scale: f32,
    max_lod: u32,
    chunk_distance: u32,
    _padding2: vec2<f32>,
    lod_distances: array<vec4<f32>, 2>,
    time: f32,
    _padding3: vec3<f32>,
}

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
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) layer_weights: vec4<f32>,
    @location(5) view_dir: vec3<f32>,
    @location(6) lod_morph: f32,
}

// Terrain renderer uses:
// group 0: camera (binding 0), terrain (binding 1)
// group 1: textures (bindings 0-4), sampler (binding 5)

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(0) @binding(1)
var<uniform> terrain: TerrainUniform;

@group(1) @binding(0)
var splat_texture: texture_2d<f32>;

@group(1) @binding(1)
var layer0_albedo: texture_2d<f32>;

@group(1) @binding(2)
var layer1_albedo: texture_2d<f32>;

@group(1) @binding(3)
var layer2_albedo: texture_2d<f32>;

@group(1) @binding(4)
var layer3_albedo: texture_2d<f32>;

@group(1) @binding(5)
var terrain_sampler_: sampler;

// Shadow map (single shadow map fitted around the camera)
struct ShadowUniform {
    light_view_proj: mat4x4<f32>,
}

@group(2) @binding(0)
var<uniform> shadow: ShadowUniform;

@group(2) @binding(1)
var shadow_map: texture_depth_2d;

@group(2) @binding(2)
var shadow_sampler_: sampler_comparison;

const SHADOW_MAP_SIZE: f32 = 4096.0;
const SHADOW_DEPTH_BIAS: f32 = 0.001;
const SHADOW_NORMAL_BIAS: f32 = 0.3;

// 3x3 PCF shadow lookup. Returns 1.0 in sunlight, 0.0 in full shadow.
fn sample_shadow(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    let biased_pos = world_pos + normal * SHADOW_NORMAL_BIAS;
    let light_clip = shadow.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);

    // Outside the shadow box: treat as fully lit
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }

    let texel = 1.0 / SHADOW_MAP_SIZE;
    let depth = ndc.z - SHADOW_DEPTH_BIAS;
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel * 0.75;
            // Compare level 0 explicitly: implicit-derivative sampling is not valid after the early return above
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler_, uv + offset, depth);
        }
    }
    let lit = sum / 9.0;

    // Fade to fully lit near the shadow box edge so the boundary is soft
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let fade = smoothstep(0.0, 0.05, edge);
    return mix(1.0, lit, fade);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Sample splat map for layer weights
    let splat_uv = input.world_pos.xz * terrain.uv_scale;
    let splat_weights = textureSample(splat_texture, terrain_sampler_, splat_uv).rgba;

    // Combine with vertex weights
    let final_weights = input.layer_weights * splat_weights;

    // Normalize weights
    let weight_sum = final_weights.x + final_weights.y + final_weights.z + final_weights.w;
    let weights = final_weights / max(weight_sum, 0.001);

    // Sample layer textures with triplanar mapping
    let layer0 = sample_layer_triplanar(layer0_albedo, terrain_sampler_, input.world_pos, input.normal, terrain.uv_scale * 4.0);
    let layer1 = sample_layer_triplanar(layer1_albedo, terrain_sampler_, input.world_pos, input.normal, terrain.uv_scale * 4.0);
    let layer2 = sample_layer_triplanar(layer2_albedo, terrain_sampler_, input.world_pos, input.normal, terrain.uv_scale * 4.0);
    let layer3 = sample_layer_triplanar(layer3_albedo, terrain_sampler_, input.world_pos, input.normal, terrain.uv_scale * 4.0);

    // Blend layers
    var albedo = vec3<f32>(0.0);
    albedo += layer0.rgb * weights.x;
    albedo += layer1.rgb * weights.y;
    albedo += layer2.rgb * weights.z;
    albedo += layer3.rgb * weights.w;

    // Apply vertex color tint
    albedo *= input.color.rgb;

    // Add detail texture (high frequency)
    let detail_uv = input.world_pos.xz * terrain.uv_scale * 16.0;
    let detail = textureSample(layer0_albedo, terrain_sampler_, detail_uv).rgb;
    albedo = mix(albedo, albedo * detail, 0.3);

    // Material properties per layer (simplified)
    let metallic = 0.0;
    let roughness = 0.95;

    // Normal mapping (would need normal textures per layer)
    let normal = input.normal;

    // Lighting - use hardcoded sun direction (same as main renderer)
    let view_dir = normalize(input.view_dir);
    // Direction from the surface toward the sun (matches the renderer light direction)
    let light_dir = normalize(vec3<f32>(0.75, 0.45, 0.35));
    let light_color = vec3<f32>(1.0, 0.95, 0.85) * 4.5;

    // PBR calculation
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let h = half_vector(view_dir, light_dir);
    let n_dot_l = max(dot(normal, light_dir), 0.0);
    let n_dot_v = max(dot(normal, view_dir), 0.0);
    let n_dot_h = max(dot(normal, h), 0.0);
    let v_dot_h = max(dot(view_dir, h), 0.0);

    // Fresnel
    let f = fresnel_schlick(v_dot_h, f0);

    // Distribution
    let d = distribution_ggx(normal, h, roughness);

    // Geometry
    let g = geometry_smith(normal, view_dir, light_dir, roughness);

    // Specular
    let specular = f * d * g / (4.0 * n_dot_v * n_dot_l + 0.001);

    // Diffuse
    let kd = (1.0 - f) * (1.0 - metallic);
    let diffuse = kd * albedo * RECIP_PI;

    // Sun shadow (terrain casts shadows on itself)
    let shadow_factor = sample_shadow(input.world_pos, normal);

    // Combined
    let color = (diffuse + specular) * light_color * n_dot_l * shadow_factor;

    // Ambient sky light
    let ambient = albedo * vec3<f32>(0.25, 0.32, 0.45) * 0.35;

    // Distance fog, blended toward the sky horizon color (linear HDR)
    let fog_color = vec3<f32>(0.07, 0.14, 0.32);
    let fog_distance = length(camera.position - input.world_pos);
    let fog_factor = 1.0 - exp(-fog_distance * 0.0004);
    let final_color = mix(color + ambient, fog_color, fog_factor);

    // Output linear HDR; tonemapping and gamma are done in the post pass
    return vec4<f32>(final_color, 1.0);
}

fn sample_layer_triplanar(
    texture: texture_2d<f32>,
    sampler_: sampler,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    scale: f32
) -> vec4<f32> {
    // Triplanar mapping weights based on normal
    let abs_normal = abs(normal);
    let weights = abs_normal / (abs_normal.x + abs_normal.y + abs_normal.z);

    // Project UVs on three planes
    let uv_xy = world_pos.xy * scale;
    let uv_yz = world_pos.yz * scale;
    let uv_zx = world_pos.zx * scale;

    // Sample three projections
    let sample_xy = textureSample(texture, sampler_, uv_xy);
    let sample_yz = textureSample(texture, sampler_, uv_yz);
    let sample_zx = textureSample(texture, sampler_, uv_zx);

    // Blend based on normal
    return sample_xy * weights.z + sample_yz * weights.x + sample_zx * weights.y;
}

@fragment
fn fs_wireframe(input: VertexOutput) -> @location(0) vec4<f32> {
    // Wireframe color based on height
    let height = input.world_pos.y;
    let color = mix(
        vec3<f32>(0.2, 0.6, 0.2), // Low - green
        vec3<f32>(0.6, 0.4, 0.2), // High - brown
        smoothstep(-50.0, 200.0, height)
    );
    return vec4<f32>(color, 1.0);
}