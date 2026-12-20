// PBR Fragment Shader
// Implements physically-based rendering with metallic-roughness workflow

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

// Shadow uniform (single sun shadow map, shared with the terrain shader)
struct ShadowUniform {
    light_view_proj: mat4x4<f32>,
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

// Per-material uniform (group 3, binding 6). Matches MaterialUniform in renderer.rs.
struct MaterialUniform {
    base_color_factor: vec4<f32>,
    emissive_factor: vec4<f32>,
    metallic_factor: f32,
    roughness_factor: f32,
    normal_scale: f32,
    occlusion_strength: f32,
    alpha_mode: u32,
    alpha_cutoff: f32,
    double_sided: u32,
    _padding: f32,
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

// Microfacet BRDF for GGX
struct MicrofacetBRDF {
    albedo: vec3<f32>,
    f0: vec3<f32>,
    roughness: f32,
    metallic: f32,
}

fn microfacet_brdf(brdf: MicrofacetBRDF, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let h = half_vector(v, l);
    let n_dot_v = max(dot(n, v), EPSILON);
    let n_dot_l = max(dot(n, l), EPSILON);
    let n_dot_h = max(dot(n, h), EPSILON);
    let v_dot_h = max(dot(v, h), EPSILON);

    // F (Fresnel)
    let f = fresnel_schlick(v_dot_h, brdf.f0);

    // D (Distribution)
    let d = distribution_ggx(n, h, brdf.roughness);

    // G (Geometry)
    let g = geometry_smith(n, v, l, brdf.roughness);

    // Specular
    let specular = f * d * g / (4.0 * n_dot_v * n_dot_l + EPSILON);

    // Diffuse
    let kd = (vec3<f32>(1.0) - f) * (1.0 - brdf.metallic);
    let diffuse = kd * brdf.albedo * RECIP_PI;

    return diffuse + specular;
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

// Lighting calculations and utilities

// Common shader definitions and structures

// Camera uniform
fn evaluate_directional_light(
    light: LightUniform,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    material: MicrofacetBRDF
) -> vec3<f32> {
    let light_dir = -light.direction;
    let n_dot_l = max(dot(normal, light_dir), 0.0);

    if n_dot_l <= 0.0 {
        return vec3<f32>(0.0);
    }

    let brdf_result = microfacet_brdf(material, normal, view_dir, light_dir);
    let light_color = light.color * light.intensity * n_dot_l;

    return brdf_result * light_color;
}

// Point light evaluation
fn evaluate_point_light(
    position: vec3<f32>,
    color: vec3<f32>,
    intensity: f32,
    range: f32,
    attenuation: vec3<f32>, // constant, linear, quadratic
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    material: MicrofacetBRDF
) -> vec3<f32> {
    let light_vec = position - world_pos;
    let distance = length(light_vec);
    let light_dir = light_vec / distance;

    let n_dot_l = max(dot(normal, light_dir), 0.0);
    if n_dot_l <= 0.0 {
        return vec3<f32>(0.0);
    }

    // Attenuation
    let attenuation_factor = 1.0 / (attenuation.x + attenuation.y * distance + attenuation.z * distance * distance);
    // Smooth falloff near range limit
    let range_falloff = smoothstep(range, range * 0.8, distance);
    let total_attenuation = attenuation_factor * range_falloff;

    let brdf_result = microfacet_brdf(material, normal, view_dir, light_dir);
    let light_color = color * intensity * total_attenuation * n_dot_l;

    return brdf_result * light_color;
}

// Spot light evaluation
fn evaluate_spot_light(
    position: vec3<f32>,
    direction: vec3<f32>,
    color: vec3<f32>,
    intensity: f32,
    range: f32,
    inner_cos: f32,
    outer_cos: f32,
    attenuation: vec3<f32>,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    material: MicrofacetBRDF
) -> vec3<f32> {
    let light_vec = position - world_pos;
    let distance = length(light_vec);
    let light_dir = light_vec / distance;

    let n_dot_l = max(dot(normal, light_dir), 0.0);
    if n_dot_l <= 0.0 {
        return vec3<f32>(0.0);
    }

    // Spot angle attenuation
    let spot_cos = dot(-light_dir, direction);
    let spot_factor = smoothstep(outer_cos, inner_cos, spot_cos);
    if spot_factor <= 0.0 {
        return vec3<f32>(0.0);
    }

    // Distance attenuation
    let attenuation_factor = 1.0 / (attenuation.x + attenuation.y * distance + attenuation.z * distance * distance);
    let range_falloff = smoothstep(range, range * 0.8, distance);
    let total_attenuation = attenuation_factor * range_falloff * spot_factor;

    let brdf_result = microfacet_brdf(material, normal, view_dir, light_dir);
    let light_color = color * intensity * total_attenuation * n_dot_l;

    return brdf_result * light_color;
}

// Image-Based Lighting (IBL) - Pre-filtered environment map
fn evaluate_ibl(
    env_map: texture_cube<f32>,
    sampler_: sampler,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    material: MicrofacetBRDF,
    roughness: f32
) -> vec3<f32> {
    // This would use pre-filtered environment maps
    // Simplified implementation:
    let reflect_dir = reflect(-view_dir, normal);
    let env_color = textureSample(env_map, sampler_, reflect_dir).rgb;

    // Approximate with split-sum
    // In practice, use pre-filtered cubemap mip levels for roughness
    let f0 = material.f0;
    let f = fresnel_schlick(max(dot(normal, view_dir), 0.0), f0);

    let kd = (vec3<f32>(1.0) - f) * (1.0 - material.metallic);
    let diffuse = kd * material.albedo * RECIP_PI * env_color;
    let specular = f * env_color; // Simplified

    return diffuse + specular;
}

const SHADOW_MAP_SIZE: f32 = 4096.0;
const SHADOW_DEPTH_BIAS: f32 = 0.001;
const SHADOW_NORMAL_BIAS: f32 = 0.15;

// 3x3 PCF lookup in the single sun shadow map. Returns 1.0 in sunlight, 0.0 in full shadow.
fn shadow_factor(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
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
            // Explicit LOD 0: implicit-derivative sampling is not valid after the early return above
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler_, uv + offset, depth);
        }
    }
    let lit = sum / 9.0;

    // Fade to fully lit near the shadow box edge so the boundary is soft
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let fade = smoothstep(0.0, 0.05, edge);
    return mix(1.0, lit, fade);
}

// Screen-space ambient occlusion (SSAO)
fn ssao(
    normal: vec3<f32>,
    world_pos: vec3<f32>,
    noise_texture: texture_2d<f32>,
    noise_sampler_: sampler,
    ssao_radius: f32,
    ssao_bias: f32,
    ssao_kernel: array<vec3<f32>, 64>
) -> f32 {
    // Reconstruct view space position from depth
    // Sample kernel
    var occlusion = 0.0;
    for (var i = 0; i < 64; i++) {
        let sample_pos = world_pos + ssao_kernel[i] * ssao_radius;
        // Would need depth buffer access
        // occlusion += step(...);
    }
    return 1.0 - occlusion / 64.0;
}

// Volumetric fog
fn volumetric_fog(
    world_pos: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    fog_density: f32,
    fog_height_falloff: f32,
    fog_ground_level: f32,
    phase_g: f32
) -> vec3<f32> {
    // Ray march through fog
    // Simplified single-scattering
    let height_factor = exp(-max(world_pos.y - fog_ground_level, 0.0) * fog_height_falloff);
    let density = fog_density * height_factor;

    // Phase function (Henyey-Greenstein)
    let cos_theta = dot(view_dir, light_dir);
    let phase = (1.0 - phase_g * phase_g) / (4.0 * PI * pow(1.0 + phase_g * phase_g - 2.0 * phase_g * cos_theta, 1.5));

    // Light scattering
    let scattering = density * phase;

    return vec3<f32>(scattering);
}

// Bloom threshold
fn bloom_threshold(color: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    // Soft threshold
    return max(vec3<f32>(0.0), color - threshold) * (1.0 / (color + knee));
}

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(1) @binding(0)
var<uniform> light: LightUniform;

@group(4) @binding(0)
var<uniform> shadow: ShadowUniform;

@group(4) @binding(1)
var shadow_map: texture_depth_2d;

@group(4) @binding(2)
var shadow_sampler_: sampler_comparison;

@group(2) @binding(0)
var<uniform> global: GlobalUniform;

@group(3) @binding(0)
var albedo_texture: texture_2d<f32>;

@group(3) @binding(1)
var normal_texture: texture_2d<f32>;

@group(3) @binding(2)
var metallic_roughness_texture: texture_2d<f32>;

@group(3) @binding(3)
var occlusion_texture: texture_2d<f32>;

@group(3) @binding(4)
var emissive_texture: texture_2d<f32>;

@group(3) @binding(5)
var material_sampler_: sampler;

@group(3) @binding(6)
var<uniform> material: MaterialUniform;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) bitangent: vec3<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) uv2: vec2<f32>,
    @location(6) view_dir: vec3<f32>,
}

@fragment
fn fs_main(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    // Sample material textures. Color textures use sRGB formats (decoded to linear by the GPU);
    // normal, metallic-roughness and occlusion textures use linear formats.
    let albedo_sample = textureSample(albedo_texture, material_sampler_, input.uv);
    let albedo = albedo_sample.rgb * material.base_color_factor.rgb;
    let alpha = albedo_sample.a * material.base_color_factor.a;

    let metallic_roughness = textureSample(metallic_roughness_texture, material_sampler_, input.uv);
    let metallic = clamp(material.metallic_factor * metallic_roughness.b, 0.0, 1.0);
    let roughness = clamp(material.roughness_factor * metallic_roughness.g, 0.04, 1.0);

    let occlusion_sample = textureSample(occlusion_texture, material_sampler_, input.uv).r;
    let ao = clamp(1.0 + material.occlusion_strength * (occlusion_sample - 1.0), 0.0, 1.0);

    let emissive = textureSample(emissive_texture, material_sampler_, input.uv).rgb * material.emissive_factor.rgb;

    // Alpha test (MASK). All texture samples happen before this branch so derivatives stay in uniform control flow.
    if (material.alpha_mode == 1u && alpha < material.alpha_cutoff) {
        discard;
    }

    // Normal mapping. Back faces of double-sided materials flip the geometric normal.
    var geometric_normal = normalize(input.normal);
    if (material.double_sided != 0u && !front_facing) {
        geometric_normal = -geometric_normal;
    }
    let normal_map = textureSample(normal_texture, material_sampler_, input.uv).rgb;
    var normal_ts = normal_map * 2.0 - 1.0;
    normal_ts = normalize(vec3<f32>(normal_ts.xy * material.normal_scale, normal_ts.z));
    let normal = normalize(perturb_normal(geometric_normal, input.tangent, input.bitangent, normal_ts));

    // View direction
    let view_dir = normalize(input.view_dir);

    // Light direction
    let light_dir = -light.direction;

    // Calculate BRDF
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = fresnel_schlick(dot(view_dir, half_vector(view_dir, light_dir)), f0);
    let ndf = distribution_ggx(normal, half_vector(view_dir, light_dir), roughness);
    let g = geometry_smith(normal, view_dir, light_dir, roughness);

    // Specular
    let numerator = f * ndf * g;
    let denominator = 4.0 * max(dot(normal, view_dir), 0.0) * max(dot(normal, light_dir), 0.0) + 0.001;
    let specular = numerator / denominator;

    // Diffuse
    let kd = (1.0 - f) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;

    // Shadow from the shared sun shadow map (terrain and objects both cast into it)
    let sun_visibility = shadow_factor(input.world_pos, geometric_normal);

    // Light contribution
    let n_dot_l = max(dot(normal, light_dir), 0.0);
    let light_color = light.color * light.intensity;
    let radiance = light_color * n_dot_l * sun_visibility;

    // Small ambient fill so faces in shadow keep their color instead of going black
    let ambient = albedo * 0.12;

    // Final color (linear HDR; tonemapping and gamma are done in the post pass)
    let color = (diffuse + specular) * radiance * ao + ambient * ao + emissive;
    let out_alpha = select(1.0, alpha, material.alpha_mode == 2u);
    return vec4<f32>(color, out_alpha);
}

@fragment
fn fs_wireframe(_input: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}