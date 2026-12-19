// Lighting calculations and utilities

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
// BRDF (Bidirectional Reflectance Distribution Function) implementations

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

// Disney BRDF implementation
struct DisneyBRDF {
    base_color: vec3<f32>,
    metallic: f32,
    roughness: f32,
    specular: f32,
    specular_tint: f32,
    anisotropic: f32,
    sheen: f32,
    sheen_tint: f32,
    clearcoat: f32,
    clearcoat_gloss: f32,
}

// Evaluate Disney BRDF
fn disney_brdf(brdf: DisneyBRDF, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let h = half_vector(v, l);
    let n_dot_v = max(dot(n, v), EPSILON);
    let n_dot_l = max(dot(n, l), EPSILON);
    let n_dot_h = max(dot(n, h), EPSILON);
    let v_dot_h = max(dot(v, h), EPSILON);

    // Diffuse (Burley)
    let fd90 = 0.5 + 2.0 * v_dot_h * v_dot_h * brdf.roughness;
    let light_scatter = (1.0 - n_dot_l) * (1.0 - n_dot_v);
    let fd = (1.0 + (fd90 - 1.0) * light_scatter);
    let fss90 = v_dot_h * v_dot_h * brdf.roughness;
    let fs = (1.0 + (fss90 - 1.0) * light_scatter);
    let ss = 1.25 * (fd * (1.0 / PI) * fs * brdf.sheen * mix(vec3<f32>(1.0), brdf.base_color / max(max(brdf.base_color.r, brdf.base_color.g), brdf.base_color.b), brdf.sheen_tint));

    // Specular (GGX)
    let c_spec = mix(brdf.specular * 0.08 * mix(vec3<f32>(1.0), brdf.base_color / max(max(brdf.base_color.r, brdf.base_color.g), brdf.base_color.b), brdf.specular_tint), brdf.base_color, brdf.metallic);
    let csheen = brdf.base_color;
    let cdiff = (1.0 - brdf.metallic) * brdf.base_color / PI;

    let f = fresnel_schlick(v_dot_h, c_spec);
    let d = distribution_ggx(n, h, brdf.roughness);
    let g = geometry_smith(n, v, l, brdf.roughness);

    let specular = f * d * g / (4.0 * n_dot_v * n_dot_l + EPSILON);
    let diffuse = cdiff * fd;

    // Clearcoat
    let clearcoat = brdf.clearcoat * 0.25 * distribution_ggx(n, h, mix(0.1, 0.001, brdf.clearcoat_gloss)) * geometry_smith(n, v, l, mix(0.1, 0.001, brdf.clearcoat_gloss)) * fresnel_schlick(v_dot_h, vec3<f32>(0.04));

    return diffuse + specular + ss + vec3<f32>(clearcoat);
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

// Anisotropic GGX Distribution
fn distribution_ggx_aniso(n: vec3<f32>, h: vec3<f32>, tangent: vec3<f32>, bitangent: vec3<f32>, roughness_x: f32, roughness_y: f32) -> f32 {
    let a_x = roughness_x * roughness_x;
    let a_y = roughness_y * roughness_y;
    let n_dot_h = max(dot(n, h), EPSILON);
    let t_dot_h = dot(tangent, h);
    let b_dot_h = dot(bitangent, h);
    let denom = n_dot_h * n_dot_h * (t_dot_h * t_dot_h / a_x + b_dot_h * b_dot_h / a_y + n_dot_h * n_dot_h) + EPSILON;
    return 1.0 / (PI * a_x * a_y * denom * denom);
}

// Cloth BRDF (for fabric materials)
struct ClothBRDF {
    color: vec3<f32>,
    roughness: f32,
}

fn cloth_brdf(brdf: ClothBRDF, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let h = half_vector(v, l);
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 0.0);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    // Oren-Nayar diffuse
    let s = brdf.roughness * brdf.roughness;
    let a = 1.0 - (s / (2.0 * (s + 0.33)));
    let b = 0.45 * s / (s + 0.09);
    let sin_theta_i = sqrt(max(1.0 - n_dot_l * n_dot_l, 0.0));
    let sin_theta_o = sqrt(max(1.0 - n_dot_v * n_dot_v, 0.0));
    let cos_phi = max(dot(normalize(v - n * n_dot_v), normalize(l - n * n_dot_l)), 0.0);
    let diffuse = brdf.color * (a + b * cos_phi * sin_theta_i * sin_theta_o / max(n_dot_l, n_dot_v)) * RECIP_PI;

    // Specular (simplified)
    let specular = vec3<f32>(0.04) * pow(n_dot_h, 1.0 / (brdf.roughness * brdf.roughness + 0.01)) / (n_dot_l + n_dot_v - n_dot_l * n_dot_v + EPSILON);

    return diffuse + specular;
}

// Hair BRDF (Kajiya-Kay / Marschner)
struct HairBRDF {
    color: vec3<f32>,
    roughness: f32,
    ior: f32,
}

fn hair_brdf(brdf: HairBRDF, tangent: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let t_dot_v = dot(tangent, v);
    let t_dot_l = dot(tangent, l);
    let h = normalize(v + l);
    let t_dot_h = dot(tangent, h);

    // Longitudinal scattering (R)
    let r = 1.0 / (1.0 + brdf.roughness * 10.0);
    let cos_theta_r = t_dot_v * t_dot_l;
    let longitudinal = pow(abs(cos_theta_r), r) * brdf.color;

    // Azimuthal scattering (TT)
    let cos_theta_tt = t_dot_h * t_dot_h;
    let azimuthal = pow(cos_theta_tt, 10.0 / (brdf.roughness + 0.1)) * brdf.color;

    return longitudinal + azimuthal;
}

// Directional light evaluation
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

// Shadow mapping (PCF)
fn shadow_pcf(
    shadow_map: texture_2d_array<f32>,
    shadow_sampler_: sampler_comparison,
    shadow_coord: vec4<f32>,
    cascade_index: u32,
    bias: f32
) -> f32 {
    let depth = shadow_coord.z / shadow_coord.w;
    let proj_coord = shadow_coord.xy / shadow_coord.w;

    // PCF 3x3
    let texel_size = 1.0 / vec2<f32>(textureDimensions(shadow_map));
    var shadow = 0.0;
    for (var x = -1; x <= 1; x++) {
        for (var y = -1; y <= 1; y++) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel_size;
            shadow += textureSampleCompare(
                shadow_map,
                shadow_sampler_,
                vec3<f32>(proj_coord + offset, depth - bias),
                f32(cascade_index)
            );
        }
    }
    return shadow / 9.0;
}

// Cascaded shadow map selection
fn get_cascade_index(depth: f32, splits: array<f32, 4>) -> u32 {
    if (depth < splits[0]) { return 0; }
    if (depth < splits[1]) { return 1; }
    if (depth < splits[2]) { return 2; }
    return 3;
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