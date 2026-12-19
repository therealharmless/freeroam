// Object Shadow Vertex Shader
// Writes object depth from the sun's point of view into the shared shadow map.

// Single sun cascade shadow uniform (same layout as the terrain shadow uniform)
struct ShadowUniform {
    light_view_proj: mat4x4<f32>,
}

@group(0) @binding(0)
var<uniform> shadow: ShadowUniform;

// Per-object model matrix (the same matrix buffer the PBR material bind group uses)
@group(0) @binding(1)
var<uniform> model_matrix: mat4x4<f32>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) uv2: vec2<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> @builtin(position) vec4<f32> {
    let world_pos = (model_matrix * vec4<f32>(input.position, 1.0)).xyz;
    return shadow.light_view_proj * vec4<f32>(world_pos, 1.0);
}
