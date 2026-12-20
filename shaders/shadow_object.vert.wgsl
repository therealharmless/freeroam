// Object Shadow Vertex Shader
// Writes object depth from the sun's point of view into the shared shadow map.

// Single sun shadow uniform (same layout as the terrain shadow uniform)
struct ShadowUniform {
    light_view_proj: mat4x4<f32>,
}

@group(0) @binding(0)
var<uniform> shadow: ShadowUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) uv2: vec2<f32>,
    // Per-instance model matrix columns (vertex buffer slot 1, step mode Instance)
    @location(5) model_0: vec4<f32>,
    @location(6) model_1: vec4<f32>,
    @location(7) model_2: vec4<f32>,
    @location(8) model_3: vec4<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(input.model_0, input.model_1, input.model_2, input.model_3);
    let world_pos = (model * vec4<f32>(input.position, 1.0)).xyz;
    return shadow.light_view_proj * vec4<f32>(world_pos, 1.0);
}
