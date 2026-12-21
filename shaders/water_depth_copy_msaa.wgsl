// Copies the nearest multisampled scene depth sample into an R32Float texture
// for water shading.

@group(0) @binding(0)
var scene_depth: texture_depth_multisampled_2d;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(position.xy);
    var depth = textureLoad(scene_depth, coord, 0);
    let sample_count = i32(textureNumSamples(scene_depth));
    for (var sample_index = 1; sample_index < sample_count; sample_index = sample_index + 1) {
        depth = min(depth, textureLoad(scene_depth, coord, sample_index));
    }
    return vec4<f32>(depth, 0.0, 0.0, 1.0);
}
