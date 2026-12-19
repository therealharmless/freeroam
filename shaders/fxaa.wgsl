// FXAA (Fast Approximate Anti-Aliasing) fragment shader
// Runs on the HDR scene colors. Luminance is computed on a sqrt-encoded
// value so the edge detection matches how bright the colors look.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0)
var tex: texture_2d<f32>;

@group(0) @binding(1)
var samp: sampler;

fn perceptual_luma(c: vec3<f32>) -> f32 {
    let s = sqrt(max(c, vec3<f32>(0.0)));
    return dot(s, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let res = vec2<f32>(textureDimensions(tex));
    let inv = 1.0 / res;
    let uv = in.uv;

    let rgbM = textureSample(tex, samp, uv).rgb;
    let lumaM = perceptual_luma(rgbM);

    let rgbNW = textureSample(tex, samp, uv + vec2<f32>(-1.0, -1.0) * inv).rgb;
    let rgbNE = textureSample(tex, samp, uv + vec2<f32>(1.0, -1.0) * inv).rgb;
    let rgbSW = textureSample(tex, samp, uv + vec2<f32>(-1.0, 1.0) * inv).rgb;
    let rgbSE = textureSample(tex, samp, uv + vec2<f32>(1.0, 1.0) * inv).rgb;

    let lumaNW = perceptual_luma(rgbNW);
    let lumaNE = perceptual_luma(rgbNE);
    let lumaSW = perceptual_luma(rgbSW);
    let lumaSE = perceptual_luma(rgbSE);

    let lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    let lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

    // Not an edge: keep the color.
    if (lumaMax - lumaMin < max(0.0312, lumaMax * 0.125)) {
        return vec4<f32>(rgbM, 1.0);
    }

    // Edge direction from the 2x2 diagonal luma gradient.
    var dir = vec2<f32>(
        -((lumaNW + lumaNE) - (lumaSW + lumaSE)),
        (lumaNW + lumaSW) - (lumaNE + lumaSE),
    );
    let dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.25 * 0.25, 0.0078125);
    let rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2<f32>(-8.0), vec2<f32>(8.0)) * inv;

    // Sample along the edge direction.
    let rgbA = 0.5 * (
        textureSample(tex, samp, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
        textureSample(tex, samp, uv + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    let rgbB = rgbA * 0.5 + 0.25 * (
        textureSample(tex, samp, uv + dir * -0.5).rgb +
        textureSample(tex, samp, uv + dir * 0.5).rgb
    );

    // If the wider blend is off the edge, use the tighter blend.
    let lumaB = perceptual_luma(rgbB);
    if (lumaB < lumaMin || lumaB > lumaMax) {
        return vec4<f32>(rgbA, 1.0);
    }
    return vec4<f32>(rgbB, 1.0);
}
