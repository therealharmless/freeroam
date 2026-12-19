// Bloom fragment shaders: bright extract + separable gaussian blur.
// The bloom targets are half resolution; the blur is 9 taps on each axis.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0)
var tex: texture_2d<f32>;

@group(0) @binding(1)
var samp: sampler;

const BLOOM_THRESHOLD: f32 = 2.0;
const BLOOM_KNEE: f32 = 0.5;

// Extract pixels brighter than the threshold with a soft knee.
@fragment
fn fs_extract(in: VertexOutput) -> @location(0) vec4<f32> {
    let c = textureSample(tex, samp, in.uv).rgb;
    let br = max(c.r, max(c.g, c.b));
    let soft = clamp(br - BLOOM_THRESHOLD + BLOOM_KNEE, 0.0, 2.0 * BLOOM_KNEE);
    let softc = soft * soft / (4.0 * BLOOM_KNEE + 1e-4);
    let contrib = max(softc, br - BLOOM_THRESHOLD) / max(br, 1e-4);
    return vec4<f32>(c * contrib, 1.0);
}

fn blur9(uv: vec2<f32>, step: vec2<f32>) -> vec3<f32> {
    let w = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    let o = array<f32, 5>(0.0, 1.384615, 3.230769, 5.076923, 6.923077);
    var r = textureSample(tex, samp, uv).rgb * w[0];
    for (var i = 1; i < 5; i++) {
        r += textureSample(tex, samp, uv + step * o[i]).rgb * w[i];
        r += textureSample(tex, samp, uv - step * o[i]).rgb * w[i];
    }
    return r;
}

// Wider tap spacing spreads the glow over a larger area (run H+V twice)
const BLUR_STEP: f32 = 3.0;

@fragment
fn fs_blur_h(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(tex));
    return vec4<f32>(blur9(in.uv, vec2<f32>(texel.x * BLUR_STEP, 0.0)), 1.0);
}

@fragment
fn fs_blur_v(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(tex));
    return vec4<f32>(blur9(in.uv, vec2<f32>(0.0, texel.y * BLUR_STEP)), 1.0);
}
