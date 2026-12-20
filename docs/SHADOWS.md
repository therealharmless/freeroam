# Shadows

The engine uses one sun shadow map. Terrain and test cubes cast into it.
Terrain and PBR objects sample it to receive shadows.

## Resources

The shadow map lives in `TerrainRenderer` (`src/graphics/terrain.rs`):

- `shadow_texture`: `Depth32Float`, 4096 x 4096, one layer.
- `shadow_sampler`: comparison sampler with `CompareFunction::LessEqual` and linear filtering.
- `shadow_uniform_buffer`: one 4x4 `light_view_proj` matrix.
- `shadow_view`, `shadow_sampler` and `shadow_uniform_buffer` are public. `Renderer` reuses them to build the PBR shadow bind group.

## Shadow box

`TerrainRenderer::update_shadow` fits an orthographic box around the camera every frame:

- `flat_fwd` is the camera forward vector flattened on the ground plane.
- `center = camera.position + flat_fwd * 100`.
- `eye = center - light.direction * 500`.
- View: `look_at_rh(eye, center, Y)`.
- Projection: orthographic, `half_extent = 400` (an 800 m box), near 1, far 1000.

Objects outside the box get no shadow and are treated as lit.

## Shadow pass

`TerrainRenderer::render_shadow` starts one render pass on the shadow map:

1. Clear depth to 1.0.
2. Draw terrain tiles with the terrain shadow pipeline (vertex entry `vs_shadow`, no fragment shader, depth bias constant 2, slope scale 2.0).
3. Call the `draw_objects` closure. `Renderer` passes a closure that draws the cubes, markers, glTF model batches and streamed chunk object batches with `object_shadow_pipeline` (`shaders/shadow_object.vert.wgsl`), using per-instance model matrices from vertex buffer slot 1.

All casters use the same `light_view_proj`, so terrain and cubes share one depth map.

## Receiving shadows

### Terrain (`shaders/terrain.frag.wgsl`)

- `sample_shadow()` moves the world position along its normal by `SHADOW_NORMAL_BIAS = 0.3`.
- It transforms the point with `light_view_proj`, converts to UV, and compares with `textureSampleCompareLevel` at LOD 0.
- Depth bias: `SHADOW_DEPTH_BIAS = 0.001`.
- 3x3 PCF with 0.75-texel offsets. The result is the average of the 9 samples.
- Edge fade: the lit value blends to 1.0 (fully lit) over the outer 5 percent of the shadow box. The boundary is soft instead of a hard line.

### PBR objects (`shaders/pbr.frag.wgsl`)

- `shadow_factor()` works the same way with `SHADOW_NORMAL_BIAS = 0.15` and the same depth bias and 3x3 PCF.
- The result multiplies the sun radiance. A small ambient term (`albedo * 0.12`) keeps shadowed faces from going black.
- The same edge fade applies: fully lit over the outer 5 percent of the shadow box.

### Sampler note

The comparison sampler is `LessEqual`. With this setup the test passes when `reference depth <= stored depth`, which means the fragment is lit.
The sampler is created only for the sun shadow map. The old cascade shadow pipeline, shader and light dummy texture were removed. The shadow pass uses a separate pipeline layout and a uniform-only bind group at group 2, so it writes to the map without binding it or a dummy depth texture.

## Tuning notes

- The bias values were checked from low camera angles with the cubes on sunlit ground: cast shadows stay attached at the base and no acne appears.
- The PCF footprint was reduced from 1.5 to 0.75 texels. At the 28.5 degree sun angle the wider filter blurred cube-on-cube shadows almost completely.
- The sun is low, so ground shadows are stretched and soft. Soft edges near the cast shadow come from the PCF kernel and the shadow map resolution (about 0.2 m per texel).

## Test scene check

The origin is in the cast shadow of the hill toward (+x, +z), so cubes at the origin do not show cast shadows on lit ground.
The cubes sit on the sunlit hill instead:

| Cube | Position (x, z) |
|------|-----------------|
| White | (22.6, 133.9) |
| Yellow | (25, 135) |
| Red | (15, 135) |
| Magenta | (25, 145) |
| Blue | (15, 145) |
| Green | (20, 140) |

- The yellow cube is uphill of the white cube, 2.6 m along the shadow direction. Yellow's shadow lands on the top and front of the white cube.
- The default camera (26, 75, 113 looking at 21, 54.5, 139.5, FOV 38) shows all six cubes, each cast shadow on the terrain, and the shadow on the white cube.

To check a cube receiving a shadow directly, temporarily output `sun_visibility` as color in `pbr.frag.wgsl`:
`return vec4<f32>(vec3<f32>(sun_visibility), 1.0);`.
Shadowed regions then show as dark gray on the cubes.

## Known limits

- One shadow box only. The box moves with the camera, so distant objects outside 800 m get no shadow.
- No front-face culling in the shadow pass. Clay-acne is avoided with bias instead.
- The shadow fades out over the last 5 percent of the box, so shadows near the box edge get weaker.
