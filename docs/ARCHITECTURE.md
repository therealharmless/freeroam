# Architecture

This page describes how the engine is put together: modules, frame flow, render passes and shaders.
Details of the shadow system are in [SHADOWS.md](SHADOWS.md).

## Crates and binaries

- `src/lib.rs` is the library crate `freeroam`. All modules live here.
- `src/main.rs` is the `freeroam` binary. It starts the app loop.
- `src/minimal_main.rs` is the separate `minimal_demo` binary. It is a small wgpu window example.

## Module map

| Module | Path | Role |
|--------|------|------|
| Engine | `src/engine/` | `App` event loop, `Config`, `Time` |
| Graphics | `src/graphics/` | `Renderer`, pipelines, camera, light, terrain, sky, water, debug |
| World | `src/world/` | Region map layout, streaming, chunks, LOD, vegetation, weather |
| Gameplay | `src/gameplay/` | Player controller, wanted level |
| AI | `src/ai/` | Behavior trees, pedestrians, drivers, police, navmesh |
| Physics | `src/physics/` | Rapier3D world, character/ragdoll and vehicle physics |
| Audio | `src/audio/` | Mixer, spatial audio, sources |
| ECS | `src/ecs/` | Components, resources, systems |
| Assets | `src/assets/` | glTF loader, texture loader, asset manager |
| UI | `src/ui/` | egui debug overlay |
| Utils | `src/utils/` | Perlin noise |

## Frame flow

Each frame, `App` does these steps:

1. Update `Time` and run fixed-step updates at 60 Hz.
2. Read camera input and update the camera controller.
3. Ask the renderer for a frame (`begin_frame`).
4. Call `Renderer::render_scene` (see below).
5. Draw the egui debug overlay into a second command encoder.
6. Present the frame (`end_frame`).

## Render passes

`Renderer::render_scene` runs these passes in order:

1. **Terrain update**: update visible terrain tiles and upload mesh buffers.
2. **Uniform update**: camera, light, global and shadow matrices are written to their buffers.
3. **Shadow pass**: render terrain and object depth from the sun into one depth texture.
4. **Geometry pass**: draw the test cube and the colored cubes with the PBR pipeline into the HDR target (`Rgba16Float`). With MSAA on (default 4x), this target is multisampled.
5. **Terrain pass**: draw terrain tiles into the same HDR target with the terrain pipeline.
6. **Sky pass**: full-screen sky triangle with depth test at the far plane.
7. **Transparent pass**: draw the water plane (alpha blended, depth tested, no depth write). This is the last scene pass, so the multisampled target resolves into the single-sample HDR texture here.
8. **Post-processing**:
   - FXAA pass (resolved HDR texture to the FXAA target),
   - bloom extract and two blur pairs on half-resolution targets,
   - final pass: combine scene and bloom, tonemap, grade, vignette and grain to the swapchain.

The deferred lighting pass is an empty function and is not used (the engine is forward only).

MSAA: the PBR, wireframe, terrain, sky and water pipelines use `config.msaa_samples` (default 4). The depth target, HDR targets and pipelines all use the same sample count. When MSAA is on, the geometry, terrain, sky and transparent passes share one multisampled color and depth target. The resolve runs at the end of the transparent pass.

## Bind groups

| Group | Name | Contents |
|-------|------|----------|
| 0 | Camera | `CameraUniform`, inverse view-projection matrix (binding 4, used by the sky) |
| 1 | Light | `LightUniform` |
| 2 | Global | `GlobalUniform` (time, delta time, resolution, frame index) |
| 3 | Material | albedo, normal, metal/roughness, occlusion, emissive textures, sampler, per-object model matrix (binding 6) |
| 4 | Shadow | `ShadowUniform` (light view-projection), shadow map, comparison sampler |

The terrain pipeline uses its own layouts: camera and terrain uniforms in group 0, terrain material textures in group 1, and the shadow map in group 2.
The object shadow pass uses a layout with the shared shadow uniform and the object model matrix.

## Shaders

| Shader | Used by |
|--------|---------|
| `shaders/pbr.vert.wgsl`, `shaders/pbr.frag.wgsl` | PBR cubes and wireframe view |
| `shaders/terrain.vert.wgsl`, `shaders/terrain.frag.wgsl` | Terrain (lit, wireframe and shadow entry points) |
| `shaders/shadow_object.vert.wgsl` | Cube depth in the sun shadow map |
| `shaders/sky.vert.wgsl`, `shaders/sky.frag.wgsl` | Sky pass |
| `shaders/post.vert.wgsl`, `shaders/post.frag.wgsl` | Final tonemap and grade pass |
| `shaders/fxaa.wgsl` | FXAA pass |
| `shaders/bloom.wgsl` | Bloom extract and blur passes |
| `shaders/water.vert.wgsl`, `shaders/water.frag.wgsl` | Water plane in the transparent pass (Gerstner waves, Fresnel blend of reflection and refraction placeholders) |
| `shaders/common.wgsl`, `shaders/brdf.wgsl`, `shaders/lighting.wgsl` | Shared helper code (reference copies) |

Shaders are loaded with `include_str!`, so a rebuild picks up shader edits.

## Renderer ownership

- `Renderer` owns the device, queue, surface, HDR and post targets, camera, light, the PBR pipelines, the cubes, the optional `TerrainRenderer` and the `WaterRenderer`.
- `WaterRenderer` owns the water pipeline, its radial plane mesh, uniform buffer, placeholder water textures and bind groups. It shares the camera, light and global uniform buffers with `Renderer`. Its group 0 is camera, light, global and water uniforms; group 1 is the water textures and two samplers. The water plane sits at world height 45 (`WATER_LEVEL` in `renderer.rs`).
- `TerrainRenderer` owns terrain tiles, terrain pipelines and the sun shadow map resources (depth texture, sampler, shadow uniform buffer). The renderer builds its PBR shadow bind group and object shadow setup from these public fields.

## Physics and map data

- `PhysicsWorld` uses Rapier3D collision groups per `PhysicsLayer`. Water and trigger layers are sensor volumes (queries find them, bodies pass through). Queries (`raycast`, `cast_sphere_filtered`, `shape_intersects`) accept a layer bit mask such as `PhysicsLayer::Dynamic.mask()`.
- `CharacterController` changes its capsule shape for crouching and uses a shape query to check headroom before standing. Ragdoll mode creates six parts linked by spherical joints and removes them on disable.
- `VehiclePhysics` uses raycast suspension, Pacejka lateral tire forces, traction-limited rear drive, torque-curve engine, brakes, handbrake, reverse and manual/auto gearbox.
- `RegionLayout` in `src/world/map_layout.rs` holds roads, junctions and signs sampled on the terrain heightmap. `WorldMap::layout()` exposes the active layout. Generated PNGs live in `assets/textures/roads/`, `assets/textures/signs/` and `assets/maps/`; `examples/generate_map_assets.rs` rebuilds them.

## Configuration

`Config` in `src/engine/config.rs` holds window, graphics, audio, gameplay and debug settings.
Defaults:

- window 1920x1080, resizable, cursor grabbed
- DX12 backend on Windows, auto elsewhere
- `msaa_samples = 4` (set to 1 to turn MSAA off)
- shadow map 4096, sun intensity 3.0
- no `cascade_count` field (the single sun shadow map has no cascades)
- terrain tile size 256 m, 65x65 grid per tile, height scale 250

The config is not written to disk yet.

## Test scene

- Sun direction: `(-0.75, -0.45, -0.35)` normalized (direction of travel), so the sun sits toward (+x, +y, +z) at about 28.5 degrees up.
- Six cubes: the white test cube and five colored cubes. Each cube is 2 m wide and rests on the terrain mesh at its center point.
- Cube material: 1x1 sRGB textures for albedo (the cube color), flat normal, matte non-metal, full occlusion and black emissive.
- The default camera is at (26, 75, 113), looking at (21, 54.5, 139.5), FOV 38 degrees.
