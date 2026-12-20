# FreeRoam - Project Status

**Last Updated**: 2026-12-20
**Status**: Phase 2 physics complete; first region map model and generated road/sign textures ready
**Platform**: Windows 11, AMD Radeon RX 7800 XT, DX12 backend

---

## Project Overview

FreeRoam is a GTA-inspired open-world game and engine in Rust using wgpu and winit:
- Forward PBR rendering into an HDR target (`Rgba16Float`) with 4x MSAA, resolved to a single-sample texture before FXAA
- One sun shadow map (4096 x 4096, 800 m box around the camera) with a soft fade at the box edge
- Sky pass (full-screen triangle, depth tested at the far plane)
- Water pass: a radial water plane with Gerstner waves, alpha blended in the transparent pass, at world height 45
- Post-processing chain: FXAA, bloom (extract, two blur pairs), final tonemap and grade pass
- Procedural terrain with LOD tiles, biome blending and frustum culling
- ECS module with custom component storage
- Working Rapier3D physics: character, ragdoll, vehicle, layers, sensors and queries
- First region map model (roads, junctions, signs) with generated road and highway-sign textures and a top-down preview map
- Frameworks and stubs for AI, audio, world streaming and parts of the asset pipeline

See [README.md](README.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/SHADOWS.md](docs/SHADOWS.md) for full detail.

---

## Current Working State

### Test scene
- **White test cube** at (22.6, 133.9)
- **5 colored cubes** at red (15, 135), magenta (25, 145), blue (15, 145), yellow (25, 135), green (20, 140)
- **Default camera** at (26, 75, 113) looking at (21, 54.5, 139.5), FOV 38 degrees
- **Procedural terrain** with biome-based texturing (sand, grass, dirt, rock), height scale 250
- **Free camera controller**: WASD or arrow keys, mouse look, Space / C or Ctrl for up / down, Shift to move faster
- **Directional sun light** at about 28.5 degrees up, direction `(-0.75, -0.45, -0.35)` normalized, intensity 3.0
- **Cubes cast and receive shadows**: the cubes and the terrain write depth into the same sun shadow map. Terrain and cubes sample it to receive shadows

### Shadow notes
- One sun shadow map owned by `TerrainRenderer`: `Depth32Float`, 4096 x 4096
- Fitted every frame: center = camera position + flat forward * 100, half extent 400, near 1, far 1000
- The 4096 map over 800 m keeps the old texel size (about 0.2 m) and covers twice the area
- Terrain draws first in the shadow pass, then cubes with `shaders/shadow_object.vert.wgsl`
- Lookup: comparison sampler is `LessEqual`, sampled at LOD 0 with `textureSampleCompareLevel`, 3x3 PCF with 0.75-texel offsets
- Bias values: terrain depth 0.001 / normal 0.3, PBR depth 0.001 / normal 0.15
- Edge fade: both shaders blend the shadow to fully lit over the outer 5 percent of the shadow box, so the boundary is soft
- The origin is in the hill's cast shadow (shadows fall toward -x, -z), so the cubes sit on the sunlit hill near (20, 140)
- The yellow cube is uphill of the white cube along the shadow line, so its shadow falls on the white cube
- The old cascade shadow pipeline, the cascade shader, the old cascade module and the dummy light shadow texture were removed

### Cube material notes
- Each cube uses its own 1x1 sRGB textures: solid albedo, flat normal (188, 188, 255), matte non-metal (0, 194, 0), full occlusion (white) and black emissive
- `shaders/pbr.frag.wgsl` adds a small ambient fill (`albedo * 0.12`) so faces in shadow keep their color

### Core systems

| System | Status |
|--------|--------|
| wgpu / winit initialization | Working (DX12 backend on Windows) |
| Render loop | Working, 60 Hz fixed timestep |
| Camera controller | Working (Free / Orbit / ThirdPerson modes in code) |
| PBR pipeline | Working: forward PBR into the HDR target |
| MSAA | Working: 4x on the HDR and depth targets; resolved at the end of the sky pass |
| Shadow mapping | Working: one sun shadow map, terrain + cubes cast, terrain + cubes receive |
| Sky | Working: sky pass runs before post-processing |
| Post-processing | Working: FXAA, bloom extract + blur, final tonemap / grade / vignette / grain |
| Terrain rendering | Working: LOD tiles, biome blending, frustum culling, sun shadows |
| Debug overlay | Working: egui overlay |
| ECS | Framework with custom component storage |
| Physics | Working: Rapier3D world, terrain heightfield collider, dynamic/kinematic bodies, collision layers and sensor volumes, substepping, layer-filtered rays/sphere/shape queries, spherical joints |
| Character controller | Working: Rapier kinematic character controller with collide-and-slide, gravity, jump, real crouching capsule with headroom check, active toggle, impulse velocity and a 6-part jointed ragdoll |
| Vehicle physics | Working: dynamic chassis box, 4 raycast suspension wheels, Pacejka lateral tire forces, traction-limited rear drive, brakes and handbrake, reverse, manual shifts (Q/E), auto gearbox, clutch and tire slip data |
| World map | Working: height/water queries and chunk streaming (256 m chunks, 65 x 65 grid, radius 2 around the focus); first region layout with 11 roads, 23 junctions and 8 signs |
| Map assets | Generated road/sign textures in `assets/textures/` and preview in `assets/maps/`; loaded at startup by the asset manager |
| AI | Framework: behavior trees and agent types |
| Audio | Stub: mixer and spatial types, no playback |
| World streaming / vegetation / weather | `WorldMap` streams chunks around the camera; vegetation and weather are data structures and helpers |
| Assets | glTF loader and texture helpers, incomplete |
| Water | Working: radial plane mesh, Gerstner waves, Fresnel blend of reflection, refraction and volume color, drawn in the transparent pass |
| Transparent pass | Working: draws water, resolves the MSAA target into the HDR texture |

---

## Project Structure

```
freeroam/
├── Cargo.toml
├── Cargo.lock
├── README.md
├── LICENSE                      # MIT
├── PROJECT_STATUS.md
├── docs/
│   ├── ARCHITECTURE.md
│   └── SHADOWS.md
├── shaders/                     # WGSL shader files (loaded with include_str!)
│   ├── pbr.vert.wgsl / pbr.frag.wgsl
│   ├── terrain.vert.wgsl / terrain.frag.wgsl
│   ├── shadow_object.vert.wgsl  # cube depth in the sun shadow map
│   ├── sky.vert.wgsl / sky.frag.wgsl
│   ├── post.vert.wgsl / post.frag.wgsl
│   ├── fxaa.wgsl / bloom.wgsl
│   ├── water.vert.wgsl / water.frag.wgsl   # water plane (transparent pass)
│   └── common.wgsl / brdf.wgsl / lighting.wgsl  # shared helper code
└── src/
    ├── main.rs                  # freeroam binary entry point
    ├── minimal_main.rs          # minimal_demo binary (small wgpu window example)
    ├── lib.rs                   # library crate freeroam
    ├── engine/
    │   ├── app.rs               # App event loop, input handling
    │   ├── config.rs            # Config (window, graphics, audio, gameplay, debug)
    │   ├── time.rs              # Fixed / variable timestep
    │   └── mod.rs
    ├── graphics/
    │   ├── renderer.rs          # Renderer, frame passes, cubes, material setup
    │   ├── pipeline.rs          # PipelineManager (PBR, wireframe, sky, post, FXAA, bloom)
    │   ├── camera.rs            # Camera + CameraController
    │   ├── light.rs             # Directional / Point / Spot lights
    │   ├── sky.rs               # Sky helper types
    │   ├── terrain.rs           # TerrainRenderer, sun shadow map, heightmap sampler
    │   ├── water.rs             # WaterRenderer, radial WaterMesh, water textures
    │   ├── debug.rs             # Debug line / box / sphere types
    │   └── mod.rs
    ├── assets/                  # AssetManager, glTF loader, texture helpers
    ├── physics/                 # Rapier3D physics world, character, ragdoll, vehicle
    ├── ai/                      # Behavior trees, pedestrians, drivers, police, navmesh
    ├── gameplay/                # Player controller, 5-star wanted system
    ├── world/                   # Streaming, chunks, LOD, vegetation, weather
    ├── ecs/                     # Components, resources, systems
    ├── audio/                   # Mixer, spatial audio, sources
    ├── ui/                      # egui debug overlay
    ├── utils/                   # Perlin noise
    └── platform/                # Platform helpers
```

---

## Key Technical Decisions

### 1. DX12 backend on Windows
- Vulkan has Epic Games overlay layer conflicts (`EOSOverlayVkLayer`)
- `GraphicsBackend::Dx12` is the default on Windows, `Auto` on other systems

### 2. MSAA on the HDR scene target (`msaa_samples = 4`)
- The geometry, terrain and sky passes render into one multisampled `Rgba16Float` target and a multisampled depth target
- The swapchain is never multisampled: the sky pass (last scene pass) resolves the MSAA target into the single-sample HDR texture, and post-processing reads that
- The PBR, wireframe, terrain, sky and water pipelines use the same sample count
- The resolve now runs at the end of the transparent pass (after water), which is the last scene pass
- Set `msaa_samples = 1` to turn MSAA off

### 3. Forward PBR into an HDR target
- Scene pipelines render into `Rgba16Float` (`SCENE_FORMAT`)
- The geometry pass draws cubes with the PBR pipeline; the terrain pass draws tiles into the same target
- Light math and tonemapping are separate: PBR writes linear HDR color, the post pass tonemaps

### 4. One sun shadow map
- One `Depth32Float` texture, 4096 x 4096, one layer (no cascades)
- Orthographic box: half extent 400, near 1, far 1000, fitted around the camera ahead of the view
- Terrain and cubes share one light matrix and one depth map
- Sampler: `LessEqual` comparison, linear filtering
- 3x3 PCF with 0.75-texel offsets; bias values tuned at low sun angle
- Objects outside the box are treated as lit; the shadow fades to fully lit over the outer 5 percent of the box

### 5. Post-processing chain
1. FXAA: resolved HDR scene texture to the FXAA target
2. Bloom extract: bright pixels to half-resolution target A
3. Bloom blur: A to B (horizontal), B to A (vertical), twice
4. Final pass: combine scene and bloom, tonemap (ACES), color grade, vignette and grain to the swapchain

### Water
- `WaterRenderer` in `src/graphics/water.rs` builds a radial plane mesh (4000 m radius, 200 rings, 128 sectors, dense near the origin)
- Shader pair: `shaders/water.vert.wgsl` (four Gerstner waves, analytic normals) and `shaders/water.frag.wgsl` (detail normals, Fresnel, reflection, refraction, volume color, sun specular, foam, caustics, underwater fog)
- Group 0: camera, light, global and water uniforms (the camera, light and global buffers are shared with `Renderer`); group 1: placeholder textures (flat normal maps, black foam and caustics, simple reflection sky gradient, deep refraction color) and two samplers
- Drawn in the transparent pass after the sky: alpha blended, depth tested (LessEqual) against the scene, no depth write
- World height: `WATER_LEVEL = 45.0` in `renderer.rs`. Low valleys around the test hill fill with water; the cubes (about y = 52 to 55) stay dry

### 6. Uniform buffer alignment
- WGSL `array<f32, N>` has 4-byte stride unless it is a `vec4` array
- Use `array<vec4<f32>, 2>` for 16-byte stride where needed

### 7. Bind group layouts
```
Group 0 (Camera):     binding 0 = CameraUniform, binding 4 = InverseViewProj
Group 1 (Light):      binding 0 = LightUniform
Group 2 (Global):     binding 0 = GlobalUniform
Group 3 (Material):   bindings 0-4 = textures, 5 = sampler, 6 = model matrix
Group 4 (Shadow):     binding 0 = ShadowUniform, 1 = ShadowMap, 2 = ShadowSampler
```
The terrain pipeline uses its own layouts (camera + terrain uniform, terrain material, shadow map).

---

## How to Run

### Prerequisites
- Recent stable Rust toolchain (edition 2021, MSVC toolchain on Windows)
- A GPU and driver with wgpu support (DX12 on Windows)

### Commands
```bash
# Build the game binary
cargo build --bin freeroam

# Run the test scene
cargo run --bin freeroam

# Release build
cargo build --release --bin freeroam
cargo run --release --bin freeroam
```

### Controls
| Key | Action |
|-----|--------|
| WASD or arrow keys | Move camera |
| Mouse | Look around (cursor captured at start) |
| Space / C or Ctrl | Camera up / down |
| Shift | Move faster |
| Esc | Release or capture the mouse cursor |
| F1 | Toggle FPS display |
| F2 | Toggle wireframe |
| F5 | Reload shaders |
| F11 | Toggle fullscreen |

---

## Known Issues / Limitations

### Rendering
1. **Single sun shadow map** - one 800 m box fitted around the camera; terrain and objects outside it are lit
2. **Soft ground shadows** - the sun is low (about 28.5 degrees), so ground shadows are stretched and the PCF blur is wide in world space (about 0.2 m per shadow texel)
3. **Water is a deep-body approximation** - no scene depth or sky sampling yet: foam, caustics and normals use placeholder textures, and `calculate_water_depth` returns a fixed deep depth so the whole surface reads as deep water
4. **One cube material** - the six test cubes share one flat material setup, not a general material system
5. **Unused config fields** - `shadow_map_size` (the terrain uses a fixed 4096 map) and some debug flags are not read by the renderer

### Gameplay and content
6. **Map layout not in the 3D scene yet** - roads, junctions, signs and textures are data and image files; road ribbon meshes, sign models and road colliders are not built or rendered yet
7. **Asset loading incomplete** - glTF loader is partial; PNG texture loading works and the road/sign textures preload at startup
8. **World streaming, vegetation, weather** - data structures and helpers only
9. **AI and wanted system** - frameworks only
10. **Audio** - mixer and spatial types only

### Code quality
11. **Build warnings** - 0 warnings from the project code. 3 build warnings remain: 2 unused build dependencies (`naga`, `shaderc`) in the parent workspace manifest `D:\Claude Stuff\Cargo.toml`, and 1 future-incompatibility notice for the `noise` crate. The `cascade_count` field was removed

---

## Next Steps (Priority Order)

### Phase 1: Core rendering (done)
1. **MSAA resolve** - done: 4x MSAA resolved at the end of the transparent pass
2. **Better shadows** - done: 4096 x 4096 map, 800 m box, same texel size, soft edge fade
3. **Water pass** - done: `WaterRenderer` rewritten to match the water shaders and drawn in the transparent pass
4. **Warning cleanup** - done: 0 code warnings, `cascade_count` removed

### Phase 2: Physics and gameplay (done)
5. **Integrate Rapier3D** - done: `PhysicsWorld` uses Rapier3D 0.36, terrain heightfield collider, fixed step in `App::fixed_update`, real collision groups per `PhysicsLayer`, water/trigger sensors, substeps (`step(dt, collision_steps)`), layer-filtered ray/sphere/shape queries, exact collider mass and spherical joints
6. **Vehicle physics** - done: dynamic chassis with 4 raycast suspension wheels, spring/damper, Pacejka lateral tire forces, traction-limited rear drive, engine torque curve, brakes, handbrake, reverse, clutch, manual gearbox (Q/E) and auto gearbox, with wheel slip ratios/angles (`src/physics/vehicle.rs`)
7. **Character controller** - done: Rapier kinematic controller with collide-and-slide, slope walking, jump, real crouch capsule with ceiling headroom check, active toggle for vehicles, impulse velocity and a 6-part jointed ragdoll that cleans up (`src/physics/character.rs`)
8. **Player integration** - done on foot and in a car: `Player` spawns on the terrain, WASD + mouse + Space/Shift/C drive the character, a third-person camera follows it, and an orange marker box shows the player position. A parked blue car box sits near the spawn point; press F next to it to get in and drive (W/S throttle and brake, A/D steer, Space handbrake, Q/E shift down/up), press F again to step out on the left side

### Phase 3: World, map and AI
9. **Region map modelling** - started: `RegionLayout` (`src/world/map_layout.rs`) models a region around spawn/test hill with Vista Highway FR-101 (4-lane loop), 4 arterials, 5 local streets, 1 dirt track, 23 junctions, 3 exits and 8 signs (guide, exit, route shield, speed limit, street name). Road/sign textures are generated in `assets/textures/` and a preview map in `assets/maps/`; see [docs/MAP.md](docs/MAP.md)
10. **World streaming** - started: `WorldMap` (`src/world/map.rs`) loads and unloads height/water chunks around the camera; terrain tile meshing, road/sign geometry and physics colliders are not streamed yet
11. **Navigation mesh** - Recast/Detour or custom
12. **AI behavior trees** - pedestrian, driver and police logic
13. **Wanted system** - police spawning, pursuit, escalation

### Phase 4: Content and polish
14. **Asset pipeline** - full glTF loading and a material system; generated map textures already load through `TextureLoader`
15. **Vegetation system** - procedural placement, instancing
16. **Weather and time of day** - dynamic sky, precipitation
17. **Audio** - spatial audio, vehicle sounds, ambience

---

## Configuration Reference

### GraphicsConfig (config.rs)
```rust
GraphicsConfig {
    backend: GraphicsBackend::Dx12,    // DX12 on Windows, Auto elsewhere
    msaa_samples: 4,                   // 4x MSAA on the HDR scene target
    max_frames_in_flight: 2,
    shader_hot_reload: true,
    enable_debug_markers: true,
    texture_anisotropy: 16,
    shadow_map_size: 4096,             // unused; terrain.rs uses 4096
    vsync: true,
}
```

### TerrainConfig (terrain.rs)
```rust
TerrainConfig {
    tile_size: 256.0,                   // World size per tile
    tile_resolution: 65,                // Vertices per edge (65 x 65)
    max_lod: 4,                         // LOD levels
    lod_distances: [128.0, 256.0, 512.0, 1024.0, 2048.0],
    height_scale: 250.0,                // Height multiplier  (~75 m hills)
    uv_scale: 1.0 / 256.0,              // Texture tiling
    chunk_distance: 8,                  // Render distance in chunks
}
```

---

## Testing Checklist

Before committing or pushing:
- [ ] `cargo build --bin freeroam` compiles without errors
- [ ] `cargo run --bin freeroam` runs without crash
- [ ] Camera moves with WASD and mouse
- [ ] Wireframe toggle (F2) works
- [ ] Shader reload (F5) works
- [ ] All six test cubes are visible in the default view
- [ ] Cubes cast shadows on the terrain
- [ ] The white cube receives the yellow cube's shadow
- [ ] No validation errors in wgpu output
- [ ] Edges of the cubes are smooth (4x MSAA is active)
- [ ] Blue water shows behind the test hill (water plane at height 45)

---

## Quick Debugging Commands

```bash
# Verbose wgpu logging
RUST_LOG=wgpu=trace cargo run --bin freeroam 2>&1 | head -100

# Warn level only
RUST_LOG=warn cargo run --bin freeroam

# Shader compilation errors
cargo build --bin freeroam 2>&1 | grep -A 5 "Shader validation"

# Validation layers (if available)
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo run --bin freeroam
```

---

## Summary

The engine boots into the test scene and renders it with forward PBR into an HDR target, 4x MSAA resolved before FXAA, procedural terrain, one sun shadow map (4096 x 4096, 800 m box, soft edge), a water plane in the transparent pass, and the full post-processing chain. Cubes cast and receive shadows.

Phase 1 (core rendering) and Phase 2 (physics and gameplay) are complete. Phase 3 has started with the first region map layout and generated road/sign textures. The next steps are to build road ribbon and sign meshes from the layout, place them on the terrain in the 3D scene, and add matching collision shapes.
