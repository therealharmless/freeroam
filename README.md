# FreeRoam

FreeRoam is a GTA-inspired open-world game and engine written in Rust with `wgpu` and `winit`.
This is an early prototype. It boots into a test scene with real elevation terrain (procedural fallback), colored test cubes, sun shadows and post-processing.

## Current status

The engine renders a test scene and runs a fixed 60 Hz update loop.
Many gameplay systems are stubs or early frameworks. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the full, dated status list.

### What works now

- **Window and render loop**: `winit` window, `wgpu` renderer, fixed timestep update.
- **PBR rendering**: forward PBR pipeline (`shaders/pbr.vert.wgsl`, `shaders/pbr.frag.wgsl`) into an HDR target.
- **Antialiasing**: 4x MSAA on the HDR scene target. The sky pass resolves it before FXAA.
- **Terrain**: real elevation heightmap terrain (bundled Los Angeles coastal region, sea level water) with procedural fallback, real LOD tile meshes (65/33/17/9/5 grids), chunk-aligned tiles that use loaded chunk heights when available, horizontal-distance LOD choice, biome blending, camera-frustum and shadow-box tile culling (`src/world/elevation.rs`, `src/graphics/terrain.rs`).
- **Culling, LOD and stats**: chunk objects use full/far mesh LODs with distance culling; renderer model batches are frustum- and distance-culled with per-batch LODs and report `RenderStats`. Set `FREEROAM_STATS=1` to log FPS, the 60 Hz budget PASS/FAIL, stage times and draw counts once per second.
- **Shadows**: one sun shadow map (4096 x 4096, 800 m box, soft edge fade). Terrain and test cubes cast into it. Terrain and PBR objects receive it.
- **Water**: chunk water surfaces with Gerstner waves, vertical edge strips where adjacent water levels differ, a depth-only pre-pass to stop overlapping water layers from double blending, and real scene depth sampling for shallow and deep color, shore foam, refraction offset and caustics (the bundled real-elevation map stores real NOAA ocean depths, so deep open water and shallow shelves use real depths; any remaining zero column falls back to deep water), alpha blended in the transparent pass, built from loaded chunk water levels and water flags, with outer ocean around the loaded chunk bounds at the active terrain sea level (0 m for real elevation, 45 m for the procedural fallback). When the camera goes below the water surface, the water shows its bright underside (Snell's window) and the post pass adds a blue tint and distance fog. The underwater visibility depends on the water depth and the distance below the surface: shallow water stays clear and bright, while deep water gets darker with thicker fog. A floating swimmer bobs with the drawn waves, and the underwater camera test uses the same wave height as the water. When swimming toward a steep shore, the player climbs out onto banks and ledges up to 1.5 m above the water. Crossing the water surface blends the underwater view instead of cutting it. Below the surface, light shafts slant down from above and small specks drift past the camera. Entering or leaving the water sends out expanding splash rings on the surface. Three red-and-white ocean buoys float near the west bay as goals for swimmers; the swim display shows the distance to the nearest buoy.
- **Sky**: full-screen sky pass (`shaders/sky.vert.wgsl`, `shaders/sky.frag.wgsl`).
- **Post-processing**: FXAA, bloom, and a final tonemap/grade pass.
- **Physics**: working Rapier3D world, on-foot character controller, 6-part ragdoll, arcade vehicle physics, collision layers, sensors and queries (`src/physics/`).
- **Gameplay**: third-person player on foot and in a car, with a follow camera and movable player/car markers. Wading slows movement in shallow water, and deep water makes the player float and swim at the surface instead of walking on the sea floor. While swimming, hold C/Ctrl to dive below the surface and hold Space to come back up; with neither key held the swimmer stays at the current depth. When the camera goes below the water surface, the view turns blue with fog and shows the surface from below; shallow water is clear and bright, and deep water gets darker with depth. While in the water, a small display at the top of the screen shows the depth below the surface and the remaining air. Air drains while the head is under water, refills at the surface, and empty air hurts the player.
- **Map model and assets**: first region layout with 11 roads, 23 junctions and 8 signs (`src/world/map_layout.rs`), generated road and highway-sign textures in `assets/textures/`, and a top-down preview in `assets/maps/`. See [docs/MAP.md](docs/MAP.md).
- **Chunk files**: stable `FRCH` binary chunk format (terrain, water, roads, buildings, signs, props and colliders) with validation and checksum, `FileChunkProvider` (`chunk_{x}_{z}.frchunk`), optional `assets/chunks` loading with generator fallback, and `cargo run --example export_chunks` to write region chunks. Loaded chunk heights and water data drive terrain and water rendering (`src/world/chunk_format.rs`).
- **Debug overlay**: egui-based overlay (FPS, frame stats and the swim display). `App::render` submits the overlay command encoder before presenting the frame.

### Early frameworks and stubs

- **Audio**: mixer and spatial types, no playback yet (`src/audio/`).
- **AI**: behavior trees and agent types (`src/ai/`).
- **World streaming, vegetation, weather**: data structures and helpers (`src/world/`).
- **Asset loading**: glTF and texture helpers (`src/assets/`).

## Requirements

- A recent stable Rust toolchain (Cargo, edition 2021).
- A GPU and driver that support the `wgpu` backend in use.
  The default backend is DX12 on Windows and auto-selected on other systems.
- To run on Windows, use the MSVC toolchain.

## Build and run

```bash
# Debug build of the game binary
cargo build --bin freeroam

# Run the test scene
cargo run --bin freeroam

# Release build
cargo build --release --bin freeroam
```

Set `RUST_LOG` to change log output, for example `RUST_LOG=warn`.

## Controls

| Input | Action |
|-------|--------|
| W / A / S / D or arrow keys | Move the character; wade in shallow water, swim in deep water; drive (throttle/brake/steer) in a car |
| Mouse | Look around (cursor is captured at start) |
| Space | Jump on foot and while wading; swim up while swimming; handbrake in a car |
| C or Ctrl | Crouch on foot; dive while swimming |
| Shift | Sprint on foot; swim faster in deep water |
| F | Enter or exit the parked car when close |
| Q / E | Manual shift down / up in a car (takes over the auto gearbox) |
| Esc | Release or capture the mouse cursor |
| F1 | Toggle FPS display |
| F2 | Toggle wireframe |
| F5 | Reload shaders |
| F11 | Toggle fullscreen |

The player wades when water is at least 0.4 m deep and starts swimming at 1.3 m. In deep water the player floats near the surface and moves with the normal movement keys. Hold C/Ctrl to dive, and hold Space to swim up. Release both keys to stay at the current depth. The feet stop just above the sea floor. The swim display shows depth and air; the air lasts about 30 seconds under water, refills in a few seconds at the surface, and empty air deals damage until the player surfaces.

## Test scene

- The default camera is at (26, 75, 113), looking at (21, 54.5, 139.5). The field of view is 38 degrees.
- Six 2 m cubes rest on the terrain on a sunlit hill near (20, 140):
  - white cube at (22.6, 133.9)
  - red (15, 135), magenta (25, 145), blue (15, 145), yellow (25, 135), green (20, 140)
- The sun shines from (+x, +z), so shadows fall toward (-x, -z).
- The yellow cube is uphill of the white cube, so its shadow falls on the white cube. This shows a cube receiving a shadow.
- Every cube casts a shadow on the terrain.

## Project layout

```
src/
  main.rs            Game entry point (freeroam binary)
  lib.rs             Library crate root
  engine/            App loop, config, time
  graphics/          Renderer, pipelines, camera, lights, terrain, sky, water, debug
  world/             Streaming, chunks, LOD, vegetation, weather
  gameplay/          Player and wanted system
  ai/                Behavior trees, pedestrians, drivers, police, navmesh
  physics/           Rapier3D world, character, ragdoll, vehicle
  audio/             Mixer, spatial audio, sources
  assets/            glTF and texture helpers
examples/             Reusable generators (map assets)
assets/               Generated textures, signs and map preview
  ecs/               Components, resources, systems
  ui/                Debug overlay
  utils/             Noise
shaders/             WGSL shaders for all pipelines
docs/                Architecture and rendering notes
PROJECT_STATUS.md    Dated status and notes for each system
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): module map, frame flow, render passes, bind groups and shaders.
- [docs/SHADOWS.md](docs/SHADOWS.md): sun shadow map, filtering, bias and the test-scene check.
- [docs/MAP.md](docs/MAP.md): first region map layout, roads, signs, textures and regeneration command.
- [PROJECT_STATUS.md](PROJECT_STATUS.md): current state, known issues and next steps.

## Known limitations

- The current region layout is a test sandbox. Roads, signs, buildings and props render as streamed chunk meshes, and static box colliders exist for buildings, crates, barriers, lamps and signs, but road beds are not flattened into the terrain yet.
- The sun shadow map covers an 800 m box fitted around the camera.
  Things outside the box are lit. The shadow fades out near the box edge.
- Water samples a real scene depth copy for shallow and deep color, shore foam, refraction offset and caustics. The bundled terrain uses real NOAA ocean depths below sea level, and the water shader uses the deep-water fallback for any remaining zero column. Water still uses placeholder textures for normals, foam, caustics, reflection and refraction, and it does not sample the sky yet.
- The terrain shadows are soft because the sun is low (about 28 degrees).

## License

MIT. See [LICENSE](LICENSE).

Repository: <https://github.com/therealharmless/freeroam>
