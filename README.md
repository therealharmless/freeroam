# FreeRoam

FreeRoam is a GTA-inspired open-world game and engine written in Rust with `wgpu` and `winit`.
This is an early prototype. It boots into a test scene with procedural terrain, colored test cubes, sun shadows and post-processing.

## Current status

The engine renders a test scene and runs a fixed 60 Hz update loop.
Many gameplay systems are stubs or early frameworks. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the full, dated status list.

### What works now

- **Window and render loop**: `winit` window, `wgpu` renderer, fixed timestep update.
- **PBR rendering**: forward PBR pipeline (`shaders/pbr.vert.wgsl`, `shaders/pbr.frag.wgsl`) into an HDR target.
- **Antialiasing**: 4x MSAA on the HDR scene target. The sky pass resolves it before FXAA.
- **Terrain**: procedural heightmap terrain with LOD tiles, biome blending and frustum culling (`src/graphics/terrain.rs`).
- **Shadows**: one sun shadow map (4096 x 4096, 800 m box, soft edge fade). Terrain and test cubes cast into it. Terrain and PBR objects receive it.
- **Water**: a large radial water plane with Gerstner waves, alpha blended in the transparent pass, at world height 45 (fills the low valleys around the test hill).
- **Sky**: full-screen sky pass (`shaders/sky.vert.wgsl`, `shaders/sky.frag.wgsl`).
- **Post-processing**: FXAA, bloom, and a final tonemap/grade pass.
- **Debug overlay**: egui-based overlay (FPS and frame stats).
- **Camera**: free camera controlled by mouse and keyboard.

### Early frameworks and stubs

- **Physics**: stubbed (`src/physics/`).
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
| W / A / S / D or arrow keys | Move camera |
| Mouse | Look around (cursor is captured at start) |
| Space / C or Ctrl | Move camera up / down |
| Shift | Move faster |
| Esc | Release or capture the mouse cursor |
| F1 | Toggle FPS display |
| F2 | Toggle wireframe |
| F5 | Reload shaders |
| F11 | Toggle fullscreen |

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
  physics/           Physics world and character/vehicle stubs
  audio/             Mixer, spatial audio, sources
  assets/            glTF and texture helpers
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
- [PROJECT_STATUS.md](PROJECT_STATUS.md): current state, known issues and next steps.

## Known limitations

- Physics is not integrated.
- The sun shadow map covers an 800 m box fitted around the camera.
  Things outside the box are lit. The shadow fades out near the box edge.
- Water uses placeholder textures (flat normal maps, no foam, no caustics, simple reflection gradient).
  It does not sample the scene depth or the sky yet.
- The terrain shadows are soft because the sun is low (about 28 degrees).

## License

MIT. See [LICENSE](LICENSE).

Repository: <https://github.com/therealharmless/freeroam>
