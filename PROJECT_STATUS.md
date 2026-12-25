# FreeRoam - Project Status

**Last Updated**: 2026-12-20
**Status**: Phase 2 physics complete; core fundamentals items 1-9 done; real elevation terrain active with procedural fallback; stable chunk file format and file-backed loading ready; region map model and generated road/sign textures ready
**Platform**: Windows 11, AMD Radeon RX 7800 XT, DX12 backend

---

## Project Overview

FreeRoam is a GTA-inspired open-world game and engine in Rust using wgpu and winit:
- Forward PBR rendering into an HDR target (`Rgba16Float`) with 4x MSAA, resolved to a single-sample texture before FXAA; per-material glTF textures and factors, mipmaps and GPU instancing
- One sun shadow map (4096 x 4096, 800 m box around the camera) with a soft fade at the box edge
- Sky pass (full-screen triangle, depth tested at the far plane)
- Water pass: chunk water surfaces with Gerstner waves, vertical edge strips at differing water-level boundaries, a depth-only pre-pass to stop overlapping water layers from double blending, and an opaque scene depth copy sampled for shallow and deep color, shore foam, refraction offset and caustics (the bundled real-elevation heightmap stores real NOAA ocean depths, so deep open water and shallow shelves use real depths; any remaining zero column falls back to deep water), alpha blended in the transparent pass, built from loaded chunk water levels and water flags, with outer ocean around loaded chunks at the active terrain sea level (0 m for real elevation, 45 m for the procedural fallback); when the camera goes below the water surface, the post pass adds a blue tint and depth fog and the water shader draws the bright underside of the surface (Snell's window); recent water entries and exits send out expanding splash rings and foam
- Post-processing chain: FXAA, bloom (extract, two blur pairs), final tonemap and grade pass
- Terrain with LOD tiles, biome blending and frustum culling: real elevation heightmap by default, procedural terrain as fallback, loaded chunk heights for chunk-aligned tiles
- ECS module with custom component storage
- Working Rapier3D physics: character, ragdoll, vehicle, layers, sensors and queries
- Test-sandbox region map model (roads, junctions, signs) with generated road and highway-sign textures and a top-down preview map
- Frameworks and stubs for AI, audio, world streaming and parts of the asset pipeline

### Map goal
- The final map is a close 1:1 copy of Los Angeles at real-world scale (1 world unit = 1 meter).
- It works like GTA V's Los Santos, but with no compression of distance or area: real road layout, coast, terrain heights and buildings.
- Real map work starts after all the core fundamentals are complete.
- The current region layout (Vista Highway FR-101 and nearby streets) is only a test sandbox. It tests physics, rendering, streaming and map assets. It is not the final map.

### Core fundamentals before the Los Angeles map

The Los Angeles map needs these engine basics first. Real map work starts when every box is checked.

- [x] **1. Asynchronous chunk streaming** - Generate terrain chunks on worker threads (background CPU threads). Commit finished chunks on the main thread with a small per-frame budget. The game must not stall when the player crosses a chunk border. Done: `WorldMap::update_async` queues chunks for `map-chunk-*` worker threads and commits at most the budget per call; `App` commits 2 chunks per frame.
- [x] **2. General mesh rendering** - Load glTF meshes into the engine vertex format and draw them with the PBR and sun shadow pipelines. The cube-only path must stop being the only way to draw a model. Done: `GltfLoader` converts glTF primitives into the engine `Vertex` layout (56 bytes: position, normal, tangent, UV, UV2) and loads glTF from file or bytes; `Renderer::add_model` uploads the mesh buffers and draws every mesh in the PBR and sun shadow passes. A test pyramid (`assets/models/test_monument.gltf`) loads at startup in front of the spawn point at (28, 106).
- [x] **3. Material, texture and instancing pipeline** - Give each material its own textures and factors (albedo, normal, metallic-roughness, occlusion, emissive, alpha). Add texture mipmaps with correct sRGB / linear handling. Add GPU instancing for many copies of one mesh. Done: glTF materials load their own textures and factors into a per-material bind group (group 3: five textures, sampler, material uniform); base color and emissive textures use sRGB formats, normal / metallic-roughness / occlusion use linear formats; textures get a full mip chain (sRGB averaged in linear light); opaque, alpha-mask, alpha-blend and double-sided pipeline variants; `Renderer::add_model_instanced` draws many copies of one mesh with one instanced draw call per mesh using a per-instance matrix vertex buffer. Test model: `assets/models/test_material_panel.gltf` (3 instances).
- [x] **4. Streamed world objects** - Spawn and despawn chunk meshes (buildings, roads, props, signs) when a chunk loads or unloads. Done: `ChunkObjectStreamer` (`src/world/object_stream.rs`) applies each `MapUpdate`; loaded chunks build meshes with `build_chunk_objects` (`src/world/objects.rs`) and add one renderer model batch, unloaded chunks remove the batch with `Renderer::remove_model`. Meshes: road ribbons clipped to chunk bounds with road textures, sign faces/back panels/posts from the layout, deterministic buildings with roofs and crates, roadside lamps and barriers. Objects snap to the rendered terrain mesh height. Test scene: 2 dry chunks around spawn spawn 6 buildings, 183 road segments, 30 props and 8 signs.
- [x] **5. Chunked physics** - Stream terrain heightfields and static colliders with the chunks around the player. Remove the single fixed 1024 m heightfield. Done: `ChunkPhysics` (`src/physics/chunk_stream.rs`) applies each `MapUpdate`; each loaded 256 m chunk adds one static heightfield body (65 x 65 heights) plus static box bodies for its buildings, crates, barriers, lamp posts and sign panels/posts. Unloaded chunks remove all their bodies. `App` no longer builds the fixed 1024 m heightfield; `PhysicsWorld::add_heightfield` stays as a helper for tests. Around spawn: 25 chunks, 25 terrain bodies and 56 static object colliders.
- [x] **6. Floating origin and large-world precision** - Rebase the world near the camera so rendering and physics stay accurate tens of kilometers from the origin. Done: `FloatingOrigin` (`src/world/origin.rs`) snaps the local origin to a 256 m grid near the camera and rebases when the horizontal camera distance passes 1024 m (Y stays 0). `WorldMap`, chunk grids and heightmap sampling stay in absolute coordinates; physics bodies, player/camera, renderer objects, chunk meshes and water use local coordinates (`absolute - origin`). On rebase, `PhysicsWorld::translate_all` moves every body and refreshes collider positions and broad-phase AABBs so queries stay correct immediately, `Player::shift_local` moves the player and camera, and `Renderer::rebase_origin` shifts cubes, markers, model batches and the camera. Terrain tiles store tile-center-local vertices and add the per-tile local offset with a vertex push constant; the water shader uses the origin for wave, UV and foam phases. `tests/floating_origin.rs` checks origin rebasing over 80 km and physics, terrain queries and chunk streaming at 32-50 km absolute positions.
- [x] **7. Real elevation terrain** - Add a heightmap source that reads real elevation data and uses sea level for water. Roads and buildings must sit on the real terrain. Keep the procedural terrain as a fallback. Done: `RealElevation` (`src/world/elevation.rs`) loads sidecar JSON metadata plus a PNG heightmap (`terrarium` RGB or `gray16` with min/max meters) and bilinear-samples it in world meters. The bundled `assets/elevation/los_angeles_region.{json,png}` is a 12.3 km coastal Los Angeles region (768 x 768 px, 16 m/px, stitched from z12 tiles 699-701 / 1635-1637 of Mapzen Terrain Tiles on AWS Open Data; sea level 0 m, heights -211..584 m). Ocean depths come from NOAA NCEI U.S. Coastal Relief Model - Southern California Version 2 (1 arc-second, Mean Sea Level), merged into the same raster below sea level; deep bay water reaches about -211 m and real shallow shelves stay shallow. `HeightmapSampler` holds either real elevation (`from_real`) or the procedural fallback; `sea_level()` sets the water plane (0 m real, 45 m fallback). `App` loads `DEFAULT_ELEVATION_CONFIG` before the renderer and map, logs the source, and falls back to procedural terrain if the asset fails. The same sampler feeds `TerrainRenderer` (tile bounds use sampled min/max heights), `WorldMap::from_sampler`, `RegionLayout` roads/signs, streamed chunk objects, chunk physics and water. `Renderer::new_with_heightmap` injects the sampler; `Renderer::new` and `WorldMap::new` keep the procedural fallback APIs. `RealElevation::sample` returns decoded heights directly, with no synthetic seabed fill; `HeightmapSampler::sample` uses it for terrain, map, physics and water. `tests/real_elevation.rs` checks the asset, real ocean depths and sea-level ocean chunks (heights at or below water level count as water), bilinear sampling, Gray16 loading, fallback, roads and buildings on real terrain, and physics alignment.
- [x] **8. Mesh LOD, culling and performance budget** - Add real mesh LODs, distance culling and a way to measure frame time, so a dense city view can hold 60 Hz. Done: `src/graphics/culling.rs` provides `Aabb`, `frustum_planes_from_view_proj`, `select_lod` and `model_visibility` (frustum cull, draw distance, LOD choice). `TerrainRenderer` builds real per-LOD tile meshes at vertex resolutions 65 / 33 / 17 / 9 / 5 (8192 down to 32 triangles per tile), rebuilds and re-uploads only when a tile's LOD changes, selects LOD by the horizontal distance from the camera to the nearest point of the tile bounds (deep ocean depth no longer skews coastal tile LOD, and tiles next to the camera stay full detail), and culls tiles against both the camera frustum and the sun shadow box. `build_chunk_objects_lod` adds `ChunkObjectLod::{Full, Far}`: far keeps road ribbons and building wall boxes only and drops roofs, crates, roadside props, signs and colliders. `ChunkObjectStreamer` uploads both levels per chunk through `Renderer::add_model_instanced_lod`; chunks use full detail under 320 m, far detail up to 1200 m, and are culled beyond that. `Renderer` model batches store multiple mesh LODs and combined instance bounds; the shadow, opaque and alpha-blended passes share the same culling and LOD choice, and batch bounds shift on floating-origin rebase. `RenderStats` (`Renderer::frame_stats`) reports per-frame terrain and model culling, LOD histograms, draw calls and triangles. `FREEROAM_STATS=1` logs FPS, average frame time, the 16.67 ms (60 Hz) budget PASS/FAIL, update/fixed/variable/render CPU times and render counts about once per second. `tests/render_lod.rs` checks frustum planes, AABB distance and transforms, LOD thresholds, terrain LOD resolutions and the far/full chunk mesh reduction.
- [x] **9. Chunk data format and file-backed loading** - Define a stable chunk data format (terrain, water, roads, buildings, colliders) and a file-backed chunk provider. The Los Angeles data converter will write chunks in this format. Done: `src/world/chunk_format.rs` defines the versioned little-endian `FRCH` binary format (magic, version, chunk coordinate, size, resolution, flags, section table, FNV-1a body checksum) with sections `TERR` (heights plus min/max), `WATR` (water level, fraction, has-water), `ROAD` (clipped ribbon segments with texture path and V range), `BLDG` (footprint, base Y, height, yaw, wall index, detail seed), `SIGN`, `PROP` (crate, barrier, lamp parts) and `COLL` (static box colliders). `ChunkData` has `new` (computes terrain summary), `validate`, `to_bytes`, `from_bytes`, `read_file` and `write_file`; bad magic, version, flags, truncation, checksum, lengths, NaN values and invalid records are rejected. `ChunkProvider` and `FileChunkProvider` store `chunk_{x}_{z}.frchunk` files and check the requested coordinate. `MapChunk` carries `objects: ChunkObjectRecords` and `from_file`; `WorldMap::with_chunk_provider` loads matching files for both `update` and `update_async` worker threads, and falls back to terrain generation for missing, unreadable, corrupt or mismatched files. `src/world/objects.rs` now collects object records (`collect_chunk_object_records`) and builds meshes (`build_chunk_objects_from_records`) from those records; file-backed chunks use their stored roads, buildings, signs, props and colliders for meshes and `ChunkPhysics`, and `ChunkObjectStreamer` loads textures named by file records on demand. `App` uses `assets/chunks` as a file provider when that folder exists. `examples/export_chunks.rs` writes region chunks as converter/reference output. `tests/chunk_format.rs` checks roundtrip, file provider, corruption and validation errors, sync and async file-backed `WorldMap` loading with fallback, record-driven objects and colliders, and generated-record parity after a file roundtrip.

Gameplay and content systems (AI, navigation, audio, wanted system, weather, vegetation) are not blockers for map work. They can come after map work starts.

See [README.md](README.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/SHADOWS.md](docs/SHADOWS.md) for full detail.

---

## Current Working State

### Test scene
- **White test cube** at (22.6, 133.9)
- **5 colored cubes** at red (15, 135), magenta (25, 145), blue (15, 145), yellow (25, 135), green (20, 140)
- **glTF test monument** at (28, 106), in front of the spawn point: a 2 x 2 x 4 m flat-shaded pyramid loaded from `assets/models/test_monument.gltf`, drawn with the PBR and shadow pipelines using its own material factors (beige stone)
- **Material test panels** at (31, 104), (33.5, 105) and (36, 106): three GPU-instanced copies of `assets/models/test_material_panel.gltf` (a 2 x 2 x 0.4 m box plus a glass pane). The stone material uses albedo, normal, metallic-roughness, occlusion and emissive textures with factors; the glass material uses alpha blend.
- **Real elevation terrain**: `RealElevation` loads `assets/elevation/los_angeles_region.json` and its 768 x 768 Terrarium PNG (12.3 km across, 16 m per pixel, real Los Angeles coast and hills plus NOAA ocean depths). Sea level (0 m) is the water plane, so the ocean west of spawn (coast about 2.5 km away; real depths below sea level) fills with water while the spawn plateau at 43.5 m stays dry. If the asset fails to load, the app logs a warning and uses the procedural terrain fallback (water at 45 m).
- **Streamed chunk objects**: roads, signs, lamps, barriers, crates and buildings spawn as chunk meshes when a map chunk loads and despawn when it unloads. The road layout, signs and roadside props follow the active heightmap (real elevation by default); buildings appear on dry land clear of roads and sit on the real terrain footprint.
- **Streamed chunk physics**: terrain heightfields and static box colliders for buildings, crates, barriers, lamp posts and signs spawn and despawn with the map chunks around the player. There is no fixed heightfield.
- **Floating origin**: the local origin stays on a 256 m grid within 1024 m of the camera in XZ. Chunks stream in absolute coordinates, while physics, rendering, water and the player use local coordinates. At the default spawn the local origin is (0, 0), so local positions match absolute positions.
- **Default camera** at (26, 75, 113) looking at (21, 54.5, 139.5), FOV 38 degrees
- **Terrain** with biome-based texturing (sand, grass, dirt, rock): real elevation by default, procedural fallback with height scale 250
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
- The old cascade shadow pipeline, the cascade shader, the old cascade module, the dummy light shadow texture and the terrain shadow-pass dummy texture were removed; the terrain shadow pass uses a uniform-only group 2

### Material notes
- Test cubes and markers use solid-color materials: base color, metallic and roughness come from the material uniform; the five texture slots use 1x1 default textures (white albedo, flat linear normal, white metallic-roughness, white occlusion, white emissive)
- Material textures use a shared repeat/trilinear sampler with mipmaps and 16x anisotropy
- `shaders/pbr.frag.wgsl` adds a small ambient fill (`albedo * 0.12`) so faces in shadow keep their color

### Core systems

| System | Status |
|--------|--------|
| wgpu / winit initialization | Working (DX12 backend on Windows) |
| Render loop | Working, 60 Hz fixed timestep |
| Camera controller | Working (Free / Orbit / ThirdPerson modes in code) |
| PBR pipeline | Working: forward PBR into the HDR target; per-material textures and factors, alpha mask/blend and double-sided variants; draws cubes, markers, instanced glTF models and streamed chunk meshes |
| MSAA | Working: 4x on the HDR and depth targets; resolved at the end of the sky pass |
| Shadow mapping | Working: one sun shadow map, terrain + cubes + glTF models cast, terrain + objects receive |
| Sky | Working: sky pass runs before post-processing |
| Post-processing | Working: FXAA, bloom extract + blur, final tonemap / grade / vignette / grain; underwater view with depth-scaled blue tint and distance fog, slanted light shafts and drifting specks |
| Terrain rendering | Working: real elevation LOD tiles (65/33/17/9/5 vertex grids, rebuilt on LOD or chunk data change, horizontal-distance LOD choice), chunk-aligned tiles that use loaded chunk heights and rebuild when chunks load or unload, biome blending, camera-frustum and shadow-box tile culling, sun shadows |
| Debug overlay | Working: egui overlay; draws the swim display (depth below the surface, remaining air with a bar) while the player is in the water |
| ECS | Framework with custom component storage |
| Physics | Working: Rapier3D world, chunk-streamed terrain heightfields and static object colliders, dynamic/kinematic bodies, collision layers and sensor volumes, substepping, layer-filtered rays/sphere/shape queries, spherical joints |
| Character controller | Working: Rapier kinematic character controller with collide-and-slide, gravity, jump, real crouching capsule with headroom check, depth-driven wading and swimming (slower shallow-water movement, buoyant float in deep water that bobs with the drawn wave surface, hold-to-dive below the surface and hold-to-rise back up with neutral depth hold, climbing out onto reachable steep shores and ledges up to 1.5 m above the water), a 30 s breath supply that drains under water, refills in air and causes damage when empty, active toggle, impulse velocity and a 6-part jointed ragdoll |
| Vehicle physics | Working: dynamic chassis box, 4 raycast suspension wheels, Pacejka lateral tire forces, traction-limited rear drive, brakes and handbrake, reverse, manual shifts (Q/E), auto gearbox, clutch and tire slip data |
| Ocean markers | Working: three red-and-white floating buoys placed at `BUOY_SITES` in the west bay when the water is at least 3 m deep; they bob on the drawn waves, cast shadows and draw in the PBR pass, and the swim display shows the distance to the nearest buoy |
| World map | Working: height/water/depth queries and asynchronous chunk streaming (256 m chunks, 65 x 65 grid, radius 2 around the focus; worker threads generate chunks and the main thread commits up to 2 per frame); test-sandbox region layout with 11 roads, 23 junctions and 8 signs (not the final map) |
| Chunk objects | Working: `ChunkObjectStreamer` spawns road, sign, building and prop meshes when a chunk loads and removes them when it unloads; full/far mesh LODs (full under 320 m, far roads + building walls to 1200 m), frustum and distance culling; meshes snap to the rendered terrain height; file-backed chunks build meshes from stored records |
| Render performance | Working: `RenderStats` via `Renderer::frame_stats()`; `FREEROAM_STATS=1` logs FPS, 60 Hz budget PASS/FAIL, stage CPU times, tile/batch culling and LOD counts about once per second |
| Chunk physics | Working: `ChunkPhysics` spawns one static terrain heightfield body plus static box object colliders per loaded chunk and removes them when the chunk unloads; follows the same `MapUpdate` as the map chunks; file-backed chunks use their stored colliders |
| Chunk files | Working: versioned `FRCH` binary format (`TERR`, `WATR`, `ROAD`, `BLDG`, `SIGN`, `PROP`, `COLL` sections, body checksum), `FileChunkProvider` (`chunk_{x}_{z}.frchunk`), optional `assets/chunks` loading with generator fallback, `examples/export_chunks.rs` writer; loaded chunk heights and water data drive terrain tiles and water rendering |
| Floating origin | Working: `FloatingOrigin` rebases physics, player, camera and renderer to a 256 m grid within 1024 m of the camera; terrain tiles use per-tile push constants, water uses an origin uniform and rebuilds from chunk data at the new origin, and chunk streaming stays absolute |
| Map assets | Generated road/sign textures in `assets/textures/` and preview in `assets/maps/`; loaded at startup by the asset manager |
| AI | Framework: behavior trees and agent types |
| Audio | Stub: mixer and spatial types, no playback |
| World streaming / vegetation / weather | `WorldMap` streams chunks around the camera and chunk object meshes spawn/despawn with them; vegetation and weather are data structures and helpers |
| Assets | glTF loader converts meshes to the engine `Vertex` format, loads per-material textures and factors and builds mipmaps with sRGB/linear formats; loads from file (with textures) or bytes; PNG texture helpers work |
| Water | Working: water mesh built from loaded chunk water levels and water flags (grid per water chunk plus outer ocean slabs around loaded chunks; vertical edge strips close differing water-level steps; radial fallback when no chunks are loaded), opaque scene depth copy sampled for shallow and deep color, shore foam, refraction offset and caustics (real NOAA ocean depths in the bundled heightmap make open water deep while shallow shelves stay shallow; any remaining zero column falls back to deep water), depth-only pre-pass, Gerstner waves, Fresnel blend of reflection, refraction and volume color, drawn in the transparent pass; when the camera is below the surface, the post pass adds a blue tint and depth fog and the shader draws the underside of the surface with Snell's window; up to four recent water entry and exit splashes draw expanding ripple rings and foam (`SplashTracker`, `splash_rings`) |
| Transparent pass | Working: draws alpha-blended glTF materials and water (water samples the scene depth copy and runs a depth-only pre-pass first), resolves the MSAA target into the HDR texture |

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
    ├── world/                   # Streaming, chunk files (chunk_format.rs), chunks, real elevation, region layout, objects, LOD, vegetation, weather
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
- `WaterRenderer` in `src/graphics/water.rs` builds water geometry from loaded map chunks (`ChunkWaterSurface`): one 16 x 16 grid per chunk with water at its own water level, outer ocean slabs at the sampler sea level around the loaded chunk bounds, and a local-space radial fallback plane when no chunks are loaded
- Shader pair: `shaders/water.vert.wgsl` (four Gerstner waves, analytic normals) and `shaders/water.frag.wgsl` (detail normals, Fresnel, reflection, refraction, volume color, sun specular, foam, caustics, underwater fog)
- Group 0: camera, light, global and water uniforms (the camera, light and global buffers are shared with `Renderer`); group 1: placeholder textures (flat normal maps, black foam and caustics, simple reflection sky gradient, deep refraction color) and two samplers
- Drawn in the transparent pass after the sky: alpha blended, depth tested (LessEqual) against the scene, no depth write
- World height: `HeightmapSampler::sea_level()`. Real elevation data uses its metadata sea level (0.0 m for the bundled Los Angeles region); the procedural fallback uses `PROCEDURAL_SEA_LEVEL = 45.0` (`WATER_LEVEL` re-exports it).
- Underwater camera: `App` samples the water level and water depth at the camera XZ (`camera_underwater_depth` in water.rs: 0 on dry ground or above the surface, else surface minus camera Y) and calls `Renderer::set_underwater_depth`. The value goes into the global uniform. The post shader applies a blue tint and distance fog, fading in over the first 0.35 m below the surface; fog distance comes from the scene depth copy unprojected with the inverse view-projection and camera position. The water fragment shader knows the camera is below the per-vertex surface height and draws the underside instead: a bright Snell's window when looking up near vertical, dark mirror tones at glancing angles, with the same fog color.

### 6. Uniform buffer alignment
- WGSL `array<f32, N>` has 4-byte stride unless it is a `vec4` array
- Use `array<vec4<f32>, 2>` for 16-byte stride where needed

### 6a. Floating origin and local coordinates
- `FloatingOrigin` (`src/world/origin.rs`) keeps local (0, 0, 0) on a 256 m XZ grid near the camera; `maybe_rebase` returns a shift when the horizontal camera distance passes 1024 m. Y stays 0.
- `WorldMap`, chunk grids and heightmap sampling stay absolute. Physics bodies, the player/camera, cubes, markers, model batches, streamed chunk meshes and the water plane use `local = absolute - origin`.
- Terrain tiles store vertices local to the tile center and add `tile_center - origin` with a 16-byte vertex push constant in both the lit and shadow passes. `TerrainRenderer` streams around the absolute camera (`camera.position + origin`) and culls/LODs with local centers. Water waves, normals, foam and caustics add `origin.xz` in the shaders.
- On rebase: `PhysicsWorld::translate_all(-shift)` moves bodies, updates collider poses and re-inserts broad-phase AABBs; `Player::shift_local(shift)` moves the player, camera and orbit target; `Renderer::rebase_origin(shift)` moves the camera, cubes, markers and instance buffers. Chunk streaming uses the absolute focus, so chunks do not reload.

### 7. Bind group layouts
```
Group 0 (Camera):     binding 0 = CameraUniform, binding 4 = InverseViewProj
Group 1 (Light):      binding 0 = LightUniform
Group 2 (Global):     binding 0 = GlobalUniform
Group 3 (Material):   bindings 0-4 = textures (albedo, normal, metallic-roughness, occlusion, emissive), 5 = sampler, 6 = MaterialUniform (factors, alpha, double-sided)
Group 4 (Shadow):     binding 0 = ShadowUniform, 1 = ShadowMap, 2 = ShadowSampler
```
The terrain pipeline uses its own layouts (camera + terrain uniform, terrain material, shadow map).
Object model matrices are not in a bind group: each object or model batch has a per-instance vertex buffer (slot 1, locations 5-8). The object shadow pass uses a layout with only the shared shadow uniform.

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
3. **Water reflection and detail textures are placeholders** - water samples a real opaque scene depth copy for shallow and deep color, shore foam, refraction offset and caustics (real NOAA ocean depths in the bundled heightmap; any remaining zero column falls back to deep water), but reflection and refraction still use gradient and solid placeholder textures, normal/foam/caustics maps are 1x1 placeholders, and sky sampling is not done yet
4. **Material limits** - all material textures share one repeat/trilinear sampler; glTF sampler settings, `KHR_texture_transform`, `KHR_materials_emissive_strength` and unlit materials are not applied yet. Alpha-blended materials draw in the transparent pass without sorting
5. **Unused config fields** - `shadow_map_size` (the terrain uses a fixed 4096 map) and some debug flags are not read by the renderer

### Gameplay and content
6. **Map layout is still a test sandbox** - roads, signs, buildings and props render as streamed chunk meshes and buildings, crates, barriers, lamp posts and signs have streamed static box colliders; roads use the terrain heightfield as their collider, and road beds are not flattened into the terrain yet. The current region layout is only a test sandbox; the final map goal is a 1:1 Los Angeles at real-world scale, built after the core fundamentals are complete
7. **Asset loading incomplete** - glTF meshes, materials, textures and mipmaps load; skeleton animation, skinning, morph targets and texture transforms are not done yet; PNG texture loading works and the road/sign textures preload at startup
8. **World streaming, vegetation, weather** - height/water chunks, chunk object meshes and chunk physics stream with the camera; vegetation and weather are data structures and helpers only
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
9. **Region map modelling (test sandbox)** - started: `RegionLayout` (`src/world/map_layout.rs`) models a sandbox region around spawn/test hill with Vista Highway FR-101 (4-lane loop), 4 arterials, 5 local streets, 1 dirt track, 23 junctions, 3 exits and 8 signs (guide, exit, route shield, speed limit, street name). Road/sign textures are generated in `assets/textures/` and a preview map in `assets/maps/`; see [docs/MAP.md](docs/MAP.md). This layout is only a test sandbox, not the final map. **Map goal:** a close 1:1 copy of Los Angeles at real-world scale, worked on after the core fundamentals are complete
10. **World streaming** - started: `WorldMap` (`src/world/map.rs`) loads and unloads height/water chunks around the camera. Terrain chunks generate on background worker threads (`update_async`) and commit within a per-frame budget; the test scene commits 2 chunks per frame. Chunk object meshes (roads, signs, buildings, props) and chunk physics (terrain heightfields and static object colliders) spawn and despawn with the chunks; terrain tiles are chunk-aligned and build their LOD meshes from loaded chunk data. Floating-origin rebasing keeps local coordinates small far from the origin (`src/world/origin.rs`, `tests/floating_origin.rs`). See the core fundamentals checklist above
11. **Navigation mesh** - Recast/Detour or custom
12. **AI behavior trees** - pedestrian, driver and police logic
13. **Wanted system** - police spawning, pursuit, escalation

### Phase 4: Content and polish
14. **Asset pipeline** - glTF mesh, material, texture and instancing pipeline is done (core fundamentals items 2 and 3); skeleton animation, skinning and texture transforms remain; generated map textures load through `TextureLoader` with mipmaps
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

Phase 1 (core rendering) and Phase 2 (physics and gameplay) are complete. Phase 3 has started with a test-sandbox region layout and generated road/sign textures. The final map goal is a close 1:1 copy of Los Angeles at real-world scale (1 unit = 1 meter), built after the core fundamentals are complete. Until then, the sandbox layout is used to build and test road ribbon meshes, sign meshes, terrain placement and collision shapes.
