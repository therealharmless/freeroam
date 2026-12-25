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
| World | `src/world/` | Region map layout, streaming, chunk objects, chunks, LOD, vegetation, weather |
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
4. **Geometry pass**: draw the cubes, markers, opaque / alpha-mask glTF models and streamed chunk meshes with the PBR pipeline into the HDR target (`Rgba16Float`). With MSAA on (default 4x), this target is multisampled.
5. **Terrain pass**: draw terrain tiles into the same HDR target with the terrain pipeline.
6. **Sky pass**: full-screen sky triangle with depth test at the far plane.
7. **Scene depth copy pass**: copy opaque scene depth into a single-sample `R32Float` texture (`Water Scene Depth Texture`) for water shading. With MSAA on, the pass reads the nearest sample of the multisampled depth attachment; the depth attachment is not bound during this pass. Water samples this copy to get the real distance from the surface to the ground.
8. **Transparent pass**: draw alpha-blended glTF materials, then the water plane. Water samples the scene depth copy, draws a depth-only pre-pass that writes water depth, then alpha blends with a depth test and no depth write. Shallow and deep color, shore foam, refraction offset and caustics use the real water depth; real NOAA ocean depths in the bundled heightmap make open ocean deep, and any remaining zero column falls back to deep water. Vertical edge strips close steps where adjacent water levels differ. When the camera is below the water surface, the water fragment shader draws the underside instead: a bright Snell's window where the view looks up near vertical, dark mirror tones at glancing angles, with underwater fog. This is the last scene pass, so the multisampled target resolves into the single-sample HDR texture here.
9. **Post-processing**:
   - FXAA pass (resolved HDR texture to the FXAA target),
   - bloom extract and two blur pairs on half-resolution targets,
   - final pass: combine scene and bloom, apply the underwater camera view (blue tint and distance fog when the camera is below the water surface), tonemap, grade, vignette and grain to the swapchain. The underwater fog samples the single-sample scene depth copy, unprojects it with the inverse view-projection and measures distance from the camera position; clear depth (sky or water surface) gets no distance fog. The effect fades in over the first 0.35 m below the surface.

The deferred lighting pass is an empty function and is not used (the engine is forward only).

MSAA: the PBR, wireframe, terrain, sky and water pipelines use `config.msaa_samples` (default 4). The depth target, HDR targets and pipelines all use the same sample count. When MSAA is on, the geometry, terrain, sky and transparent passes share one multisampled color and depth target. The resolve runs at the end of the transparent pass.

## Bind groups

| Group | Name | Contents |
|-------|------|----------|
| 0 | Camera | `CameraUniform`, inverse view-projection matrix (binding 4, used by the sky) |
| 1 | Light | `LightUniform` |
| 2 | Global | `GlobalUniform` (time, delta time, resolution, frame index) |
| 3 | Material | albedo, normal, metal/roughness, occlusion, emissive textures, sampler, `MaterialUniform` (factors, alpha, double-sided) at binding 6 |
| 4 | Shadow | `ShadowUniform` (light view-projection), shadow map, comparison sampler |
| 1 (post pass) | Post textures | FXAA scene, bloom, linear sampler; also scene depth copy, inverse view-projection and camera uniform for the underwater tint and fog |

`GlobalUniform` is 64 bytes: the first 48 bytes hold the old fields, then `underwater_depth` (camera depth below the surface, 0 above water) for the post shader.

The terrain pipeline uses its own layouts: camera and terrain uniforms in group 0, terrain material textures in group 1, and the shadow map in group 2.
Object model matrices are not in a bind group. Each object or model batch has a per-instance vertex buffer (slot 1, locations 5-8). The object shadow pass uses a layout with only the shared shadow uniform.

## Shaders

| Shader | Used by |
|--------|---------|
| `shaders/pbr.vert.wgsl`, `shaders/pbr.frag.wgsl` | PBR objects (cubes, markers, glTF models, streamed chunk meshes), alpha mask/blend and double-sided variants, and wireframe view |
| `shaders/terrain.vert.wgsl`, `shaders/terrain.frag.wgsl` | Terrain (lit, wireframe and shadow entry points) |
| `shaders/shadow_object.vert.wgsl` | Object depth in the sun shadow map (cubes, markers, glTF model batches, streamed chunk batches) using per-instance model matrices |
| `shaders/sky.vert.wgsl`, `shaders/sky.frag.wgsl` | Sky pass |
| `shaders/post.vert.wgsl`, `shaders/post.frag.wgsl` | Final pass: bloom combine, underwater camera tint and distance fog, tonemap and grade |
| `shaders/fxaa.wgsl` | FXAA pass |
| `shaders/bloom.wgsl` | Bloom extract and blur passes |
| `shaders/water.vert.wgsl`, `shaders/water.frag.wgsl` | Water plane in the transparent pass (Gerstner waves, Fresnel blend of reflection and refraction placeholders, real scene-depth water color, shore foam and refraction offset; underside view with Snell's window when the camera is below the surface) |
| `shaders/water_depth_copy.wgsl`, `shaders/water_depth_copy_msaa.wgsl` | Scene depth copy pass (single-sample and multisampled depth sources into `R32Float`) |
| `shaders/common.wgsl`, `shaders/brdf.wgsl`, `shaders/lighting.wgsl` | Shared helper code (reference copies) |

Shaders are loaded with `include_str!`, so a rebuild picks up shader edits.

## Renderer ownership

- `Renderer` owns the device, queue, surface, HDR and post targets, camera, light, the PBR pipelines, the cubes, loaded model batches (glTF models and streamed chunk meshes), the optional `TerrainRenderer` and the `WaterRenderer`. It also keeps per-frame `RenderStats` (culling, LOD histogram, draw calls, triangles); `Renderer::frame_stats()` returns a copy after `render_scene`. Model batches store one or more mesh LOD levels, combined instance bounds, LOD distance thresholds and a draw distance. The shadow, opaque and geometry passes use the same frustum/distance culling and LOD choice (`src/graphics/culling.rs`), and `rebase_origin` shifts both instance transforms and stored batch bounds.
- `WaterRenderer` owns the water pipeline, its water vertex/index buffers, uniform buffer, placeholder water textures and bind groups. It shares the camera, light, global and inverse view-projection buffers with `Renderer`. Its group 0 is camera, light, global, water uniforms and inverse view-projection; group 1 is the water textures and two samplers; group 2 is the single-sample scene depth copy. `Renderer` runs the scene depth copy pass before the transparent pass and calls `WaterRenderer::set_scene_depth_view` when the depth copy target is recreated on resize. It keeps the water level, size and has-water flag of each loaded map chunk (`ChunkWaterSurface`). `build_water_geometry` builds one grid per loaded chunk with water at `chunk.water_level - base_water_level` and outer ocean slabs around the loaded chunk bounds at the base level, which is the active sampler sea level: 0 m for real elevation or 45 m for the procedural fallback (`WATER_LEVEL` re-exports `PROCEDURAL_SEA_LEVEL`). Vertical edge strips split into 16 segments close steps along shared chunk edges and chunk-to-outer-ocean edges where adjacent water levels differ; equal levels and dry neighbors get no strip. With no loaded chunks it uses the radial plane. `WaterRenderer::update` rebuilds the mesh when chunk data or the floating origin changes. `WaterRenderer::render` draws a depth-only pre-pass (writes depth, empty color mask, lightweight `fs_depth` fragment entry) before the alpha-blended color pass, so overlapping water layers at level steps do not blend twice. The bundled real-elevation heightmap stores real NOAA ocean depths below sea level, so open ocean reads as deep water while shallow shelves use their real depth. The color shader samples the scene depth copy, unprojects the ground point with the inverse view-projection and measures the water column against the pixel's chunk surface height. Clear depth, and a near-zero column from any remaining flat sea-level floor, fall back to `depth_scale` for open water; shallow shelves below sea level and shore-overlap water keep their real shallow depth.
- `TerrainRenderer` owns terrain tiles, terrain pipelines, the active `HeightmapSampler`, loaded chunk terrain data (`TerrainChunkData`) and the sun shadow map resources (depth texture, sampler, shadow uniform buffer). The renderer builds its PBR shadow bind group and object shadow setup from these public fields.

## Underwater camera view

- `WorldMap::water_level_at` and `WorldMap::water_depth_at` at the camera's absolute XZ feed `camera_underwater_depth` (`src/graphics/water.rs`): 0 over dry ground or above the surface, otherwise surface minus camera Y.
- `App::render` samples the water depth at the camera XZ and calls `Renderer::set_underwater_view(camera_depth, water_column_depth, raw_camera_depth)` each frame. `smooth_underwater_depth` (`src/graphics/water.rs`) moves the post depth toward the real depth at 12 per second and snaps to zero just above the surface, so crossing the surface blends. `Renderer` writes the smoothed depth into `GlobalUniform.underwater_depth` (offset 44), the water column depth into `water_column_depth` (offset 48) and the real depth into `raw_underwater_depth` (offset 52); the buffer stays 64 bytes.
- `underwater_depth_factor` (`src/graphics/water.rs`) maps the water column depth to 0..1: 0 at 2 m or less, 1 at 40 m or more, with a smoothstep in between. `post.frag.wgsl` and `water.frag.wgsl` repeat the same formula (`underwater_murk`) and add a small term for the camera depth below the surface. The factor scales fog density, base fog, fog color, tint and brightness: shallow water is clear and bright, deep water gets darker with thicker fog.
- `post.frag.wgsl` applies the blue tint and distance fog when the camera is below the surface, fading in over the first 0.35 m. Its bind group 1 also holds the single-sample scene depth copy, the inverse view-projection matrix and the camera uniform, so the fog uses real distance to the opaque scene. Clear depth (sky or water surface over the sky) keeps its own shading and gets no distance fog. Two procedural effects are added after the fog: `underwater_light_shafts` draws soft slanted bands that fade with camera depth (`exp(-(depth - 0.5) / 16)`), and `underwater_specks` draws two layers of small drifting motes shifted by the camera position and time for parallax. Both scale with the surface fade-in and reduce slightly in murky deep water.
- `App::fixed_update` and `App::render` add `water_surface_height_at` at the player's or camera's absolute XZ with the current game time: a swimmer floats on the drawn waves and bobs with them, and the underwater camera test uses the same wave height as the water vertex shader. `water.frag.wgsl` draws the underside when `global.raw_underwater_depth > 0`, so the surface switches on the real crossing while the post tint fades around it. Below the surface it draws the underside: a bright Snell's window for views within about 48.6 degrees of vertical, dark mirror tones at glancing angles, fogged toward the same depth-scaled color as the post pass.

## Real elevation terrain

- `RealElevation` (`src/world/elevation.rs`) loads a sidecar JSON metadata file plus a PNG heightmap in the same folder. Metadata fields: `name`, `image`, `encoding` (`terrarium` or `gray16`), `origin` (world X/Z of the top-left raster corner), `size_m` (world X/Z size), `sea_level`, optional `min_height`/`max_height` (required for `gray16`), optional `attribution`. Terrarium decodes as `R * 256 + G + B / 256 - 32768` meters; Gray16 maps 0..65535 linearly to `min_height..max_height`. Samples are bilinear in world meters and clamp at the raster edges.
- The bundled asset `assets/elevation/los_angeles_region.{json,png}` is a 768 x 768 Terrarium heightmap (12288 m across, 16 m per pixel) stitched from z12 tiles 699-701 / 1635-1637 of Mapzen Terrain Tiles (AWS Open Data; USGS NED, SRTM and GMTED2010 sources). Ocean depths below sea level come from NOAA NCEI's U.S. Coastal Relief Model - Southern California Version 2 (1 arc-second, Mean Sea Level), merged into the same raster. Sea level is 0 m, heights span -211..584 m.
- `HeightmapSampler` (`src/graphics/terrain.rs`) holds either `HeightmapSource::Procedural` (fallback, sea level 45 m) or `HeightmapSource::Real(RealElevation)` (sea level from metadata). Constructors: `HeightmapSampler::new(tile_size, height_scale)` for the fallback and `HeightmapSampler::from_real(elevation)` for real data; `sea_level()` sets the water plane and `is_real_elevation()`/`real_elevation()` expose the active source. `mesh_height` still interpolates the rendered tile triangles so physics, roads and buildings match the visible ground. `RealElevation::sample` returns decoded heights directly, including real negative ocean depths below `sea_level`; there is no synthetic seabed fill. `HeightmapSampler::sample` uses it for terrain, map, physics and water.
- `App` loads `DEFAULT_ELEVATION_CONFIG` (`assets/elevation/los_angeles_region.json`) before creating the renderer and map, logs the name, size, sea level, height range and attribution, and falls back to procedural terrain with a warning if loading fails. The sampler is injected through `Renderer::new_with_heightmap` -> `TerrainRenderer::new` and `WorldMap::from_sampler`; `Renderer::new` and `WorldMap::new` keep their procedural fallback behavior. Terrain tile bounds use the sampled min/max heights of each tile.

## Mesh loading, materials and instancing

- `GltfLoader` reads glTF/GLB from a file (`gltf::import`) or from bytes (`gltf::import_slice`). Each primitive is converted into the engine `Vertex` layout from `src/graphics/pipeline.rs` (56 bytes: position, normal, tangent, UV, UV2). Missing normals, tangents or UVs get neutral defaults; unindexed primitives get sequential indices.
- `AssetManager::load_gltf` loads a glTF file and stores its textures in the manager. `GltfLoader` loads each texture in the color space of its slot: base color and emissive are sRGB (`Rgba8UnormSrgb`); normal, metallic-roughness and occlusion are linear (`Rgba8Unorm`). Images are converted to RGBA8 and uploaded with a full mip chain; sRGB mips are averaged in linear light.
- `MeshData` keeps CPU-side `vertices` and `indices`; `MaterialData` keeps factors and texture handles. `Renderer::add_model` and `Renderer::add_model_instanced` upload the mesh buffers once, build one material bind group per material (group 3: five textures, sampler, `MaterialUniform`), and create one per-instance vertex buffer holding a model matrix per instance (slot 1, locations 5-8). They return a stable `ModelHandle`; `Renderer::remove_model` removes the batch without moving other handles.
- Pipeline variants: opaque and alpha-mask (cull back), double-sided (cull none), alpha blend (alpha blending, no depth write) and alpha blend double-sided. Blend materials draw in the transparent pass; opaque and mask materials draw in the geometry pass. All models cast shadows through `shadow_object.vert.wgsl`, which reads the same per-instance matrices.
- Test assets: `assets/models/test_monument.gltf` (single material factors) and `assets/models/test_material_panel.gltf` (two materials, five embedded textures, alpha-blended glass pane, drawn as 3 instances).

## Streamed chunk objects

- `src/world/objects.rs` produces object meshes and static colliders for one map chunk. `collect_chunk_object_records(coord, chunk_size, layout, water_level, height_at)` turns the `RegionLayout` and terrain height into `ChunkObjectRecords` (roads, buildings, signs, props and colliders); `build_chunk_objects_from_records(coord, &records, height_at, lod)` turns any records, including records loaded from a chunk file, into `ChunkObjects { meshes, colliders, counts }`. `build_chunk_objects(...)` and `build_chunk_objects_lod(..., ChunkObjectLod::Full | Far)` collect records and build them in one call. Each `ChunkCollider { center, half_extents, yaw }` is a box for a building wall, crate, barrier, lamp post or sign panel/post. `ChunkObjectLod::Far` keeps only road ribbons and building wall boxes (building counts stay the same; roofs, crates, roadside props, signs and all far colliders are dropped):
  - road ribbons from clipped road segment records, with UVs along the road and the road class texture (layout exports clip each segment to the chunk bounds so it is built once);
  - sign faces with the sign texture, plus back panels and posts, from sign records;
  - up to three deterministic buildings per chunk on dry land clear of roads and the test scene, with roof slabs; crate and roadside prop records carry their boxes and selected segment index;
  - roadside props: street lamps and barriers placed beside layout roads.
- `src/world/object_stream.rs` has `ChunkObjectStreamer`. It loads the road and sign textures from the active layout at startup, and loads texture paths named by file-backed chunk records on demand (each path once; a missing texture keeps the plain fallback material). It converts each chunk's meshes into a `ModelAsset` with textured road/sign materials and solid-color building, prop and lamp materials (lamp glow is emissive), and applies each `MapUpdate`: unloaded chunks call `Renderer::remove_model`; loaded chunks build full and far `ModelAsset`s and call `Renderer::add_model_instanced_lod` with a model transform at `chunk_center - render_origin`, LOD switch at `CHUNK_OBJECT_LOD_DISTANCE` (320 m) and draw distance `CHUNK_OBJECT_DRAW_DISTANCE` (1200 m). File-backed `MapChunk`s use `build_chunk_objects_from_records` with their stored records; generated chunks use `build_chunk_objects_lod` with the layout. Mesh vertices are built local to the chunk center, so streamed chunk transforms stay small after a floating-origin rebase. Objects snap to `Renderer::ground_height`, the rendered terrain mesh height; sign bases use the mesh height too.
- `App` calls `apply_update` after the initial `WorldMap::update` and after each `update_async` call, passing `origin.offset()` as `render_origin`. Chunk object batches draw in the PBR geometry pass and cast shadows through the same shadow pass.

## LOD, culling and performance budget

- `src/graphics/culling.rs` has the shared culling helpers: `Aabb` (distance to point, union, transform, frustum test), `frustum_planes_from_view_proj` (WebGPU clip depth 0..1), `select_lod` and `model_visibility`. `Camera::frustum_planes` uses the same plane extraction. Defaults: model draw distance 3000 m, chunk object LOD 320 m, chunk object draw distance 1200 m.
- Terrain LODs: `terrain_lod_resolution(base, lod)` gives `[65, 33, 17, 9, 5]` for a base of 65, so triangle counts per tile are `[8192, 2048, 512, 128, 32]`. `terrain_lod_for_distance` uses the configured `lod_distances` and `max_lod` (default 4). Terrain shadow rendering culls against the shadow projection box instead of drawing every loaded tile.
- Chunk object LODs: full detail under `CHUNK_OBJECT_LOD_DISTANCE` (roads, textured signs, buildings with roofs and crates, lamps and barriers); far detail above it (roads and building wall boxes only). Chunk batches are frustum- and distance-culled at `CHUNK_OBJECT_DRAW_DISTANCE` (1200 m) using combined instance bounds.
- `RenderStats` fields include terrain tiles loaded/drawn/culled, terrain LOD histogram, uploads, terrain draw calls and triangles, terrain shadow draws/triangles, model batches drawn and culled (frustum/distance), model LOD histogram, model opaque/blended/shadow draw calls, model instances and triangles, and shadow triangles.
- `FREEROAM_STATS=1` enables a once-per-second `target: "stats"` log line: FPS, average frame time, `budget_60hz=PASS|FAIL` against 16.67 ms, average update/fixed/variable/render CPU milliseconds, and the terrain/model culling, LOD and triangle counts.
- `tests/render_lod.rs` checks frustum plane extraction, AABB distance/union/transform, LOD thresholds, `model_visibility` outcomes, terrain LOD resolution/selection and far/full chunk mesh counts and triangle reduction.

## Chunk data format and file-backed loading

- `src/world/chunk_format.rs` defines the stable version 1 chunk file format. Files are little endian. The 44-byte header holds magic `FRCH`, `u32` version (1), chunk `x`/`z` (`i32`), chunk size (`f32`), terrain resolution (`u32`), flags (`u32`, 0), section count (`u32`), body length (`u32`) and a `u64` FNV-1a checksum of the body. The body holds a section table (4-byte ASCII tag plus `u32` payload length per section) followed by the payloads in table order. Sections: `TERR` (resolution squared heights as `f32`, row-major, then minimum and maximum height), `WATR` (water level, water fraction, has-water byte), `ROAD` (texture path, width, clipped start/end XZ, V start/end), `BLDG` (center XZ, half extents XZ, base Y, height, yaw, wall index, detail seed), `SIGN` (position X/base Y/Z, facing yaw, width, height, texture path), `PROP` (kind byte for crate, barrier, lamp post, lamp arm or lamp glow; center XYZ, half extents XYZ, yaw) and `COLL` (center XYZ, half extents XYZ, yaw). `TERR` and `WATR` are required; readers skip unknown sections. All positions, UV ranges and texture paths are in absolute world space; texture paths are relative to `assets/`.
- `ChunkData` holds the coordinate, chunk size, resolution, water level, heights, the terrain summary fields and `objects: ChunkObjectRecords`. `ChunkData::new` computes the min/max height, water fraction and has-water flag from the heights. `validate` checks resolution (2..=1025), chunk size, finite values, height count, summary consistency, positive extents/widths/heights, texture paths and record counts (up to 1,000,000 per section). `to_bytes`/`from_bytes` encode and decode with magic, version, flags, length and checksum checks; `read_file`/`write_file` wrap file I/O.
- `ChunkProvider` has `load_chunk(coord)`, `save_chunk(&chunk)` and `chunk_exists(coord)`. `FileChunkProvider::new(base_path)` stores chunk `(x, z)` as `chunk_{x}_{z}.frchunk`; `load_chunk` rejects files whose stored coordinate does not match the requested coordinate. `streaming.rs` re-exports these types, so `streaming::FileChunkProvider` and `streaming::ChunkProvider` are the same items.
- `MapChunk` (`src/world/map.rs`) carries `objects: ChunkObjectRecords`, `from_file: bool` and its own `water_level: f32`. `MapChunk::from_chunk_data` validates the data and checks that chunk size and resolution match the map; the file's water level is kept, so different chunks can have different water levels. `MapChunk::height_at` uses the rendered/physics triangle split (diagonal b-c) and `WorldMap::height_at`/`is_water` use loaded chunk data when the chunk is loaded. `WorldMap::with_chunk_provider(Arc<dyn ChunkProvider>)` attaches a provider; both synchronous `update` and the `map-chunk-*` worker threads of `update_async` load an existing file for a missing coordinate, falling back to terrain generation (with a warning) when a file is missing, unreadable, corrupt or has a mismatched size/resolution. `WorldMap::chunk_provider()` returns the attached provider.
- File-backed chunks use their stored data everywhere: `ChunkObjectStreamer` builds full and far meshes with `build_chunk_objects_from_records` (empty stored records spawn no meshes), `ChunkPhysics` uses `chunk.objects.colliders` for static box bodies, and terrain heightfield bodies use the stored heights. Generated chunks keep `from_file = false` and use the layout path.
- Terrain and water rendering use the loaded chunks. `Renderer::apply_map_update` copies a `MapUpdate` into `TerrainRenderer` and `WaterRenderer`; `App` calls it for the initial map update and before `ChunkObjectStreamer` and `ChunkPhysics` on later updates. Terrain tile `(x, z)` covers the same world XZ square as map chunk `(x, z)`. `TerrainRenderer` stores a `TerrainChunkData` snapshot per loaded chunk with a revision; tiles build their LOD vertex heights from `terrain_vertex_height` (chunk grid heights when the tile's chunk is loaded, heightmap sampling otherwise), rebuild bounds and meshes when the source revision changes, and `ground_height` returns the loaded chunk triangle height. Water uses `chunk.water_level` and `chunk.has_water` through `ChunkWaterSurface`; chunks without water render no surface and are left out of the outer ocean. Vertical edge strips close level steps between neighboring water chunks and between water chunks and the outer ocean. The water shader receives a per-vertex surface height so the underwater check uses the chunk's water level, and samples the scene depth copy to measure real water depth against that surface height. Flat sea-level ocean floor (zero column) uses the `depth_scale` deep fallback, while negative shelves and shore overlaps stay shallow.
- `App` attaches a `FileChunkProvider` for `assets/chunks` when that folder exists at startup and logs whether chunk files are enabled. `examples/export_chunks.rs` writes chunk files for the active region in this format (default `assets/chunks`, radius 2 around spawn, 65 x 65 heights); it is also the reference writer for the Los Angeles data converter.
- `tests/chunk_format.rs` checks encode/decode and file-provider roundtrip, bad magic/version/flags/length/checksum, validation failures, sync and async file-backed `WorldMap` loading with generated fallback for missing and corrupt files, stored-record meshes and physics colliders, per-chunk water levels and triangle heights, and that generated records survive a file roundtrip with the same counts, colliders and triangle counts. `tests/chunk_rendering.rs` checks that terrain LOD vertices use loaded chunk heights, that water geometry uses chunk water levels, water flags and outer ocean slabs, that water edges close differing chunk-to-chunk and chunk-to-outer-ocean steps without adding strips for equal levels or dry neighbors, that the depth copy and water shaders use real scene depth for single-sample and MSAA targets, verify real NOAA ocean depths in the bundled heightmap, and treat a remaining flat sea-level floor as deep while keeping shallow shelves shallow.

## Chunked physics

- `ChunkPhysics` (`src/physics/chunk_stream.rs`) keeps physics bodies in sync with `WorldMap` chunks. It stores one entry per loaded chunk: a terrain body plus the static object collider bodies.
- On a loaded chunk it creates one fixed heightfield body with `Shape::height_field(&chunk.heights, resolution, resolution, Vec3::new(size, 1.0, size))`, placed at the chunk center minus `world_origin`. For a file-backed chunk it uses `chunk.objects.colliders`; otherwise it builds the chunk objects with `build_chunk_objects` and the `Renderer::ground_height` function. It creates one `PhysicsLayer::Static` box body per `ChunkCollider` with the collider center minus `world_origin` and its yaw.
- On an unloaded chunk it removes the terrain body and all static object bodies. `App` applies the initial `MapUpdate` before the first physics step and applies later updates after each `update_async` call, passing `origin.offset()` as `world_origin`. The old fixed 1024 m heightfield is removed from `App`; `PhysicsWorld::add_heightfield` remains as a helper API for tests.
- Map chunk grids use 4 m cells starting at the chunk origin (65 x 65 points). The heightfield spans 256 m centered on the chunk, so the grid points line up with the terrain tile grid.

## Floating origin

- `FloatingOrigin` (`src/world/origin.rs`) tracks the absolute position of local (0, 0, 0). Y stays 0 and X/Z snap to a 256 m grid (`ORIGIN_SNAP`), matching the terrain tile size and texture tiling. `snap_to` starts near a far spawn; `maybe_rebase(absolute_focus)` returns `Some(shift)` when the horizontal distance passes `DEFAULT_REBASE_DISTANCE` (1024 m) and moves the origin to the snapped grid point. `absolute`/`to_local` convert between absolute (f64) and local (f32) coordinates.
- `WorldMap`, chunk grids, heightmap sampling and chunk object building stay in absolute coordinates. Physics bodies, the player/camera, cubes, markers, model batches, streamed chunk meshes and the water plane use local coordinates.
- Terrain: `TerrainRenderer` stores tile-center-local vertices (`position [local_x, height, local_z]`, heights/normals/biome sampled at absolute world XZ) and keeps absolute tile bounds. Tile coordinates match chunk coordinates: tile `(x, z)` spans `[x * 256, (x + 1) * 256]` in XZ, centered at `x * 256 + 128`. `update` streams tiles around the absolute camera (`camera.position + origin`), selects the LOD from the horizontal distance from the camera to the nearest point of the tile bounds, builds real meshes at vertex resolutions 65 / 33 / 17 / 9 / 5 (`terrain_lod_resolution`), marks a tile for rebuild and re-upload when its LOD changes or its chunk source revision changes, and uses loaded chunk bounds when present (otherwise a coarse 17 x 17 height sample with a margin). `render` culls tiles against the camera frustum; `render_shadow` culls tiles against the sun shadow box (`update_shadow` stores its planes). Both passes set a 16-byte vertex push constant `[tile_center.x - origin.x, 0, tile_center.z - origin.z, 0]`. The vertex shader adds this offset before transforms; fragment world positions are local, and 256 m origin snapping keeps texture phases continuous.
- Water: chunk water grids, outer ocean slabs and vertical level-step edge strips are stored local to the current floating origin; `WaterRenderer::update` rebuilds them when the origin or chunk data changes. `WaterUniform.origin` carries `origin.xz`; the vertex shader samples Gerstner waves, normals and UVs at `local_xz + origin.xz`, and the fragment shader anchors foam and caustics UVs the same way. `WAVE_AMPLITUDE` (0.35 m), `WAVE_FREQUENCY` (0.12) and `WAVE_SPEED` (1.2) in `src/graphics/water.rs` match the shader, and `wave_height_at` / `water_surface_height_at` repeat the four vertical wave terms on the CPU. Each water vertex carries its chunk level offset in Y; the shader adds the base level and passes the surface height for the underwater check and real water depth calculation. `WaterRenderer::render` samples the local scene depth copy and runs a depth-only pre-pass before the blended pass; the depth copy target and bind group are recreated on resize. `WaterUniform` is 288 bytes: four trailing `vec4` splash slots `[absolute x, absolute z, age, strength]` feed `splash_rings` in `water.frag.wgsl`, which draws expanding foam rings and a highlight from above and below the surface. `SplashTracker` in `src/graphics/water.rs` ages the slots each `WaterRenderer::update` and clears them after `SPLASH_LIFETIME` (2.5 s); `WaterRenderer::add_splash` / `Renderer::add_water_splash` record a splash. `App::fixed_update` emits one when the player starts swimming or wading (strength 1.0 or 0.6) and when the player leaves the water at the last in-water position (0.5).
- `App::update_floating_origin` runs after the camera copy each frame. On a shift it calls `PhysicsWorld::translate_all(-shift)` (moves every body, updates collider world poses and re-inserts broad-phase AABBs so queries see the new positions immediately), `Player::shift_local(shift)` (position, camera and orbit target), and `Renderer::rebase_origin(shift)` (camera, test cubes, markers and all model batch instance buffers). Chunk streaming keeps using the absolute camera position, so chunks do not reload on a rebase.
- Tests: `tests/floating_origin.rs` checks snap/rebase behavior over an 80 km walk, 32-50 km physics/terrain alignment, immediate raycasts after `translate_all`, character grounding after rebase and chunk unload/reload at a far focus.

## Physics and map data

- `PhysicsWorld` uses Rapier3D collision groups per `PhysicsLayer`. Water and trigger layers are sensor volumes (queries find them, bodies pass through). Queries (`raycast`, `cast_sphere_filtered`, `shape_intersects`) accept a layer bit mask such as `PhysicsLayer::Dynamic.mask()`.
- `CharacterController` changes its capsule shape for crouching and uses a shape query to check headroom before standing. `App::fixed_update` samples `WorldMap::water_depth_at` at the player's feet and passes the depth and water surface height to the player. Water at 0.4 m to 1.3 m sets `CharacterState::Wading` and slows horizontal movement. Deeper water sets `CharacterState::Swimming`: the controller ignores gravity and crouch, floats the feet near the water surface, and lets the player swim horizontally. While swimming, holding C/Ctrl (`crouch`) moves the feet down at `dive_speed` up to a limit above the sea floor, and holding Space (`rise`, passed as `CharacterInput::rise`) moves them back up at `rise_speed`; with neither held the swimmer keeps the current depth. For steep shores, `App::fixed_update` calls `swim_shore_probe` (`src/gameplay/player.rs`) 0.8 m ahead in the camera-relative movement direction: when the sampled ground there is shallower than `swim_depth` and at most `swim_exit_climb_height` (1.5 m) above the water surface, it returns that point as a local `climb_out` target and the controller moves the feet onto it. `Player` also tracks a 30 s air supply (`MAX_BREATH`): it drains while the head is under water, refills at 18 s/s in air, and empty air deals 10 damage per second. `Player::depth_below_surface` and `Player::breath_fraction` feed `SwimHud`, which `DebugOverlay::render` draws at the top center of the screen while the player swims or wades. Ragdoll mode creates six parts linked by spherical joints and removes them on disable.
- `VehiclePhysics` uses raycast suspension, Pacejka lateral tire forces, traction-limited rear drive, torque-curve engine, brakes, handbrake, reverse and manual/auto gearbox.
- `RegionLayout` in `src/world/map_layout.rs` holds roads, junctions and signs sampled on the active `HeightmapSampler` (real elevation or procedural fallback). Roads and signs follow the real terrain height; streamed buildings use the lowest corner of their footprint so they sit on the terrain. `WorldMap::layout()` exposes the active layout. Generated PNGs live in `assets/textures/roads/`, `assets/textures/signs/` and `assets/maps/`; `examples/generate_map_assets.rs` rebuilds them and still previews the procedural fallback heightmap.
- `WorldMap` in `src/world/map.rs` streams 256 m height/water chunks around a focus, using the sampler and sea level passed in (`WorldMap::from_sampler` for real elevation, `WorldMap::new` for the procedural fallback) and an optional `ChunkProvider` (`with_chunk_provider`). `update` loads chunks on the calling thread. `update_async(focus, commit_budget)` queues missing chunks on `map-chunk-*` worker threads (started on first use, 1 to 4 threads), unloads out-of-range chunks at once, and commits up to `commit_budget` finished chunks per call. Results from an old focus are dropped. `App` uses a commit budget of 2 chunks per frame. Chunk files supply terrain, water, object and collider data when present; missing coordinates still generate from terrain. `ChunkObjectStreamer` turns the `loaded` and `unloaded` lists into renderer model batches, and `ChunkPhysics` turns them into terrain heightfield and static object collider bodies.

## Configuration

`Config` in `src/engine/config.rs` holds window, graphics, audio, gameplay and debug settings.
Defaults:

- window 1920x1080, resizable, cursor grabbed
- DX12 backend on Windows, auto elsewhere
- `msaa_samples = 4` (set to 1 to turn MSAA off)
- shadow map 4096, sun intensity 3.0
- no `cascade_count` field (the single sun shadow map has no cascades)
- terrain tile size 256 m, 65x65 grid per tile, height scale 250 (procedural fallback; the real elevation asset path is fixed to `assets/elevation/los_angeles_region.json`)

The config is not written to disk yet.

## Test scene

- Sun direction: `(-0.75, -0.45, -0.35)` normalized (direction of travel), so the sun sits toward (+x, +y, +z) at about 28.5 degrees up.
- Six cubes: the white test cube and five colored cubes. Each cube is 2 m wide and rests on the terrain mesh at its center point.
- Cube and marker materials: solid-color factors with 1x1 default textures (white albedo, flat linear normal, white metallic-roughness, white occlusion, white emissive).
- GlTF test monument: a 2 x 2 x 4 m flat-shaded pyramid from `assets/models/test_monument.gltf` at (28, terrain height, 106), in front of the spawn point. It uses its own material factors (base color 0.85, 0.78, 0.62; metallic 0; roughness 0.8).
- Material test panels: three GPU-instanced copies of `assets/models/test_material_panel.gltf` at (31, 104), (33.5, 105) and (36, 106). The stone material uses albedo, normal, metallic-roughness, occlusion and emissive textures with factors; the glass pane uses alpha blend.
- Streamed chunk objects: roads, signs, lamps, barriers, crates and buildings from the loaded map chunks. Around spawn, the road layout, signs and roadside props appear; procedural buildings appear on dry land clear of roads and the test scene. Chunk physics streams matching terrain heightfields and static box colliders with the same chunks.
- The default camera is at (26, 75, 113), looking at (21, 54.5, 139.5), FOV 38 degrees.
