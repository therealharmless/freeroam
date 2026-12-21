# Region Map and Generated Assets

## Map goal

The final FreeRoam map will be a close 1:1 copy of Los Angeles at real-world scale (1 world unit = 1 meter). It works like GTA V's Los Santos, but with no compression of distance or area: the real road layout, coast, terrain heights and buildings.

Real map work starts after all the core fundamentals are complete. Until then, the current region layout is only a test sandbox.

## Test sandbox layout

The current test-sandbox map model lives in `src/world/map_layout.rs`. It is a data model on top of the active terrain heightmap: roads, junctions and signs have world positions and heights sampled with the same `HeightmapSampler` as the terrain renderer. By default that sampler reads the bundled real elevation data for a coastal Los Angeles region (sea level 0 m); the procedural terrain (`tile_size = 256 m`, `height_scale = 250`, water 45 m) stays as the fallback.

The sandbox exists to test physics, rendering, world streaming and map assets before the real map work starts. It is not the final map.

`default_region_layout()` and `RegionLayout::new(&sampler)` build a dry region layout around the player spawn `(26, 113)` and the test hill `(20, 140)`. On the real elevation data the spawn plateau is about 43.5 m above sea level; the coast and ocean begin about 2.5 km west of spawn. Ocean cells in this source are mostly at exactly 0 m, so the map counts heights at or below the water level as water.

| Item | Count | Notes |
|------|-------|-------|
| Roads | 11 | Resampled every 8 m and snapped to the terrain height |
| Highway | 1 | Vista Highway FR-101, 4 lanes, 16 m wide, 483 m closed loop |
| Arterials | 4 | Hillcrest Avenue, Harbor Boulevard, Market Street, Palm Parkway |
| Local streets | 5 | Cedar Street, Mesa Way, Depot Street, Quarry Lane, Foundry Street |
| Dirt tracks | 1 | Quarry Track, closed loop |
| Junctions | 23 | Shared road waypoints; three are highway exits 12, 13 and 14 |
| Signs | 8 | Guide, exit, route shield, speed limit and street-name signs |

Useful helpers:

- `Road::nearest_point(x, z)`, `distance_to`, `point_at(distance)`
- `RegionLayout::nearest_road`, `road_distance`, `road_by_name`, `highway`, `summary`
- `WorldMap::layout()` returns the layout owned by the streamed map
- `WorldMap::from_sampler(chunk_size, resolution, load_radius, sampler)` builds a map on real elevation and takes its water level from `sampler.sea_level()`; `WorldMap::new(...)` uses the procedural fallback

Roads, signs, buildings and props are built as streamed chunk meshes from this layout (`src/world/objects.rs` and `src/world/object_stream.rs`). Roads follow the active terrain height (real elevation by default). Road beds are not flattened yet. Buildings, crates, barriers, lamp posts and sign panels/posts have static box colliders that stream with the chunks (`src/physics/chunk_stream.rs`). Roads have no separate colliders because the streamed terrain heightfield covers the ground.

Map chunks, roads, signs and heightmap sampling stay in absolute world coordinates. Physics, rendering, water and the player use a floating origin near the camera (`src/world/origin.rs`), so local coordinates stay small tens of kilometers from (0, 0) without moving the map layout.

## Real elevation source

`assets/elevation/los_angeles_region.json` points to `los_angeles_region.png` and sets `origin = [-7216, -6680]`, `size_m = [12288, 12288]` and `sea_level = 0.0`. The PNG is a 768 x 768 Terrarium heightmap stitched from z12 Mapzen Terrain Tiles `699-701 / 1635-1637` (AWS Open Data; USGS NED, SRTM and GMTED2010 sources). Real ocean depths come from NOAA NCEI's U.S. Coastal Relief Model - Southern California Version 2 (1 arc-second, Mean Sea Level), merged below sea level in the same raster. Heights span -211..584 m; the spawn point maps to 43.5 m dry ground and the coast/ocean begins about 2.5 km west with real shallow shelves and deep bay water. The loader also supports 16-bit grayscale (`gray16`) heightmaps with configured `min_height`/`max_height`.

At startup `App` loads the source before creating the renderer and the world map. If the file is missing or invalid it logs a warning and uses the procedural terrain fallback with water at 45 m. `tests/real_elevation.rs` checks the asset, real ocean depths and sea-level ocean water, bilinear sampling, Gray16 files, fallback behavior, road and building placement on the real terrain, and physics heightfield alignment.

## Chunk data format and files

The stable chunk format lives in `src/world/chunk_format.rs`. One chunk file stores the terrain heights, water data and all object records for one map chunk, so the Los Angeles data converter can write files in a fixed format without the game.

- Files are little endian with magic `FRCH`, version 1, chunk coordinate, chunk size, grid resolution, flags, a section table, body length and an FNV-1a checksum. The header and every section are documented at the top of `chunk_format.rs`.
- Sections: `TERR` (65 x 65 terrain heights plus min/max), `WATR` (water level, fraction, has-water flag), `ROAD` (clipped road ribbon records with texture path and V range), `BLDG` (building footprint, base height, height, yaw, wall color index, detail seed), `SIGN` (sign position, facing, size, texture), `PROP` (crate, barrier and lamp boxes) and `COLL` (static box colliders).
- `ChunkData::validate` rejects wrong lengths, non-finite values, bad summary fields and invalid records. `ChunkData::from_bytes` rejects bad magic, version, flags, lengths, checksum, duplicate sections and missing `TERR`/`WATR`; unknown section tags are skipped.
- `FileChunkProvider` stores chunk `(x, z)` as `<base_path>/chunk_{x}_{z}.frchunk` and implements `ChunkProvider` (`load_chunk`, `save_chunk`, `chunk_exists`).
- `WorldMap::with_chunk_provider(provider)` loads chunk files for coordinates that have a file in both `update` and the background workers of `update_async`. Missing, unreadable, corrupt or mismatched (size or resolution) files log a warning and fall back to generated chunks. File-backed chunks keep their own water level, heights, object records and colliders; stored records with no objects spawn no chunk objects. `WorldMap::height_at` and `is_water` use loaded chunk data when the chunk is loaded.
- Loaded chunk heights and water data drive rendering. Terrain tiles line up with map chunks and build their vertices from the loaded chunk heights; a tile rebuilds when its chunk loads, unloads or changes. Water renders one surface grid per loaded chunk with `has_water` at that chunk's `water_level`, plus outer ocean slabs around the loaded chunk bounds at the map fallback water level. `ChunkObjectStreamer` and `ChunkPhysics` snap to the same rendered terrain height.
- `App` enables a `FileChunkProvider` for `assets/chunks` when that folder exists. Without that folder the game generates chunks from the terrain heightmap as before.

Write the current region as chunk files (reference writer for the converter):

```bash
# Defaults: assets/chunks, radius 2, focus (26, 113)
cargo run --example export_chunks
# Or choose output folder, radius and focus
cargo run --example export_chunks -- assets/chunks 2 26 113
```

The writer uses the real elevation asset when it loads, otherwise the procedural fallback. Each file is about 17 KB plus its object records (the spawn chunk with roads and signs is about 32 KB). To see exported data in the game, edit a chunk file's heights, water level, water flag or records; the rendered terrain and water in that chunk use the file data when `assets/chunks` is loaded.

## Textures and preview

Run the generator from the project root (it previews the procedural fallback heightmap):

```bash
cargo run --example generate_map_assets
```

It writes deterministic PNGs:

- `assets/textures/roads/`: tileable asphalt albedo + normal, 4-lane highway surface, two-lane road surface, dirt track
- `assets/textures/signs/`: green guide signs (`FREEROAM 101`, `HARBOR BLVD EXIT 14`), exit tabs 12 and 14, speed limit 55, route shield 101, street-name signs for Hillcrest Ave and Market St
- `assets/maps/freeroam_region_preview.png`: 1324 x 1024 top-down map with terrain shading, water, roads by class, sign markers, north arrow and legend

`App` logs the layout summary and preloads every road and sign texture with `AssetManager` at startup.

## Next steps (test sandbox)

These steps use the test sandbox. They prepare the road and sign mesh work that the real Los Angeles map will need later.

1. Road ribbon meshes: done - built per chunk from the sampled centreline points with UVs along the road width.
2. Sign panel, post and gantry meshes: done - panel faces use the sign textures, with back panels and posts.
3. Place the meshes on the terrain in the renderer and add road/sign colliders to the physics world: done - streamed chunk objects and static box colliders for buildings, crates, barriers, lamp posts and signs stream with the chunks; the terrain heightfield covers road beds.
4. Flatten terrain under highway and street corridors, and blend the road edges into the ground: still open.
