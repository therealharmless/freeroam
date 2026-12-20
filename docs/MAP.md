# Region Map and Generated Assets

The first FreeRoam map model lives in `src/world/map_layout.rs`. It is a data model on top of the procedural terrain heightmap: roads, junctions and signs have world positions and heights sampled with the same `HeightmapSampler` as the terrain renderer (`tile_size = 256 m`, `height_scale = 250`).

## Region layout

`default_region_layout()` and `RegionLayout::new(&sampler)` build a dry plateau region around the player spawn `(26, 113)` and the test hill `(20, 140)`.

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

Roads currently sample the raw terrain height. Flattening road beds and building meshes/colliders are next steps; the layout itself is not rendered in the 3D scene yet.

## Textures and preview

Run the generator from the project root:

```bash
cargo run --example generate_map_assets
```

It writes deterministic PNGs:

- `assets/textures/roads/`: tileable asphalt albedo + normal, 4-lane highway surface, two-lane road surface, dirt track
- `assets/textures/signs/`: green guide signs (`FREEROAM 101`, `HARBOR BLVD EXIT 14`), exit tabs 12 and 14, speed limit 55, route shield 101, street-name signs for Hillcrest Ave and Market St
- `assets/maps/freeroam_region_preview.png`: 1324 x 1024 top-down map with terrain shading, water, roads by class, sign markers, north arrow and legend

`App` logs the layout summary and preloads every road and sign texture with `AssetManager` at startup.

## Next steps

1. Build road ribbon meshes from the sampled centreline points with UVs along the road width.
2. Build sign panel, post and gantry meshes using the sign width/height and texture paths.
3. Place the meshes on the terrain in the renderer and add road/sign colliders to the physics world.
4. Flatten terrain under highway and street corridors, and blend the road edges into the ground.
