//! Checks for streamed chunk object meshes (buildings, roads, props, signs).

use freeroam::graphics::terrain::HeightmapSampler;
use freeroam::world::map::WorldMap;
use freeroam::world::map_layout::{RegionLayout, Road, RoadClass};
use freeroam::world::objects::{build_chunk_objects, ChunkMaterial, ChunkMesh, ChunkObjects};
use freeroam::world::streaming::ChunkCoord;
use glam::{Vec2, Vec3};

fn new_map() -> WorldMap {
    WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0)
}

fn build(map: &WorldMap, coord: ChunkCoord) -> ChunkObjects {
    build_chunk_objects(coord, map.chunk_size(), map.layout(), map.water_level(), |x, z| {
        map.height_at(x, z)
    })
}

fn check_meshes(objects: &ChunkObjects) {
    for mesh in &objects.meshes {
        assert!(!mesh.vertices.is_empty(), "{} has no vertices", mesh.name);
        assert!(!mesh.indices.is_empty(), "{} has no indices", mesh.name);
        assert_eq!(mesh.indices.len() % 3, 0, "{} index count is not triangles", mesh.name);
        for &index in &mesh.indices {
            assert!((index as usize) < mesh.vertices.len(), "{} index out of range", mesh.name);
        }
        for vertex in &mesh.vertices {
            assert!(vertex.position.iter().all(|v| v.is_finite()), "{} has non-finite position", mesh.name);
            assert!(vertex.normal.iter().all(|v| v.is_finite()), "{} has non-finite normal", mesh.name);
            let normal = Vec3::from(vertex.normal);
            assert!((normal.length() - 1.0).abs() < 0.01, "{} normal is not unit length", mesh.name);
        }
    }
}

#[test]
fn region_chunk_builds_roads_signs_buildings_and_props() {
    let map = new_map();
    let objects = build(&map, ChunkCoord::new(0, 0));
    check_meshes(&objects);
    assert_eq!(objects.counts.signs, 8, "all layout signs lie in chunk (0, 0)");
    assert!(objects.counts.road_segments > 50, "road segments: {}", objects.counts.road_segments);
    assert!(objects.counts.buildings >= 1, "buildings: {}", objects.counts.buildings);
    assert!(objects.counts.props >= 1, "props: {}", objects.counts.props);

    let has = |pred: &dyn Fn(ChunkMaterial) -> bool| objects.meshes.iter().any(|m| pred(m.material));
    assert!(has(&|m| matches!(m, ChunkMaterial::Road(_))));
    assert!(has(&|m| matches!(m, ChunkMaterial::SignFace(_))));
    assert!(has(&|m| matches!(m, ChunkMaterial::BuildingWall(_))));
    assert!(has(&|m| matches!(m, ChunkMaterial::BuildingRoof)));
    assert!(has(&|m| matches!(m, ChunkMaterial::SignPost)));
    assert!(has(&|m| matches!(
        m,
        ChunkMaterial::Crate | ChunkMaterial::Barrier | ChunkMaterial::LampPost | ChunkMaterial::LampGlow
    )));

    // Every road texture and sign texture used by the layout is present in the chunk meshes
    for road in &map.layout().roads {
        assert!(
            has(&|m| m == ChunkMaterial::Road(road.surface_texture)),
            "missing road material {}",
            road.surface_texture
        );
    }
    for sign in &map.layout().signs {
        assert!(
            has(&|m| m == ChunkMaterial::SignFace(sign.texture)),
            "missing sign material {}",
            sign.texture
        );
    }
}

fn border_layout() -> RegionLayout {
    let sampler = HeightmapSampler::new(256.0, 250.0);
    let p0 = Vec3::new(240.0, sampler.sample(240.0, 100.0), 100.0);
    let p1 = Vec3::new(272.0, sampler.sample(272.0, 100.0), 100.0);
    let length = p0.distance(p1);
    let road = Road {
        id: 1,
        name: "Border Road".to_string(),
        route: None,
        class: RoadClass::Local,
        width: 8.0,
        lanes: 2,
        speed_limit_kmh: 30,
        closed: false,
        surface_texture: "textures/roads/road_two_lane.png",
        points: vec![p0, p1],
        cumulative_lengths: vec![0.0, length],
        length,
    };
    RegionLayout {
        roads: vec![road],
        junctions: Vec::new(),
        signs: Vec::new(),
        bounds: [Vec2::new(240.0, 100.0), Vec2::new(272.0, 100.0)],
    }
}

#[test]
fn road_ribbon_is_clipped_at_chunk_borders() {
    let map = new_map();
    let layout = border_layout();
    let build_with = |coord| {
        build_chunk_objects(coord, 256.0, &layout, 45.0, |x, z| map.height_at(x, z))
    };
    let left = build_with(ChunkCoord::new(0, 0));
    let right = build_with(ChunkCoord::new(1, 0));
    let other = build_with(ChunkCoord::new(0, 1));
    check_meshes(&left);
    check_meshes(&right);

    assert_eq!(left.counts.road_segments, 1);
    assert_eq!(right.counts.road_segments, 1);
    assert_eq!(other.counts.road_segments, 0);

    fn road_mesh(objects: &ChunkObjects) -> &ChunkMesh {
        objects
            .meshes
            .iter()
            .find(|m| matches!(m.material, ChunkMaterial::Road(_)))
            .expect("road mesh")
    }
    let left_mesh = road_mesh(&left);
    let right_mesh = road_mesh(&right);
    let left_max_x = left_mesh.vertices.iter().map(|v| v.position[0]).fold(f32::MIN, f32::max);
    let right_min_x = right_mesh.vertices.iter().map(|v| v.position[0]).fold(f32::MAX, f32::min);
    assert!((left_max_x - 256.0).abs() < 0.01, "left road ends at {left_max_x}");
    assert!((right_min_x - 256.0).abs() < 0.01, "right road starts at {right_min_x}");
    assert!(left_mesh.vertices.iter().all(|v| v.position[0] <= 256.001));
    assert!(right_mesh.vertices.iter().all(|v| v.position[0] >= 255.999));

    // Road vertices sit just above the terrain height map
    for vertex in &left_mesh.vertices {
        let [x, y, z] = vertex.position;
        let expected = map.height_at(x, z) + freeroam::world::objects::ROAD_SURFACE_OFFSET;
        assert!((y - expected).abs() < 0.001, "road height {y} vs {expected}");
    }
}

#[test]
fn chunk_objects_are_deterministic_and_cover_loaded_chunks() {
    let map = new_map();
    let a = build(&map, ChunkCoord::new(0, 0));
    let b = build(&map, ChunkCoord::new(0, 0));
    assert_eq!(a.counts, b.counts);
    assert_eq!(a.meshes.len(), b.meshes.len());
    for (ma, mb) in a.meshes.iter().zip(b.meshes.iter()) {
        assert_eq!(ma.material, mb.material);
        assert_eq!(ma.vertices.len(), mb.vertices.len());
        assert_eq!(ma.indices, mb.indices);
        for (va, vb) in ma.vertices.iter().zip(mb.vertices.iter()) {
            assert_eq!(va.position, vb.position);
        }
    }

    // The 5 x 5 chunks around spawn include the road layout and two dry chunks;
    // each layout sign is built in exactly one chunk.
    let mut total_signs = 0;
    let mut chunks_with_objects = 0;
    for cz in -2..=2 {
        for cx in -2..=2 {
            let objects = build(&map, ChunkCoord::new(cx, cz));
            check_meshes(&objects);
            total_signs += objects.counts.signs;
            if !objects.is_empty() {
                chunks_with_objects += 1;
            }
        }
    }
    assert_eq!(total_signs, 8, "each sign must be built in exactly one chunk");
    assert!(chunks_with_objects >= 1, "no chunks have objects around spawn");
    assert!(chunks_with_objects < 25, "water chunks must not spawn objects");

    // On flat dry land away from the road layout, every chunk gets buildings and props.
    for cz in 4..=6 {
        for cx in 4..=6 {
            let objects = build_chunk_objects(
                ChunkCoord::new(cx, cz),
                256.0,
                map.layout(),
                45.0,
                |_, _| 60.0,
            );
            check_meshes(&objects);
            assert!(objects.counts.buildings >= 1, "chunk ({cx}, {cz}) has no buildings");
            assert!(objects.counts.props >= 1, "chunk ({cx}, {cz}) has no props");
            assert_eq!(objects.counts.road_segments, 0);
            assert_eq!(objects.counts.signs, 0);
        }
    }
}

#[test]
fn map_unload_reports_chunks_that_have_object_meshes() {
    let mut map = new_map();
    map.update(Vec3::new(26.0, 50.0, 113.0));
    let center = ChunkCoord::new(0, 0);
    let objects = build(&map, center);
    assert!(!objects.is_empty(), "the center chunk must have object meshes");

    let far = map.update(Vec3::new(3000.0, 50.0, -2000.0));
    assert!(
        far.unloaded.contains(&center),
        "moving far must unload the chunk with object meshes"
    );
    assert!(map.chunk(center).is_none());
}
