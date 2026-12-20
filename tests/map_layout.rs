//! Checks for the hand-modelled region layout: roads, junctions, signs and heights.

use freeroam::graphics::terrain::HeightmapSampler;
use freeroam::world::map::WorldMap;
use freeroam::world::map_layout::{
    default_region_layout, HighwaySignKind, RegionLayout, RoadClass, REGION_HEIGHT_SCALE,
    REGION_TILE_SIZE, REGION_WATER_LEVEL, ROAD_SAMPLE_STEP,
};
use glam::{Vec2, Vec3};
use std::collections::{HashMap, HashSet, VecDeque};

fn sampler() -> HeightmapSampler {
    HeightmapSampler::new(REGION_TILE_SIZE, REGION_HEIGHT_SCALE)
}

#[test]
fn region_has_connected_roads_junctions_and_signs() {
    let layout = default_region_layout();

    assert_eq!(layout.roads.len(), 11, "expected 11 modelled roads");
    assert!(!layout.junctions.is_empty());
    assert_eq!(layout.junctions.len(), 23);
    assert!(!layout.signs.is_empty());
    assert_eq!(layout.signs.len(), 8);

    for class in RoadClass::ALL {
        assert!(layout.road_count_of_class(class) > 0, "missing road class {:?}", class);
    }
    assert_eq!(layout.highway().expect("a highway").name, "Vista Highway");
    assert_eq!(layout.highway().unwrap().route.as_deref(), Some("FR-101"));
    assert_eq!(layout.highway().unwrap().lanes, 4);
    assert!(layout.highway().unwrap().closed, "highway should be a loop");

    for kind in [
        HighwaySignKind::Guide,
        HighwaySignKind::Exit,
        HighwaySignKind::RouteShield,
        HighwaySignKind::SpeedLimit,
        HighwaySignKind::StreetName,
    ] {
        assert!(layout.sign_count_of_kind(kind) > 0, "missing sign kind {:?}", kind);
    }

    let exits: Vec<u8> = layout
        .junctions
        .iter()
        .filter_map(|junction| junction.exit_number)
        .collect();
    for exit in [12u8, 13, 14] {
        assert!(exits.contains(&exit), "missing highway exit {exit}");
    }

    // Every road must be reachable from the highway through shared junctions.
    let mut adjacency: HashMap<u32, Vec<u32>> = HashMap::new();
    for junction in &layout.junctions {
        for &a in &junction.road_ids {
            for &b in &junction.road_ids {
                if a != b {
                    adjacency.entry(a).or_default().push(b);
                }
            }
        }
    }
    let mut seen = HashSet::new();
    let mut queue = VecDeque::new();
    let start = layout.highway().unwrap().id;
    seen.insert(start);
    queue.push_back(start);
    while let Some(road) = queue.pop_front() {
        for &next in adjacency.get(&road).into_iter().flatten() {
            if seen.insert(next) {
                queue.push_back(next);
            }
        }
    }
    for road in &layout.roads {
        assert!(seen.contains(&road.id), "road {} is not connected to the network", road.name);
    }

    let summary = layout.summary();
    assert!(summary.contains("11 roads"), "summary: {summary}");
    assert!(summary.contains("23 junctions"), "summary: {summary}");
    assert!(summary.contains("8 signs"), "summary: {summary}");
}

#[test]
fn roads_have_finite_terrain_heights_and_continuous_spacing() {
    let sampler = sampler();
    let layout = RegionLayout::new(&sampler);

    for road in &layout.roads {
        assert!(road.points.len() >= 2, "{} has too few points", road.name);
        assert!(road.width > 0.0 && road.lanes > 0);
        assert!(road.length > 25.0, "{} is too short: {} m", road.name, road.length);
        assert_eq!(road.points.len(), road.cumulative_lengths.len());
        let closing = if road.closed {
            road.points[0].distance(*road.points.last().unwrap())
        } else {
            0.0
        };
        assert!((road.cumulative_lengths.last().unwrap() + closing - road.length).abs() < 0.01);

        for (i, point) in road.points.iter().enumerate() {
            assert!(point.is_finite(), "{} point {i} is not finite", road.name);
            let expected = sampler.sample(point.x, point.z);
            assert!(
                (point.y - expected).abs() < 1e-4,
                "{} point {i} height {} != terrain {expected}",
                road.name,
                point.y
            );
            assert!(
                point.y > REGION_WATER_LEVEL + 1.0,
                "{} point {i} is in water: y={}",
                road.name,
                point.y
            );
            if i > 0 {
                let previous = road.points[i - 1];
                let step = Vec2::new(point.x - previous.x, point.z - previous.z).length();
                assert!(
                    step > 0.5 && step <= ROAD_SAMPLE_STEP + 0.05,
                    "{} segment {i} has bad spacing {step:.3} m",
                    road.name
                );
            }
        }
        if road.closed {
            let first = road.points[0];
            let last = *road.points.last().unwrap();
            let closing = Vec2::new(first.x - last.x, first.z - last.z).length();
            assert!(
                closing <= ROAD_SAMPLE_STEP + 0.05,
                "{} closing segment has bad spacing {closing:.3} m",
                road.name
            );
            assert!(road.point_at(-5.0).is_finite());
        } else {
            let end = road.point_at(road.length + 100.0);
            assert!(end.distance(*road.points.last().unwrap()) < 1e-4);
        }
        assert!(road.point_at(road.length * 0.5).is_finite());
        assert!(road.distance_to(road.points[0].x, road.points[0].z) < 1e-4);
    }
}

#[test]
fn junctions_lie_on_their_roads_and_near_spawn_and_hill() {
    let sampler = sampler();
    let layout = RegionLayout::new(&sampler);

    for junction in &layout.junctions {
        assert!(junction.road_ids.len() >= 2, "{} has too few roads", junction.name);
        assert!(junction.position.is_finite());
        let expected = sampler.sample(junction.position.x, junction.position.z);
        assert!((junction.position.y - expected).abs() < 1e-4);
        for &road_id in &junction.road_ids {
            let road = layout.road(road_id).expect("junction road exists");
            let distance = road.distance_to(junction.position.x, junction.position.z);
            assert!(
                distance < 0.05,
                "junction '{}' is {distance:.3} m from road '{}'",
                junction.name,
                road.name
            );
        }
    }

    // The spawn and the test hill both have a road close by.
    let spawn = Vec2::new(26.0, 113.0);
    let hill = Vec2::new(20.0, 140.0);
    let (spawn_road, spawn_distance) = layout.nearest_road(spawn.x, spawn.y).expect("roads exist");
    let (hill_road, hill_distance) = layout.nearest_road(hill.x, hill.y).expect("roads exist");
    assert!(
        spawn_distance < 20.0,
        "spawn is {spawn_distance:.1} m from {}",
        spawn_road.name
    );
    assert!(
        hill_distance < 20.0,
        "test hill is {hill_distance:.1} m from {}",
        hill_road.name
    );
    assert!(layout.road_distance(0.0, 0.0).is_finite());
    assert!(layout.road_by_name("Hillcrest Avenue").is_some());
    assert!(layout.road_by_name("No Such Road").is_none());
}

#[test]
fn signs_are_above_water_near_roads_and_inside_bounds() {
    let sampler = sampler();
    let layout = RegionLayout::new(&sampler);
    let [min, max] = layout.bounds;
    assert!(min.x < max.x && min.y < max.y);
    let [preview_min, preview_max] = layout.preview_bounds();
    assert!(preview_min.x <= min.x && preview_min.y <= min.y);
    assert!(preview_max.x >= max.x && preview_max.y >= max.y);

    for sign in &layout.signs {
        assert!(sign.position.is_finite());
        assert!(sign.width_m > 0.0 && sign.height_m > 0.0);
        assert!(sign.facing_yaw.is_finite());
        assert!(!sign.lines.is_empty());
        let expected = sampler.sample(sign.position.x, sign.position.z);
        assert!(
            (sign.position.y - expected).abs() < 1e-4,
            "sign {} height {} != terrain {expected}",
            sign.id,
            sign.position.y
        );
        assert!(
            sign.position.y > REGION_WATER_LEVEL + 1.0,
            "sign {} is in water at y={}",
            sign.id,
            sign.position.y
        );
        let distance = layout.road_distance(sign.position.x, sign.position.z);
        assert!(distance < 25.0, "sign {} is {distance:.1} m from any road", sign.id);
        assert!(sign.texture.starts_with("textures/signs/"));
        assert!(sign.texture.ends_with(".png"));
        if let Some(road_id) = sign.road_id {
            assert!(layout.road(road_id).is_some(), "sign {} references a missing road", sign.id);
        }
        if let Some(junction_id) = sign.junction_id {
            assert!(layout.junction(junction_id).is_some(), "sign {} references a missing junction", sign.id);
        }
        assert!(
            sign.position.x >= min.x
                && sign.position.x <= max.x
                && sign.position.z >= min.y
                && sign.position.z <= max.y,
            "sign {} is outside the layout bounds",
            sign.id
        );
    }
}

#[test]
fn world_map_exposes_the_region_layout() {
    let mut map = WorldMap::new(
        REGION_TILE_SIZE,
        REGION_HEIGHT_SCALE,
        REGION_TILE_SIZE,
        65,
        2,
        REGION_WATER_LEVEL,
    );
    map.update(Vec3::new(26.0, 50.0, 113.0));
    let layout = map.layout();
    assert_eq!(layout.roads.len(), 11);
    assert!(layout.highway().is_some());
    assert!(!layout.signs.is_empty());
    let spawn_height = map.height_at(26.0, 113.0);
    assert!((spawn_height - 48.4).abs() < 1.0);
}
