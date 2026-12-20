//! Checks for render culling, terrain LOD meshes and chunk object LODs.

use freeroam::graphics::culling::{
    frustum_planes_from_view_proj, model_visibility, select_lod, Aabb, ModelCullReason,
    ModelVisibility, CHUNK_OBJECT_DRAW_DISTANCE, CHUNK_OBJECT_LOD_DISTANCE,
    DEFAULT_MODEL_DRAW_DISTANCE,
};
use freeroam::graphics::terrain::{terrain_lod_for_distance, terrain_lod_resolution};
use freeroam::world::map::WorldMap;
use freeroam::world::objects::{
    build_chunk_objects, build_chunk_objects_lod, ChunkMaterial, ChunkObjectLod, ChunkObjects,
};
use freeroam::world::streaming::ChunkCoord;
use glam::{Mat4, Vec3};

fn camera_planes() -> [[f32; 4]; 6] {
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
    let proj = Mat4::perspective_rh(60f32.to_radians(), 16.0 / 9.0, 0.1, 1000.0);
    frustum_planes_from_view_proj(proj * view)
}

#[test]
fn frustum_planes_keep_visible_box_and_reject_box_behind_camera() {
    let planes = camera_planes();
    let visible = Aabb::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
    assert!(visible.in_frustum(&planes));

    // The camera is at z = +10 and looks toward -Z, so z = +50 is behind it.
    let behind = Aabb::new(Vec3::new(-1.0, -1.0, 49.0), Vec3::new(1.0, 1.0, 51.0));
    assert!(!behind.in_frustum(&planes));

    // A box far outside the side of the view is rejected too.
    let side = Aabb::new(Vec3::new(500.0, -1.0, -1.0), Vec3::new(510.0, 1.0, 1.0));
    assert!(!side.in_frustum(&planes));
}

#[test]
fn aabb_distance_and_transform_work() {
    let unit = Aabb::new(Vec3::new(-1.0, -1.0, -2.0), Vec3::new(1.0, 1.0, 2.0));
    assert_eq!(unit.distance_to_point(Vec3::ZERO), 0.0);
    assert!((unit.distance_to_point(Vec3::new(4.0, 0.0, 0.0)) - 3.0).abs() < 1e-5);
    assert!((unit.distance_to_point(Vec3::new(0.0, 0.0, 7.0)) - 5.0).abs() < 1e-5);

    let moved = unit.translated(Vec3::new(10.0, 0.0, -4.0));
    assert_eq!(moved.min, Vec3::new(9.0, -1.0, -6.0));
    assert_eq!(moved.max, Vec3::new(11.0, 1.0, -2.0));
    let combined = unit.union(&moved);
    assert_eq!(combined.min, Vec3::new(-1.0, -1.0, -6.0));
    assert_eq!(combined.max, Vec3::new(11.0, 1.0, 2.0));

    let scaled = unit.transformed(&Mat4::from_scale(Vec3::new(2.0, 1.0, 0.5)));
    assert_eq!(scaled.min, Vec3::new(-2.0, -1.0, -1.0));
    assert_eq!(scaled.max, Vec3::new(2.0, 1.0, 1.0));
}

#[test]
fn lod_selection_uses_distance_thresholds() {
    let thresholds = [100.0, 200.0, 400.0, 800.0, 1600.0];
    assert_eq!(select_lod(0.0, &thresholds), 0);
    assert_eq!(select_lod(100.0, &thresholds), 0);
    assert_eq!(select_lod(100.1, &thresholds), 1);
    assert_eq!(select_lod(200.0, &thresholds), 1);
    assert_eq!(select_lod(200.1, &thresholds), 2);
    assert_eq!(select_lod(1600.1, &thresholds), 5);
    assert_eq!(select_lod(9999.0, &thresholds), 5);
    assert_eq!(select_lod(9999.0, &[]), 0);
}

#[test]
fn model_visibility_culls_by_frustum_and_distance_and_picks_lod() {
    let planes = camera_planes();
    let camera_pos = Vec3::new(0.0, 0.0, 10.0);
    let near = Aabb::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
    let thresholds = [100.0, 200.0];

    let visible = model_visibility(&near, &planes, camera_pos, DEFAULT_MODEL_DRAW_DISTANCE, &thresholds);
    assert_eq!(visible, ModelVisibility::Visible { lod: 0, distance: near.distance_to_point(camera_pos) });

    let culled_far = model_visibility(&near, &planes, camera_pos, 5.0, &thresholds);
    assert_eq!(culled_far, ModelVisibility::Culled(ModelCullReason::Distance));

    let behind = Aabb::new(Vec3::new(-1.0, -1.0, 49.0), Vec3::new(1.0, 1.0, 51.0));
    let culled_frustum = model_visibility(&behind, &planes, camera_pos, 1000.0, &thresholds);
    assert_eq!(culled_frustum, ModelVisibility::Culled(ModelCullReason::Frustum));

    // A box about 149 m in front of the camera in the same view direction selects LOD 1.
    let far = Aabb::new(Vec3::new(-1.0, -1.0, -141.0), Vec3::new(1.0, 1.0, -139.0));
    let far_visible = model_visibility(&far, &planes, camera_pos, 1000.0, &thresholds);
    assert!(matches!(far_visible, ModelVisibility::Visible { lod: 1, .. }));

    assert!(CHUNK_OBJECT_LOD_DISTANCE < CHUNK_OBJECT_DRAW_DISTANCE);
}

#[test]
fn terrain_lod_resolution_halves_the_grid_per_level() {
    let resolutions: Vec<u32> = (0..5).map(|lod| terrain_lod_resolution(65, lod)).collect();
    assert_eq!(resolutions, vec![65, 33, 17, 9, 5]);
    let triangles: Vec<u32> = resolutions.iter().map(|r| (r - 1) * (r - 1) * 2).collect();
    assert_eq!(triangles, vec![8192, 2048, 512, 128, 32]);
    assert_eq!(terrain_lod_resolution(65, 99), 2);
    // A lower base resolution still yields at least 2x2 vertices.
    assert_eq!(terrain_lod_resolution(17, 0), 17);
    assert_eq!(terrain_lod_resolution(17, 4), 2);
}

#[test]
fn terrain_lod_selection_respects_distance_and_max_lod() {
    let thresholds = [128.0, 256.0, 512.0, 1024.0, 2048.0];
    assert_eq!(terrain_lod_for_distance(0.0, &thresholds, 4), 0);
    assert_eq!(terrain_lod_for_distance(128.0, &thresholds, 4), 0);
    assert_eq!(terrain_lod_for_distance(129.0, &thresholds, 4), 1);
    assert_eq!(terrain_lod_for_distance(300.0, &thresholds, 4), 2);
    assert_eq!(terrain_lod_for_distance(2000.0, &thresholds, 4), 4);
    assert_eq!(terrain_lod_for_distance(9999.0, &thresholds, 4), 4);
    assert_eq!(terrain_lod_for_distance(300.0, &thresholds, 2), 2);
}

fn total_triangles(objects: &ChunkObjects) -> usize {
    objects.meshes.iter().map(|mesh| mesh.indices.len() / 3).sum()
}

#[test]
fn far_chunk_objects_drop_small_props_and_roofs() {
    let map = WorldMap::new(256.0, 250.0, 256.0, 65, 2, 45.0);
    let coord = ChunkCoord::new(0, 0);
    let height_at = |x: f32, z: f32| map.height_at(x, z);
    let full = build_chunk_objects(coord, map.chunk_size(), map.layout(), map.water_level(), height_at);
    let far = build_chunk_objects_lod(
        coord,
        map.chunk_size(),
        map.layout(),
        map.water_level(),
        height_at,
        ChunkObjectLod::Far,
    );

    assert!(full.meshes.len() > far.meshes.len(), "full meshes: {}, far meshes: {}", full.meshes.len(), far.meshes.len());
    assert!(total_triangles(&far) < total_triangles(&full));
    assert_eq!(far.counts.buildings, full.counts.buildings);
    assert_eq!(far.counts.road_segments, full.counts.road_segments);
    assert_eq!(far.counts.signs, 0);
    assert_eq!(far.counts.props, 0);
    assert!(far.colliders.is_empty(), "far terrain has no colliders");
    assert!(!full.colliders.is_empty());

    let has = |objects: &ChunkObjects, pred: &dyn Fn(ChunkMaterial) -> bool| {
        objects.meshes.iter().any(|mesh| pred(mesh.material))
    };
    assert!(has(&far, &|m| matches!(m, ChunkMaterial::Road(_))));
    assert!(has(&far, &|m| matches!(m, ChunkMaterial::BuildingWall(_))));
    assert!(!has(&far, &|m| matches!(
        m,
        ChunkMaterial::BuildingRoof
            | ChunkMaterial::SignFace(_)
            | ChunkMaterial::SignPost
            | ChunkMaterial::Crate
            | ChunkMaterial::Barrier
            | ChunkMaterial::LampPost
            | ChunkMaterial::LampGlow
    )));

    for mesh in &far.meshes {
        assert!(!mesh.vertices.is_empty(), "{} has no vertices", mesh.name);
        assert!(!mesh.indices.is_empty(), "{} has no indices", mesh.name);
        assert_eq!(mesh.indices.len() % 3, 0, "{} index count is not triangles", mesh.name);
    }
}
