//! File checks for the generated map assets (textures, signs and preview image).

use std::path::Path;

fn size(rel: &str) -> (u32, u32) {
    let path = Path::new("assets").join(rel);
    let img = image::open(&path).unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let rgba = img.to_rgba8();
    (rgba.width(), rgba.height())
}

#[test]
fn generated_road_textures_exist_with_expected_sizes() {
    for (file, expected) in [
        ("textures/roads/asphalt_albedo.png", (512, 512)),
        ("textures/roads/asphalt_normal.png", (512, 512)),
        ("textures/roads/highway_lanes_4lane.png", (512, 1024)),
        ("textures/roads/road_two_lane.png", (512, 1024)),
        ("textures/roads/dirt_track_albedo.png", (512, 512)),
    ] {
        assert_eq!(size(file), expected, "unexpected size for {file}");
    }
}

#[test]
fn generated_sign_textures_exist_with_expected_sizes() {
    for (file, expected) in [
        ("textures/signs/guide_freeroam_101.png", (1024, 512)),
        ("textures/signs/guide_harbor_exit14.png", (1024, 512)),
        ("textures/signs/exit_12.png", (512, 192)),
        ("textures/signs/exit_14.png", (512, 192)),
        ("textures/signs/speed_limit_55.png", (512, 640)),
        ("textures/signs/route_shield_101.png", (512, 512)),
        ("textures/signs/street_hillcrest_ave.png", (1024, 256)),
        ("textures/signs/street_market_st.png", (1024, 256)),
    ] {
        assert_eq!(size(file), expected, "unexpected size for {file}");
    }
    assert_eq!(size("maps/freeroam_region_preview.png"), (1324, 1024));
}

#[test]
fn layout_texture_paths_match_generated_files() {
    let layout = freeroam::world::map_layout::default_region_layout();
    for road in &layout.roads {
        assert!(Path::new("assets").join(road.surface_texture).exists(), "missing texture for {}", road.name);
    }
    for sign in &layout.signs {
        assert!(Path::new("assets").join(sign.texture).exists(), "missing texture for sign {}", sign.id);
    }
}
