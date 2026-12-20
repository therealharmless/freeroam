//! Deterministic generator for the first map asset set.
//!
//! Run with:
//!   cargo run --example generate_map_assets
//!
//! Writes road textures, highway sign textures and a top-down region preview
//! into `assets/`. The generator uses only the existing `image`, `glam` and
//! `freeroam` dependencies so the output can be rebuilt at any time.

use anyhow::Result;
use freeroam::graphics::terrain::HeightmapSampler;
use freeroam::world::map_layout::{
    RegionLayout, Road, RoadClass, REGION_HEIGHT_SCALE, REGION_TILE_SIZE, REGION_WATER_LEVEL,
};
use glam::Vec2;
use image::imageops::FilterType;
use image::{Rgba, RgbaImage};
use std::fs;
use std::path::Path;

type Color = [u8; 4];

const WHITE: Color = [245, 245, 240, 255];
const BLACK: Color = [18, 18, 18, 255];
const SIGN_GREEN: Color = [15, 107, 60, 255];
const SIGN_GREEN_DARK: Color = [10, 84, 48, 255];
const SIGN_YELLOW: Color = [244, 194, 12, 255];

fn main() -> Result<()> {
    let road_dir = Path::new("assets/textures/roads");
    let sign_dir = Path::new("assets/textures/signs");
    let map_dir = Path::new("assets/maps");
    fs::create_dir_all(road_dir)?;
    fs::create_dir_all(sign_dir)?;
    fs::create_dir_all(map_dir)?;

    // --- Road surface textures -------------------------------------------------
    let asphalt = generate_asphalt_albedo(512, 101);
    save(&asphalt, &road_dir.join("asphalt_albedo.png"))?;
    let asphalt_normal = generate_asphalt_normal(512, 101, 5.0);
    save(&asphalt_normal, &road_dir.join("asphalt_normal.png"))?;

    let highway = generate_highway_lanes(512, 1024, &asphalt);
    save(&highway, &road_dir.join("highway_lanes_4lane.png"))?;
    let two_lane = generate_two_lane_road(512, 1024, &asphalt);
    save(&two_lane, &road_dir.join("road_two_lane.png"))?;
    let dirt = generate_dirt_track(512);
    save(&dirt, &road_dir.join("dirt_track_albedo.png"))?;

    // --- Highway and street signs ----------------------------------------------
    let guide_101 = render_guide_sign(&["FREEROAM 101", "CITY CENTER", "NORTH EXIT"]);
    save(&guide_101, &sign_dir.join("guide_freeroam_101.png"))?;

    let guide_harbor = render_guide_sign(&["HARBOR BLVD", "PORT", "EXIT 14"]);
    save(&guide_harbor, &sign_dir.join("guide_harbor_exit14.png"))?;

    let exit_12 = render_exit_tab("EXIT 12");
    save(&exit_12, &sign_dir.join("exit_12.png"))?;

    let exit_14 = render_exit_tab("EXIT 14");
    save(&exit_14, &sign_dir.join("exit_14.png"))?;

    let speed_55 = render_speed_limit("SPEED", "LIMIT", "55");
    save(&speed_55, &sign_dir.join("speed_limit_55.png"))?;

    let shield_101 = render_route_shield("101");
    save(&shield_101, &sign_dir.join("route_shield_101.png"))?;

    let street_hillcrest = render_street_sign("HILLCREST AVE");
    save(&street_hillcrest, &sign_dir.join("street_hillcrest_ave.png"))?;

    let street_market = render_street_sign("MARKET ST");
    save(&street_market, &sign_dir.join("street_market_st.png"))?;

    // --- Region preview map -----------------------------------------------------
    let sampler = HeightmapSampler::new(REGION_TILE_SIZE, REGION_HEIGHT_SCALE);
    let layout = RegionLayout::new(&sampler);
    let preview = render_preview(&sampler, &layout, 1024);
    save(&preview, &map_dir.join("freeroam_region_preview.png"))?;

    println!("Generated map assets:");
    println!("  assets/textures/roads/asphalt_albedo.png (512x512)");
    println!("  assets/textures/roads/asphalt_normal.png (512x512)");
    println!("  assets/textures/roads/highway_lanes_4lane.png (512x1024)");
    println!("  assets/textures/roads/road_two_lane.png (512x1024)");
    println!("  assets/textures/roads/dirt_track_albedo.png (512x512)");
    println!("  assets/textures/signs/guide_freeroam_101.png (1024x512)");
    println!("  assets/textures/signs/guide_harbor_exit14.png (1024x512)");
    println!("  assets/textures/signs/exit_12.png (512x192)");
    println!("  assets/textures/signs/exit_14.png (512x192)");
    println!("  assets/textures/signs/speed_limit_55.png (512x640)");
    println!("  assets/textures/signs/route_shield_101.png (512x512)");
    println!("  assets/textures/signs/street_hillcrest_ave.png (1024x256)");
    println!("  assets/textures/signs/street_market_st.png (1024x256)");
    println!("  assets/maps/freeroam_region_preview.png (1324x1024)");
    println!("Region layout: {}", layout.summary());
    Ok(())
}

fn save(img: &RgbaImage, path: &Path) -> Result<()> {
    img.save(path)?;
    Ok(())
}

// ============================================================================
// Image pixel helpers
// ============================================================================

#[inline]
fn set_px(img: &mut RgbaImage, x: i32, y: i32, color: Color) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 {
        return;
    }
    img.put_pixel(x as u32, y as u32, Rgba(color));
}

#[inline]
fn get_px(img: &RgbaImage, x: i32, y: i32) -> Color {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 {
        return [0, 0, 0, 0];
    }
    img.get_pixel(x as u32, y as u32).0
}

fn blend_px(img: &mut RgbaImage, x: i32, y: i32, color: Color, alpha: f32) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let dst = get_px(img, x, y);
    let out = [
        (color[0] as f32 * a + dst[0] as f32 * (1.0 - a)) as u8,
        (color[1] as f32 * a + dst[1] as f32 * (1.0 - a)) as u8,
        (color[2] as f32 * a + dst[2] as f32 * (1.0 - a)) as u8,
        dst[3],
    ];
    set_px(img, x, y, out);
}

fn fill_rect(img: &mut RgbaImage, x: i32, y: i32, w: i32, h: i32, color: Color) {
    let y0 = y.max(0);
    let y1 = (y + h).min(img.height() as i32);
    let x0 = x.max(0);
    let x1 = (x + w).min(img.width() as i32);
    for py in y0..y1 {
        for px in x0..x1 {
            set_px(img, px, py, color);
        }
    }
}

fn fill_rounded_rect(
    img: &mut RgbaImage,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: f32,
    color: Color,
) {
    let cx = x as f32 + w as f32 * 0.5;
    let cy = y as f32 + h as f32 * 0.5;
    let half_w = w as f32 * 0.5;
    let half_h = h as f32 * 0.5;
    let r = radius.min(half_w).min(half_h).max(0.0);
    for py in y.max(0)..(y + h).min(img.height() as i32) {
        for px in x.max(0)..(x + w).min(img.width() as i32) {
            let qx = (px as f32 + 0.5 - cx).abs() - (half_w - r);
            let qy = (py as f32 + 0.5 - cy).abs() - (half_h - r);
            let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
            let inside = qx.max(qy).min(0.0) + outside - r;
            if inside <= 0.0 {
                set_px(img, px, py, color);
            }
        }
    }
}

fn fill_disc(img: &mut RgbaImage, cx: f32, cy: f32, radius: f32, color: Color) {
    let x0 = (cx - radius - 1.0).floor() as i32;
    let x1 = (cx + radius + 1.0).ceil() as i32;
    let y0 = (cy - radius - 1.0).floor() as i32;
    let y1 = (cy + radius + 1.0).ceil() as i32;
    for py in y0..=y1 {
        for px in x0..=x1 {
            let dx = px as f32 + 0.5 - cx;
            let dy = py as f32 + 0.5 - cy;
            if dx * dx + dy * dy <= radius * radius {
                set_px(img, px, py, color);
            }
        }
    }
}

fn fill_polygon(img: &mut RgbaImage, points: &[(f32, f32)], color: Color) {
    let min_x = points.iter().map(|p| p.0).fold(f32::MAX, f32::min).floor() as i32;
    let max_x = points.iter().map(|p| p.0).fold(f32::MIN, f32::max).ceil() as i32;
    let min_y = points.iter().map(|p| p.1).fold(f32::MAX, f32::min).floor() as i32;
    let max_y = points.iter().map(|p| p.1).fold(f32::MIN, f32::max).ceil() as i32;
    for py in min_y.max(0)..=max_y.min(img.height() as i32 - 1) {
        for px in min_x.max(0)..=max_x.min(img.width() as i32 - 1) {
            if point_in_polygon(px as f32 + 0.5, py as f32 + 0.5, points) {
                set_px(img, px, py, color);
            }
        }
    }
}

fn point_in_polygon(x: f32, y: f32, points: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let mut j = points.len() - 1;
    for i in 0..points.len() {
        let (xi, yi) = points[i];
        let (xj, yj) = points[j];
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

// ============================================================================
// Pixel font (5 x 7) for crisp sign lettering
// ============================================================================

fn glyph(c: char) -> Option<[&'static str; 7]> {
    Some(match c {
        'A' => [" ### ", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
        'B' => ["#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "],
        'C' => [" ### ", "#   #", "#    ", "#    ", "#    ", "#   #", " ### "],
        'D' => ["#### ", "#   #", "#   #", "#   #", "#   #", "#   #", "#### "],
        'E' => ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"],
        'F' => ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    "],
        'G' => [" ### ", "#   #", "#    ", "# ###", "#   #", "#   #", " ####"],
        'H' => ["#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
        'I' => [" ### ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
        'J' => ["  ###", "   # ", "   # ", "   # ", "   # ", "#  # ", " ##  "],
        'K' => ["#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #"],
        'L' => ["#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####"],
        'M' => ["#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #"],
        'N' => ["#   #", "##  #", "# # #", "#  ##", "#   #", "#   #", "#   #"],
        'O' => [" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
        'P' => ["#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "],
        'Q' => [" ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #"],
        'R' => ["#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #"],
        'S' => [" ####", "#    ", "#    ", " ### ", "    #", "    #", "#### "],
        'T' => ["#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "],
        'U' => ["#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
        'V' => ["#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  "],
        'W' => ["#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #"],
        'X' => ["#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #"],
        'Y' => ["#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "],
        'Z' => ["#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"],
        '0' => [" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "],
        '1' => ["  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
        '2' => [" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"],
        '3' => ["#####", "   # ", "  #  ", "   # ", "    #", "#   #", " ### "],
        '4' => ["   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "],
        '5' => ["#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "],
        '6' => [" ### ", "#    ", "#    ", "#### ", "#   #", "#   #", " ### "],
        '7' => ["#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "],
        '8' => [" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "],
        '9' => [" ### ", "#   #", "#   #", " ####", "    #", "    #", " ### "],
        '-' => ["     ", "     ", "     ", "#####", "     ", "     ", "     "],
        '/' => ["    #", "   # ", "   # ", "  #  ", " #   ", " #   ", "#    "],
        '&' => [" ##  ", "#  # ", "# #  ", " #   ", "# # #", "#  # ", " ## #"],
        '(' => ["  ## ", " #   ", "#    ", "#    ", "#    ", " #   ", "  ## "],
        ')' => [" ##  ", "   # ", "    #", "    #", "    #", "   # ", " ##  "],
        ',' => ["     ", "     ", "     ", "     ", "     ", "  ## ", "  #  "],
        _ => return None,
    })
}

fn text_width(text: &str, scale: i32) -> i32 {
    let chars = text.chars().count() as i32;
    if chars == 0 {
        0
    } else {
        (chars * 6 - 1) * scale
    }
}

fn draw_text(img: &mut RgbaImage, text: &str, x: i32, y: i32, scale: i32, color: Color) {
    let mut cursor = x;
    for ch in text.chars() {
        if let Some(rows) = glyph(ch) {
            for (row, line) in rows.iter().enumerate() {
                for (col, bit) in line.chars().enumerate() {
                    if bit == '#' {
                        fill_rect(
                            img,
                            cursor + col as i32 * scale,
                            y + row as i32 * scale,
                            scale,
                            scale,
                            color,
                        );
                    }
                }
            }
        }
        cursor += 6 * scale;
    }
}

fn draw_text_centered(
    img: &mut RgbaImage,
    text: &str,
    x0: i32,
    x1: i32,
    y: i32,
    scale: i32,
    color: Color,
) {
    let width = text_width(text, scale);
    let x = x0 + (x1 - x0 - width) / 2;
    draw_text(img, text, x, y, scale, color);
}

// ============================================================================
// Road textures
// ============================================================================

#[inline]
fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iy as u32).wrapping_mul(0x85EB_CA6B)
        ^ seed.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    h as f32 / u32::MAX as f32
}

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn value_noise_periodic(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = smooth(x - x0 as f32);
    let fy = smooth(y - y0 as f32);
    let wrap = |n: i32| n.rem_euclid(period as i32);
    let a = hash2(wrap(x0), wrap(y0), seed);
    let b = hash2(wrap(x0 + 1), wrap(y0), seed);
    let c = hash2(wrap(x0), wrap(y0 + 1), seed);
    let d = hash2(wrap(x0 + 1), wrap(y0 + 1), seed);
    let top = a + (b - a) * fx;
    let bottom = c + (d - c) * fx;
    top + (bottom - top) * fy
}

fn fbm_periodic(u: f32, v: f32, base_period: u32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amplitude = 1.0;
    let mut weight = 0.0;
    let mut period = base_period;
    for i in 0..octaves {
        sum += value_noise_periodic(u, v, period, seed.wrapping_add(i * 977 + 13)) * amplitude;
        weight += amplitude;
        amplitude *= 0.5;
        period *= 2;
    }
    sum / weight
}

/// Height field in 0..1 used for both the asphalt colour and its normal map.
fn asphalt_height(u: f32, v: f32, seed: u32) -> f32 {
    let broad = fbm_periodic(u, v, 4, 4, seed);
    let medium = fbm_periodic(u, v, 24, 3, seed + 101);
    let fine = fbm_periodic(u, v, 96, 2, seed + 211);
    (broad * 0.45 + medium * 0.35 + fine * 0.20).clamp(0.0, 1.0)
}

fn asphalt_color(u: f32, v: f32, seed: u32, x: u32, y: u32, size: u32) -> [u8; 3] {
    let height = asphalt_height(u, v, seed);
    let mut value = 43.0 + height * 26.0;
    // Fine aggregate grains; wrapped coordinates keep the tile seamless.
    let grain = hash2(
        (x % size) as i32,
        (y % size) as i32,
        seed.wrapping_add(7919),
    );
    if grain > 0.988 {
        value += 22.0;
    } else if grain < 0.018 {
        value -= 12.0;
    }
    let warm = (height - 0.5) * 4.0;
    [
        (value + warm).clamp(0.0, 255.0) as u8,
        value.clamp(0.0, 255.0) as u8,
        (value - warm * 0.8).clamp(0.0, 255.0) as u8,
    ]
}

fn generate_asphalt_albedo(size: u32, seed: u32) -> RgbaImage {
    let mut img = RgbaImage::new(size, size);
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;
            let [r, g, b] = asphalt_color(u, v, seed, x, y, size);
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    img
}

fn generate_asphalt_normal(size: u32, seed: u32, strength: f32) -> RgbaImage {
    let sz = size as usize;
    let mut heights = vec![0.0f32; sz * sz];
    for y in 0..sz {
        for x in 0..sz {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;
            // A little grain in the height field gives the normal map fine pores.
            let grain = hash2(x as i32, y as i32, seed.wrapping_add(7919));
            let grain_height = if grain > 0.988 {
                0.18
            } else if grain < 0.018 {
                -0.12
            } else {
                0.0
            };
            heights[y * sz + x] = asphalt_height(u, v, seed) + grain_height;
        }
    }
    let mut img = RgbaImage::new(size, size);
    for y in 0..sz {
        for x in 0..sz {
            let left = heights[y * sz + (x + sz - 1) % sz];
            let right = heights[y * sz + (x + 1) % sz];
            let up = heights[((y + sz - 1) % sz) * sz + x];
            let down = heights[((y + 1) % sz) * sz + x];
            let dx = (right - left) * strength;
            let dy = (down - up) * strength;
            let normal = glam::Vec3::new(-dx, -dy, 1.0).normalize();
            let r = ((normal.x * 0.5 + 0.5) * 255.0) as u8;
            let g = ((normal.y * 0.5 + 0.5) * 255.0) as u8;
            let b = ((normal.z * 0.5 + 0.5) * 255.0) as u8;
            img.put_pixel(x as u32, y as u32, Rgba([r, g, b, 255]));
        }
    }
    img
}

fn paint_mark(img: &mut RgbaImage, x: u32, y: u32, color: [u8; 3], opacity: f32) {
    let base = img.get_pixel(x, y).0;
    let a = opacity.clamp(0.0, 1.0);
    let out = [
        (base[0] as f32 * (1.0 - a) + color[0] as f32 * a) as u8,
        (base[1] as f32 * (1.0 - a) + color[1] as f32 * a) as u8,
        (base[2] as f32 * (1.0 - a) + color[2] as f32 * a) as u8,
        255,
    ];
    img.put_pixel(x, y, Rgba(out));
}

fn generate_highway_lanes(width: u32, height: u32, base_tile: &RgbaImage) -> RgbaImage {
    let mut img = RgbaImage::new(width, height);
    let tile_size = base_tile.width();
    for y in 0..height {
        for x in 0..width {
            let p = base_tile.get_pixel(x % tile_size, y % tile_size).0;
            img.put_pixel(x, y, Rgba([p[0], p[1], p[2], 255]));
        }
    }

    let white = [236, 236, 228];
    let yellow = [232, 180, 32];
    let scale = width as f32 / 512.0;
    let px = |v: f32| (v * scale) as u32;
    let edge_inner = px(46.0);
    let edge_outer = px(36.0);
    let yellow_inner = px(253.0);
    let yellow_mid_outer = px(243.0);
    let yellow_right_inner = px(260.0);
    let yellow_right_outer = px(270.0);
    let lane_left = px(145.0);
    let lane_left_end = px(155.0);
    let lane_right = px(357.0);
    let lane_right_end = px(367.0);

    for y in 0..height {
        // White solid edge lines.
        for x in edge_outer..edge_inner {
            paint_mark(&mut img, x, y, white, 0.92);
            paint_mark(&mut img, width - 1 - x, y, white, 0.92);
        }
        // Double yellow centre line.
        for x in yellow_mid_outer..yellow_inner {
            paint_mark(&mut img, x, y, yellow, 0.94);
        }
        for x in yellow_right_inner..yellow_right_outer {
            paint_mark(&mut img, x, y, yellow, 0.94);
        }
        // White dashed lane dividers: 72 px dash, 56 px gap, 8 repeats per tile.
        if y % 128 < 72 {
            for x in lane_left..lane_left_end {
                paint_mark(&mut img, x, y, white, 0.90);
            }
            for x in lane_right..lane_right_end {
                paint_mark(&mut img, x, y, white, 0.90);
            }
        }
    }
    img
}

fn generate_two_lane_road(width: u32, height: u32, base_tile: &RgbaImage) -> RgbaImage {
    let mut img = RgbaImage::new(width, height);
    let tile_size = base_tile.width();
    for y in 0..height {
        for x in 0..width {
            let p = base_tile.get_pixel(x % tile_size, y % tile_size).0;
            img.put_pixel(x, y, Rgba([p[0], p[1], p[2], 255]));
        }
    }

    let white = [236, 236, 228];
    let yellow = [232, 180, 32];
    let scale = width as f32 / 512.0;
    let px = |v: f32| (v * scale) as u32;
    let edge_outer = px(36.0);
    let edge_inner = px(46.0);
    let centre_outer = px(250.0);
    let centre_inner = px(262.0);
    for y in 0..height {
        for x in edge_outer..edge_inner {
            paint_mark(&mut img, x, y, white, 0.92);
            paint_mark(&mut img, width - 1 - x, y, white, 0.92);
        }
        for x in centre_outer..centre_inner {
            paint_mark(&mut img, x, y, yellow, 0.94);
        }
    }
    img
}

fn generate_dirt_track(size: u32) -> RgbaImage {
    let mut img = RgbaImage::new(size, size);
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;
            let broad = fbm_periodic(u, v, 4, 4, 503);
            let fine = fbm_periodic(u, v, 32, 3, 601);
            let grain = hash2(x as i32, y as i32, 733);
            let n = broad * 0.55 + fine * 0.35 + grain * 0.10;
            // Two soft tire ruts running along V.
            let rut = |centre: f32| {
                let d = (u - centre) / 0.045;
                (-d * d).exp()
            };
            let ruts = (rut(0.30) + rut(0.70)).clamp(0.0, 1.0);
            let value = 1.0 - ruts * 0.24;
            let r = ((118.0 + n * 34.0) * value) as u8;
            let g = ((84.0 + n * 30.0) * value) as u8;
            let b = ((52.0 + n * 24.0) * value) as u8;
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    img
}

// ============================================================================
// Highway and street signs
// ============================================================================

fn render_guide_sign(lines: &[&str]) -> RgbaImage {
    const OUT_W: u32 = 1024;
    const OUT_H: u32 = 512;
    let (w, h) = (OUT_W as i32 * 2, OUT_H as i32 * 2);
    let mut canvas = RgbaImage::from_pixel(w as u32, h as u32, Rgba([245, 245, 240, 0]));

    fill_rounded_rect(&mut canvas, 24, 24, w - 48, h - 48, 48.0, WHITE);
    fill_rounded_rect(&mut canvas, 48, 48, w - 96, h - 96, 30.0, SIGN_GREEN);

    let count = lines.len() as i32;
    let scale = 16;
    let line_h = 7 * scale;
    let gap = 44;
    let total = count * line_h + (count - 1).max(0) * gap;
    let mut y = (h - total) / 2;
    for line in lines {
        draw_text_centered(&mut canvas, line, 48, w - 48, y, scale, WHITE);
        y += line_h + gap;
    }

    image::imageops::resize(&canvas, OUT_W, OUT_H, FilterType::Lanczos3)
}

fn render_exit_tab(text: &str) -> RgbaImage {
    const OUT_W: u32 = 512;
    const OUT_H: u32 = 192;
    let (w, h) = (OUT_W as i32 * 2, OUT_H as i32 * 2);
    let mut canvas = RgbaImage::from_pixel(w as u32, h as u32, Rgba([244, 194, 12, 0]));

    fill_rounded_rect(&mut canvas, 16, 16, w - 32, h - 32, 36.0, BLACK);
    fill_rounded_rect(&mut canvas, 36, 36, w - 72, h - 72, 22.0, SIGN_YELLOW);

    let scale = 14;
    let text_h = 7 * scale;
    draw_text_centered(&mut canvas, text, 36, w - 36, (h - text_h) / 2, scale, BLACK);

    image::imageops::resize(&canvas, OUT_W, OUT_H, FilterType::Lanczos3)
}

fn render_speed_limit(top: &str, middle: &str, number: &str) -> RgbaImage {
    const OUT_W: u32 = 512;
    const OUT_H: u32 = 640;
    let (w, h) = (OUT_W as i32 * 2, OUT_H as i32 * 2);
    let mut canvas = RgbaImage::from_pixel(w as u32, h as u32, Rgba([245, 245, 240, 0]));

    fill_rounded_rect(&mut canvas, 16, 16, w - 32, h - 32, 30.0, BLACK);
    fill_rounded_rect(&mut canvas, 36, 36, w - 72, h - 72, 14.0, WHITE);

    let top_scale = 22;
    let top_h = 7 * top_scale;
    let gap = 30;
    let num_scale = 52;
    let num_h = 7 * num_scale;
    let total = top_h * 2 + gap + 54 + num_h;
    let mut y = (h - total) / 2;
    draw_text_centered(&mut canvas, top, 60, w - 60, y, top_scale, BLACK);
    y += top_h + gap;
    draw_text_centered(&mut canvas, middle, 60, w - 60, y, top_scale, BLACK);
    y += top_h + 54;
    draw_text_centered(&mut canvas, number, 60, w - 60, y, num_scale, BLACK);

    image::imageops::resize(&canvas, OUT_W, OUT_H, FilterType::Lanczos3)
}

fn render_route_shield(number: &str) -> RgbaImage {
    const OUT: u32 = 512;
    let size = (OUT * 2) as i32;
    let mut canvas = RgbaImage::from_pixel(size as u32, size as u32, Rgba([18, 18, 18, 0]));
    let s = size as f32;

    let shield = |factor: f32| -> Vec<(f32, f32)> {
        let base = [
            (0.50, 0.07),
            (0.74, 0.10),
            (0.91, 0.22),
            (0.94, 0.46),
            (0.86, 0.70),
            (0.68, 0.86),
            (0.50, 0.94),
            (0.32, 0.86),
            (0.14, 0.70),
            (0.06, 0.46),
            (0.09, 0.22),
            (0.26, 0.10),
        ];
        let cx = 0.5;
        let cy = 0.5;
        base.iter()
            .map(|(x, y)| {
                (
                    (s * 0.5 + (x * s - cx * s) * factor),
                    (s * 0.5 + (y * s - cy * s) * factor),
                )
            })
            .collect()
    };
    fill_polygon(&mut canvas, &shield(1.0), BLACK);
    fill_polygon(&mut canvas, &shield(0.88), WHITE);

    let scale = 34;
    let text_h = 7 * scale;
    draw_text_centered(&mut canvas, number, 0, size, (size - text_h) / 2 - 12, scale, BLACK);

    image::imageops::resize(&canvas, OUT, OUT, FilterType::Lanczos3)
}

fn render_street_sign(text: &str) -> RgbaImage {
    const OUT_W: u32 = 1024;
    const OUT_H: u32 = 256;
    let (w, h) = (OUT_W as i32 * 2, OUT_H as i32 * 2);
    let mut canvas = RgbaImage::from_pixel(w as u32, h as u32, Rgba([15, 107, 60, 0]));

    fill_rounded_rect(&mut canvas, 16, 16, w - 32, h - 32, 34.0, WHITE);
    fill_rounded_rect(&mut canvas, 34, 34, w - 68, h - 68, 20.0, SIGN_GREEN_DARK);

    let scale = 18;
    let text_h = 7 * scale;
    draw_text_centered(&mut canvas, text, 34, w - 34, (h - text_h) / 2, scale, WHITE);

    image::imageops::resize(&canvas, OUT_W, OUT_H, FilterType::Lanczos3)
}

// ============================================================================
// Region preview map
// ============================================================================

fn class_order(class: RoadClass) -> u8 {
    match class {
        RoadClass::Dirt => 0,
        RoadClass::Local => 1,
        RoadClass::Arterial => 2,
        RoadClass::Highway => 3,
    }
}

fn road_color(class: RoadClass) -> Color {
    match class {
        RoadClass::Highway => [242, 170, 46, 255],
        RoadClass::Arterial => [234, 226, 209, 255],
        RoadClass::Local => [184, 178, 164, 255],
        RoadClass::Dirt => [166, 120, 76, 255],
    }
}

fn preview_to_pixel(p: Vec2, min: Vec2, scale: f32) -> Vec2 {
    Vec2::new((p.x - min.x) * scale, (p.y - min.y) * scale)
}

fn draw_thick_polyline(
    img: &mut RgbaImage,
    points: &[Vec2],
    width: f32,
    color: Color,
    closed: bool,
) {
    if points.len() < 2 {
        return;
    }
    let radius = width * 0.5;
    let segment_count = if closed { points.len() } else { points.len() - 1 };
    for i in 0..segment_count {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        let min_x = (a.x.min(b.x) - radius - 1.0).floor() as i32;
        let max_x = (a.x.max(b.x) + radius + 1.0).ceil() as i32;
        let min_y = (a.y.min(b.y) - radius - 1.0).floor() as i32;
        let max_y = (a.y.max(b.y) + radius + 1.0).ceil() as i32;
        let ab = b - a;
        let len_sq = ab.length_squared().max(1e-6);
        for py in min_y.max(0)..=max_y.min(img.height() as i32 - 1) {
            for px in min_x.max(0)..=max_x.min(img.width() as i32 - 1) {
                let q = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                let t = ((q - a).dot(ab) / len_sq).clamp(0.0, 1.0);
                let dist = q.distance(a + ab * t);
                if dist <= radius + 0.6 {
                    let coverage = ((radius + 0.6 - dist) / 1.2).clamp(0.0, 1.0);
                    blend_px(img, px, py, color, coverage * (color[3] as f32 / 255.0));
                }
            }
        }
    }
}

fn draw_dashed_polyline(
    img: &mut RgbaImage,
    points: &[Vec2],
    width: f32,
    color: Color,
    closed: bool,
    dash: f32,
    gap: f32,
) {
    if points.len() < 2 {
        return;
    }
    let radius = width * 0.5;
    let period = (dash + gap).max(1.0);
    let segment_count = if closed { points.len() } else { points.len() - 1 };
    let mut travelled = 0.0f32;
    for i in 0..segment_count {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        let ab = b - a;
        let seg_len = ab.length();
        let len_sq = seg_len * seg_len;
        if seg_len < 1e-4 {
            continue;
        }
        let min_x = (a.x.min(b.x) - radius - 1.0).floor() as i32;
        let max_x = (a.x.max(b.x) + radius + 1.0).ceil() as i32;
        let min_y = (a.y.min(b.y) - radius - 1.0).floor() as i32;
        let max_y = (a.y.max(b.y) + radius + 1.0).ceil() as i32;
        for py in min_y.max(0)..=max_y.min(img.height() as i32 - 1) {
            for px in min_x.max(0)..=max_x.min(img.width() as i32 - 1) {
                let q = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                let t = ((q - a).dot(ab) / len_sq).clamp(0.0, 1.0);
                let dist = q.distance(a + ab * t);
                if dist <= radius + 0.5 {
                    let along = travelled + t * seg_len;
                    if along.rem_euclid(period) <= dash {
                        let coverage = ((radius + 0.5 - dist) / 1.0).clamp(0.0, 1.0);
                        blend_px(img, px, py, color, coverage * (color[3] as f32 / 255.0));
                    }
                }
            }
        }
        travelled += seg_len;
    }
}

fn terrain_color(height: f32, shade: f32) -> [u8; 3] {
    if height <= REGION_WATER_LEVEL {
        let depth = ((REGION_WATER_LEVEL - height) / 9.0).clamp(0.0, 1.0);
        let shallow = [72.0, 140.0, 154.0];
        let deep = [20.0, 62.0, 96.0];
        return [
            ((shallow[0] + (deep[0] - shallow[0]) * depth) * shade).clamp(0.0, 255.0) as u8,
            ((shallow[1] + (deep[1] - shallow[1]) * depth) * shade).clamp(0.0, 255.0) as u8,
            ((shallow[2] + (deep[2] - shallow[2]) * depth) * shade).clamp(0.0, 255.0) as u8,
        ];
    }
    let t = ((height - REGION_WATER_LEVEL) / 28.0).clamp(0.0, 1.0);
    let low = [92.0, 126.0, 72.0];
    let mid = [126.0, 138.0, 86.0];
    let high = [156.0, 145.0, 112.0];
    let (a, b, k) = if t < 0.5 {
        (low, mid, t / 0.5)
    } else {
        (mid, high, (t - 0.5) / 0.5)
    };
    [
        ((a[0] + (b[0] - a[0]) * k) * shade).clamp(0.0, 255.0) as u8,
        ((a[1] + (b[1] - a[1]) * k) * shade).clamp(0.0, 255.0) as u8,
        ((a[2] + (b[2] - a[2]) * k) * shade).clamp(0.0, 255.0) as u8,
    ]
}

fn render_preview(sampler: &HeightmapSampler, layout: &RegionLayout, size: u32) -> RgbaImage {
    let [min, max] = layout.preview_bounds();
    let span = (max.x - min.x).max(1.0);
    let scale = size as f32 / span;
    let sz = size as usize;
    let sidebar_w: u32 = 300;

    // Sample the real procedural terrain once.
    let mut heights = vec![0.0f32; sz * sz];
    for py in 0..size {
        for px in 0..size {
            let wx = min.x + (px as f32 + 0.5) / scale;
            let wz = min.y + (py as f32 + 0.5) / scale;
            heights[py as usize * sz + px as usize] = sampler.sample(wx, wz);
        }
    }

    let mut img = RgbaImage::new(size, size);
    let cell = span / size as f32;
    for py in 0..size {
        for px in 0..size {
            let idx = |x: i32, y: i32| -> f32 {
                let cx = x.clamp(0, size as i32 - 1) as usize;
                let cy = y.clamp(0, size as i32 - 1) as usize;
                heights[cy * sz + cx]
            };
            let x = px as i32;
            let y = py as i32;
            let h = idx(x, y);
            let dx = (idx(x + 1, y) - idx(x - 1, y)) / (2.0 * cell);
            let dz = (idx(x, y + 1) - idx(x, y - 1)) / (2.0 * cell);
            let shade = (1.0 + (dx + dz) * 1.8).clamp(0.76, 1.18);
            let [r, g, b] = terrain_color(h, shade);
            img.put_pixel(px, py, Rgba([r, g, b, 255]));
        }
    }

    // Roads: dirt and locals first, highway on top.
    let mut roads: Vec<&Road> = layout.roads.iter().collect();
    roads.sort_by_key(|road| class_order(road.class));

    let px_per_m = size as f32 / span;
    let to_px = |p: Vec2| preview_to_pixel(p, min, scale);
    let surface: Vec<(&Road, Vec<Vec2>)> = roads
        .iter()
        .map(|road| {
            let pts = road
                .points
                .iter()
                .map(|p| to_px(Vec2::new(p.x, p.z)))
                .collect::<Vec<_>>();
            (*road, pts)
        })
        .collect();

    for (road, pts) in &surface {
        let outline = road.width * px_per_m + 2.6;
        draw_thick_polyline(&mut img, pts, outline, [36, 31, 26, 255], road.closed);
    }
    for (road, pts) in &surface {
        let width = (road.width * px_per_m).max(2.0);
        draw_thick_polyline(&mut img, pts, width, road_color(road.class), road.closed);
    }
    for (road, pts) in &surface {
        match road.class {
            RoadClass::Highway => {
                draw_dashed_polyline(
                    &mut img,
                    pts,
                    (1.0 * px_per_m).max(1.4),
                    [255, 236, 170, 235],
                    road.closed,
                    12.0,
                    9.0,
                );
            }
            RoadClass::Arterial => {
                draw_dashed_polyline(
                    &mut img,
                    pts,
                    (0.5 * px_per_m).max(1.0),
                    [120, 105, 82, 190],
                    road.closed,
                    9.0,
                    11.0,
                );
            }
            _ => {}
        }
    }

    // Sign markers.
    for sign in &layout.signs {
        let p = preview_to_pixel(Vec2::new(sign.position.x, sign.position.z), min, scale);
        fill_disc(&mut img, p.x, p.y, 7.5, [28, 18, 24, 255]);
        fill_disc(&mut img, p.x, p.y, 5.6, [255, 82, 170, 255]);
        fill_disc(&mut img, p.x, p.y, 2.2, [255, 244, 250, 255]);
    }

    draw_north_arrow(&mut img);

    // Put the legend in its own sidebar so it does not cover any roads or signs.
    let mut out = RgbaImage::new(sidebar_w + size, size);
    for y in 0..size {
        for x in 0..sidebar_w {
            out.put_pixel(x, y, Rgba([17, 23, 27, 255]));
        }
    }
    image::imageops::replace(&mut out, &img, sidebar_w as i64, 0);
    draw_legend_sidebar(&mut out, layout, sidebar_w as i32);
    out
}

fn draw_legend_sidebar(img: &mut RgbaImage, layout: &RegionLayout, sidebar_w: i32) {
    let x0 = 0;
    let x1 = sidebar_w;
    // Accent bars at the top and next to the map.
    fill_rect(img, x0, 0, sidebar_w, 8, SIGN_GREEN);
    fill_rect(img, sidebar_w - 4, 0, 4, img.height() as i32, [10, 14, 17, 255]);

    draw_text_centered(img, "FREEROAM", x0, x1, 34, 4, [246, 240, 220, 255]);
    draw_text_centered(img, "REGION", x0, x1, 76, 4, [246, 240, 220, 255]);
    draw_text_centered(img, "MAP MODEL 01", x0, x1, 122, 2, [160, 206, 174, 255]);
    fill_rect(img, 24, 150, sidebar_w - 48, 2, [70, 86, 86, 255]);

    let heading = |img: &mut RgbaImage, text: &str, y: i32| {
        draw_text(img, text, 24, y, 2, [244, 194, 12, 255]);
    };
    let swatch_row = |img: &mut RgbaImage, y: i32, color: Color, label: &str| {
        fill_rect(img, 24, y + 1, 26, 14, [8, 11, 13, 255]);
        fill_rect(img, 27, y + 4, 20, 8, color);
        draw_text(img, label, 62, y, 2, [232, 232, 224, 255]);
    };

    heading(img, "ROADS", 172);
    swatch_row(img, 198, road_color(RoadClass::Highway), "HIGHWAY 4-LANE");
    swatch_row(img, 224, road_color(RoadClass::Arterial), "ARTERIAL");
    swatch_row(img, 250, road_color(RoadClass::Local), "LOCAL STREET");
    swatch_row(img, 276, road_color(RoadClass::Dirt), "DIRT TRACK");
    draw_text(img, "VISTA HIGHWAY FR-101", 24, 316, 2, [255, 210, 130, 255]);
    let highway = layout
        .highway()
        .map(|road| format!("{} M LOOP", road.length.round()))
        .unwrap_or_default();
    draw_text(img, &highway, 24, 340, 2, [164, 182, 172, 255]);
    fill_rect(img, 24, 374, sidebar_w - 48, 2, [70, 86, 86, 255]);

    heading(img, "MAP KEY", 392);
    swatch_row(img, 418, [255, 82, 170, 255], "ROAD SIGNS");
    swatch_row(img, 444, [62, 118, 148, 255], "WATER");
    swatch_row(img, 470, [92, 126, 72, 255], "LAND / HILLS");

    // Sign-kind list, two lines to stay inside the sidebar.
    draw_text(img, "GUIDE / EXIT / SHIELD", 24, 518, 2, [200, 202, 196, 255]);
    draw_text(img, "SPEED LIMIT / STREETS", 24, 542, 2, [200, 202, 196, 255]);
    fill_rect(img, 24, 578, sidebar_w - 48, 2, [70, 86, 86, 255]);

    heading(img, "REGION STATS", 596);
    let stat = |img: &mut RgbaImage, y: i32, value: String, label: &str| {
        draw_text(img, &value, 24, y, 2, [246, 240, 220, 255]);
        let value_w = text_width(&value, 2);
        draw_text(img, label, 24 + value_w + 10, y, 2, [160, 206, 174, 255]);
    };
    stat(img, 624, layout.roads.len().to_string(), "ROADS");
    stat(img, 650, layout.junctions.len().to_string(), "JUNCTIONS");
    stat(img, 676, layout.signs.len().to_string(), "SIGNS");

    let exits = layout
        .junctions
        .iter()
        .filter_map(|junction| junction.exit_number)
        .count();
    stat(img, 702, exits.to_string(), "HIGHWAY EXITS");

    fill_rect(img, 24, 742, sidebar_w - 48, 2, [70, 86, 86, 255]);
    draw_text(img, "SPAWN (26, 113)", 24, 762, 2, [164, 182, 172, 255]);
    draw_text(img, "TEST HILL (20, 140)", 24, 786, 2, [164, 182, 172, 255]);

    draw_text_centered(img, "NORTH UP", x0, x1, img.height() as i32 - 40, 2, [110, 128, 122, 255]);
}

fn draw_north_arrow(img: &mut RgbaImage) {
    let w = img.width() as i32;
    let cx = w - 64;
    // Dark badge behind the arrow.
    fill_rounded_rect(img, cx - 32, 18, 64, 122, 16.0, [16, 22, 26, 235]);
    draw_text_centered(img, "N", cx - 32, cx + 32, 24, 3, [246, 240, 220, 255]);
    // Arrow shaft and head.
    for py in 72..=122 {
        for px in (cx - 2)..=(cx + 2) {
            set_px(img, px, py, [246, 240, 220, 255]);
        }
    }
    let head = [(cx as f32, 62.0), (cx as f32 - 12.0, 84.0), (cx as f32 + 12.0, 84.0)];
    fill_polygon(img, &head, [246, 240, 220, 255]);
}
