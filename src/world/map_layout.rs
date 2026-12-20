//! Hand-modelled region layout for the first FreeRoam map.
//!
//! The region sits on dry ground around the player spawn `(26, 113)` and the test
//! hill near `(20, 140)`. All road waypoints are resampled at a fixed step and snapped
//! to the active heightmap sampler (real elevation or the procedural fallback) that
//! the terrain renderer and physics world use.

use crate::graphics::terrain::HeightmapSampler;
use glam::{Vec2, Vec3};

pub const REGION_TILE_SIZE: f32 = 256.0;
pub const REGION_HEIGHT_SCALE: f32 = 250.0;
pub const REGION_WATER_LEVEL: f32 = crate::graphics::terrain::PROCEDURAL_SEA_LEVEL;
/// Distance between sampled road points in meters.
pub const ROAD_SAMPLE_STEP: f32 = 8.0;

/// Road classification. The class controls the default width, lane count, speed
/// limit and surface texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoadClass {
    Highway,
    Arterial,
    Local,
    Dirt,
}

impl RoadClass {
    pub const ALL: [RoadClass; 4] = [
        RoadClass::Highway,
        RoadClass::Arterial,
        RoadClass::Local,
        RoadClass::Dirt,
    ];

    pub fn label(self) -> &'static str {
        match self {
            RoadClass::Highway => "highway",
            RoadClass::Arterial => "arterial",
            RoadClass::Local => "local",
            RoadClass::Dirt => "dirt",
        }
    }

    pub fn default_width(self) -> f32 {
        match self {
            RoadClass::Highway => 16.0,
            RoadClass::Arterial => 11.0,
            RoadClass::Local => 8.0,
            RoadClass::Dirt => 5.0,
        }
    }

    pub fn default_lanes(self) -> u8 {
        match self {
            RoadClass::Highway => 4,
            RoadClass::Arterial | RoadClass::Local => 2,
            RoadClass::Dirt => 1,
        }
    }

    pub fn default_speed_limit_kmh(self) -> u32 {
        match self {
            RoadClass::Highway => 55,
            RoadClass::Arterial => 40,
            RoadClass::Local => 30,
            RoadClass::Dirt => 20,
        }
    }

    pub fn surface_texture(self) -> &'static str {
        match self {
            RoadClass::Highway => "textures/roads/highway_lanes_4lane.png",
            RoadClass::Arterial | RoadClass::Local => "textures/roads/road_two_lane.png",
            RoadClass::Dirt => "textures/roads/dirt_track_albedo.png",
        }
    }
}

/// A continuous road centreline with terrain-sampled height at every point.
#[derive(Debug, Clone)]
pub struct Road {
    pub id: u32,
    pub name: String,
    pub route: Option<String>,
    pub class: RoadClass,
    /// Full paved or dirt width in meters.
    pub width: f32,
    pub lanes: u8,
    pub speed_limit_kmh: u32,
    /// True when the last point connects back to the first point.
    pub closed: bool,
    pub surface_texture: &'static str,
    /// Centreline points from start to end. Closed roads do not repeat the first point.
    pub points: Vec<Vec3>,
    /// Distance from the start to each point (same length as `points`).
    pub cumulative_lengths: Vec<f32>,
    pub length: f32,
}

impl Road {
    /// Squared distance from a point (x, z) to a segment in the XZ plane, plus the
    /// interpolated segment point and parameter.
    fn closest_on_segment(&self, a: Vec3, b: Vec3, q: Vec2) -> (f32, Vec3) {
        let axz = Vec2::new(a.x, a.z);
        let bxz = Vec2::new(b.x, b.z);
        let ab = bxz - axz;
        let len_sq = ab.length_squared();
        let t = if len_sq > 1e-8 {
            ((q - axz).dot(ab) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let point = a.lerp(b, t);
        let distance = q.distance(Vec2::new(point.x, point.z));
        (distance, point)
    }

    /// Closest point on the centreline and its distance from (x, z).
    pub fn nearest_point(&self, x: f32, z: f32) -> (f32, Vec3) {
        let q = Vec2::new(x, z);
        let mut best = (f32::MAX, self.points.first().copied().unwrap_or(Vec3::ZERO));
        for pair in self.points.windows(2) {
            let (distance, point) = self.closest_on_segment(pair[0], pair[1], q);
            if distance < best.0 {
                best = (distance, point);
            }
        }
        if self.closed && self.points.len() > 2 {
            let (distance, point) = self.closest_on_segment(
                *self.points.last().unwrap(),
                self.points[0],
                q,
            );
            if distance < best.0 {
                best = (distance, point);
            }
        }
        best
    }

    /// Planar distance from (x, z) to the road centreline.
    pub fn distance_to(&self, x: f32, z: f32) -> f32 {
        self.nearest_point(x, z).0
    }

    /// Position at a distance along the centreline. Distances wrap on closed roads
    /// and clamp to the end points on open roads.
    pub fn point_at(&self, distance: f32) -> Vec3 {
        if self.points.is_empty() {
            return Vec3::ZERO;
        }
        if self.points.len() == 1 {
            return self.points[0];
        }
        let mut d = distance;
        if self.closed && self.length > 0.0 {
            d = d.rem_euclid(self.length);
        } else {
            d = d.clamp(0.0, self.length);
        }
        let segment_count = if self.closed {
            self.points.len()
        } else {
            self.points.len() - 1
        };
        for i in 0..segment_count {
            let a = self.points[i];
            let b = self.points[(i + 1) % self.points.len()];
            let start = self.cumulative_lengths[i];
            let end = if i + 1 < self.cumulative_lengths.len() {
                self.cumulative_lengths[i + 1]
            } else {
                self.length
            };
            if d <= end || i + 1 == segment_count {
                let span = (end - start).max(1e-6);
                return a.lerp(b, ((d - start) / span).clamp(0.0, 1.0));
            }
        }
        *self.points.last().unwrap()
    }
}

/// A named road junction, usually a shared waypoint of two or more roads.
#[derive(Debug, Clone)]
pub struct Junction {
    pub id: u32,
    pub name: String,
    pub position: Vec3,
    pub road_ids: Vec<u32>,
    /// Highway exit number when this junction is a highway exit.
    pub exit_number: Option<u8>,
}

/// Kind of roadside or overhead sign.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HighwaySignKind {
    Guide,
    Exit,
    RouteShield,
    SpeedLimit,
    StreetName,
}

impl HighwaySignKind {
    pub fn label(self) -> &'static str {
        match self {
            HighwaySignKind::Guide => "guide",
            HighwaySignKind::Exit => "exit",
            HighwaySignKind::RouteShield => "route shield",
            HighwaySignKind::SpeedLimit => "speed limit",
            HighwaySignKind::StreetName => "street name",
        }
    }
}

/// Placement and content of one highway or street sign.
#[derive(Debug, Clone)]
pub struct HighwaySign {
    pub id: u32,
    pub kind: HighwaySignKind,
    /// Sign base position on the terrain (x, y, z).
    pub position: Vec3,
    /// Yaw of the sign face in radians (0 faces +Z).
    pub facing_yaw: f32,
    pub width_m: f32,
    pub height_m: f32,
    /// Path under `assets/`, for example `textures/signs/exit_12.png`.
    pub texture: &'static str,
    pub lines: Vec<String>,
    pub road_id: Option<u32>,
    pub junction_id: Option<u32>,
}

/// Complete first-pass region: roads, junctions and signs.
#[derive(Debug, Clone)]
pub struct RegionLayout {
    pub roads: Vec<Road>,
    pub junctions: Vec<Junction>,
    pub signs: Vec<HighwaySign>,
    /// World-space XZ bounds of road and sign points.
    pub bounds: [Vec2; 2],
}

fn xz(x: f32, z: f32) -> Vec2 {
    Vec2::new(x, z)
}

fn make_road(
    sampler: &HeightmapSampler,
    id: u32,
    name: &str,
    route: Option<&str>,
    class: RoadClass,
    closed: bool,
    waypoints: &[Vec2],
) -> Road {
    let mut points = Vec::new();
    let segment_count = if closed {
        waypoints.len()
    } else {
        waypoints.len().saturating_sub(1)
    };
    for i in 0..segment_count {
        let a = waypoints[i];
        let b = waypoints[(i + 1) % waypoints.len()];
        let segment_length = a.distance(b);
        let steps = ((segment_length / ROAD_SAMPLE_STEP).ceil() as usize).max(1);
        // Closed roads leave out the end point of each segment because it is the
        // start point of the next segment (or the first point of the loop). Open
        // roads skip a segment's start point after the first segment to avoid duplicates.
        let first_step = if !closed && i > 0 { 1 } else { 0 };
        let last_step = if closed { steps } else { steps + 1 };
        for step in first_step..last_step {
            let t = step as f32 / steps as f32;
            let p = a.lerp(b, t);
            points.push(Vec3::new(p.x, sampler.sample(p.x, p.y), p.y));
        }
    }
    if !closed && waypoints.len() == 1 {
        let p = waypoints[0];
        points.push(Vec3::new(p.x, sampler.sample(p.x, p.y), p.y));
    }

    let mut cumulative_lengths = Vec::with_capacity(points.len());
    let mut length = 0.0;
    for (i, p) in points.iter().enumerate() {
        if i > 0 {
            length += p.distance(points[i - 1]);
        }
        cumulative_lengths.push(length);
    }
    if closed && points.len() > 1 {
        length += points[0].distance(*points.last().unwrap());
    }

    Road {
        id,
        name: name.to_string(),
        route: route.map(str::to_string),
        class,
        width: class.default_width(),
        lanes: class.default_lanes(),
        speed_limit_kmh: class.default_speed_limit_kmh(),
        closed,
        surface_texture: class.surface_texture(),
        points,
        cumulative_lengths,
        length,
    }
}

fn make_junction(
    sampler: &HeightmapSampler,
    id: u32,
    name: &str,
    position: Vec2,
    road_ids: &[u32],
    exit_number: Option<u8>,
) -> Junction {
    Junction {
        id,
        name: name.to_string(),
        position: Vec3::new(position.x, sampler.sample(position.x, position.y), position.y),
        road_ids: road_ids.to_vec(),
        exit_number,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_sign(
    sampler: &HeightmapSampler,
    id: u32,
    kind: HighwaySignKind,
    x: f32,
    z: f32,
    facing_yaw: f32,
    width_m: f32,
    height_m: f32,
    texture: &'static str,
    lines: &[&str],
    road_id: Option<u32>,
    junction_id: Option<u32>,
) -> HighwaySign {
    HighwaySign {
        id,
        kind,
        position: Vec3::new(x, sampler.sample(x, z), z),
        facing_yaw,
        width_m,
        height_m,
        texture,
        lines: lines.iter().map(|line| line.to_string()).collect(),
        road_id,
        junction_id,
    }
}

impl RegionLayout {
    /// Build the hand-modelled region layout with heights from `sampler`.
    pub fn new(sampler: &HeightmapSampler) -> Self {
        // Road IDs
        const HIGHWAY: u32 = 1;
        const HILLCREST: u32 = 2;
        const HARBOR: u32 = 3;
        const MARKET: u32 = 4;
        const PALM: u32 = 5;
        const CEDAR: u32 = 6;
        const MESA: u32 = 7;
        const DEPOT: u32 = 8;
        const QUARRY: u32 = 9;
        const FOUNDRY: u32 = 10;
        const TRACK: u32 = 11;

        // A loop around the dry plateau. The listed waypoints line up with every
        // highway junction so exits sit on exact road coordinates.
        let highway_waypoints = [
            xz(52.0, 58.0),   // Exit 12 - Hillcrest Avenue
            xz(110.0, 48.0),
            xz(165.0, 75.0),
            xz(172.0, 90.0),  // Palm Parkway interchange
            xz(185.0, 120.0), // Market Street interchange
            xz(180.0, 150.0), // Exit 14 - Harbor Boulevard
            xz(160.0, 185.0),
            xz(110.0, 205.0),
            xz(66.0, 185.0),
            xz(52.0, 150.0),  // Exit 13 - Harbor Boulevard
            xz(49.0, 120.0),  // Market Street interchange
            xz(48.0, 105.0),
            xz(50.0, 90.0),   // Palm Parkway interchange
        ];

        let roads = vec![
            make_road(
                sampler,
                HIGHWAY,
                "Vista Highway",
                Some("FR-101"),
                RoadClass::Highway,
                true,
                &highway_waypoints,
            ),
            make_road(
                sampler,
                HILLCREST,
                "Hillcrest Avenue",
                None,
                RoadClass::Arterial,
                false,
                &[
                    xz(52.0, 58.0),
                    xz(34.0, 58.0),
                    xz(34.0, 90.0),
                    xz(34.0, 105.0),
                    xz(34.0, 120.0),
                    xz(34.0, 135.0),
                    xz(34.0, 150.0),
                ],
            ),
            make_road(
                sampler,
                HARBOR,
                "Harbor Boulevard",
                None,
                RoadClass::Arterial,
                false,
                &[
                    xz(34.0, 150.0),
                    xz(52.0, 150.0),
                    xz(80.0, 150.0),
                    xz(120.0, 150.0),
                    xz(150.0, 150.0),
                    xz(180.0, 150.0),
                ],
            ),
            make_road(
                sampler,
                MARKET,
                "Market Street",
                None,
                RoadClass::Arterial,
                false,
                &[
                    xz(34.0, 120.0),
                    xz(49.0, 120.0),
                    xz(80.0, 120.0),
                    xz(120.0, 120.0),
                    xz(135.0, 120.0),
                    xz(150.0, 120.0),
                    xz(185.0, 120.0),
                ],
            ),
            make_road(
                sampler,
                PALM,
                "Palm Parkway",
                None,
                RoadClass::Arterial,
                false,
                &[
                    xz(34.0, 90.0),
                    xz(50.0, 90.0),
                    xz(80.0, 90.0),
                    xz(120.0, 90.0),
                    xz(172.0, 90.0),
                ],
            ),
            make_road(
                sampler,
                CEDAR,
                "Cedar Street",
                None,
                RoadClass::Local,
                false,
                &[xz(80.0, 90.0), xz(80.0, 120.0), xz(80.0, 150.0)],
            ),
            make_road(
                sampler,
                MESA,
                "Mesa Way",
                None,
                RoadClass::Local,
                false,
                &[xz(120.0, 90.0), xz(120.0, 120.0), xz(120.0, 150.0)],
            ),
            make_road(
                sampler,
                DEPOT,
                "Depot Street",
                None,
                RoadClass::Local,
                false,
                &[xz(34.0, 105.0), xz(80.0, 105.0)],
            ),
            make_road(
                sampler,
                QUARRY,
                "Quarry Lane",
                None,
                RoadClass::Local,
                false,
                &[xz(34.0, 135.0), xz(80.0, 135.0)],
            ),
            make_road(
                sampler,
                FOUNDRY,
                "Foundry Street",
                None,
                RoadClass::Local,
                false,
                &[xz(150.0, 120.0), xz(150.0, 150.0)],
            ),
            make_road(
                sampler,
                TRACK,
                "Quarry Track",
                None,
                RoadClass::Dirt,
                true,
                &[
                    xz(135.0, 120.0),
                    xz(148.0, 126.0),
                    xz(150.0, 138.0),
                    xz(140.0, 146.0),
                    xz(128.0, 140.0),
                    xz(128.0, 128.0),
                ],
            ),
        ];

        let junctions = vec![
            make_junction(sampler, 1, "Exit 12 - Hillcrest Avenue", xz(52.0, 58.0), &[HIGHWAY, HILLCREST], Some(12)),
            make_junction(sampler, 2, "Hillcrest Avenue & Palm Parkway", xz(34.0, 90.0), &[HILLCREST, PALM], None),
            make_junction(sampler, 3, "Hillcrest Avenue & Depot Street", xz(34.0, 105.0), &[HILLCREST, DEPOT], None),
            make_junction(sampler, 4, "Hillcrest Avenue & Market Street", xz(34.0, 120.0), &[HILLCREST, MARKET], None),
            make_junction(sampler, 5, "Hillcrest Avenue & Quarry Lane", xz(34.0, 135.0), &[HILLCREST, QUARRY], None),
            make_junction(sampler, 6, "Hillcrest Avenue & Harbor Boulevard", xz(34.0, 150.0), &[HILLCREST, HARBOR], None),
            make_junction(sampler, 7, "Exit 13 - Harbor Boulevard West", xz(52.0, 150.0), &[HIGHWAY, HARBOR], Some(13)),
            make_junction(sampler, 8, "Palm Parkway & Vista Highway West", xz(50.0, 90.0), &[HIGHWAY, PALM], None),
            make_junction(sampler, 9, "Market Street & Vista Highway West", xz(49.0, 120.0), &[HIGHWAY, MARKET], None),
            make_junction(sampler, 10, "Depot Street & Cedar Street", xz(80.0, 105.0), &[DEPOT, CEDAR], None),
            make_junction(sampler, 11, "Cedar Street & Palm Parkway", xz(80.0, 90.0), &[CEDAR, PALM], None),
            make_junction(sampler, 12, "Cedar Street & Market Street", xz(80.0, 120.0), &[CEDAR, MARKET], None),
            make_junction(sampler, 13, "Cedar Street & Quarry Lane", xz(80.0, 135.0), &[CEDAR, QUARRY], None),
            make_junction(sampler, 14, "Cedar Street & Harbor Boulevard", xz(80.0, 150.0), &[CEDAR, HARBOR], None),
            make_junction(sampler, 15, "Mesa Way & Palm Parkway", xz(120.0, 90.0), &[MESA, PALM], None),
            make_junction(sampler, 16, "Mesa Way & Market Street", xz(120.0, 120.0), &[MESA, MARKET], None),
            make_junction(sampler, 17, "Quarry Track & Market Street", xz(135.0, 120.0), &[TRACK, MARKET], None),
            make_junction(sampler, 18, "Mesa Way & Harbor Boulevard", xz(120.0, 150.0), &[MESA, HARBOR], None),
            make_junction(sampler, 19, "Foundry Street & Market Street", xz(150.0, 120.0), &[FOUNDRY, MARKET], None),
            make_junction(sampler, 20, "Foundry Street & Harbor Boulevard", xz(150.0, 150.0), &[FOUNDRY, HARBOR], None),
            make_junction(sampler, 21, "Palm Parkway & Vista Highway East", xz(172.0, 90.0), &[HIGHWAY, PALM], None),
            make_junction(sampler, 22, "Market Street & Vista Highway East", xz(185.0, 120.0), &[HIGHWAY, MARKET], None),
            make_junction(sampler, 23, "Exit 14 - Harbor Boulevard East", xz(180.0, 150.0), &[HIGHWAY, HARBOR], Some(14)),
        ];

        let signs = vec![
            make_sign(sampler, 1, HighwaySignKind::Guide, 43.0, 66.0, 0.0, 5.4, 2.7, "textures/signs/guide_freeroam_101.png", &["FREEROAM 101", "CITY CENTER", "NORTH EXIT"], Some(HIGHWAY), Some(1)),
            make_sign(sampler, 2, HighwaySignKind::Exit, 43.0, 61.0, 0.0, 1.8, 0.65, "textures/signs/exit_12.png", &["EXIT 12"], Some(HIGHWAY), Some(1)),
            make_sign(sampler, 3, HighwaySignKind::RouteShield, 43.0, 71.0, 0.0, 1.1, 1.1, "textures/signs/route_shield_101.png", &["101"], Some(HIGHWAY), Some(1)),
            make_sign(sampler, 4, HighwaySignKind::Guide, 171.0, 143.0, 0.0, 5.4, 2.7, "textures/signs/guide_harbor_exit14.png", &["HARBOR BLVD", "PORT", "EXIT 14"], Some(HIGHWAY), Some(23)),
            make_sign(sampler, 5, HighwaySignKind::Exit, 171.0, 147.5, 0.0, 1.8, 0.65, "textures/signs/exit_14.png", &["EXIT 14"], Some(HIGHWAY), Some(23)),
            make_sign(sampler, 6, HighwaySignKind::SpeedLimit, 70.0, 64.0, 0.0, 0.9, 1.2, "textures/signs/speed_limit_55.png", &["SPEED LIMIT", "55"], Some(HIGHWAY), None),
            make_sign(sampler, 7, HighwaySignKind::StreetName, 38.5, 126.5, 0.0, 2.2, 0.5, "textures/signs/street_hillcrest_ave.png", &["HILLCREST AVE"], Some(HILLCREST), Some(4)),
            make_sign(sampler, 8, HighwaySignKind::StreetName, 84.0, 126.0, 0.0, 2.2, 0.5, "textures/signs/street_market_st.png", &["MARKET ST"], Some(MARKET), Some(12)),
        ];

        let mut min = Vec2::new(f32::MAX, f32::MAX);
        let mut max = Vec2::new(f32::MIN, f32::MIN);
        for road in &roads {
            for p in &road.points {
                min = min.min(Vec2::new(p.x, p.z));
                max = max.max(Vec2::new(p.x, p.z));
            }
        }
        for sign in &signs {
            min = min.min(Vec2::new(sign.position.x, sign.position.z));
            max = max.max(Vec2::new(sign.position.x, sign.position.z));
        }

        Self {
            roads,
            junctions,
            signs,
            bounds: [min, max],
        }
    }

    pub fn road(&self, id: u32) -> Option<&Road> {
        self.roads.iter().find(|road| road.id == id)
    }

    pub fn road_by_name(&self, name: &str) -> Option<&Road> {
        self.roads
            .iter()
            .find(|road| road.name.eq_ignore_ascii_case(name))
    }

    pub fn junction(&self, id: u32) -> Option<&Junction> {
        self.junctions.iter().find(|junction| junction.id == id)
    }

    pub fn highway(&self) -> Option<&Road> {
        self.roads.iter().find(|road| road.class == RoadClass::Highway)
    }

    /// Road closest to a world XZ point and the distance to its centreline.
    pub fn nearest_road(&self, x: f32, z: f32) -> Option<(&Road, f32)> {
        self.roads
            .iter()
            .map(|road| (road, road.distance_to(x, z)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Distance to the nearest road centreline (f32::MAX when there are no roads).
    pub fn road_distance(&self, x: f32, z: f32) -> f32 {
        self.nearest_road(x, z).map(|(_, d)| d).unwrap_or(f32::MAX)
    }

    pub fn road_count_of_class(&self, class: RoadClass) -> usize {
        self.roads.iter().filter(|road| road.class == class).count()
    }

    pub fn sign_count_of_kind(&self, kind: HighwaySignKind) -> usize {
        self.signs.iter().filter(|sign| sign.kind == kind).count()
    }

    /// Fixed square preview frame for the map image, in world XZ meters.
    /// North is -Z (the top of the preview).
    pub fn preview_bounds(&self) -> [Vec2; 2] {
        [Vec2::new(-10.0, 10.0), Vec2::new(230.0, 250.0)]
    }

    /// One-line description for logs and debug overlays.
    pub fn summary(&self) -> String {
        let highway = self
            .highway()
            .map(|road| {
                let route = road.route.as_deref().unwrap_or("");
                format!("{}, {} m", if route.is_empty() { road.name.as_str() } else { route }, road.length.round())
            })
            .unwrap_or_else(|| "none".to_string());
        format!(
            "{} roads (1 highway [{}], {} arterial, {} local, {} dirt), {} junctions, {} signs",
            self.roads.len(),
            highway,
            self.road_count_of_class(RoadClass::Arterial),
            self.road_count_of_class(RoadClass::Local),
            self.road_count_of_class(RoadClass::Dirt),
            self.junctions.len(),
            self.signs.len(),
        )
    }
}

/// Build the default region layout from the procedural fallback terrain.
pub fn default_region_layout() -> RegionLayout {
    let sampler = HeightmapSampler::new(REGION_TILE_SIZE, REGION_HEIGHT_SCALE);
    RegionLayout::new(&sampler)
}
